"""Regression cases for AOE validity, blinded calibration and paid dispatch gates."""

from argparse import Namespace
from copy import deepcopy

from httpx2 import Client, MockTransport, Response
from openai import OpenAI
import pytest

from evaluation import aoe, aoe_study as study
from evaluation.aoe_study.calibration import make_pack, pair_id, synthetic
from evaluation.aoe_study.judge import FixtureTransport, Ledger, OpenAITransport, StructuredJudge, request, validate
from evaluation.aoe_study.protocols import BASE, CELL, NORMALIZED, ROW_CELL, Table, evaluate, optimum
from evaluation.aoe_study.report import export
from evaluation.common import canonical, fingerprint, strict_json

CONFIG = study.read(study.ROOT / "configs/evaluation_v1.json")
SETTINGS = study.read(study.ROOT / "configs/aoe_study_v1.json")["judge"]
FREE = {**SETTINGS, "pricing": {**SETTINGS["pricing"], "count_max_usd": "0"}}


def record(values):
    return {"record_id": "sample", "task": "academic_0", "query": "Record the cited finding.",
            "documents": [], "key_columns": ["Cited paper title"],
            "table_schema": {"columns": [{"name": "Cited paper title", "about": "Name"},
                                         {"name": "Finding", "about": "Evidence", "valid_type": "fuzzy_match"}]},
            "answers": [{"Cited paper title": key, "Finding": value} for key, value in values]}


def table(gold, pred):
    source = record(gold)
    prediction = {"rows": record(pred)["answers"]}
    orig, groups, cells = aoe.evaluate(source, prediction, "old", CONFIG, BASE)
    return Table(source, prediction, groups, CONFIG), orig, {"groups": groups, "cells": cells}


def response(context, verdict):
    if context["kind"] == "row":
        rules = {"same": ("identity", 1), "different": ("identity_conflict", 0), "abstain": ("insufficient_context", None)}
        extra = {}
    else:
        rules = {"equivalent": ("essential_equivalence", 1), "partial": ("substantial_overlap", .5),
                 "contradictory": ("material_conflict", 0), "unrelated": ("no_overlap", 0),
                 "abstain": ("insufficient_context", None)}
        extra = {"matches": [], "numeric": None}
    rule, score = rules[verdict]
    r = {"verdict": verdict, "score": score, "rule": rule, "explanation": "Fixture verdict.",
         "contradictions": ["Conditions differ."] if verdict in ("different", "contradictory") else [],
         "missing": ["The second claim is absent."] if verdict == "partial" else [],
         "uncertainty": "The condition is unspecified." if verdict == "abstain" else None, **extra}
    if context["kind"] == "cell" and verdict == "partial" and isinstance(context["gold"], list):
        r.update(rule="list_overlap", score=.6, matches=[{"gold": i, "prediction": i} for i in range(3)])
    if context["kind"] == "cell" and verdict == "equivalent" and context.get("numeric_rule"):
        import re
        a, b = (re.search(r"0\.\d+|\d+%", context[k])[0] for k in ("gold", "prediction"))
        r.update(rule="numeric_candidate", numeric={"gold": {"literal": a, "scale": "fraction"},
                                                     "prediction": {"literal": b, "scale": "percent"}})
    return r


def test_reordered_duplicate_bounds_and_sparse_cardinality():
    t, orig, _ = table([("Paper A", "Alpha"), ("Paper A", "Beta")], [("Paper A", "Beta"), ("Paper A", "Alpha")])
    result = evaluate(t, CELL, lambda c: validate(response(c, "partial"), c), "test")
    assert result["rows"]["f1"] == orig["rows"]["f1"] == 1
    assert result["informative"]["lower"]["f1"] == .5
    assert result["informative"]["upper"]["f1"] == 1
    assert result["ambiguous_groups"] == 1 and result["informative"]["status"] == "exact"
    edges = [(0, 0), (0, 1), (1, 0)]
    assert optimum(edges, {(0, 0): 100, (0, 1): 25, (1, 0): 0}, maximize=True) == (25, [(0, 1), (1, 0)])
    t, _, _ = table([("Paper A", "Alpha")], [("Paper A", "Alpha"), ("Paper A", "Alpha")])
    result = evaluate(t, NORMALIZED, lambda _: None, "dup")
    assert result["rows"]["f1"] == result["informative"]["lower"]["f1"] == 2 / 3
    assert result["unmatched"]["duplicate_predictions"] == {"1": 0}


def test_row_identity_admits_edges_without_target_values_and_abstention_is_pending():
    t, _, _ = table([("Alpha paper", "same")], [("Beta paper", "same")])
    [(pair, context)] = list(t.row_requests())
    assert pair == (0, 0) and set(context["gold"]) == {"Cited paper title"}
    assert "model" not in context and "Finding" not in str(context)
    assert evaluate(t, ROW_CELL, lambda c: validate(response(c, "different"), c), "test")["rows"]["f1"] == 0
    assert evaluate(t, ROW_CELL, lambda c: validate(response(c, "same"), c), "test")["rows"]["f1"] == 1
    pending = evaluate(t, ROW_CELL, lambda c: validate(response(c, "abstain"), c), "test")
    assert pending["rows"] is None and pending["informative"]["gold"] == 1
    assert pending["informative"]["lower"] is None and pending["unresolved_row_components"]


def test_contextual_numbers_are_eligible_and_numeric_credits_checked():
    number_rule = {"kind": "numeric", "absolute_tolerance": "0.000001", "relative_tolerance": "0.000001"}
    from evaluation.aoe_study.protocols import normalize_comparison
    from evaluation.cells import marker_map
    markers = marker_map(CONFIG["missing"]["default"])
    both = ("IoU: 0.75", "75% IoU", (markers, number_rule), "academic_1", "result")
    assert normalize_comparison(*both)["informative_units"] == 2
    assert normalize_comparison("Accuracy: 0.75", *both[1:])["informative_units"] == 0
    assert normalize_comparison("A system scores 0.75 test IoU", *both[1:])["judge_eligible"]
    assert not normalize_comparison(None, *both[1:])["judge_eligible"]
    negative = normalize_comparison("None", "No improvement", (markers, {"kind": "semantic"}), "medical_0", "Outcome")
    assert negative["judge_eligible"] and negative["gold_missing_kind"] is None
    context = {"kind": "cell", "gold": "IoU: 0.75", "prediction": "75% IoU", "numeric_rule": number_rule}
    verdict = response(context, "equivalent")
    assert validate(verdict, context)["credit"] == 100
    assert validate(verdict, {**context, "prediction": "The reported IoU is 75%."})["credit"] == 100
    with pytest.raises(ValueError, match="equivalent"):
        validate({**verdict, "numeric": {**verdict["numeric"], "prediction": {"literal": "70%", "scale": "percent"}}},
                 {**context, "prediction": "70% IoU"})
    with pytest.raises(ValueError, match="exactly one"):
        validate(verdict, {**context, "prediction": "75% precision or 75% IoU"})


def test_list_contract_checks_unique_indices_and_score():
    context = {"kind": "cell", "gold": ["A", "B", "C", "D"], "prediction": ["A", "B", "C"], "numeric_rule": None}
    answer = response(context, "partial")
    assert validate(answer, context)["credit"] == 60
    with pytest.raises(ValueError, match="reuses"):
        validate({**answer, "matches": [answer["matches"][0]] * 3}, context)
    with pytest.raises(ValueError, match="score"):
        validate({**answer, "score": .5}, context)


def test_wire_schema_requires_rubric_codes_for_rows_and_cells():
    expected = {
        "row": {"identity", "identity_conflict", "insufficient_context"},
        "cell": {"essential_equivalence", "material_conflict", "no_overlap", "insufficient_context",
                 "minor_omission", "substantial_overlap", "limited_overlap", "list_overlap", "numeric_candidate"},
    }
    for kind, allowed in expected.items():
        payload = request({"kind": kind}, SETTINGS)
        properties = payload["text"]["format"]["schema"]["properties"]
        assert set(properties["rule"]["enum"]) == allowed
        assert all(code in payload["instructions"] for code in allowed)
        assert properties["explanation"] == {"type": "string"}

    context = synthetic("row", "same", 1, "development")
    verdict = response(context, "same")
    assert validate(verdict, context)["credit"] == 100
    with pytest.raises(ValueError, match="invalid row rubric rule"):
        validate({**verdict, "rule": "All required key components must match."}, context)


def test_openai_responses_transport_uses_real_sdk_without_network(tmp_path):
    c = synthetic("row", "same", 1, "development")
    seen = []

    def respond(http):
        payload = strict_json(http.content)
        seen.append((http.url.path, payload))
        if http.url.path.endswith("/input_tokens"):
            return Response(200, json={"object": "response.input_tokens", "input_tokens": 200})
        return Response(200, json={"id": "resp_mock", "model": SETTINGS["model"], "status": "completed",
                                  "object": "response", "output": [{"type": "message", "id": "msg_mock",
                                  "status": "completed", "role": "assistant", "content": [{"type": "output_text",
                                  "text": canonical(response(c, "same")).decode(), "annotations": []}]}],
                                  "usage": {"input_tokens": 200, "output_tokens": 30, "total_tokens": 230,
                                            "input_tokens_details": {"cached_tokens": 0},
                                            "output_tokens_details": {"reasoning_tokens": 0}}},
                        headers={"x-request-id": "req_mock"})

    with OpenAI(api_key="mock", max_retries=0, http_client=Client(transport=MockTransport(respond))) as client:
        with Ledger(tmp_path / "ledger.db") as ledger:
            ledger.authorize("plan", 4_000_000, False)
            judge = StructuredJudge(ledger, FREE, "phase", plan="plan", transport=OpenAITransport(client, "mock", FREE))
            assert judge.compare(c)["credit"] == 100
            assert judge.compare(c, consumer="another_run")["credit"] == 100
            assert ledger.snapshot()["cache_hits"] == 1
            assert ledger.get(judge.key(c), "generate")["spent"] == 650_000
            assert len(seen) == 2
            assert seen[0][1]["text"] == seen[1][1]["text"]
            assert seen[1][1]["text"]["format"]["strict"] and seen[1][1]["store"] is False
            assert seen[1][1]["truncation"] == "disabled"
            assert strict_json(ledger.get(judge.key(c), "generate")["receipt"])["request_id"] == "req_mock"


def test_resume_honors_intent_and_validates_cached_payload(tmp_path):
    c = synthetic("row", "same", 1, "development")
    a = synthetic("row", "same", 2, "development")
    supplier = FixtureTransport({fingerprint(a): response(a, "same")}, SETTINGS["model"])
    path = tmp_path / "ledger.db"
    with Ledger(path) as ledger:
        ledger.authorize("approved", 10_000_000, False)
        judge = StructuredJudge(ledger, FREE, "phase", plan="approved", transport=supplier)
        assert ledger.claim("approved", judge.key(c), "generate", 100, request(c, FREE))
    with Ledger(path) as ledger:
        ledger.authorize("approved", 11_000_000, True)
        judge = StructuredJudge(ledger, FREE, "phase", plan="approved", transport=supplier)
        assert judge.compare(c) is None and supplier.attempts == 0
        assert judge.compare(a)["credit"] == 100 and supplier.attempts == 2
        assert sum(ledger.totals("approved")) > 100
        with ledger.db:
            ledger.db.execute("UPDATE attempts SET decision=? WHERE key=? AND stage='generate'",
                              (canonical({"credit": 45}), judge.key(a)))
        with pytest.raises(ValueError, match="integrity"):
            judge.compare(a)


def test_blinded_pack_source_split_and_replica_count():
    pool = [(f"paper{i}", synthetic("row", "same", i + 100, "development")) for i in range(4)]
    pack, cases = make_pack(pool, 42)
    assert len(cases) == len({pair_id(c["context"]) for c in cases}) == 240
    assert sum(c["repeated"] for c in cases) == 48
    assert len([c for c in cases if c["partition"] == "heldout"]) == 120
    assert {c["source_group"] for c in cases if c["partition"] == "development"}.isdisjoint(
        c["source_group"] for c in cases if c["partition"] == "heldout")
    assert all(x.keys() == {"case_id", "context"} for x in pack["cases"])
    assert pack == make_pack(list(reversed(pool)), 42)[0]


def local_study(tmp_path):
    instance = study.Study.__new__(study.Study)
    instance.root = tmp_path
    instance.workspace = tmp_path / "study"
    instance.dataset = tmp_path / "data"
    instance.base_config = CONFIG
    instance.judge = {**SETTINGS, "pricing": {**SETTINGS["pricing"],
                                                 "count_max_usd": None, "count_terms_source": None}}
    instance.config = {"seed": 42}
    instance.study_id = "fixture-study"
    instance.provenance = {"archives": "fixture"}
    instance.cases = []
    for split in ("pilot", "test"):
        for i in range(4):
            for regime in sorted(study.REGIMES):
                title = f"Finding {i} ({split})"
                t, original, detail = table([(title, f"Patient {i} outcomes improved")], [(title, f"Better outcomes for patient {i}")])
                run = {"run_id": fingerprint([regime, split, i]), "configuration_id": "vcl", "repetition": 1,
                       "instance_id": f"{split}-{i}", "split": split, "experimental_regime": regime}
                original |= {"task": t.record["task"], "prediction_valid": True, "extraction_status": "success",
                             "raw_reference": {"line": 1}, "gold_reference": {"line": 1}}
                instance.cases.append({"run": run, "archive": {"regime": regime, "report": None},
                                       "table": t, "base": original, "baseline_detail": detail,
                                       "source_group": f"publication-{i}", "gold": t.record,
                                       "prediction": {"rows": t.pred}, "journal": None})
    return instance


def test_complete_offline_pipeline_and_freeze_gate(tmp_path, monkeypatch):
    import llm
    import openai

    monkeypatch.setattr(llm, "embedding_key", lambda *_: pytest.fail("offline test accessed provider credentials"))
    monkeypatch.setattr(openai, "OpenAI", lambda **_: pytest.fail("offline test constructed a live client"))
    experiment = local_study(tmp_path)
    pack, cases = experiment.pack()
    fixtures = {}
    human = {}
    for case in cases:
        c = case["context"]
        answer = response(c, case["controlled_verdict"] or "equivalent")
        fixtures[case["case_id"]] = answer
        human[case["case_id"]] = {k: answer[k] for k in ("verdict", "score")}
    for case in experiment.cases:
        for c in case["table"].cell_requests([(0, 0)]):
            fixtures[fingerprint(c)] = response(c, "equivalent")
    fixture = tmp_path / "fixture.json"
    fixture.write_bytes(canonical(fixtures))
    paths = {}
    for reviewer in ("reviewer_a", "reviewer_b", "adjudication"):
        paths[reviewer] = tmp_path / (reviewer + ".json")
        paths[reviewer].write_bytes(canonical({"pack_sha256": pack["pack_sha256"], "reviewer": reviewer,
                                               "labels": {} if reviewer == "adjudication" else human}))

    def plan(phase, partition=None, freeze=None, simulated=True):
        fixture_sha = study.file_hash(fixture) if simulated else None
        planned = experiment.format_plan(phase, partition, freeze, fixture_sha)
        study.sealed(study.artifact(experiment.workspace, "plans", planned["plan_sha256"], "plan.json"), planned)
        return planned["plan_sha256"]

    def run_options(identity, development=None, simulated=True):
        return Namespace(command="run", approve_plan=identity, fixture=fixture if simulated else None,
                         max_cost_usd="0" if simulated else ".50", resume=False, development_plan=development)

    with pytest.raises(ValueError, match="verified token-count"):
        study.run_plan(experiment, run_options(plan("calibration", "development", simulated=False), simulated=False))
    dev = plan("calibration", "development")
    heldout = plan("calibration", "heldout")
    with pytest.raises(ValueError, match="development plan"):
        study.run_plan(experiment, run_options(heldout))
    study.run_plan(experiment, run_options(dev))
    study.run_plan(experiment, run_options(heldout, dev))
    study.run_plan(experiment, Namespace(**{**vars(run_options(heldout, dev)), "resume": True}))
    with pytest.raises(ValueError, match="distinct reviewers"):
        study.execute(experiment, Namespace(command="calibration-report", plan=heldout, development_plan=dev,
                                            review_a=paths["reviewer_a"], review_b=paths["reviewer_a"],
                                            adjudication=paths["adjudication"]))
    study.execute(experiment, Namespace(command="calibration-report", plan=heldout, development_plan=dev,
                                        review_a=paths["reviewer_a"], review_b=paths["reviewer_b"],
                                        adjudication=paths["adjudication"]))
    passed = next((experiment.workspace / "calibration-results").glob("*/report.json"))
    report = study.read(passed)
    assert report["gate_passed"] and report["fixture_sha256"]
    assert report["metrics"]["cell"]["judge_vs_adjudicated"]["agreement_determinate"] == 1
    assert report["metrics"]["row"]["repeat_stability"]["count"] == 24
    assert not (experiment.workspace / "freezes").exists()
    study.execute(experiment, Namespace(command="freeze", approve_review=report["review_sha256"]))
    freeze = study.read(next((experiment.workspace / "freezes").glob("*/freeze.json")))
    reeval = plan("reevaluation", freeze=freeze)
    study.run_plan(experiment, run_options(reeval))
    selected = study.plan_at(experiment, reeval)
    cases, decisions, usage = study.evaluate_with_plan(experiment,
                                    study.budget_path(experiment, selected["fixture_sha256"]), selected)
    assert all(c["scores"][BASE]["informative"]["lower"]["f1"] == 0 for c in cases)
    assert all(c["scores"][CELL]["informative"]["lower"]["f1"] == 1 for c in cases)
    assert usage["reconciled_estimate_usd"] == "0.000000000" and usage["cache_hits"] > 0
    output = export(experiment, cases, decisions, usage, selected, report, html=True)
    html = output.read_text(encoding="utf-8")
    assert "Synthetic judge fixture data" in html and "Query explorer" in html and "Human calibration" in html
    assert "Judg" in "".join(p.read_text(encoding="utf-8") for p in (output.parent / "instances").glob("*.html"))
    assert not (experiment.workspace / "judge-ledger.sqlite3").exists()


def test_guided_launcher_declines_paid_work_and_still_builds_html(tmp_path, monkeypatch):
    import evaluate_aoe

    experiment = local_study(tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr(study, "run_plan", lambda *_: pytest.fail("declining a plan dispatched it"))
    assert evaluate_aoe.workflow(experiment) == 0
    assert (experiment.workspace / "calibration").is_dir()
    assert not (experiment.workspace / "judge-ledger.sqlite3").exists()
    [report] = (experiment.workspace / "reports").glob("*/report.html")
    assert "Query explorer" in report.read_text(encoding="utf-8")


def test_guided_launcher_requires_confirmation_and_preserves_resume(tmp_path, monkeypatch):
    import evaluate_aoe

    experiment = local_study(tmp_path)
    plan = evaluate_aoe.prepare_plan(experiment, "calibration", partition="development")
    identity = plan["plan_sha256"]
    with Ledger(study.budget_path(experiment, None)) as ledger:
        ledger.authorize(identity, 500_000_000, False)

    calls = []
    monkeypatch.setattr(study, "run_plan", lambda s, args: calls.append((s, args)))
    answers = iter(("0.60", "NO"))
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert not evaluate_aoe.live_run(experiment, plan)
    assert calls == []

    answers = iter(("0.60", "YES"))
    assert evaluate_aoe.live_run(experiment, plan)
    owner, options = calls[0]
    assert owner is experiment
    assert options.approve_plan == identity and options.max_cost_usd == "0.60"
    assert options.resume is True and options.fixture is None


def test_guided_launcher_reports_saved_reevaluation_after_a_budget_pause(tmp_path, monkeypatch):
    import evaluate_aoe

    experiment = local_study(tmp_path)
    freeze = {"freeze_sha256": fingerprint("approved test freeze")}
    monkeypatch.setattr(evaluate_aoe, "current_freeze", lambda _: freeze)

    def pause(_, plan):
        assert plan["phase"] == "reevaluation"
        raise ValueError("approved judge budget is exhausted")

    reported = []
    monkeypatch.setattr(evaluate_aoe, "live_run", pause)
    monkeypatch.setattr(study, "execute", lambda _, args: reported.append(args))
    assert evaluate_aoe.workflow(experiment) == 1
    assert len(reported) == 1 and reported[0].command == "report"
    actual = study.read(study.artifact(experiment.workspace, "plans", reported[0].plan, "plan.json"))
    assert actual["freeze_sha256"] == freeze["freeze_sha256"]


def test_exploratory_plan_dispatch_and_report_without_a_freeze(tmp_path, monkeypatch):
    experiment = local_study(tmp_path)
    monkeypatch.setattr(study, "frozen_at", lambda *_: pytest.fail("exploratory mode requested a freeze"))
    fixtures = {}
    for case in experiment.cases:
        for c in case["table"].cell_requests([(0, 0)]):
            fixtures[fingerprint(c)] = response(c, "equivalent")
    fixture = tmp_path / "fixture.json"
    fixture.write_bytes(canonical(fixtures))

    study.execute(experiment, Namespace(command="plan", phase=study.EXPLORATORY, partition=None,
                                        freeze=None, fixture=fixture))
    [file] = (experiment.workspace / "plans").glob("*/plan.json")
    plan = study.read(file)
    assert plan["interpretation"] == "exploratory_no_human_review"
    assert "freeze_sha256" not in plan
    assert study.namespace_for(plan)[0] == study.EXPLORATORY
    with pytest.raises(ValueError, match="requires a freeze"):
        experiment.format_plan("reevaluation", None, None, None)

    study.run_plan(experiment, Namespace(approve_plan=plan["plan_sha256"], max_cost_usd="0", resume=False,
                                        fixture=fixture, development_plan=None))
    study.execute(experiment, Namespace(command="report", plan=plan["plan_sha256"]))
    [index] = (experiment.workspace / "reports").glob("*/report.html")
    manifest = study.read(index.with_name("manifest.json"))
    assert manifest["evaluation_mode"] == "exploratory"
    assert manifest["primary_protocol"] == BASE
    assert "Exploratory LLM-as-a-judge evaluation without human review" in index.read_text(encoding="utf-8")
    assert "Exploratory LLM-as-a-judge evaluation without human review" in next(
        (index.parent / "instances").glob("*.html")).read_text(encoding="utf-8")
    results = [strict_json(line) for line in index.with_name("assessments.jsonl").read_bytes().splitlines()]
    assert all(c["scores"][BASE]["informative"]["lower"]["f1"] == 0 for c in results)
    assert all(c["scores"][CELL]["informative"]["lower"]["f1"] == 1 for c in results)
    assert not (experiment.workspace / "calibration-results").exists()
    assert not (experiment.workspace / "freezes").exists()


def test_exploratory_launcher_generates_html_without_human_inputs_or_live_calls(tmp_path, monkeypatch):
    import evaluate_aoe

    experiment = local_study(tmp_path)
    monkeypatch.setattr(evaluate_aoe, "current_freeze", lambda _: pytest.fail("requested a human freeze"))
    monkeypatch.setattr(evaluate_aoe, "review_and_freeze", lambda *_: pytest.fail("requested human labels"))
    monkeypatch.setattr(study, "run_plan", lambda *_: pytest.fail("dispatched in report-only mode"))
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("prompted in report-only mode"))
    assert evaluate_aoe.workflow(experiment, report_only=True, exploratory=True) == 0
    [index] = (experiment.workspace / "reports").glob("*/report.html")
    assert "Exploratory LLM-as-a-judge evaluation without human review" in index.read_text(encoding="utf-8")
    assert not (experiment.workspace / "judge-ledger.sqlite3").exists()


def test_completed_calibration_survives_orchestration_change_without_live_replay(tmp_path):
    experiment = local_study(tmp_path)
    context = synthetic("row", "same", 1, "development")
    experiment.pack = lambda: ({"pack_sha256": fingerprint("pack")},
                               [{"context": context, "partition": "development", "repeated": False}])
    experiment.provenance = {"implementation": {**study.PRE_EXPLORATORY_IMPLEMENTATION, "evaluator": "same"},
                             "rubric_sha256": "same"}
    experiment.study_id = fingerprint(experiment.provenance)
    fixture = tmp_path / "fixture.json"
    fixture.write_bytes(canonical({fingerprint(context): response(context, "same")}))
    plan = experiment.format_plan("calibration", "development", None, study.file_hash(fixture))
    identity = plan["plan_sha256"]
    study.sealed(study.artifact(experiment.workspace, "plans", identity, "plan.json"), plan)
    args = Namespace(approve_plan=identity, max_cost_usd="0", resume=False, fixture=fixture, development_plan=None)
    study.run_plan(experiment, args)

    experiment.provenance = {**experiment.provenance, "implementation": {
        **experiment.provenance["implementation"], "evaluation/aoe_study/__init__.py": "changed"}}
    experiment.study_id = fingerprint(experiment.provenance)
    assert study.plan_at(experiment, identity, allow_saved_calibration=True) == plan
    with pytest.raises(ValueError, match="implementation changed"):
        study.run_plan(experiment, args)
