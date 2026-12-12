from copy import deepcopy
from math import log2

import pytest

from benchmark import prepare_input
from deepreadUQ.artifacts import load
from deepreadUQ.main_UQ import AOE, EVALUATION_CONFIG, configuration, instance_results, select
from deepreadUQ.pilot import CONDITIONS, CONFIG, DEFERRED
from deepreadUQ.pilot_analysis import all_sample_evaluations, graph_saturation, resampling, summarize_samples
from deepreadUQ.table_graph import table_to_graph
from deepreadUQ.uncertainty import analyze
from experiments.persistence import save


def test_scientific_conditions_share_limits():
    for condition in (*CONDITIONS, *DEFERRED):
        config = configuration(CONFIG, condition)
        assert config["max_policy_calls"] == 21
        assert config["max_elementary_actions"] == 20
        assert config["base_match_action_budget"]
        assert config["max_actions_per_block"] == (3 if condition in DEFERRED else 1)
        assert config["adaptive_stop"] == (condition in {"DR-STOP", "BMS-3-STOP"})
        assert not any(config[key] for key in ("intermediate_kg", "kg_in_finalization", "online_uq"))
        t = 1 if condition in ("DR-BASE", "DR-REPLAY") else 5
        assert (config["trajectories"], config["generations"]) == (t, t)
    assert configuration(None, "DR-BASE")["max_policy_calls"] == 10


def test_gold_changes_cannot_change_inference_input():
    record = select("pilot", ["academic_PMD_1_en"])[0]
    tampered = deepcopy(record)
    tampered["answers"] = [{"method": "gold-only-sentinel"}]
    assert prepare_input("aoe", record, AOE) == prepare_input("aoe", tampered, AOE)


def test_singleton_saturation_and_shared_resampling():
    columns = ["paper_name", "method", "result", "models_and_settings"]

    def graph(value):
        return table_to_graph({"rows": [{"paper_name": "A", "method": "X", "result": value,
                                         "models_and_settings": ""}]}, "academic_1", columns)

    grid = [[graph(1), graph(2)], [], [graph(3)]]
    stats = analyze(grid)["graph"]
    diagnostic = graph_saturation(grid, stats)
    assert diagnostic["singleton_count"] == 3
    assert diagnostic["fraction_of_limit"] == {"u_tot": 1.0, "u_gen": 1.0, "u_exploration": 1.0}
    assert diagnostic["limits_bits"]["u_tot"] == log2(2) + .5
    draws = resampling(grid, 20, 42)
    assert draws == resampling(grid, 20, 42)
    assert draws["rows"] and draws["edges"] and draws["cells"]
    assert draws["graph"]["hierarchical_bootstrap"]["u_tot"]["defined"] == 20


def test_all_sample_score_failure_classes_and_systematic_omission(tmp_path, monkeypatch):
    record = select("pilot", ["academic_PMD_1_en"])[0]
    gold = next(row for row in record["answers"] if row["method"] == "SAM2-UNet")
    ref = ("2", "6", 2)
    evidence = f'{gold["method"]} {gold["result"]}'
    monkeypatch.setattr("deepreadUQ.pilot_analysis.lookup_evidence",
                        lambda _: ({"2": gold["paper_name"]}, {ref: evidence}))
    source, output = tmp_path / "source", tmp_path / "analysis"
    read = {"result": {"ref": {"doc_id": "2", "node_id": "6"}, "paragraphs": [{"paragraph_index": 2, "text": evidence}]}}
    for i, steps in ((1, [read]), (2, [])):
        run = source / "trajectories" / str(i)
        save(run / "terminal_state.json", {"steps": steps})
        save(run / "sample-1.json", {"status": "valid_empty", "prediction": {"rows": []}})
        save(run / "sample-2.json", {"status": "provider_error", "prediction": None})
    cfg = load(EVALUATION_CONFIG)
    _, evaluations = instance_results(source, record, cfg, 2, 2)
    rows = all_sample_evaluations(source, output, record, cfg, 2, 2, evaluations)
    stats = summarize_samples(rows)["raw"]
    assert stats["all_attempts"]["format_valid"] == .5
    assert stats["selected"]["format_valid"] == 1
    assert stats["instances"][record["record_id"]]["status_counts"] == {"valid_empty": 2, "provider_error": 2}
    audit = load(output / "failure_audit.json")
    sam2 = record["answers"].index(gold)
    assert sam2 in audit["systematic"]["raw"]["omitted_in_every_valid_sample"]
    stages = {row["trajectory_id"]: row["stage"] for row in audit["omissions"]
              if row["representation"] == "raw" and row["gold_index"] == sam2}
    assert stages == {1: "evidence_utilization_failure", 2: "exploration_failure"}


def test_paired_comparison_reports_non_pmd_subset(tmp_path):
    from deepreadUQ.pilot_analysis import paired_metrics

    case = ["academic_PMD_1_en", "academic_21_0_en"]
    for side, values in (("left", [0.0, .5]), ("right", [1.0, .25])):
        root = tmp_path / side
        save(root / "manifest.json", {"experiment_id": side})
        instances = {name: {scope: {"row_f1": value, "cell_f1": value}
                            for scope in ("selected", "all_attempts", "conditional_on_valid")} for name, value in zip(case, values)}
        save(root / "all_samples_summary.json", {mode: {"instances": instances} for mode in ("raw", "normalized")})
    data = paired_metrics(tmp_path / "left", tmp_path / "right", tmp_path / "left", tmp_path / "right")
    assert data["raw"]["macro_delta"]["selected"]["row_f1"] == .375
    assert data["raw"]["non_pmd_macro_delta"]["selected"]["row_f1"] == -.25


def test_published_expansion_is_an_audit_alias_only():
    from deepreadUQ.pilot_analysis import alias_candidates, lookup_evidence
    from evaluation.aoe import DETERMINISTIC, evaluate

    record = select("pilot", ["academic_PMD_1_en"])[0]
    row = next(item for item in record["answers"] if item["method"] == "HetNet")
    prediction = {"rows": [{**row, "method": "HetNet (Multi-level Heterogeneous Network)"}]}
    _, blocks = lookup_evidence(record)
    metrics, groups, _ = evaluate(record, prediction, "source-check", load(EVALUATION_CONFIG), DETERMINISTIC)
    aliases = alias_candidates(record, prediction, {"alignment": groups}, blocks)
    assert any(["1", "3", 9] in item["explicit_alias_references"] for item in aliases)
    assert metrics["rows"]["f1"] == 0

def test_separated_output_caps_and_bms_defaults(tmp_path):
    from types import SimpleNamespace

    from deepreadUQ.exploration import validate_actions
    from deepreadUQ.main_UQ import preflight
    from deepreadUQ.sampling import get_client
    from experiments.accounting import pricing_table

    file = tmp_path / "config.json"
    save(file, {"max_output_tokens": 100, "max_policy_output_tokens": 200, "max_final_output_tokens": 500})
    for arm in DEFERRED:
        config = configuration(file, arm)
        assert (config["concurrency"], config["max_actions_per_block"]) == (5, 3)
        actions = [{"action": "SEARCH", "args": {"query": str(i)}} for i in range(4)]
        index = SimpleNamespace(nodes_by_doc={})
        assert validate_actions({"actions": actions[:3]}, index, config, 20, set()) == actions[:3]
        with pytest.raises(ValueError, match="provide 1 to 3"):
            validate_actions({"actions": actions}, index, config, 20, set())
        policy = get_client(config, None, None)
        final = get_client(config, None, None, final=True)
        assert policy.max_output_tokens == 200 and final.max_output_tokens == 500
        profile = pricing_table(load(EVALUATION_CONFIG.parents[1] / config["pricing"]))
        bound = preflight(config, [{}], profile)
        legacy = preflight(configuration(None, arm), [{}], profile)
        assert float(bound["finalization_headroom_per_instance_usd"]) < float(legacy["finalization_headroom_per_instance_usd"])
    with pytest.raises(ValueError, match="no separate final output cap"):
        configuration(file, "DR-BASE")

def test_recovery_plan_only_uses_failed_slots_with_frozen_state(tmp_path):
    from deepreadUQ.recovery import recovery_plan

    source = tmp_path / "source"
    manifest = {"instances": ["case"], "config": {"trajectories": 2, "generations": 2}}
    for i, termination in ((1, "policy_budget"), (2, "provider_error")):
        folder = source / "instances" / "case" / "trajectories" / str(i)
        save(folder / "trace.json", {"termination": termination})
        save(folder / "sample-1.json", {"status": "invalid_json" if i == 1 else "provider_error", "prediction": None})
        save(folder / "sample-2.json", {"status": "partial", "prediction": {"rows": []}})
        if i == 1:
            save(folder / "terminal_state.json", {"termination": termination})
    original = {f: f.read_bytes() for f in source.rglob("*.json")}
    jobs, excluded = recovery_plan(source, manifest)
    assert [(job["trajectory"], job["generation"]) for job in jobs] == [(1, 1)]
    assert excluded[0]["reason"] == "no_frozen_state"
    assert all(f.read_bytes() == data for f, data in original.items())

def test_cross_fit_excludes_target_from_frequency_and_candidate_discovery():
    from deepreadUQ.pilot_validation import fits

    columns = ["paper_name", "method", "result", "models_and_settings"]

    def table(method, value):
        return table_to_graph({"rows": [{"paper_name": "A", "method": method, "result": value,
                                         "models_and_settings": ""}]}, "academic_1", columns, representation="normalized")

    grid = {(1, 1): table("Only target", 9), (1, 2): table("Other", 2),
            (2, 1): table("Other", 3), (2, 2): table("Other", 3),
            (3, 1): table("Other", 3), (3, 2): table("Other", 3)}
    key = next(iter(grid[1, 1]["records"]))
    target = {"key": key, "column": "result", "error": True}
    for scheme in ("logo", "loto"):
        row, = fits(grid, {(1, 1): [target]}, {key}, scheme)
        assert row["fixed"] and not row["dynamic"] and not row["intersection"]
        assert row["value_rarity"] == 1
        assert row["u_tot"] == 0


def test_rank_stability_handles_ties_and_disjoint_candidates():
    from deepreadUQ.pilot_validation import compare_ranks

    assert compare_ranks({"a": 0}, {"b": 1})["spearman"] is None
    metric = compare_ranks({"a": 0, "b": 1, "c": 2}, {"a": 2, "b": 1, "c": 0})
    assert metric["spearman"] == -1 and metric["top_jaccard"] == 0

def test_checkpoint_arms_share_protocol_and_candidate_support():
    from deepreadUQ.checkpoints import checkpoint_diagnostic, observed_candidates, policy_feedback

    profile = CONFIG.with_name("scientific_online_feedback.json")
    configs = {arm: configuration(profile, arm) for arm in ("DR-KG-UQ", "DR-KG-UQ-BLIND", "DR-KG-RARITY")}
    drop = {"condition", "blind_online_uq", "online_feedback_signal"}
    common = [{k: v for k, v in cfg.items() if k not in drop} for cfg in configs.values()]
    assert all(c == common[0] for c in common)
    assert all(cfg["online_uq"] and cfg["adaptive_stop"] and not cfg["kg_in_finalization"] for cfg in configs.values())
    columns = ["paper_name", "method", "result", "models_and_settings"]
    texts = {("1", "3", 5): "| Method | Result |\n| --- | --- |\n| Found | 2 |",
             ("2", "7", 1): "A loose mention of hidden candidate."}
    candidates = observed_candidates(texts, {"1": "Observed.md", "2": "Other.md", "3": "Unread.md"},
                                     "academic_1", columns, "")
    assert len(candidates) == 1 and candidates[0]["evidence"] == [["1","3",5]]

    def graph(value):
        return table_to_graph({"rows":[{"paper_name":"Observed","method":"Found","result":value}]},
                              "academic_1", columns, representation="normalized")

    report = checkpoint_diagnostic([graph(1), graph(1), graph(2)], candidates, columns, {"valid":3}, ["stop"])
    payloads = {arm: policy_feedback(report, cfg) for arm,cfg in configs.items()}
    for payload in payloads.values():
        assert payload["observed_candidates"] == candidates
        assert [(c["record_id"], c["column"]) for c in payload["cells"]] == [
            (candidates[0]["record_id"], column) for column in columns]
        assert "valid_samples" not in payload and "potential_omission" not in payload
    assert payloads["DR-KG-UQ-BLIND"]["graph_score"] is None
    assert all(c["score"] is None for c in payloads["DR-KG-UQ-BLIND"]["cells"])
    assert payloads["DR-KG-RARITY"]["graph_score"] == 0.333
    assert payloads["DR-KG-UQ"]["graph_score"] > payloads["DR-KG-RARITY"]["graph_score"]
    assert checkpoint_diagnostic([graph(1)], candidates, columns, {"valid":1}, ["stop"])["graph"]["entropy"] is None


def test_economical_profile_changes_only_n():
    economic = CONFIG.with_name("scientific_pilot_economy.json")
    for arm in ("DR-UQ", "DR-STOP", *DEFERRED):
        original = configuration(CONFIG, arm)
        variant = configuration(economic, arm)
        assert original["trajectories"] == original["generations"] == 5
        assert variant == {**original, "generations": 3}

def test_checkpoint_frequency_order_and_n4_tie():
    from deepreadUQ.checkpoints import conditional_scores

    triples = [conditional_scores(values) for values in ("aaa", "aab", "abc")]
    for signal in ("entropy", "rarity"):
        assert triples[0][signal] < triples[1][signal] < triples[2][signal]
    left, right = map(conditional_scores, ("aabb", "aabc"))
    assert left["rarity"] == right["rarity"] == 0.5
    assert (left["entropy"], right["entropy"]) == (0.5, 0.75)


def test_checkpoint_blind_excludes_omission_support_scores_and_provisional_candidates():
    from deepreadUQ.checkpoints import candidate_union, checkpoint_diagnostic, policy_feedback

    observed = [{"record_id": "observed", "record_key": ["a"], "evidence": [["1","2",3]]}]
    provision = {"signature": "g", "records": {"generated": {"key": ["b"], "incomplete_key": False}}}
    report = checkpoint_diagnostic([provision, provision], observed, ["value"], {"valid":2}, ["stop"])
    missing = report["potential_omission"]
    assert missing == {"evidence_candidates":1,"usable_generations":2,"absent_from_all_usable":["observed"],"count":1}
    assert checkpoint_diagnostic([], observed, ["value"], {}, [])["potential_omission"]["count"] is None
    union = candidate_union(observed, [provision])
    assert {c["record_id"] for c in union} == {"observed","generated"}
    cfg = {"blind_online_uq":True}
    baseline = policy_feedback(report, cfg)
    report.update(valid_samples=100, graph={"entropy":-42}, potential_omission={"sentinel":"leaked"},
                  cells=[{"record_id":"generated","column":"value","entropy": 8}], union=union)
    assert baseline == policy_feedback(report, cfg)
    assert baseline["cells"] == [{"record_id":"observed","column":"value","score":None}]

def test_checkpoint_timeline_measures_next_state_delta(tmp_path):
    import json
    from deepreadUQ.diagnostics import checkpoint_timeline

    record = select("pilot", ["academic_PMD_1_en"])[0]
    observation = {"kind": "observation", "round": 2, "action": {"action":"READ"},
                   "result": {"ok": True, "ref": {"doc_id":"1", "node_id":"2"},
                              "paragraphs": [{"paragraph_index":3, "text":"observed"}]}}
    checkpoints = []
    for i, steps, value in ((1, [], 0.75), (2, [observation], 0.5)):
        folder = tmp_path / "checkpoints" / str(i)
        save(folder / "state.json", {"steps":steps})
        score = {"entropy_bits":value, "entropy":value, "rarity":value}
        checkpoints.append({"checkpoint_id":i, "round":i, "event_offset":i-1, "policy_calls_before_feedback":i,
                            "valid_samples":3, "graph":score, "cells":[{"record_id":"record","column":"result",**score}]})
    call = {"status":"completed", "messages":[{"content":json.dumps({"checkpoint_feedback":{"graph_score":None}})}]}
    save(tmp_path / "trace.json", {"trajectory_id":1, "termination":"stop", "events":[observation],
                                    "calls":[call,call,call], "checkpoints":checkpoints})
    save(tmp_path / "sample-1.json", {"status":"valid_empty","prediction":{"rows":[]}})
    data = checkpoint_timeline(tmp_path, record, 1, load(EVALUATION_CONFIG))
    first, second = data["checkpoints"]
    assert first["new_evidence"] == [{"coordinate":["1","2",3],"text":"observed"}]
    assert first["change_to_next_checkpoint"]["graph_delta"]["entropy_bits"] == -0.25
    assert first["change_to_next_checkpoint"]["cell_deltas"][0]["rarity"] == -0.25
    assert first["policy_feedback"][0]["policy_call"] == 2
    assert second["change_to_next_checkpoint"] is None
    assert data["final_extraction_quality"][0]["scores"]["raw"]["row_f1"] == 0

def test_online_live_requires_campaign_before_loading_credentials(tmp_path, monkeypatch, capsys):
    from deepreadUQ import main_UQ

    def unexpected(*args, **kwargs):
        pytest.fail("credentials loaded without a cumulative campaign plan")

    monkeypatch.setattr(main_UQ, "live_settings", unexpected)
    profile = tmp_path / "online.json"
    save(profile, {"condition":"DR-KG-UQ","trajectories":2,"generations":2})
    with pytest.raises(SystemExit) as exc:
        main_UQ.main(["run","--config",str(profile),"--instance","academic_PMD_1_en","--live",
                      "--experiment-id","unapproved","--max-cost-usd","2"])
    assert exc.value.code == 2
    assert "requires a cumulative --campaign-plan" in capsys.readouterr().err
