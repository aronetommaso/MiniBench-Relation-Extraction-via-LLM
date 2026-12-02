from copy import deepcopy
from itertools import permutations
from pathlib import Path
from random import Random

import pytest

import evaluate
from evaluation import aoe, docred
from evaluation.alignment import align_rows, assignment
from evaluation.cells import column_policy, compare, missing_kind, validate_config
from evaluation.common import canonical, digest_bytes, metrics, strict_json
from evaluation.judge import FixtureJudge


CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "evaluation_v1.json"


@pytest.fixture
def config():
    return validate_config(strict_json(CONFIG_PATH.read_bytes()))


def table(rows, *, task="medical_0", key="source_doc", extra_columns=()):
    schema = {"columns": [{"name": name, "about": name, "valid_type": "fuzzy_match" if name in extra_columns else "exact_match"}
                          for name in rows[0]]}
    return {"record_id": "fixture", "task": task, "query": "A synthetic query", "key_columns": [key], "table_schema": schema,
            "answers": rows, "documents": [{"source_path": "medical/example.md", "path": "documents/example.md"}]}


def test_assignment_matches_exhaustive_search_on_sparse_graphs():
    rng = Random(42)
    for gcount in range(1, 5):
        for pcount in range(1, 5):
            for _ in range(20):
                weights = {(g, p): rng.randrange(5) for g in range(gcount) for p in range(pcount) if rng.random() > 0.3}
                possible = [(0, 0)]
                for size in range(1, min(gcount, pcount) + 1):
                    for gs in permutations(range(gcount), size):
                        for ps in permutations(range(pcount), size):
                            pairs = list(zip(gs, ps))
                            if all((g, p) in weights for g, p in pairs):
                                possible.append((size, sum(weights[p] for p in pairs)))
                cardinality = max(size for size, _ in possible)
                valid = [credit for size, credit in possible if size == cardinality]
                for maximize in (False, True):
                    cost, pairs = assignment(gcount, pcount, weights, maximize=maximize)
                    assert len(pairs) == cardinality
                    assert len({g for g, _ in pairs}) == len({p for _, p in pairs}) == cardinality
                    assert cost == (max(valid) if maximize else min(valid))


def test_docred_sets_evidence_and_first_prediction(config):
    record = {"labels": [{"h": 0, "r": "P1", "t": 1, "evidence": [0, 1]}, {"h": 1, "r": "P1", "t": 0, "evidence": [2]}],
              "sents": [["Zero"], ["One"], ["Two"]], "vertexSet": [[{"name": "A"}], [{"name": "B"}]]}
    pred = {"relations": [{"h": 0, "r": "P1", "t": 1, "evidence": [0, 0]}, {"h": 0, "r": "P1", "t": 1, "evidence": [1]},
                          {"h": 1, "r": "P2", "t": 0, "evidence": [2]}]}
    summary, details = docred.evaluate(record, pred, "scope", {"P1": "fixture", "P2": "other"})
    assert summary["relations"] == metrics(2, 2, 1)
    assert summary["evidence_end_to_end"]["f1"] == 0.4
    assert summary["evidence_conditional"]["f1"] == pytest.approx(2 / 3)
    assert summary["duplicate_predictions"] == 1
    assert details[0]["gold_evidence_group"] == "multi_sentence"
    assert details[0]["source_sentences"][1] == {"index": 1, "tokens": ["One"], "official_gold": True, "predicted": False}


@pytest.mark.parametrize("extra,expected", [(False, (0.50, 1.00, 1.00)), (True, (0.40, 0.80, 0.80))])
def test_nonzero_minimum_and_duplicate_penalty(config, extra, expected):
    gold = [{"source_doc": "example.md", "common": "Yes", "value": "X"},
            {"source_doc": "example.md", "common": "Yes", "value": "Y"}]
    pred = [*reversed(gold), *([gold[0]] if extra else [])]
    score, alignment, details = aoe.evaluate(table(gold), {"rows": pred}, "scope", config, aoe.DETERMINISTIC)
    bounds = score["informative_cells"]
    assert (bounds["lower"]["f1"], bounds["upper"]["f1"], score["rows"]["f1"]) == expected
    assert bounds["status"] == "exact" and score["ambiguous_groups"] == 1
    assert (bounds["lower"]["credit"], bounds["upper"]["credit"]) == (2, 4)
    assert len({item["cell_id"] for item in details}) == len(details)
    group, *_ = alignment
    assert {edge["edge_id"] for edge in group["edges"]} >= set(group["objectives"]["informative_units"]["lower_edges"])


def test_perfect_reordering_normalization_and_missing_rows(config):
    rows = [{"source_doc": "example.md", "status": "No improvement"}, {"source_doc": "another.md", "status": "None"}]
    instance = table(rows)
    pred = [{**rows[1]}, {**rows[0], "source_doc": "example"}]
    score, groups, _ = aoe.evaluate(instance, {"rows": pred}, "scope", config, aoe.DETERMINISTIC)
    assert score["rows"]["f1"] == score["informative_cells"]["lower"]["f1"] == 1
    assert {item["strategy"] for item in groups} == {"exact_key", "normalized_key"}
    score, _, _ = aoe.evaluate(instance, {"rows": pred[1:]}, "scope", config, aoe.DETERMINISTIC)
    assert score["informative_cells"]["lower"]["f1"] == pytest.approx(2 / 3)


def test_conservative_fuzzy_keys_require_reciprocal_margin_and_same_numbers():
    key = "paper_name"
    ref = "a long scientific paper about model version 1234"
    similar = ref.replace("scientific", "scienlific")
    alternative = ref.replace("scientific", "scienlixic")
    align = lambda pred: align_rows([{key: ref}], [{key: value} for value in pred], [key], lambda *_: False, [])[0]
    assert align([similar])[0]["strategy"] == "fuzzy_title"
    assert align([similar, alternative]) == []
    assert align([similar.replace("1234", "1235")]) == []


def test_missing_categories_and_numeric_conversion(config):
    markers, rule = column_policy(config, "medical_0", {"name": "status"})
    assert [missing_kind(v, markers) for v in ("", "  ", None, " n/a ", "Not reported", "not applicable")] == [
        "blank", "blank", "null", "literal_na", "not_reported", "not_applicable"]
    assert all(missing_kind(v, markers) is None for v in ("None", "No improvement", "Negative", 0, False))
    assert compare("", " ", (markers, rule))["fixed_units"] == 2
    assert compare("", None, (markers, rule))["fixed_units"] == 0
    assert compare("0", "", (markers, rule))["classification"] == "missing_cell"
    local = deepcopy(config)
    local["missing"]["tasks"]["medical_0"] = {"literal_na": []}
    local["missing"]["columns"]["medical_0"] = {"one_column": {"literal_na": ["-", "N/A"]}}
    validate_config(local)
    assert missing_kind("N/A", column_policy(local, "medical_0", {"name": "status"})[0]) is None
    assert missing_kind("N/A", column_policy(local, "medical_0", {"name": "one_column"})[0]) == "literal_na"
    numeric = {"kind": "numeric"}
    assert compare("0.728", "72.8%", (markers, numeric))["classification"] == "incompatible_unit"
    assert compare("0.728", "72.8%", (markers, {**numeric, "unit_scales": {"": "1", "%": "0.01"}}))["fixed_units"] == 2
    assert compare("1e-1", "0.1000001", (markers, numeric))["fixed_units"] == 2
    assert compare("1-2", "1.5", (markers, numeric))["classification"] == "non_comparable_numeric"
    assert compare("1-2", "1-2", (markers, numeric))["classification"] == "exact_numeric_literal"
    assert metrics(0, 0, 0)["f1"] is None and metrics(0, 1, 0)["f1"] == 0


def test_hybrid_limits_use_judge_on_alternative_edges_and_cache(config, tmp_path):
    gold = [{"source_doc": "example.md", "value": "Alpha"}, {"source_doc": "example.md", "value": "Beta"}]
    instance = table(gold, extra_columns=("value",))
    requests = [{"context": {"task": "medical_0", "query": instance["query"], "column": "value", "description": "value",
                             "gold": a, "prediction": b}, "response": {"verdict": "partial", "score": 0.5, "explanation": "Some overlap."}}
                for a, b in (("Alpha", "Beta"), ("Beta", "Alpha"))]
    path = tmp_path / "judge.jsonl"
    path.write_bytes(b"".join(canonical(item) + b"\n" for item in requests))
    cache = tmp_path / "cache"
    judge = FixtureJudge(path, cache)
    score, _, cells = aoe.evaluate(instance, {"rows": gold}, "scope", config, aoe.HYBRID, judge)
    assert score["informative_cells"]["lower"]["f1"] == 0.5
    assert score["informative_cells"]["upper"]["f1"] == 1
    assert len(judge.calls) == len(list(cache.iterdir())) == 2
    assert not any({"method", "model", "trajectory"} & item["request"]["context"].keys() for item in judge.calls.values())
    assert len({cell["judge_id"] for cell in cells if cell.get("judge_id")}) == 2
    assert aoe.evaluate(instance, {"rows": gold}, "scope", config, aoe.HYBRID, FixtureJudge(path, cache))[0] == score
    next(cache.iterdir()).write_bytes(b"{}")
    failed, _, _ = aoe.evaluate(instance, {"rows": gold}, "scope", config, aoe.HYBRID, FixtureJudge(path, cache))
    assert failed["evaluation_status"] == "evaluation_error"
    path.write_bytes(canonical(requests[0]) + b"\n")
    score, _, _ = aoe.evaluate(instance, {"rows": gold}, "scope", config, aoe.HYBRID, FixtureJudge(path, cache))
    assert score["evaluation_status"] == "evaluation_pending" and score["informative_cells"]["lower"] is None
    requests[0]["response"]["score"] = 1
    path.write_bytes(canonical(requests[0]) + b"\n")
    score, _, _ = aoe.evaluate(instance, {"rows": gold}, "scope", config, aoe.HYBRID, FixtureJudge(path))
    assert score["evaluation_status"] == "evaluation_error" and score["informative_cells"]["status"] == "unavailable"


def test_aoe_official_profile_fixed_slot_and_unsupported(config):
    rows = [{"paper_name": "A", "method": "M", "result": "72.8%", "models_and_settings": "Text"}]
    record = table(rows, task="academic_1", key="paper_name")
    record["key_columns"].append("method")
    pred = [{**rows[0], "result": "0.728", "models_and_settings": "Other"}]
    score, _, _ = aoe.evaluate(record, {"rows": pred}, "scope", config, aoe.COMPATIBLE)
    assert score["target_columns"] == ["result"] and score["fixed_slot_cells"]["lower"]["f1"] == 1
    assert score["informative_cells"] is None
    for record, prediction in ((record, pred * 2), (table([{"source_doc": "a", "value": 1}]), [])):
        assert aoe.evaluate(record, {"rows": prediction}, "scope", config, aoe.COMPATIBLE)[0]["evaluation_status"] == "not_applicable"


def write(path, value):
    path.write_bytes(canonical(value) + b"\n")
    return digest_bytes(path.read_bytes())


def test_cli_repro_and_manifest_missing_run(tmp_path, capsys):
    folder = tmp_path / "relation_extraction"
    folder.mkdir()
    record = {"id": "fixture", "sents": [["one"]], "vertexSet": [[{"name": "A"}], [{"name": "B"}]],
              "labels": [{"h": 0, "r": "P1", "t": 1, "evidence": [0]}]}
    write(folder / "pilot.jsonl", record)
    (folder / "test.jsonl").touch()
    write(folder / "relations.json", {"P1": "example"})
    write(folder / "manifest.json", {"revision": "fixture", "instances": {"pilot": [{"id": "fixture"}], "test": []}})
    raw = {"dataset": "docred", "split": "pilot", "instance_id": "fixture", "method": "vcl", "status": "success",
           "prediction": {"relations": record["labels"]}}
    source = tmp_path / "predictions.jsonl"
    sha = write(source, raw)
    output = tmp_path / "out"
    options = ["--predictions", str(source), "--dataset-root", str(tmp_path), "--output", str(output)]
    assert evaluate.main(options) == 0
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    assert evaluate.main(options) == 0
    assert before == {p.name: p.read_bytes() for p in output.iterdir()}
    score = strict_json(before["instance_scores.jsonl"])
    assert score["relations"]["f1"] == 1 and score["gold_reference"]["line"] == 1 and score["raw_reference"]["file_sha256"] == sha
    assert "0 API calls" in capsys.readouterr().out
    experiment = tmp_path / "experiment_manifest.json"
    snapshot = strict_json(before["evaluation_manifest.json"])["datasets"]["docred"]["snapshot_sha256"]
    raw["run_id"] = "completed"
    sha = write(source, raw)
    write(experiment, {"schema_version": "experiment-v1", "dataset_snapshots": {"docred": snapshot},
                       "predictions": [{"path": source.name, "sha256": sha}],
                       "planned_runs": [raw, {**raw, "run_id": "missing"}]})
    assert evaluate.main(["--experiment", str(experiment), "--dataset-root", str(tmp_path), "--output", str(tmp_path / "out2")]) == 0
    results = [strict_json(line) for line in (tmp_path / "out2" / "instance_scores.jsonl").read_bytes().splitlines()]
    assert [row["evaluation_status"] for row in results] == ["scored", "evaluation_pending"]
    write(source, {**raw, "status": "invalid_json", "prediction": None})
    assert evaluate.main(options) == 1
    assert evaluate.main(["--experiment", str(experiment), "--dataset-root", str(tmp_path)]) == 1
    write(source, {**raw, "status": "dry_run"})
    assert evaluate.main(options[:-1] + [str(tmp_path / "dry")]) == 1
    assert evaluate.main(options[:-1] + [str(tmp_path / "dry"), "--synthetic"]) == 0


@pytest.mark.parametrize("status,valid", [("invalid_json", False), ("success", False), ("missing_run", None)])
def test_failed_and_pending_extraction(config, status, valid):
    record = table([{"source_doc": "example.md", "value": "Yes"}])
    raw = {"dataset": "aoe", "status": status, "prediction": {"rows": [{"unexpected": "bad schema"}]}}
    score, *_ = evaluate.evaluate_run(("run", "attempt", raw, None), record, {}, None, config, aoe.DETERMINISTIC, "eval", None, False)
    assert score["prediction_valid"] is valid
    if valid is None:
        assert score["evaluation_status"] == "evaluation_pending" and "informative_cells" not in score
    else:
        assert score["end_to_end_empty_prediction"] and score["informative_cells"]["lower"]["f1"] == 0
