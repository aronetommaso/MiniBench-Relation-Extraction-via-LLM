"""Exercise the reporting joins, statistics, and output safety with independent fixtures."""

import json
from pathlib import Path

import pytest

import analyze_results
import evaluate
import generate_report
from analysis.diagnostics import aoe_errors, lexical, witnesses
from analysis.statistics import connected_groups, intervals, summarize
from evaluation.aoe import DETERMINISTIC, evaluate as aoe_evaluate
from evaluation.common import digest_bytes, strict_json
from reporting.builder import embedded, redact
from demo_corpus import SCHEMA, SENTINEL, materialize


def read(path):
    return strict_json(path.read_bytes())


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("observatory")
    experiment, deterministic, hybrid, data = materialize(root)
    return root, experiment, deterministic, hybrid, data


def run_analysis(demo, target, *, partial=True, hybrid=True):
    _, experiment, deterministic, secondary, data = demo
    args = ["--experiment", str(experiment), "--evaluation", str(deterministic), "--dataset-root", str(data),
            "--output", str(target)]
    if hybrid:
        args += ["--evaluation", str(secondary)]
    if partial:
        args += ["--allow-partial"]
    return analyze_results.main(args)


def test_micro_macro_and_blank():
    result = summarize([[1, 1, 1], [9, 9, 0], [0, 0, 0]])
    assert result["macro"] == .5
    assert result["micro"]["f1"] == .1
    assert result["n_scores"] == 2 and result["n_counts"] == 3
    assert summarize([[0, 0, 0]])["micro"]["f1"] is None
    assert summarize([[2, 0, 0]])["micro"]["f1"] == 0


def test_connected_components_and_paired_bootstrap_are_stable():
    rows = [{"key": i, "dataset": "aoe", "domain": "academic", "split": "pilot", "source_group": group,
             "documents": [{"sha256": d} for d in docs]} for i, group, docs in [
                 ("a", "t", ["1"]), ("b", None, ["1", "2"]), ("c", None, ["2"]), ("d", "t", ["3"]), ("e", None, ["4"])]]
    groups = connected_groups(rows)
    assert groups == {"a": "a", "b": "a", "c": "a", "d": "a", "e": "e"}
    settings = analyze_results.configuration(analyze_results.DEFAULT) | {"minimum_independent_groups": 2}
    items = [("a", (1, 1, 1), (1, 1, 0)), ("a", (9, 9, 0), (9, 9, 0)), ("e", (4, 4, 4), (4, 4, 0))]
    for mode, lower in (("macro", .5), ("micro", .1)):
        a = intervals(items, mode, settings, "seed", paired=True)
        assert a == intervals(items, mode, settings, "seed", paired=True)
        assert a["groups"] == 2 and a["interval"] == pytest.approx([lower, 1])
    assert intervals(items, "micro", settings | {"minimum_independent_groups": 3}, "seed", paired=True)["interval"] is None


def test_witnesses_do_not_count_every_alternative():
    config = read(Path("configs/evaluation_v1.json"))
    gold_rows = [{"Trial": "Atlas", "result": "0.69", "models_and_settings": "bright setting"},
                 {"Trial": "Atlas", "result": "0.69", "models_and_settings": "quiet setting"}]
    record = {"task": "academic_1", "key_columns": ["Trial"], "table_schema": SCHEMA, "answers": gold_rows, "documents": []}
    score, groups, cells = aoe_evaluate(record, {"rows": gold_rows[::-1]}, "scope", config, DETERMINISTIC)
    score |= {"assessment_id": "scope", "run_id": "run", "attempt_id": "a0001"}
    assert score["rows"]["f1"] == 1
    assert score["informative_cells"]["lower"]["f1"] == .5
    assert score["informative_cells"]["upper"]["f1"] == 1
    views = witnesses(score, groups, cells)
    assert len(cells) == 8 and len(views["informative_lower"]["cells"]) == 4
    errors = aoe_errors(score, groups, cells, views)
    assert len(errors) == 2 and all(e["ambiguous"] for e in errors)
    score, groups, cells = aoe_evaluate(record, {"rows": gold_rows[:1]}, "scope", config, DETERMINISTIC)
    assert witnesses(score, groups, cells)["informative_lower"]["unmatched"][0]["derived"]


def test_lexical_candidates_retain_original_offsets():
    text = "Archive marked 0.690. Trial Atlas appears here."
    hit, = lexical("0.690", text)
    assert text[hit["start"]:hit["end"]] == "0.690" and hit["confidence"] == "ambiguous"
    assert not lexical("0.69", text)  # Do not silently normalize a number into an unrelated span.
    assert lexical("trial atlas", text)[0]["confidence"] == "lexical only"


def test_real_contracts_on_fictional_inputs(demo):
    root = demo[0]
    target = root / "analysis"
    assert run_analysis(demo, root / "strict", partial=False) == 1
    assert run_analysis(demo, target) == 0
    before = (target / "analysis_manifest.json").read_bytes()
    assert run_analysis(demo, target) == 0
    assert before == (target / "analysis_manifest.json").read_bytes()
    meta = read(target / "analysis_manifest.json")
    assert meta["synthetic"] and meta["counts"]["planned_runs"] == 36 and meta["partial_notices"]
    assert meta["counts"]["events"] > 200
    rows = [json.loads(line) for line in (target / "instance_metrics.jsonl").read_bytes().splitlines()]
    assert {"failed", "planned", "interrupted", "delivery_unknown", "success"} <= {r["execution_state"] for r in rows}
    pending = [r for r in rows if r["execution_state"] == "delivery_unknown"]
    assert all(not r["metrics"] and r["resources"]["total"]["retained_usd"] == "0.010" for r in pending)
    assert all(r["attempt_id"] in {"a0001", None} for r in rows)
    alternative = [a for r in read(target / "trajectory_index.json") for a in r["attempts"] if a["number"] == 2]
    assert len(alternative) == 2
    for row in rows:
        counts = row["metrics"].get("informative_cells_lower")
        if counts:
            columns = row["breakdowns"]["columns"].values()
            assert [sum(parts) for parts in zip(*columns, strict=True)] == counts


def test_integrity_rejects_journal_dataset_and_evaluation_tampering(demo):
    root, experiment, evaluation, _, data = demo
    candidates = [
        next((experiment / "attempts").rglob("events.jsonl")),
        next((experiment / "payloads").rglob("*.json")),
        data / "relation_extraction" / "relations.json",
        evaluation / "instance_scores.jsonl",
    ]
    for path in candidates:
        original = path.read_bytes()
        try:
            path.write_bytes(b"bad" + original)
            assert run_analysis(demo, root / "tampered", hybrid=False) == 1
        finally:
            path.write_bytes(original)
    target = root / "filtered-evaluation"
    assert evaluate.main(["--experiment", str(experiment), "--dataset-root", str(data), "--synthetic",
                          "--method", "vcl", "--output", str(target)]) == 0
    assert run_analysis((root, experiment, target, None, data), root / "filtered-analysis", hybrid=False) == 0


def test_standalone_bundle_and_summary_exports(demo):
    root = demo[0]
    analysis = root / "publish-analysis"
    assert run_analysis(demo, analysis) == 0
    for kind in ("standalone", "bundle"):
        report = root / kind
        assert generate_report.main(["--analysis", str(analysis), "--output", str(report), "--format", kind]) == 0
        meta = read(report / "report_manifest.json")
        assert meta["format"] == kind and "report.html" in meta["files"]
        file = report / "report.html"
        assert meta["files"]["report.html"] == digest_bytes(file.read_bytes())
        text = file.read_text(encoding="utf-8")
        assert "Content-Security-Policy" in text and "connect-src 'none'" in text
        assert SENTINEL not in text
        if kind == "bundle":
            assert len(list((report / "instances").glob("*.html"))) == 6
            assert list((report / "payloads").glob("*.html"))
    report = root / "summary"
    assert generate_report.main(["--analysis", str(analysis), "--output", str(report), "--summary-only"]) == 0
    text = (report / "report.html").read_text(encoding="utf-8")
    assert '"summary_only":true' in text and "Fictional quality measurement" not in text
    assert redact({"Authorization": "X", "message": "Bearer synthetic-secret-value"})["message"] == "[redacted credential]"
    packed = embedded({"text": SENTINEL + "\u2028"})
    assert "</script>" not in packed and json.loads(packed)["text"] == SENTINEL + "\u2028"
    corrupt = analysis / "instance_metrics.jsonl"
    original = corrupt.read_bytes()
    try:
        corrupt.write_bytes(b"invalid")
        assert generate_report.main(["--analysis", str(analysis), "--output", str(root / "bad-report")]) == 1
    finally:
        corrupt.write_bytes(original)
