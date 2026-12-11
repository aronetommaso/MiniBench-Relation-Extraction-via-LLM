"""Regression cases for the verified, scoped AOE report overlay."""

import pytest

from evaluation.common import canonical, digest_bytes, fingerprint
from reporting.aoe_judge import CELL, NORMALIZED, PRIMARY, ROW_CELL, join, verified_input


@pytest.fixture
def study(tmp_path):
    key, second = "a" * 64, "b" * 64
    context = {"kind": "cell", "gold": "observed", "prediction": "reported"}
    request_id = fingerprint(context)
    manifest_plan = "f" * 64
    native_score = {"status": "scored", "rows": {"gold": 1, "predicted": 1, "credit": 1}}
    pending = {"status": "pending_semantic", "cells": [{"request_id": request_id}],
               "informative": {"lower": None, "upper": None}}
    scope = {"cases": 2, "dataset_sha256": "dataset", "evaluation_sha256": "evaluation",
             "experiment_sha256": "campaign", "regime": "relaxed_resource_limits", "split": "test"}
    meta = {"dataset_snapshots": {"aoe": "dataset"}, "experiment_manifest_sha256": "campaign",
            "evaluations": {PRIMARY: {"sha256": "evaluation"}}}
    observations, cases, assessments = [], {}, []
    for query, run_id in (("x", key), ("y", second)):
        run = {"run_id": run_id, "instance_id": query, "split": "test", "dataset": "aoe",
               "configuration_id": "vcl", "repetition": 1, "experimental_regime": "ablation"}
        references = {"raw_reference": {"line": 2}, "gold_reference": {"line": 3},
                      "extraction_status": "success"}
        observations.append({**run, "instance_key": query, "protocol": PRIMARY, "task": "academic_0",
                             "metrics": {"rows": [1, 1, 1]}})
        cases[query] = {"cases": [{"run": run, "protocol": PRIMARY, "score": references}]}
        assessments.append({"run": run, "regime": scope["regime"], "task": "academic_0", **references,
                            "scores": {PRIMARY: native_score, NORMALIZED: native_score, CELL: pending, ROW_CELL: pending}})

    usage = {"attempts": 2}
    comparisons = {"evaluation_mode": "exploratory"}
    decisions = {request_id: {"decision": None, "count": {"plan": manifest_plan, "stage": "count",
                  "state": "completed", "spent": 0, "reserved": 0, "request": {"input": canonical(context).decode(),
                  "model": "gpt-5.6-luna"}}, "generate": {"plan": manifest_plan, "stage": "generate",
                  "state": "invalid_response", "spent": 250_000, "reserved": 0,
                  "request": {"input": canonical(context).decode(), "model": "gpt-5.6-luna"},
                  "receipt": {"validation_error": "invalid numeric evidence"}}}}

    def write(records):
        files = {"judge_decisions.json": canonical(decisions), "evaluation_resources.json": canonical(usage),
                 "comparisons.json": canonical(comparisons),
                 "assessments.jsonl": b"\n".join(canonical(r) for r in records)}
        for name, value in files.items():
            (tmp_path / name).write_bytes(value)
        (tmp_path / "manifest.json").write_bytes(canonical({
            "schema": "aoe-study-artifacts-v1", "evaluation_mode": "exploratory", "synthetic_judge": False,
            "primary_protocol": PRIMARY, "study_id": "study", "plan_sha256": manifest_plan,
            "artifact_id": fingerprint(["study", manifest_plan, decisions, usage, comparisons]),
            "derived_artifacts": {name: digest_bytes(value) for name, value in files.items()},
            "provenance": {"archives": [scope]}}))

    write(assessments)
    return tmp_path, meta, observations, cases.__getitem__, assessments, write


def test_pending_and_shared_scope_cost(study):
    root, meta, observations, instance, *_ = study
    overlay = join(root, meta, observations, instance)
    assert overlay["info"]["scoped_ledger"] == {
        "states": {"invalid_response": 1}, "requests": 1, "estimated_usd": .00025, "reserved_usd": 0.0}
    assert overlay["info"]["coverage"][ROW_CELL] == {"scored": 0, "planned": 2}
    assert len(overlay["issues"][0]["links"]) == 4
    assert all(not row["metrics"] for row in overlay["observations"] if row["protocol"] == ROW_CELL)


def test_overlay_rejects_wrong_reference_duplicate_and_tampering(study):
    root, meta, observations, instance, assessments, write = study
    write([*assessments, assessments[0]])
    with pytest.raises(ValueError, match="duplicate"):
        join(root, meta, observations, instance)
    write([{**assessments[0], "raw_reference": {"line": 99}}, assessments[1]])
    with pytest.raises(ValueError, match="scoring inputs"):
        join(root, meta, observations, instance)
    (root / "judge_decisions.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest mismatch"):
        verified_input(root)
