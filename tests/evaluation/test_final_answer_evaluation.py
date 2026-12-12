import json
from types import SimpleNamespace

import pytest

from evaluation.final_answer_metrics import ranking, aggregate_queries, evaluate
from evaluation.comparison_cache import ComparisonCache, VERIFIER_PROMPT, verifier_schema, validate_equivalence
from evaluation.aoe_semantic_posthoc.runner import SETTINGS
from evaluation.aoe_study.judge import convert_cost
from deepreadUQ.sese_pilot import spending


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("unexpected API dispatch")
    monkeypatch.setattr("llm.request_payload", blocked)
    monkeypatch.setattr("llm.OpenAI", blocked)


def test_continuous_risk_thresholds_and_query_aggregation():
    rows = [{"instance": str(i), "task": "task", "scores": {"s": s}, "loss": l}
            for i, (s, l) in enumerate(((0, 0), (1, .2), (2, .8), (3, 1))) ]
    result = ranking(rows, "s")
    assert result["auroc"] == 1 and result["prevalence"] == .5
    assert result["aurc"] < .5
    assert ranking([rows[0]], "s")["auroc"] is None
    replicas = [{**rows[0], "semantic_cell_f1": 1 - l, "replica": i, "loss": l} for i, l in enumerate((0, .5, 1))]
    query = aggregate_queries(replicas, 3)
    assert len(query) == 1 and query[0]["loss"] == .5
    assert not aggregate_queries(replicas[:2], 3)
    output = evaluate(rows, ["s"], replicates=20)
    assert output["bootstrap"]["paired_by_query"]


class Transport:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def count(self, payload):
        self.calls.append("count")
        return 800, {}

    def generate(self, payload):
        self.calls.append("generate")
        if self.fail:
            raise TimeoutError("fixture delivery unknown")
        contexts = json.loads(payload["input"])
        answers = [{"comparison_id": c["comparison_id"], "answer": {"verdict": "related", "reason": "Shared topic only."}}
                   for c in contexts]
        return {"model": SETTINGS["model"], "status": "completed", "text": json.dumps({"answers": answers}),
                "usage": {"input_tokens": 800, "output_tokens": 80}}

    def error(self, exc):
        return {"error": str(exc)}


@pytest.mark.parametrize("fail", [False, True])
def test_batched_point_cache_and_unknown_resume(tmp_path, fail):
    contexts = [{"kind": "cell", "left": f"Generated {i}", "right": f"Other {i}"} for i in range(4)]
    transport = Transport(fail)
    for resume in (False, True):
        cache = ComparisonCache(tmp_path / "c.sqlite3", "plan", SETTINGS, "generated-equivalence", VERIFIER_PROMPT,
                                verifier_schema, validate_equivalence, transport)
        cache.ledger.authorize("plan", convert_cost("1"), resume)
        values = cache.compare_all(contexts[::-1] if resume else contexts, batch_size=4)
        assert all(v is None for v in values.values()) if fail else all(v["verdict"] == "related" for v in values.values())
        assert bool(cache.ledger.totals("plan")[1]) == fail
        cache.close()
    assert transport.calls == ["count", "generate"]


def test_campaign_budget_upgrade_preserves_grants(tmp_path, monkeypatch):
    plan = {"plan_sha256": "frozen"}
    args = SimpleNamespace(approve_plan="frozen", phase="verification", campaign_max_cost_usd="5", max_cost_usd="5")
    with spending(tmp_path, plan, args) as value:
        assert value == "5"
    first = (tmp_path / ".campaign/grants/0001.json").read_bytes()
    args.campaign_max_cost_usd = args.max_cost_usd = "15"
    with spending(tmp_path, plan, args) as value:
        assert value == "15"
    assert (tmp_path / ".campaign/grants/0001.json").read_bytes() == first
    second = json.loads((tmp_path / ".campaign/grants/0002.json").read_bytes())
    assert second["previous_sha256"] == json.loads(first)["sha256"]
    args.campaign_max_cost_usd = "10"
    with pytest.raises(ValueError, match="cannot decrease"):
        with spending(tmp_path, plan, args):
            pass


def test_payload_parity_exposes_only_the_declared_uncertainty():
    from deepreadUQ.sese_pilot import parity, refinement_messages, ARMS
    bundle = {"task": {"dataset": "aoe", "query": "Extract", "columns": [{"name": "x"}]}, "schema": "academic_0",
        "common": {"original_table": {"rows": []}, "candidates": ["A"], "evidence": [],
                   "semantic_classes": {"A": ["alias"]}, "candidate_frequencies": {"A": .5}},
        "annotations": {"structural": {"rows": {"A": {"u_tot": 1}}, "cells": {}},
                        "semantic": {"rows": {"A": {"u_tot": 0}}, "cells": {}}}}
    assert parity(bundle)
    payloads = [json.loads(refinement_messages(bundle, arm)[1]["content"].split("\nArchived inputs\n")[1]) for arm in ARMS]
    assert payloads[0]["local_uncertainty"] is None
    assert payloads[1]["local_uncertainty"]["rows"]["A"]["u_tot"] == 1
    assert payloads[2]["local_uncertainty"]["rows"]["A"]["u_tot"] == 0


def test_final_correctness_forbids_nested_targets(tmp_path):
    from evaluation.final_answer_judge import entries, make_cache
    with pytest.raises(ValueError, match="non-final"):
        entries([{"arm": "nested"}], {})
    context = {"kind": "cell", "left": "A", "right": "B"}
    verifier = ComparisonCache(tmp_path / "v.sqlite3", "plan", SETTINGS, "generated-equivalence", VERIFIER_PROMPT,
                               verifier_schema, validate_equivalence)
    correct = make_cache(tmp_path / "j.sqlite3", "plan")
    assert verifier.key(context) != correct.key(context)
    verifier.close()
    correct.close()


def test_partial_batch_retry_does_not_repeat_valid_points(tmp_path):
    class Partial(Transport):
        def generate(self, payload):
            result = super().generate(payload)
            if self.calls.count("generate") == 1:
                reply = json.loads(result["text"])
                reply["answers"][0]["answer"] = {"verdict": "abstain"}
                result["text"] = json.dumps(reply)
            return result
    transport = Partial()
    cache = ComparisonCache(tmp_path / "c.sqlite3", "plan", SETTINGS, "generated-equivalence", VERIFIER_PROMPT,
                            verifier_schema, validate_equivalence, transport)
    cache.ledger.authorize("plan", convert_cost("1"), False)
    contexts = [{"kind": "cell", "left": str(i), "right": "B"} for i in range(4)]
    first = cache.compare_all(contexts, batch_size=4)
    assert sum(v is not None for v in first.values()) == 3
    second = cache.compare_all(contexts, batch_size=4)
    assert all(v is not None for v in second.values())
    rows = cache.ledger.db.execute("SELECT attempts FROM comparisons").fetchall()
    assert sorted(r[0] for r in rows) == [1, 1, 1, 2]
    assert all(cache.get(c) is not None for c in contexts)
    cache.close()
