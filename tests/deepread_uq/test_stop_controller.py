import json
from time import perf_counter

import pytest

from deepreadUQ import exploration, main_UQ
from deepreadUQ.artifacts import FinalizationLedger, RunStore, amount, load
from experiments.accounting import pricing_table
from llm import LLM


@pytest.mark.parametrize("condition, expected", [("DR-COVERAGE", "observe_only"), ("DR-STOP", "unobserved_source")])
def test_coverage_and_stop_are_separate(tmp_path, monkeypatch, condition, expected):
    monkeypatch.setattr("llm.request_payload", lambda *a, **k: pytest.fail("unexpected network dispatch"))
    config = tmp_path / "pmd.json"
    config.write_text(json.dumps({"retriever": "vector", "trajectories": 1}), encoding="utf-8")
    main_UQ.main(["run", "--output-root", str(tmp_path), "--config", str(config), "--condition", condition,
                  "--instance", "academic_PMD_1_en", "--experiment-id", "trial"])
    run = tmp_path / "trial" / "instances" / "academic_PMD_1_en"
    report = load(run / "trajectory_report.json")["trajectories"][0]
    assert report["stop_reviews"][0]["reason"] == expected
    assert report["tool_actions"] == (2 if condition == "DR-COVERAGE" else 3)
    assert report["documentary_incompleteness_risk"]["unobserved_fraction"] == (0.5 if condition == "DR-COVERAGE" else 0)
    if condition == "DR-STOP":
        assert [event["decision"] for event in report["stop_reviews"]] == ["defer", "defer", "accept"]
        trace = load(run / "trajectories/1/trace.json")
        targeted = [event for event in trace["events"] if event["kind"] == "targeted_fallback"]
        assert [event["doc_id"] for event in targeted] == ["2"]
    assert len(report["samples"]) == 2
    assert report["uncertainty"]["normalized"]["samples"] == 2


def test_stop_followup_cannot_spend_finalization_reserve(tmp_path):
    config = main_UQ.configuration(None, "DR-STOP")
    prices = pricing_table(load(main_UQ.ROOT / config["pricing"]), live=True)
    ledger = FinalizationLedger({"max_cost_usd": "0.530", "max_generation_attempts": 11, "request_timeout_seconds": 1},
                               prices, deadline=perf_counter() + 60)
    store = RunStore(tmp_path, {"config": config, "live": True}, ledger)
    payload = {"model": config["model"], "max_output_tokens": 4096}
    ledger.final_reservation = amount(ledger.reserve("generation", "openai", payload)[0])
    store.reserve_final_slots({"trajectory.g1"})
    llm = LLM(model=config["model"], observer=store.observer("trajectory"))
    assert exploration.followup_blocker(llm, [], None, config) == "finalization_budget_reserved"
    assert ledger.attempts["generation"] == 0


@pytest.mark.parametrize("condition, include_memory", [("DR-KG", False), ("DR-KG-FINAL", True)])
def test_finalization_receives_only_grounded_memory_in_opt_in_arm(tmp_path, monkeypatch, condition, include_memory):
    def script(round_id, index, task, trajectory_id):
        coordinates = {"doc_id": "1", "node_id": "14", "start_paragraph": 1, "end_paragraph": 2}
        if round_id == 1:
            return json.dumps({"actions": [{"action": "READ", "args": coordinates}], "facts": []})
        paragraph = index.read_section(**coordinates, include_images=False)["paragraphs"][0]
        fact = {"record": "observation fixture", "column": "result", "value": "fixture value", "doc_id": "1",
                "node_id": "14", "paragraph_index": 1, "quote": paragraph["text"][:20]}
        speculative = {**fact, "value": "unsupported value", "quote": "this phrase is absent from the source"}
        return json.dumps({"actions": [{"action": "STOP", "reason": "scripted"}], "facts": [fact, speculative]})

    monkeypatch.setattr(exploration, "synthetic_decision", script)
    config = tmp_path / "test.json"
    config.write_text(json.dumps({"trajectories": 1}), encoding="utf-8")
    main_UQ.main(["run", "--output-root", str(tmp_path), "--config", str(config), "--condition", condition,
                  "--instance", "academic_PMD_1_en", "--experiment-id", "memory"])
    root = tmp_path / "memory" / "instances" / "academic_PMD_1_en" / "trajectories" / "1"
    trace = load(root / "trace.json")
    assert trace["intermediate_kg"]
    assert trace["kg_records_in_finalization"] == int(include_memory)
    payload = load(root / "sample-1.json")["calls"][0]["request"]
    final_prompt = payload["input"][1]["content"]
    assert ('"intermediate_kg"' in final_prompt) == include_memory
    assert ("fixture value" in final_prompt) == include_memory
    assert "unsupported value" not in final_prompt
