import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark import prepare_input
from deepreadUQ import exploration, main_UQ, sampling
from deepreadUQ.artifacts import FinalizationLedger, RunStore, load
from deepreadUQ.features import Evidence
from deepreadUQ.reliability import (
    error_category, integrity, restore_prefix, selection, snapshot_writer, recorded_calls, can_retry,
)
from evaluation.common import fingerprint
from experiments.accounting import CampaignStop, pricing_table
from experiments.persistence import save
from methods.deepread_adapter import build_index


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("unexpected API dispatch")
    monkeypatch.setattr("llm.request_payload", blocked)
    monkeypatch.setattr("llm.OpenAI", blocked)


@pytest.fixture
def config():
    c = main_UQ.configuration(None, "DR-UQ")
    return {**c, "runtime_protocol": "reliability-v1", "retriever": "bm25", "live": False,
            "max_final_output_tokens": 8192, "max_policy_output_tokens": 4096}


@pytest.fixture
def raw():
    return load(Path(__file__).with_name("runtime_failure_raw.json"))


def test_observed_read_errors_and_truncated_policy_prefixes(raw, config):
    assert len(raw["reads"]) == 47 and len(raw["policies"]) == 4
    index = SimpleNamespace(nodes_by_doc={"1": {"1": {"paragraphs": ["x"] * 10}}})
    for text in raw["reads"]:
        decision, _ = exploration.parse_decision(text)
        action = decision["actions"][0]
        assert action["args"]["start_paragraph"] == action["args"]["end_paragraph"]
    for row in raw["policies"]:
        decision, parsing = exploration.parse_decision(row["raw"])
        assert len(decision["actions"]) == 1 and parsing["discarded_suffix_chars"] > 0
        action = decision["actions"][0]
        if action["action"] == "READ":
            action["action"] = "READ_RANGE"
        args = action["args"]
        index.nodes_by_doc.setdefault(args.get("doc_id", "1"), {})[args.get("node_id", "1")] = {"paragraphs": ["x"] * 20}
        coords = {(d, n) for d, nodes in index.nodes_by_doc.items() for n in nodes}
        assert exploration.validate_actions(decision, index, config, 8, coords)
    assert len(raw["finals"]) == 5
    for row in raw["finals"]:
        assert row["provider_status"] == "incomplete"
        with pytest.raises(json.JSONDecodeError):
            json.loads(row["raw"])


@pytest.mark.parametrize("start,end,valid", [(0, 1, True), (9, 10, True), (1, 1, False),
                                           (-1, 2, False), (9, 11, False), (0, -1, False)])
def test_read_range_bounds(config, start, end, valid):
    index = SimpleNamespace(nodes_by_doc={"1": {"1": {"paragraphs": ["x"] * 10}}})
    decision = {"actions": [{"action": "READ_RANGE", "args": {
        "doc_id": "1", "node_id": "1", "start_paragraph": start, "end_paragraph": end}}]}
    if valid:
        assert exploration.validate_actions(decision, index, config, 1, {("1", "1")})[0]["action"] == "READ"
    else:
        with pytest.raises(ValueError):
            exploration.validate_actions(decision, index, config, 1, {("1", "1")})


def test_single_paragraph_and_legacy_replay(config):
    index = SimpleNamespace(nodes_by_doc={"1": {"1": {"paragraphs": ["x"] * 10}}})
    action = {"action": "READ_PARAGRAPH", "args": {"doc_id": "1", "node_id": "1", "paragraph_index": 7}}
    resolved = exploration.validate_actions({"actions": [action]}, index, config, 1, {("1", "1")})[0]
    assert resolved["args"]["start_paragraph"] == 7 and resolved["args"]["end_paragraph"] == 8
    assert action["args"] == {"doc_id": "1", "node_id": "1", "paragraph_index": 7}
    resolved["args"]["end_paragraph"] = -1
    legacy = {**config, "runtime_protocol": "legacy"}
    assert exploration.validate_actions({"actions": [resolved]}, index, legacy, 1, {("1", "1")})


@pytest.mark.parametrize("reply,blocked,expected", [
    ('{"actions":[{"action":"SEARCH","args":{"query":"test"}}]} trailing', False, True),
    ('{"actions":[', False, True),
    (None, True, False),
])
def test_policy_recovery_and_progressive_persistence(tmp_path, monkeypatch, config, reply, blocked, expected):
    record = main_UQ.select("pilot", ["academic_PMD_1_en"])[0]
    task, docs = prepare_input("aoe", record, main_UQ.AOE)
    assert "answers" not in task
    index, sources = build_index(task, docs)
    store = RunStore(tmp_path, {"config": config, "live": False}, FinalizationLedger({}, {}))
    observer = store.observer("trajectory")
    client = sampling.get_client(config, None, observer)
    final = sampling.get_client(config, None, None, final=True)
    original = client.generate
    def generate(messages, **kwargs):
        if len(client.calls) == 1:
            original(messages, **{**kwargs, "simulate": reply or "blocked"})
            client.calls[-1].update(status="provider_error" if blocked else "incomplete",
                raw_response=reply, error={"http_status": 400, "code": "invalid_prompt", "message": "Request flagged"}
                if blocked else {"reason": "max_output_tokens"})
            return None
        return original(messages, **kwargs)
    monkeypatch.setattr(client, "generate", generate)
    state, trace = exploration.explore(task, index, sources, client, final, config, Evidence(index, sources, config),
        1, lambda *args: None, lambda e: observer.emit("trajectory_event", e), snapshot_writer(tmp_path, observer, config))
    assert (state is not None) == expected
    snapshots = list((tmp_path / "snapshots").glob("*.json"))
    assert len(snapshots) == 1 + sum(e["kind"] == "observation" for e in trace["events"])
    restored = restore_prefix(store, "trajectory")
    assert restored["actions"] == trace["actions"]
    assert len(restored["events"]) == len(trace["events"])
    assert restored["evidence_references"]
    if reply and "trailing" in reply:
        assert any(e["kind"] == "policy_recovery" for e in trace["events"])


def test_snapshot_crash_gap_and_hash_guard(tmp_path, config):
    store = RunStore(tmp_path, {"config": config, "live": False}, FinalizationLedger({}, {}))
    observer = store.observer("t")
    state = {"task": {}, "directory": {"sources": {"1": "Doc"}}, "events": [], "actions": 0,
             "coverage": {"1": {"total_paragraphs": 2}}}
    persist = snapshot_writer(tmp_path, observer, config)
    persist(state)
    action = {"action": "READ", "args": {"doc_id": "1", "node_id": "1"}}
    observer.emit("trajectory_event", {"kind": "action_intended", "action": action})
    observer.emit("trajectory_event", {"kind": "observation", "action": action, "result": {
        "ok": True, "ref": {"doc_id": "1", "node_id": "1"}, "paragraphs": [{"paragraph_index": 0, "text": "Evidence"}]}})
    # No snapshot was written after the durable observation, as in a crash gap.
    restored = restore_prefix(store, "t")
    assert restored["actions"] == 1 and restored["coverage"]["1"]["observed_paragraphs"] == 1
    assert restore_prefix(store, "t") == restored


def test_receipt_recovery_before_parsed_response_and_provider_block(tmp_path, config):
    ledger = FinalizationLedger({}, {})
    store = RunStore(tmp_path, {"config": config, "live": False}, ledger)
    observer = store.observer("op")
    observer.emit("generation_request", {"request": {}}, call_id="call")
    ledger.outcomes["call"] = {"status": "received", "disposition": "response_received", "usage": {},
        "response": {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": '{"rows":[]}'}]}]}}
    calls = recorded_calls(store, "op")
    assert calls[0]["raw_response"] == '{"rows":[]}' and calls[0]["status"] == "completed"
    ledger.outcomes["call"].update(status="provider_error", response={
        "http_status": 400, "code": "invalid_prompt", "message": "Request flagged"})
    assert error_category(recorded_calls(store, "op")[-1]) == "provider_block"
    ledger.outcomes["call"].update(disposition="delivery_unknown")
    assert recorded_calls(store, "op")[-1]["status"] == "delivery_unknown"


def test_unknown_final_response_never_retried(config):
    store = SimpleNamespace(manifest={"live": True}, ledger=SimpleNamespace(outcomes={
        "call": {"cost_usd": None, "disposition": "delivery_unknown"}}))
    sample = {"prediction": None, "status": "provider_error", "calls": [{"observation_id": "call",
        "status": "provider_error", "error": {"http_status": 520}}]}
    assert not can_retry(sample, store)
    store.ledger.outcomes["call"] = {"cost_usd": "0", "disposition": "response_received"}
    assert can_retry(sample, store)
    sample["calls"][0]["error"] = {"http_status": 400, "code": "invalid_response", "message": "Request blocked"}
    assert not can_retry(sample, store)


def test_recovery_preparation_and_frozen_source_hashes(tmp_path):
    from deepreadUQ.reliability_study import prepare, verify
    plan = prepare(tmp_path)
    assert len(plan["jobs"]) == 25
    assert plan["preflight"]["recovery"]["max_final_requests"] == 45
    assert sum(x["reason"] == "provider_block" for x in plan["excluded"]) == 35
    assert sum(x["reason"] == "no_observed_state" for x in plan["excluded"]) == 5
    assert plan["preflight"]["micro-pilot"]["max_generation_calls"] == 930
    assert verify(tmp_path)["plan_sha256"] == plan["plan_sha256"]


def test_final_retry_same_state_and_idempotent_resume(tmp_path, monkeypatch, config):
    record = main_UQ.select("pilot", ["academic_PMD_1_en"])[0]
    task, _ = prepare_input("aoe", record, main_UQ.AOE)
    config = {**config, "columns": [c["name"] for c in task["columns"]]}
    store = RunStore(tmp_path, {"config": config, "live": False}, FinalizationLedger({}, {}))
    seen = []
    def answer(frozen, client, **kwargs):
        seen.append(frozen)
        raw = '{"rows":[' if len(seen) == 1 else sampling.synthetic_table(config["columns"], record["task"], 1, 1)
        client.calls.append({"status": "incomplete" if len(seen) == 1 else "completed", "raw_response": raw,
                             "error": {"reason": "max_output_tokens"} if len(seen) == 1 else None})
        return raw
    monkeypatch.setattr(sampling, "generate_answer", answer)
    path = tmp_path / "sample-1.json"
    first = sampling.generate_sample(path, "t.g1", store, config, None, task, record["task"], b"state", 1, 1)
    assert first["prediction"] is not None and len(first["attempts"]) == 2
    assert seen == [b"state", b"state"]
    assert sampling.generate_sample(path, "t.g1", store, config, None, task, record["task"], b"state", 1, 1) == first
    assert len(seen) == 2


def test_financial_stop_leaves_final_slot_pending(tmp_path, monkeypatch, config):
    record = main_UQ.select("pilot", ["academic_PMD_1_en"])[0]
    task, _ = prepare_input("aoe", record, main_UQ.AOE)
    config = {**config, "columns": [c["name"] for c in task["columns"]]}
    store = RunStore(tmp_path, {"config": config, "live": False}, FinalizationLedger({}, {}))
    def stop(*args, **kwargs):
        raise CampaignStop("campaign_cost_limit", "fixture budget exhausted")
    monkeypatch.setattr(sampling, "generate_answer", stop)
    path = tmp_path / "sample-1.json"
    with pytest.raises(CampaignStop):
        sampling.generate_sample(path, "g1", store, config, None, task, record["task"], b"state", 1, 1)
    assert not path.exists()
    assert not (tmp_path / "final-attempts/1/attempt-1.json").exists()


def test_insufficient_concurrent_budget_never_dispatches(tmp_path, monkeypatch, config):
    config.pop("live")
    path = tmp_path / "runtime.json"
    save(path, config)
    monkeypatch.setattr(main_UQ, "live_settings", lambda *a, **k: (None, "fixture"))
    with pytest.raises(SystemExit) as exc:
        main_UQ.main(["run", "--live", "--max-cost-usd", "0.01", "--instance", "academic_PMD_1_en",
                      "--config", str(path), "--output-root", str(tmp_path), "--experiment-id", "insufficient"])
    assert exc.value.code == 2
    assert not list((tmp_path / "insufficient").glob("attempts/*/*/events.jsonl"))


def test_fallback_is_gold_free_and_empty_is_usable(tmp_path):
    save(tmp_path / "trajectories/1/sample-1.json", {"prediction": None})
    save(tmp_path / "trajectories/1/sample-2.json", {"prediction": {"rows": []}})
    save(tmp_path / "trajectories/2/sample-1.json", {"prediction": {"rows": [{"method": "later"}]}})
    picked = selection(tmp_path, 2, 2)
    assert picked["original"]["prediction"] is None
    assert picked["fallback"] == {"trajectory": 1, "generation": 2, "prediction": {"rows": []}}


def test_integrity_does_not_merge_settings():
    row = {"paper_name": "A", "method": "M", "models_and_settings": "split train", "result": "10%"}
    pred = {"rows": [row, dict(row), {**row, "models_and_settings": "split test", "result": "20%"}]}
    before = deepcopy(pred)
    result = integrity(pred, "academic_1")
    assert len(result["exact_duplicates"]) == 1
    assert len(result["repeated_keys_with_different_values"]) == 1
    assert pred == before and not result["content_modified"]


def test_reservations_protect_both_final_attempts(config):
    prices = pricing_table(load(main_UQ.ROOT / config["pricing"]), live=True)
    ledger = FinalizationLedger({"max_generation_attempts": 10, "max_cost_usd": "1"}, prices)
    per_call = ledger.reserve("generation", "openai", {"model": config["model"], "max_output_tokens": 8192})[0]
    ledger.final_reservation = main_UQ.amount(per_call)
    ledger.final_slots = {"final.a1", "final.a2"}
    ledger.limits["max_cost_usd"] = str(ledger.final_reservation * 2)
    with pytest.raises(CampaignStop) as error:
        ledger.reserve("generation", "openai", {"model": config["model"], "max_output_tokens": 4096})
    assert error.value.status == "finalization_budget_reserved"


def test_reliability_six_instance_simulation_and_preflight(tmp_path, config):
    path = tmp_path / "runtime.json"
    config.pop("live")
    config.update(retriever="vector", trajectories=5, generations=5, concurrency=5,
                  max_elementary_actions=20, max_policy_calls=21)
    path.write_text(json.dumps(config))
    args = ["run", "--config", str(path), "--output-root", str(tmp_path), "--experiment-id", "simulated"]
    assert main_UQ.main(args) == 0
    root = tmp_path / "simulated"
    preflight = load(root / "preflight.json")
    assert preflight["max_generation_calls"] == 930
    assert len(list(root.glob("instances/*/trajectories/*/sample-[1-5].json"))) == 150
    for trace_path in root.glob("instances/*/trajectories/*/trace.json"):
        trace = load(trace_path)
        assert not any(e["kind"] == "invalid_plan" for e in trace["events"])
    assert main_UQ.main(args + ["--resume"]) == 0
    for path in root.glob("instances/*/fallback.normalized.json"):
        assert load(path)["selection"]["fallback"] is not None
