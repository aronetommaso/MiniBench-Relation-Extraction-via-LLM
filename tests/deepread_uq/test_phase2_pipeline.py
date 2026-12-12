import json
from copy import deepcopy
from decimal import Decimal
from time import perf_counter
from types import SimpleNamespace

import pytest

from benchmark import prepare_input
from deepreadUQ import exploration, main_UQ
from deepreadUQ.artifacts import FinalizationLedger, RunStore, load
from deepreadUQ.features import Evidence
from deepreadUQ.table_graph import table_to_graph
from experiments.accounting import CampaignStop, Ledger, amount, pricing_table
from methods.deepread_adapter import build_index


def block_network(*args, **kwargs):
    pytest.fail("unexpected API dispatch")


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr("llm.request_payload", block_network)
    monkeypatch.setattr("llm.OpenAI", block_network)


def test_aoe_smoke_resume_reanalysis(tmp_path, offline):
    args = ["smoke", "--output-root", str(tmp_path), "--experiment-id", "smoke"]
    assert main_UQ.main(args) == 0
    experiment = tmp_path / "smoke"
    instance = experiment / "instances" / "academic_PMD_1_en"
    assert len(list(instance.glob("trajectories/*/sample-*.raw.graph.json"))) == 4
    assert len(list(instance.glob("trajectories/*/sample-*.normalized.graph.json"))) == 4
    assert len(list(instance.glob("trajectories/*/terminal_state.json"))) == 2
    trace = load(instance / "trajectories/1/trace.json")
    assert trace["termination"] == "stop"
    assert [event["action"]["action"] for event in trace["events"] if event["kind"] == "observation"] == ["SEARCH", "READ"]
    selection = load(instance / "prediction.json")
    assert selection == load(instance / "trajectories/1/sample-1.json")["prediction"]
    first, second = [load(instance / "trajectories" / "1" / f"sample-{j}.json")["calls"][0] for j in (1, 2)]
    assert first["request"] == second["request"]
    assert "tools" not in first["request"]
    assert "text" not in first["request"]
    assert trace["calls"][0]["request"]["text"]["format"]["strict"] is True
    assert load(instance / "uncertainty.json")["graph"]["u_exploration"] == pytest.approx(1)
    before = {path: path.read_bytes() for path in experiment.rglob("events.jsonl")}
    assert main_UQ.main(args) == 0
    assert all(path.read_bytes() == contents for path, contents in before.items())
    assert main_UQ.main(["reanalyze", "--output-root", str(tmp_path), "--experiment-id", "smoke",
                         "--trajectories", "2", "--generations", "2"]) == 0
    repro = load(next(experiment.glob("analyses/*/*/uncertainty.json")))
    assert repro["graph"] == load(instance / "uncertainty.json")["graph"]
    normalized = load(next(experiment.glob("analyses/*/*/uncertainty.normalized.json")))
    assert normalized["graph"] == load(instance / "uncertainty.normalized.json")["graph"]
    assert len(list(experiment.glob("analyses/*/*/graphs/*/sample-*.normalized.graph.json"))) == 4
    assert load(experiment / "resources.json")["generation"]["observed_attempts"] == 0


def test_concurrent_vector_and_bms(tmp_path, monkeypatch, offline):
    config = tmp_path / "bms.json"
    config.write_text(json.dumps({"condition": "BMS-2", "retriever": "vector", "concurrency": 2}), encoding="utf-8")
    original = exploration.synthetic_decision

    def script(round_id, index, task, trajectory_id):
        value = json.loads(original(round_id, index, task, trajectory_id))
        if round_id == 1:
            value["actions"].append(deepcopy(value["actions"][0]))
            value["actions"][1]["args"]["doc_id"] = str(3 - trajectory_id)
        return json.dumps(value)

    monkeypatch.setattr(exploration, "synthetic_decision", script)
    assert main_UQ.main(["run", "--output-root", str(tmp_path), "--config", str(config),
                         "--instance", "academic_PMD_1_en", "--experiment-id", "bms"]) == 0
    root = tmp_path / "bms"
    traces = [load(path) for path in sorted(root.glob("instances/*/trajectories/*/trace.json"))]
    assert [trace["actions"] for trace in traces] == [3, 3]
    assert [trace["events"][0]["actions"][0]["args"]["doc_id"] for trace in traces] == ["1", "2"]
    assert all(len(trace["events"][0]["actions"]) == 2 for trace in traces)
    resources = load(root / "resources.json")
    assert resources["embedding"]["simulated_calls"] == 11
    assert resources["generation"]["simulated_calls"] == 10


def test_tools_deterministic_and_evidence_provenance():
    record = main_UQ.select("pilot", ["academic_PMD_1_en"])[0]
    task, documents = prepare_input("aoe", record, main_UQ.AOE)
    index, sources = build_index(task, documents)
    config = {**main_UQ.configuration(None), "intermediate_kg": True, "columns": ["result"]}
    evidence = Evidence(index, sources, config)
    search = {"action": "SEARCH", "args": {"query": "PMD"}}
    left = exploration.execute_action(search, index, config, evidence)
    assert left == exploration.execute_action(search, index, config, evidence)
    assert left["results"]
    ref = left["results"][0]["ref"]
    position = ref["paragraph_indexes"][0]
    read = {"action": "READ", "args": {"doc_id": ref["doc_id"], "node_id": ref["node_id"],
                                      "start_paragraph": position, "end_paragraph": position + 1}}
    result = exploration.execute_action(read, index, config, evidence)
    assert result == exploration.execute_action(read, index, config, evidence)
    evidence.observe(read, result)
    missing = {"record": "Model", "column": "result", "value": "0", "doc_id": ref["doc_id"], "node_id": ref["node_id"],
               "paragraph_index": position, "quote": "this verifiably does not appear here"}
    supported = {**missing, "value": "1", "quote": result["paragraphs"][0]["text"][:12]}
    assert evidence.update_facts([missing, supported]) == {"new_record", "conflict", "unsupported"}
    facts = evidence.export_facts()[0]
    assert facts["status"] == "conflict"
    assert facts["alternatives"][0]["evidence"] == []
    assert facts["alternatives"][1]["evidence"][0]["paragraph_index"] == position


def test_billable_intent_is_retained_and_never_redispatched(tmp_path):
    config = main_UQ.configuration(None)
    profiles = pricing_table(load(main_UQ.ROOT / config["pricing"]), live=True)
    limits = {"max_cost_usd": "1", "max_generation_attempts": 2, "request_timeout_seconds": 1}
    manifest = {"config": config, "live": True}
    ledger = Ledger(limits, profiles, deadline=perf_counter() + 60)
    store = RunStore(tmp_path, manifest, ledger)
    observer = store.observer("trajectory.g1")
    call = {"phase": "final_generation", "messages": []}
    payload = {"model": config["model"], "max_output_tokens": 30}
    observer.open("generation", "openai", call, payload)
    observer.admit("generation", "openai", call, payload)
    pending = ledger.held
    assert isinstance(pending, Decimal) and pending > 0
    for _ in range(2):
        restored = RunStore(tmp_path, manifest, Ledger(limits, profiles))
        assert restored.ledger.held == pending
        assert restored.interrupted["trajectory.g1"] == "delivery_unknown"
        assert restored.resources()["generation"]["delivery_unknown"] == 1


def test_finalization_reservation_blocks_policy_but_admits_final(tmp_path):
    config = main_UQ.configuration(None)
    profiles = pricing_table(load(main_UQ.ROOT / config["pricing"]), live=True)
    ledger = FinalizationLedger({"max_cost_usd": "0.40", "max_generation_attempts": 2, "request_timeout_seconds": 1},
                                profiles, deadline=perf_counter() + 60)
    store = RunStore(tmp_path, {"config": config, "live": True}, ledger)
    payload = {"model": config["model"], "max_output_tokens": 30}
    ledger.final_reservation = amount(ledger.reserve("generation", "openai", payload)[0])
    store.reserve_final_slots({"trajectory.g1"})
    policy = store.observer("trajectory")
    plan = {"phase": "policy", "messages": []}
    policy.open("generation", "openai", plan, payload)
    with pytest.raises(CampaignStop) as error:
        policy.admit("generation", "openai", plan, payload)
    assert error.value.status == "finalization_budget_reserved"
    final = store.observer("trajectory.g1")
    call = {"phase": "final_generation", "messages": []}
    final.open("generation", "openai", call, payload)
    assert final.admit("generation", "openai", call, payload) is not None
    assert ledger.held == ledger.final_reservation


def test_live_dispatch_path_with_fake_transport(tmp_path, monkeypatch):
    config = tmp_path / "mocked.json"
    config.write_text(json.dumps({"trajectories": 1, "generations": 2}), encoding="utf-8")
    monkeypatch.setattr(main_UQ, "live_settings", lambda *a, **k: ("gpt-6-luna", "mock-credential"))
    requests = []

    def fake_transport(provider, api_key, payload, timeout):
        assert provider == "openai" and timeout > 0 and "tools" not in payload
        requests.append(payload)
        output = '{"actions":[{"action":"STOP","reason":"fixture"}]}' if len(requests) == 1 else '{"rows": []}'
        message = SimpleNamespace(type="message", content=[], model_dump=lambda **kw: {"output_text": output})
        usage = SimpleNamespace(input_tokens=400, output_tokens=40, total_tokens=440,
                                input_tokens_details=SimpleNamespace(cached_tokens=0, cache_write_tokens=0),
                                output_tokens_details=SimpleNamespace(reasoning_tokens=0))
        return SimpleNamespace(model=payload["model"], status="completed", output_text=output,
                               id=f"mock-{len(requests)}", output=[message], usage=usage)

    monkeypatch.setattr("llm.request_payload", fake_transport)
    arguments = ["run", "--output-root", str(tmp_path), "--config", str(config), "--experiment-id", "mocked",
                 "--instance", "academic_PMD_1_en", "--live", "--max-cost-usd", "2"]
    assert main_UQ.main(arguments) == 0
    assert main_UQ.main(arguments) == 0
    assert len(requests) == 3
    assert requests[1] == requests[2]
    assert requests[0]["text"]["format"]["type"] == "json_schema"
    assert "text" not in requests[1]
    assert load(tmp_path / "mocked/resources.json")["generation"]["observed_attempts"] == 3


def test_bms_rejects_stop_mixed_with_actions():
    config = main_UQ.configuration(None, "BMS-2")
    actions = [{"action": "SEARCH", "args": {"query": "x"}}, {"action": "STOP", "reason": "too soon"}]
    with pytest.raises(ValueError):
        exploration.validate_actions({"actions": actions}, None, config, 2, set())


def test_holdout_excludes_regression_and_pricing_preflight(offline):
    config = main_UQ.configuration(main_UQ.PILOT_CONFIG)
    holdout = main_UQ.freeze_holdout(config, [])
    assert "academic_TimeQuestions_1_en" not in holdout["ids"]
    assert len(holdout["ids"]) == 29
    profiles = pricing_table(load(main_UQ.ROOT / config["pricing"]))
    preflight = main_UQ.preflight(config, main_UQ.select("pilot", None), profiles)
    assert preflight["max_generation_calls"] == 390
    assert preflight["max_embedding_queries"] == 300
    assert preflight["cold_index_batches"] == 66
    assert preflight["cold_index_tokens"] == 181563


def test_concurrent_policy_and_checkpoint_admission_preserves_final_slots(tmp_path):
    from deepreadUQ.scheduler import schedule

    cfg = main_UQ.configuration(None)
    prices = pricing_table(load(main_UQ.ROOT / cfg["pricing"]), live=True)
    limits = {"max_cost_usd": "1", "max_generation_attempts": 10, "request_timeout_seconds": 30}
    ledger = FinalizationLedger(limits, prices, deadline=perf_counter() + 60)
    store = RunStore(tmp_path, {"config": cfg, "live": True}, ledger)
    request = {"model": cfg["model"], "max_output_tokens": 4096}
    unit = amount(ledger.reserve("generation", "openai", request)[0])
    ledger.final_reservation = unit
    store.reserve_final_slots({"t1.g1", "t2.g1"})

    def admit(i):
        observer = store.observer(str(i))
        call = {"phase": "online_checkpoint" if i % 2 else "policy"}
        observer.open("generation", "openai", call, request)
        try:
            observer.admit("generation", "openai", call, request)
        except CampaignStop as error:
            assert error.status == "finalization_budget_reserved"
            return False
        return True

    assert sum(schedule(admit, range(1, 6), 5)) == 1
    assert ledger.held == unit
    for operation in ("t1.g1", "t2.g1"):
        observer = store.observer(operation)
        call = {"phase": "final_generation"}
        observer.open("generation", "openai", call, request)
        assert observer.admit("generation", "openai", call, request) is not None
        observer.finish(call, disposition="delivery_unknown", status="timeout")
    assert ledger.held == 3 * unit and ledger.held <= amount(limits["max_cost_usd"])

def test_campaign_replays_peer_holds_under_exclusive_lease(tmp_path):
    from deepreadUQ.campaign import campaign_limit
    from evaluation.common import fingerprint
    from experiments.persistence import Journal, save

    plan = {"campaign_id":"pilot","max_cost_usd":"1","arms":["first","second"]}
    first = tmp_path / "first"
    manifest = {"campaign":{"id":"pilot","sha256":fingerprint(plan)}}
    with campaign_limit(tmp_path, "first", "0.9", plan) as limit:
        assert amount(limit) == amount("0.9")
        with pytest.raises(ValueError, match="already has a writer"):
            with campaign_limit(tmp_path, "second", "0.9", plan):
                pytest.fail("another arm acquired the lease")
        save(first / "manifest.json", manifest)
        j = Journal(first, "t1.g1", "a0001")
        j.emit("dispatch_intended", {"call_id":"priced","reservation_usd":"0.4"})
        j.emit("dispatch_outcome", {"call_id":"priced","cost_usd":"0.2"})
        j.emit("dispatch_intended", {"call_id":"unknown","reservation_usd":"0.3"})
        j.emit("dispatch_outcome", {"call_id":"unknown","cost_usd":None})
        j.emit("dispatch_intended", {"call_id":"crash","reservation_usd":"0.4"})
    with campaign_limit(tmp_path, "second", "0.8", plan) as limit:
        assert amount(limit) == amount("0.1")
        second = tmp_path / "second"
        save(second / "manifest.json", manifest)
        j = Journal(second, "t1.g1", "a0001")
        j.emit("dispatch_intended", {"call_id":"second","reservation_usd":"0.1"})
    with campaign_limit(tmp_path, "first", "0.95", plan) as limit:
        assert amount(limit) == amount("0.9")
    with pytest.raises(ValueError, match="immutable artifact differs"):
        with campaign_limit(tmp_path, "second", "0.8", {**plan,"max_cost_usd":"2"}):
            pytest.fail("changed cap accepted")


def test_campaign_unsafe_peer_blocks_new_arm(tmp_path):
    from deepreadUQ.campaign import campaign_limit
    from evaluation.common import fingerprint
    from experiments.persistence import Journal, save

    plan = {"campaign_id":"pilot","max_cost_usd":"1","arms":["first","second"]}
    first = tmp_path / "first"
    save(first / "manifest.json", {"campaign":{"id":"pilot","sha256":fingerprint(plan)}})
    journal = Journal(first, "t1", "a0001")
    journal.emit("dispatch_intended", {"call_id":"bad","reservation_usd":"0.2"})
    journal.emit("dispatch_outcome", {"call_id":"bad","cost_usd":None,"out_of_envelope":True})
    with pytest.raises(ValueError, match="unsafe billing exposure"):
        with campaign_limit(tmp_path, "second", "0.8", plan):
            pytest.fail("unsafe billing exposure was ignored")

def test_campaign_cli_holds_provider_failure_against_later_arm(tmp_path, monkeypatch):
    from experiments.persistence import save

    profile, plan = tmp_path / "profile.json", tmp_path / "plan.json"
    save(profile, {"trajectories":1,"generations":1})
    save(plan, {"campaign_id":"pilot","max_cost_usd":"0.75","arms":["first","second"]})
    monkeypatch.setattr(main_UQ, "live_settings", lambda *a, **k: ("gpt-6-luna", "mock-credential"))
    requests = []

    def interrupted(*args):
        requests.append(args)
        raise ValueError("fixture lost the response")

    monkeypatch.setattr("llm.request_payload", interrupted)
    common = ["run","--output-root",str(tmp_path),"--config",str(profile),
              "--instance","academic_PMD_1_en","--live","--max-cost-usd","0.75","--campaign-plan",str(plan)]
    assert main_UQ.main(common + ["--experiment-id","first"]) == 0
    before = load(tmp_path / "first" / "resources.json")
    assert len(requests) == 1 and before["totals"]["delivery_unknown"] == 1
    assert main_UQ.main(common + ["--experiment-id","second"]) == 0
    after = load(tmp_path / "second" / "resources.json")
    assert len(requests) == 1 and after["totals"]["observed_attempts"] == 0
    assert amount(after["remaining_budget_usd"]) + amount(before["totals"]["retained_reservations_usd"]) == amount("0.75")
