from copy import deepcopy
from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import pytest
from httpx2 import Client, MockTransport, Response
from openai import OpenAI

import benchmark
import evaluate
import llm
import run_experiments
from embeddings import EmbeddingSettings, Embeddings
from evaluation.common import canonical, strict_json
from experiments.accounting import CampaignStop, Ledger, Observer, cost, pricing_table
from experiments.persistence import Journal, atomic, save, writer_lock
from experiments.planning import build_plan, docker_ready, validate_config
from experiments.runner import authorize, partial_result, prediction_path, restore, seal, wrapped
from methods.rlm_runtime import client as rlm_client


ROOT = Path(__file__).resolve().parents[2]
LIMITS = {"max_generation_attempts": 4, "max_embedding_attempts": 2, "request_timeout_seconds": 10,
          "campaign_timeout_seconds": 120, "max_cost_usd": "10"}


def pilot_config():
    return strict_json((ROOT / "configs" / "pilot_v1.json").read_bytes())


def profile(provider="openai", model="gpt-6-luna", kind="generation"):
    origin = "https://developers.openai.com/api/docs/pricing" if provider == "openai" else "https://ai.google.dev/gemini-api/docs/pricing"
    base = {"provider": provider, "model": model, "kind": kind, "source": origin, "input_cap": 100_000,
            "input_rate": "2", "reported_models": []}
    return (base | {"output_cap": 10_000, "request_caps_billed_output": True, "cached_input_rate": "0.5",
                   "cache_write_rate": "2", "output_rate": "4", "reasoning_in_output": True} if kind == "generation"
            else base | {"use_reference_tokens": True})


def price_config(*profiles, mode="synthetic"):
    return {"schema_version": "pricing-v1", "currency": "USD", "pricing_date": "2026-01-01",
            "mode": mode, "profiles": list(profiles)}


def test_frozen_plan_counts_stability_and_grouping():
    config = pilot_config()
    first, _ = build_plan(config, benchmark.DATA)
    second, _ = build_plan(deepcopy(config), benchmark.DATA)
    assert first == second
    assert len(first["planned_runs"]) == len({row["run_id"] for row in first["planned_runs"]}) == 66
    for start in range(0, 66, 6):
        runs = first["planned_runs"][start:start + 6]
        assert len({row["instance_id"] for row in runs}) == 1
        assert len({row["configuration_id"] for row in runs}) == 6
    assert all(row["model"] == row["sub_model"] for row in first["planned_runs"] if row["method"] == "rlm")
    other, _ = build_plan(config | {"regime": "ablation", "embedding_cache_policy": "shared_per_experiment"}, benchmark.DATA)
    assert not {r["run_id"] for r in other["planned_runs"]} & {r["run_id"] for r in first["planned_runs"]}
    with pytest.raises(ValueError, match="unsafe"):
        validate_config(config | {"experiment_id": ".."})
    with pytest.raises(ValueError, match="comparison group"):
        validate_config(config | {"methods": [*config["methods"], {"method": "vcl", "max_input_tokens": 9}]})


@pytest.mark.parametrize("provider, model", [("openai", "gpt-6-luna"), ("gemini", "gemini-3.1-flash-lite")])
def test_observed_generation_payload_matches_original_sdk_and_blocks(provider, model, tmp_path, monkeypatch):
    intercepted = []

    def handle(request):
        intercepted.append(json.loads(request.content))
        if provider == "gemini":
            body = {"id": "synthetic", "model": model, "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28,
                              "prompt_tokens_details": {"cached_tokens": 2}, "completion_tokens_details": {"reasoning_tokens": 3}}}
        else:
            body = {"id": "synthetic", "model": model, "object": "response", "status": "completed",
                    "output": [{"id": "message", "type": "message", "role": "assistant", "status": "completed",
                                "content": [{"type": "output_text", "text": "{}", "annotations": []}]}],
                    "usage": {"input_tokens": 20, "output_tokens": 8, "total_tokens": 28,
                              "input_tokens_details": {"cached_tokens": 2}, "output_tokens_details": {"reasoning_tokens": 3}}}
        return Response(200, json=body)

    monkeypatch.setattr(llm, "OpenAI", lambda **kw: OpenAI(**kw, http_client=Client(transport=MockTransport(handle))))
    journal = Journal(tmp_path, "run", "a0001", ("fixture-secret",))
    ledger = Ledger(LIMITS | {"max_generation_attempts": 1}, pricing_table(price_config(profile(provider, model))))
    observer = Observer(journal, ledger, {"run_id": "run"}, live=True)
    messages = [{"role": "system", "content": "System."}, {"role": "user", "content": "Query."}]
    for current in (None, observer):
        agent = llm.LLM(model=model, provider=provider, api_key="fixture-secret", observer=current)
        assert agent.generate(messages, max_output_tokens=4096, phase="final") == "{}"
    assert intercepted[0] == intercepted[1]
    assert len(ledger.outcomes) == 1 and ledger.reconciled == Decimal("0.000069")
    with pytest.raises(CampaignStop, match="limit exhausted"):
        agent.generate(messages, max_output_tokens=4096, phase="final")
    assert len(intercepted) == 2
    event_data = journal.read()
    assert [event["event_type"] for event, _ in event_data].count("dispatch_intended") == 1
    assert any(event["event_type"] == "dispatch_blocked" for event, _ in event_data)
    assert all(b"fixture-secret" not in file.read_bytes() for file in tmp_path.rglob("*.json*"))


def test_reservations_cache_and_reasoning():
    billing = profile() | {"cache_write_rate": "3"}
    usage = {"input_tokens": 100, "cached_tokens": 20, "cache_write_tokens": 10, "output_tokens": 20, "reasoning_tokens": 9}
    assert cost(billing, usage) == Decimal("0.000260")
    assert cost(billing | {"reasoning_in_output": False}, usage) == Decimal("0.000296")
    assert cost(billing, usage | {"cache_write_tokens": None}) is None
    prices = pricing_table(price_config(billing, profile(model="text-embedding-3-small", kind="embedding")))
    ledger = Ledger(LIMITS, prices)
    value, input_cap, output_cap = ledger.reserve("generation", "openai", {"model": "gpt-6-luna", "max_output_tokens": 4096})
    assert Decimal(value) == Decimal("0.316384")
    intent = {"call_id": "call", "kind": "generation", "provider": "openai", "requested_model": "gpt-6-luna",
              "reservation_usd": value, "input_cap": input_cap, "output_cap": output_cap}
    ledger.replay("dispatch_intended", intent)
    ledger.replay("dispatch_outcome", ledger.outcome("call", disposition="delivery_unknown", usage=None, reported_model=None, status="timeout"))
    assert ledger.held == Decimal(value) and ledger.remaining() == 10 - Decimal(value)
    assert ledger.reserve("embedding", "openai", {"model": "text-embedding-3-small"}, 100) == ("0.0002", 100, None)
    with pytest.raises(CampaignStop):
        Ledger(LIMITS | {"max_cost_usd": "0.01"}, prices).reserve("generation", "openai", {"model": "gpt-6-luna"})
    with pytest.raises(CampaignStop):
        Ledger(LIMITS, prices, deadline=perf_counter() - 1).check_time()


def test_embedding_budget_and_request_observation(tmp_path, monkeypatch):
    def handle(request):
        assert json.loads(request.content)["input"] == ["source"]
        return Response(200, json={"object": "list", "model": "text-embedding-3-small", "data": [
                        {"object": "embedding", "index": 0, "embedding": [1.0] * 1536}],
                        "usage": {"prompt_tokens": 5, "total_tokens": 5}})

    monkeypatch.setattr(llm, "OpenAI", lambda **kw: OpenAI(**kw, http_client=Client(transport=MockTransport(handle))))
    journal = Journal(tmp_path, "run", "a0001")
    ledger = Ledger(LIMITS, pricing_table(price_config(profile(model="text-embedding-3-small", kind="embedding"))))
    observer = Observer(journal, ledger, {"run_id": "run"}, live=True)
    embeddings = Embeddings(EmbeddingSettings(), api_key="fixture", simulated=False, cache_dir=tmp_path / "unused",
                            tokenizer_path=Path("unused"), observer=observer)
    embeddings._request(["source"], 5, "document", "doc-1")
    assert ledger.reconciled == Decimal("0.00001")
    expected = ["embedding_request", "dispatch_intended", "dispatch_outcome", "embedding_response"]
    assert [event["event_type"] for event, _ in journal.read()] == expected


def test_rlm_supervisor_checks_reservation_before_crossing_ipc(tmp_path, monkeypatch):
    journal = Journal(tmp_path, "run", "a0001")
    ledger = Ledger(LIMITS | {"max_cost_usd": "0.001"}, pricing_table(price_config(profile())))
    observer = Observer(journal, ledger, {"run_id": "run"}, live=True)
    transport = rlm_client.SupervisedTransport(observer=observer)
    transport.process = object()

    class Pipe:
        def send_bytes(self, _):
            pytest.fail("blocked request crossed trusted IPC")

    transport.connection = Pipe()
    monkeypatch.setattr(rlm_client, "bounded_io", lambda operation, *_: operation())
    packet = {"model": "gpt-6-luna", "max_output_tokens": 4096}
    call = {"api_attempts": 0, "phase": "rlm_subcall"}
    observer.open("generation", "openai", call, packet)
    with pytest.raises(CampaignStop, match="reservation"):
        transport("openai", "fixture", packet, perf_counter() + 10, call)
    assert call["api_attempts"] == 0 and not ledger.intents


def crash_fixture(root, phase):
    import os

    run = {"run_id": "test-run", "configuration_id": "vcl"}
    attempt = {"run_id": "test-run", "attempt_id": "a0001", "attempt": 1, "previous_attempt_id": None}
    journal = Journal(root, "test-run", "a0001")
    if phase == 0:
        os._exit(25)
    save(journal.directory / "attempt.json", attempt, immutable=True)
    if phase == 1:
        os._exit(25)
    journal.emit("run_started")
    if phase == 2:
        os._exit(25)
    ledger = Ledger(LIMITS, pricing_table(price_config(profile())))
    observer = Observer(journal, ledger, run, live=True)
    payload = {"model": "gpt-6-luna", "input": "observable payload", "max_output_tokens": 100}
    call = {"phase": "root"}
    observer.open("generation", "openai", call, payload)
    observer.admit("generation", "openai", call, payload)
    if phase == 3:
        os._exit(25)
    atomic(root / "mock_invoked", b"started")
    if phase == 4:
        os._exit(25)
    observer.finish(call, disposition="response_received", status="completed", usage={"input_tokens": 8, "output_tokens": 4, "cached_tokens": 0},
                    reported_model="gpt-6-luna", response={"visible": "kept"})
    if phase == 5:
        os._exit(25)
    for event in ("retrieval_result", "memory_update", "repl_execution", "generation_response"):
        journal.emit(event, {"observable": event})
    if phase == 6:
        with journal.path.open("ab") as stream:
            stream.write(b'{"incomplete":')
        os._exit(25)
    wrapper = wrapped(run, attempt, "live", "success", partial_result(run, "success", "Synthetic example"))
    if phase == 7:
        journal.emit("prediction_prepared", wrapper)
    else:
        seal(root, run, journal, wrapper)
    os._exit(25)


@pytest.mark.parametrize("phase,state", list(enumerate([
    None, "interrupted", "interrupted", "delivery_unknown", "delivery_unknown", "interrupted", "interrupted", "success", "success",
])))
def test_subprocess_crash_windows_and_recovery(phase, state, tmp_path):
    base = Path(__file__).parent
    code = "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); from test_runner import crash_fixture; crash_fixture(Path(sys.argv[2]), int(sys.argv[3]))"
    result = subprocess.run([sys.executable, "-c", code, str(base), str(tmp_path), str(phase)], cwd=ROOT, timeout=30)
    assert result.returncode == 25
    run = {"run_id": "test-run", "configuration_id": "vcl"}
    plan = {"planned_runs": [run]}
    ledger = Ledger(LIMITS, pricing_table(price_config(profile())))
    history = restore(tmp_path, plan, {"mode": "live"}, ledger, repair=True)["test-run"]
    if state is None:
        assert history == []
        return
    entry, = history
    assert entry["state"] == state and prediction_path(tmp_path, run, "a0001").exists()
    assert bool(ledger.held) == (state == "delivery_unknown")
    if phase >= 5:
        assert any(p and p.get("response") == {"visible": "kept"} for e, p in entry["events"] if e["event_type"] == "dispatch_outcome")
    if phase == 6:
        names = {event["event_type"] for event, _ in entry["events"]}
        assert {"retrieval_result", "memory_update", "repl_execution", "generation_response"} <= names
        assert len(list(tmp_path.rglob("*.partial"))) == 1


def test_authorization_and_entry_point_compatibility(tmp_path, monkeypatch):
    config = pilot_config() | {"experiment_id": "tiny", "method_ids": ["vcl"], "datasets": ["docred"], "instance_ids": ["docred-dev-0244"]}
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path)
    monkeypatch.setattr(benchmark, "live_settings", lambda *_: pytest.fail("dry-run accessed credentials"))
    path = tmp_path / "config.json"
    path.write_bytes(canonical(config))
    assert run_experiments.main(["--config", str(path), "--plan"]) == 0
    assert run_experiments.main(["--config", str(path), "--live", "--approve-plan", "wrong"]) == 1
    assert not (tmp_path / "tiny").exists()
    assert run_experiments.main(["--config", str(path), "--dry-run"]) == 0
    root = tmp_path / "tiny"
    manifest = (root / "experiment_manifest.json").read_bytes()
    assert run_experiments.main(["--resume", str(root)]) == 0
    assert (root / "experiment_manifest.json").read_bytes() == manifest
    with writer_lock(root):
        with pytest.raises(ValueError, match="writer"):
            with writer_lock(root):
                pytest.fail("second writer acquired the lock")
    assert evaluate.main(["--experiment", str(root), "--dataset-root", str(benchmark.DATA), "--synthetic", "--output", str(tmp_path / "eval")]) == 0
    assert evaluate.main(["--experiment", str(root), "--dataset-root", str(benchmark.DATA), "--output", str(tmp_path / "live-eval")]) == 1


def test_test_split_requires_freeze_and_verified_prices():
    config = pilot_config() | {"split": "test", "method_ids": ["vcl"], "limits": LIMITS}
    prices = price_config(profile(), mode="verified")
    plan, _ = build_plan(config, benchmark.DATA, pricing=prices)
    plan["provenance"]["benchmark_dirty_state"] = False
    with pytest.raises(ValueError, match="allow-test"):
        authorize(plan, live=True, approved_hash=plan["execution_plan_hash"])
    with pytest.raises(ValueError, match="pilot-freeze"):
        authorize(plan, live=True, approved_hash=plan["execution_plan_hash"], allow_test=True)
    plan["pricing"]["mode"] = "synthetic"
    with pytest.raises(ValueError, match="verified USD"):
        authorize(plan, live=True, approved_hash=plan["execution_plan_hash"], allow_test=True)


def test_retry_preserves_primary_and_rejects_provenance_change(tmp_path, monkeypatch):
    config = pilot_config() | {"experiment_id": "retry", "method_ids": ["vcl"], "datasets": ["docred"], "instance_ids": ["docred-dev-0244"]}
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path)
    path = tmp_path / "config.json"
    path.write_bytes(canonical(config))
    native = benchmark.run_instance
    calls = []

    def fail_once(*args, **kwargs):
        calls.append(True)
        result = native(*args, **kwargs)
        return result if len(calls) > 1 else result | {"status": "invalid_json", "prediction": None}

    monkeypatch.setattr(benchmark, "run_instance", fail_once)
    assert run_experiments.main(["--config", str(path), "--dry-run"]) == 1
    root = tmp_path / "retry"
    manifest = strict_json((root / "experiment_manifest.json").read_bytes())
    run, = manifest["planned_runs"]
    raw = prediction_path(root, run, "a0001").read_bytes()
    resuming = ["--resume", str(root)]
    assert run_experiments.main(resuming) == 1 and len(calls) == 1
    assert run_experiments.main(resuming + ["--retry", run["run_id"]]) == 1 and len(calls) == 1
    assert run_experiments.main(resuming + ["--retry", run["run_id"], "--ack-previous-attempt", "a0001"]) == 1
    assert len(calls) == 2 and raw == prediction_path(root, run, "a0001").read_bytes()
    assert strict_json(prediction_path(root, run, "a0002").read_bytes())["execution_state"] == "success"
    monkeypatch.setattr(run_experiments, "build_plan", lambda *a, **k: ({}, {}))
    assert run_experiments.main(resuming) == 1 and len(calls) == 2


@pytest.mark.parametrize("method,cut", [("deepread_bm25", "retrieval_result"), ("memagent", "memory_update"), ("rlm", "repl_execution")])
def test_actual_adapter_journal_survives_interruption(method, cut, tmp_path, monkeypatch):
    if method == "rlm" and not docker_ready():
        if os.environ.get("MINIBENCH_REQUIRE_RLM_DOCKER") == "1":
            pytest.fail("real Docker worker is required")
        pytest.skip("real Docker worker unavailable")
    config = pilot_config() | {"experiment_id": "interrupted", "method_ids": [method], "datasets": ["docred"], "instance_ids": ["docred-dev-0244"]}
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path)
    path = tmp_path / "config.json"
    path.write_bytes(canonical(config))
    emit = Journal.emit
    triggered = []

    def stop_after_write(self, name, *args, **kwargs):
        event_id = emit(self, name, *args, **kwargs)
        if name == cut and (method != "rlm" or args[0]["cell"] == 2) and not triggered:
            triggered.append(event_id)
            raise KeyboardInterrupt
        return event_id

    monkeypatch.setattr(Journal, "emit", stop_after_write)
    assert run_experiments.main(["--config", str(path), "--dry-run"]) == 130
    root = tmp_path / "interrupted"
    assert run_experiments.main(["--resume", str(root)]) == 1
    plan = strict_json((root / "execution_plan.json").read_bytes())
    run, = plan["planned_runs"]
    events = Journal(root, run["run_id"], "a0001").read()
    assert {event["event_id"] for event, _ in events} >= set(triggered)
    completed = [(event, payload) for event, payload in events if event["event_type"] == cut]
    assert completed
    if method == "rlm":
        assert sum(event["event_type"] == "generation_response" and event["phase"] == "rlm_subcall" for event, _ in events) == 2
    if method == "memagent":
        assert completed[0][1]["accepted_memory"]
    assert strict_json(prediction_path(root, run, "a0001").read_bytes())["execution_state"] == "interrupted"
    assert not prediction_path(root, run, "a0002").exists()


def test_rlm_supervisor_reconciles_cache_writes_and_propagates_budget_stop(tmp_path, monkeypatch):
    dispatched = []

    def handle(request):
        dispatched.append(json.loads(request.content))
        return Response(200, json={
            "id": "synthetic-rlm-receipt", "model": "gpt-6-luna", "object": "response", "status": "completed",
            "output": [{"type": "message", "id": "message", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": "Result", "annotations": []}]}],
            "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                      "input_tokens_details": {"cached_tokens": 20, "cache_write_tokens": 10},
                      "output_tokens_details": {"reasoning_tokens": 9}},
        })

    monkeypatch.setattr(llm, "OpenAI", lambda **kw: OpenAI(**kw, http_client=Client(transport=MockTransport(handle))))
    journal = Journal(tmp_path, "run", "a0001")
    billing = profile() | {"cache_write_rate": "3"}
    ledger = Ledger(LIMITS | {"max_cost_usd": "0.316384"}, pricing_table(price_config(billing)))
    observer = Observer(journal, ledger, {"run_id": "run"}, live=True)
    transport = rlm_client.SupervisedTransport(observer=observer)
    transport.process = object()

    class Pipe:
        def send_bytes(self, frame):
            request = json.loads(frame)
            self.response = llm.request_text("openai", "fixture", request["payload"], 5) | {"api_attempts": 1}

        def recv_bytes(self, _max_bytes):
            return json.dumps(self.response).encode("utf-8")

    transport.connection = Pipe()
    monkeypatch.setattr(rlm_client, "bounded_io", lambda operation, *_: operation())
    agent = llm.LLM(model="gpt-6-luna", api_key="fixture", observer=observer)
    trace = {"root_iterations": []}
    governor = rlm_client.Governor(agent, rlm_client.RLMConfig(), trace, "Leaf", transport=transport)
    history = [{"role": "system", "content": "System"}, {"role": "user", "content": "Question"}]

    assert governor.root(history) == "Result"
    assert ledger.held == 0
    assert ledger.reconciled == Decimal("0.00026")
    outcome, = ledger.outcomes.values()
    assert outcome["usage"]["cache_write_tokens"] == 10
    assert outcome["cost_usd"] == "0.00026"
    with pytest.raises(CampaignStop) as blocked:
        governor.root(history)
    assert blocked.value.status == "campaign_cost_limit"
    assert len(dispatched) == 1
    assert trace["root_iterations"][-1]["status"] == "campaign_cost_limit"
    assert journal.read()[-1][0]["status"] == "campaign_cost_limit"
