import builtins
from dataclasses import replace
import json

import pytest
from tiktoken import Encoding

import benchmark
import llm
from methods import memagent_adapter as memagent
from prompts import task_instructions


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline MemAgent tests may not open SDK or HTTP connections")

    monkeypatch.setattr(llm, "OpenAI", forbidden)
    monkeypatch.setattr("requests.sessions.Session.request", forbidden)


@pytest.fixture
def local_tokenizer(monkeypatch):
    encoding = Encoding(name="local-fixture", pat_str=r"(?s).", special_tokens={},
                        mergeable_ranks={bytes([number]): number for number in range(256)})
    monkeypatch.setattr(memagent, "load_tokenizer", lambda _: encoding)
    return encoding


def test_literals_are_loaded_from_pinned_source_without_executing_upstream(monkeypatch):
    original_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name in {"aiohttp", "torch", "transformers", "verl", "ray", "vllm"}:
            pytest.fail(f"Unexpected upstream dependency {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    upstream = memagent.load_upstream()
    assert upstream.no_memory == "No previous memory"
    assert (upstream.chunk_size, upstream.max_new) == (5000, 1024)
    assert "{prompt}" in upstream.update and "{chunk}" in upstream.update and "{memory}" in upstream.update
    assert memagent.BOXED_REQUIREMENT in upstream.final
    assert memagent.MEMAGENT_REVISION == "ef4219b23499a069cb00e5daff4c426d4c600851"


@pytest.mark.parametrize("problem", ["revision", "dirty", "invalid_literal"])
def test_upstream_verification_rejects_changed_or_invalid_quickstart(tmp_path, monkeypatch, problem):
    pinned = (memagent.MEMAGENT_ROOT / "quickstart.py").read_bytes()
    if problem == "invalid_literal":
        pinned = pinned.replace(b"RECURRENT_CHUNK_SIZE = 5000", b"RECURRENT_CHUNK_SIZE = int('5000')")
    (tmp_path / "quickstart.py").write_bytes(pinned + (b"\n# change" if problem == "dirty" else b""))
    monkeypatch.setattr(memagent, "MEMAGENT_ROOT", tmp_path)

    def check_output(command, **kwargs):
        if command[-2:] == ["rev-parse", "HEAD"]:
            return (("0" * 40 if problem == "revision" else memagent.MEMAGENT_REVISION) + "\n").encode()
        assert command[-2:] == ["show", f"{memagent.MEMAGENT_REVISION}:quickstart.py"]
        return pinned

    monkeypatch.setattr(memagent.subprocess, "check_output", check_output)
    with pytest.raises(RuntimeError, match={
        "revision": "Expected MemAgent revision", "dirty": "differs from the pinned revision",
        "invalid_literal": "Invalid literal definitions",
    }[problem]):
        memagent.load_upstream()


def load_pilot(dataset, identifier):
    folder, id_key = benchmark.DATASETS[dataset]
    directory = benchmark.DATA / folder
    _, record = benchmark.select_records(directory, id_key, identifier, None, False)[0]
    return directory, record


@pytest.mark.parametrize(("provider", "dataset", "identifier"), [
    ("gemini", "docred", "docred-dev-0244"), ("openai", "aoe", "academic_PMD_1_en"),
])
def test_dry_run_covers_every_chunk_and_keeps_only_current_memory(tmp_path, monkeypatch, local_tokenizer,
                                                              provider, dataset, identifier):
    def forbidden(*args, **kwargs):
        pytest.fail("Dry runs may not access credentials or embedding cache")

    _, record = load_pilot(dataset, identifier)
    record.update(labels=["GOLD_SENTINEL"], answers=["GOLD_SENTINEL"], key_columns=["ALIGNMENT_SENTINEL"],
                  sampling={"secret": "SAMPLING_SENTINEL"})
    monkeypatch.setattr(benchmark, "select_records", lambda *args: [("pilot", record)])
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path)
    monkeypatch.setattr(benchmark, "live_settings", forbidden)
    monkeypatch.setattr(benchmark, "embedding_key", forbidden)
    args = ["--method", "memagent", "--dataset", dataset, "--instance", identifier, "--provider", provider]
    assert benchmark.main(args) == 0
    output = next(tmp_path.glob("*.jsonl")).read_text(encoding="utf-8")
    assert "SENTINEL" not in output
    result = json.loads(output)
    trace = result["method_trace"]
    chunks = trace["chunk_count"]
    assert chunks >= 1 and (chunks == 1) == (dataset == "docred")
    assert result["variant"] == "without_rl" and result["status"] == "dry_run"
    assert result["max_rounds"] == 32 and result["api_attempts"] == 0 and result["usage"] is None
    assert result["llm_calls"] == trace["planned_generation_calls"] == chunks + 1
    assert trace["processed_chunks"] == chunks and trace["termination_reason"] == "final_answer"
    assert [call["phase"] for call in result["calls"]] == ["memory_update"] * chunks + ["final_generation"]
    assert all(call["simulated"] and len(call["messages"]) == 2 for call in result["calls"])
    updates = trace["memory_updates"]
    assert [update["memory_before"] for update in updates] == [
        "No previous memory", *(update["accepted_memory"] for update in updates[:-1]),
    ]
    assert len({update["accepted_memory"] for update in updates}) == chunks
    final = result["calls"][-1]["messages"][1]["content"]
    assert trace["final_memory"] in final and "<section>" not in final and "<DOC" not in final
    assert all(update["raw_memory"] not in final for update in updates[:-1])
    assert "\\boxed" not in final
    if dataset == "aoe":
        assert {ref for chunk in trace["chunks"] for ref in chunk["source_refs"]} == {"doc-1", "doc-2"}


def test_memory_resets_between_runs(tmp_path, monkeypatch, local_tokenizer):
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path)
    assert benchmark.main(["--method", "memagent", "--dataset", "docred", "--split", "pilot"]) == 0
    rows = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).read_bytes().splitlines()]
    assert len(rows) == 5
    assert all(row["llm_calls"] == 2 and row["status"] == "dry_run" for row in rows)
    assert all(row["method_trace"]["memory_updates"][0]["memory_before"] == "No previous memory" for row in rows)


@pytest.mark.parametrize(("option", "status"), [
    ("--max-rounds", "max_rounds_reached"),
    ("--max-input-tokens", "input_too_large"),
    ("--max-total-input-tokens", "total_input_budget_exceeded"),
])
def test_preflight_rejects_known_limits_before_generation(tmp_path, monkeypatch, local_tokenizer, option, status):
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path)
    assert benchmark.main([
        "--method", "memagent", "--dataset", "docred", "--instance", "docred-dev-0244", option, "1",
    ]) == 1
    row = json.loads(next(tmp_path.glob("*.jsonl")).read_bytes())
    assert row["status"] == status and row["prediction"] is None and row["raw_response"] is None
    assert row["llm_calls"] == row["api_attempts"] == 0
    assert row["method_trace"]["planned_generation_calls"] == 2


def test_cli_missing_local_vocabulary_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path / "results")
    assert benchmark.main(["--method", "memagent", "--dataset", "docred", "--instance", "docred-dev-0244"]) == 1
    row = json.loads(next((tmp_path / "results").glob("*.jsonl")).read_bytes())
    assert row["status"] == "tokenizer_error" and row["api_attempts"] == 0
    assert "cl100k_base.tiktoken" in row["error"]["message"] and "README" in row["error"]["message"]
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(("method", "options"), [
    ("vcl", ["--chunk-size", "5000"]),
    ("deepread", ["--memory-size", "1024"]),
    ("memagent", ["--retrieval", "bm25"]),
    ("memagent", ["--max-embedding-api-attempts", "4"]),
    ("memagent", ["--max-memory-output-tokens", "0"]),
    ("memagent", ["--memory-size", "-7"]),
])
def test_cli_rejects_inapplicable_and_invalid_flags(method, options):
    with pytest.raises(SystemExit) as error:
        benchmark.main(["--method", method, "--dataset", "docred", "--instance", "docred-dev-0244", *options])
    assert error.value.code == 2


def test_preflight_reports_theoretical_cap_even_when_dry_run_can_proceed(local_tokenizer):
    config = replace(memagent.MemAgentConfig(), memory_size=4096)
    example = {"dataset": "aoe", "query": "Find values", "columns": [{"name": "example", "about": "Measured values"}]}
    docs = [{"name": "values", "text": "| value |\n| 3.5 kg |", "type": "markdown"}]
    client = llm.LLM(simulated_response='{"rows":[]}', method_config=config, max_total_input_tokens=2000)
    assert memagent.extract(example, docs, client) == '{"rows":[]}'
    assert client.method_trace["preflight"]["potential_total_limit_exceeded"]
    assert not client.method_trace["preflight"]["known_total_limit_exceeded"]
    update = client.calls[0]["messages"][1]["content"]
    assert task_instructions(example, include_output_contract=False) in update
    assert "Output shape" not in update and '{"rows":' not in update
    assert task_instructions(example) in client.calls[-1]["messages"][1]["content"]
