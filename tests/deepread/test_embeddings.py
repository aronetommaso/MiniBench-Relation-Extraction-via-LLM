import base64
from hashlib import sha256
import json
import sys

from httpx2 import Client, MockTransport, Response
import numpy as np
from openai import OpenAI
import pytest
from tiktoken import Encoding
from tiktoken_ext import openai_public

import benchmark
import embeddings
import llm
from methods import deepread_adapter as deepread


MOCK_KEY = "offline-test-embedding-key"
TASK = {"dataset": "aoe", "query": "Find supported values.", "columns": [{"name": "value", "about": "Value"}]}
DOCUMENTS = [
    {"name": "first.md", "type": "markdown", "text": "# First\n\nneedle first evidence.\n\n## Results\n\nother finding."},
    {"name": "second.md", "type": "markdown", "text": "# Second\n\nneedle second evidence.\n\n## Results\n\nanother finding."},
]


@pytest.fixture(autouse=True)
def block_unmocked_sdk(monkeypatch):
    def forbid(*args, **kwargs):
        pytest.fail("Unexpected SDK connection")

    monkeypatch.setattr(llm, "OpenAI", forbid)
    monkeypatch.setattr("requests.sessions.Session.request", forbid)


@pytest.fixture
def local_encoding(monkeypatch):
    ranks = {bytes([index]): index for index in range(256)}
    ranks[b"ab"] = 256
    encoding = Encoding(name="fixture", pat_str=r"(?s).+", mergeable_ranks=ranks, special_tokens={})
    monkeypatch.setattr(embeddings, "load_tokenizer", lambda path: encoding)
    return encoding


@pytest.fixture
def mock_embeddings(monkeypatch, local_encoding):
    requests = []
    controls = {"respond": None}

    def transport(request):
        assert request.url.host == "api.openai.com" and request.url.path == "/v1/embeddings"
        payload = json.loads(request.content)
        requests.append(payload)
        assert payload["encoding_format"] == "float"
        dimensions = embeddings.EMBEDDING_MODELS[payload["model"]]
        items = []
        for index, text in enumerate(payload["input"]):
            vector = [0.0] * dimensions
            vector[0 if "needle" in text else 1] = 1.0
            items.append({"object": "embedding", "index": index, "embedding": vector})
        body = {
            "object": "list", "model": payload["model"], "data": items[::-1],
            "usage": {"prompt_tokens": len(items) + 10, "total_tokens": len(items) + 10},
        }
        respond = controls["respond"]
        return respond(payload, body) if respond else Response(200, json=body)

    def sdk(**options):
        assert options["api_key"] == MOCK_KEY and options["max_retries"] == 0
        return OpenAI(**options, http_client=Client(transport=MockTransport(transport)))

    monkeypatch.setattr(llm, "OpenAI", sdk)
    return requests, controls


def embedding_client(tmp_path, *, simulated=False, **settings):
    return embeddings.Embeddings(
        embeddings.EmbeddingSettings(**settings), api_key=None if simulated else MOCK_KEY, simulated=simulated,
        cache_dir=tmp_path / "embeddings", tokenizer_path=tmp_path / "vocabulary",
    )


def run_extraction(client, retrieval, documents=DOCUMENTS, *, provider="gemini", top_k=1):
    generation = llm.LLM(
        provider=provider, model="offline-model", simulated_response='{"rows":[]}',
        method_config=deepread.RetrievalConfig(retrieval, top_k, client),
    )
    answer = deepread.extract(TASK, documents, generation)
    return answer, generation


def test_loads_only_authenticated_local_tokenizer_bytes(tmp_path, monkeypatch):
    def no_fetch(*args, **kwargs):
        pytest.fail("The runtime must not fetch a tokenizer vocabulary")

    monkeypatch.setattr(openai_public, "load_tiktoken_bpe", no_fetch)
    path = tmp_path / "cl100k_base.tiktoken"
    with pytest.raises(embeddings.EmbeddingError, match="Prepare the local"):
        embeddings.load_tokenizer(path)
    path.write_bytes(b"corrupted")
    with pytest.raises(embeddings.EmbeddingError, match="SHA-256"):
        embeddings.load_tokenizer(path)

    entries = [bytes([index]) for index in range(256)] + [b"ab"]
    data = b"".join(base64.b64encode(token) + f" {rank}\n".encode() for rank, token in enumerate(entries))
    digest = sha256(data).hexdigest()

    def fixture_factory():
        return {
            "name": "fixture", "pat_str": r"(?s).+", "special_tokens": {},
            "mergeable_ranks": load_tiktoken_bpe("fixture", expected_hash=digest),
        }

    # Match the real upstream factory, whose vocabulary loader is a global.
    monkeypatch.setitem(globals(), "load_tiktoken_bpe", no_fetch)
    monkeypatch.setattr(openai_public, "cl100k_base", fixture_factory)
    path.write_bytes(data)
    encoding = embeddings.load_tokenizer(path)
    assert encoding.encode_ordinary("ab") == [256]


def test_batches_align_reversed_indices_and_account_for_query_usage(tmp_path, mock_embeddings, monkeypatch):
    requests, _ = mock_embeddings
    monkeypatch.setattr(embeddings, "MAX_BATCH_TOKENS", 12)
    client = embedding_client(tmp_path, batch_size=3)
    vectors = client.embed(["needle", "other", "a third"], phase="document", doc_id="1")
    query = client.embed(["needle"], phase="query")
    assert [call["input"] for call in requests] == [["needle", "other"], ["a third"], ["needle"]]
    assert [vector[:2] for vector in vectors] == [[1, 0], [0, 1], [0, 1]]
    assert query[0][:2] == [1, 0]
    summary = client.summary()
    assert summary["document"]["counted_input_tokens"] == 18
    assert summary["document"]["input_tokens"] == 23
    assert summary["query"]["input_tokens"] == 11
    assert summary["input_tokens"] == 34 and summary["api_attempts"] == 3


@pytest.mark.parametrize("problem", ["index", "shape", "zero", "nonfinite"])
def test_invalid_embedding_batches_are_rejected(tmp_path, mock_embeddings, problem):
    requests, controls = mock_embeddings

    def invalid(_payload, body):
        entry = body["data"][0]
        if problem == "index":
            entry["index"] = body["data"][1]["index"]
        elif problem == "shape":
            entry["embedding"].pop()
        elif problem == "zero":
            entry["embedding"] = [0.0] * len(entry["embedding"])
        else:
            entry["embedding"][0] = float("nan")
        return Response(200, content=json.dumps(body), headers={"Content-Type": "application/json"})

    controls["respond"] = invalid
    client = embedding_client(tmp_path)
    with pytest.raises(embeddings.EmbeddingError) as error:
        client.embed(["needle", "other"], phase="document")
    assert error.value.status == "invalid_embeddings"
    assert len(requests) == 1 and client.summary()["document"]["input_tokens"] == 12
    assert client.calls[0]["error"]


def test_upstream_vector_and_hybrid_share_cache_with_explicit_document_ids(tmp_path, mock_embeddings):
    requests, _ = mock_embeddings
    modules = deepread.load_upstream()
    upstream = {
        modules[module].__dict__[function].__code__: function
        for module, function in [
            ("index.embedding", "build_embeddings"), ("index.embedding", "extract_embedding_inputs"),
            ("tool.vector_search", "vector_search"), ("tool.hybrid_search", "hybrid_search"),
            ("tool.bm25_search", "bm25_search"), ("tool.read_section", "read_section"),
        ]
    }
    calls = set()

    def observe(frame, event, arg):
        if event == "call" and frame.f_code in upstream:
            calls.add(upstream[frame.f_code])

    sys.setprofile(observe)
    try:
        cold = embedding_client(tmp_path)
        answer, vector = run_extraction(cold, "vector")
        assert {"build_embeddings", "extract_embedding_inputs", "vector_search", "read_section"} <= calls
        calls.clear()
        warm = embedding_client(tmp_path)
        warm_answer, hybrid = run_extraction(warm, "hybrid", provider="openai")
        assert {"hybrid_search", "vector_search", "bm25_search", "read_section"} <= calls
        assert "build_embeddings" not in calls
    finally:
        sys.setprofile(None)

    assert answer == warm_answer == '{"rows":[]}'
    assert len(requests) == 6
    assert [payload["input"] for payload in requests[:2]] == [
        ["needle first evidence.", "other finding."], ["needle second evidence.", "another finding."],
    ]
    assert cold.summary()["document"]["api_attempts"] == 2
    assert cold.summary()["new_document_embeddings"] == 4
    assert warm.summary()["document"]["api_attempts"] == 0
    assert warm.summary()["document"]["input_tokens"] is None
    assert warm.summary()["cached_document_embeddings"] == 4 and warm.summary()["query"]["api_attempts"] == 2
    assert [d["key"] for d in cold.documents] == [d["key"] for d in warm.documents]
    assert len(list((tmp_path / "embeddings").iterdir())) == 2
    assert all(path.suffix == ".npz" for path in (tmp_path / "embeddings").iterdir())
    for generation, name in [(vector, "vector_search"), (hybrid, "hybrid_search")]:
        events = [event for event in generation.method_trace["events"] if event["event"] == "tool_result"]
        assert [event["tool"] for event in events] == [name, name, "read_section", "read_section"]
        assert [events[pos]["result"]["results"][0]["ref"]["doc_id"] for pos in range(2)] == ["1", "2"]
        assert events[0]["result"]["results"][0]["ref"]["node_id"] == events[1]["result"]["results"][0]["ref"]["node_id"]
        assert len(generation.calls) == 3 and all(call["api_attempts"] == 0 for call in generation.calls)


def test_cache_invalidation_by_text_model_and_corruption(tmp_path, mock_embeddings):
    requests, _ = mock_embeddings
    first = embedding_client(tmp_path)
    run_extraction(first, "vector", DOCUMENTS[:1])
    path = tmp_path / "embeddings" / f"{first.documents[0]['key']}.npz"
    path.write_bytes(b"interrupted write")

    recovered = embedding_client(tmp_path)
    run_extraction(recovered, "vector", DOCUMENTS[:1])
    assert recovered.documents[0]["cache"] == "invalid"
    assert recovered.documents[0]["key"] == first.documents[0]["key"]

    changed = embedding_client(tmp_path)
    run_extraction(changed, "vector", [dict(DOCUMENTS[0], text=DOCUMENTS[0]["text"] + "\n\nNew evidence.")])
    assert changed.documents[0]["cache"] == "miss"

    different_model = embedding_client(tmp_path, model="text-embedding-3-large")
    run_extraction(different_model, "vector", DOCUMENTS[:1])
    assert different_model.documents[0]["cache"] == "miss"
    assert len({first.documents[0]["key"], changed.documents[0]["key"], different_model.documents[0]["key"]}) == 3
    assert len(requests) == 8


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"max_input_tokens": 1}, "embedding_input_budget_exceeded"),
        ({"max_api_attempts": 1}, "embedding_attempt_budget_exceeded"),
    ],
)
def test_document_budgets_are_checked_before_any_request(tmp_path, mock_embeddings, overrides, expected):
    requests, _ = mock_embeddings
    client = embedding_client(tmp_path, **overrides)
    raw, generation = run_extraction(client, "vector")
    assert raw is None and not requests and not generation.calls
    assert generation.method_trace["termination_reason"] == expected
    assert not client.cache_dir.exists()


def test_oversized_paragraph_keeps_coordinates_and_stops_before_requests(tmp_path, mock_embeddings):
    requests, _ = mock_embeddings
    client = embedding_client(tmp_path)
    oversized = dict(DOCUMENTS[1], text="# Giant\n\n" + "x" * (embeddings.MAX_TEXT_TOKENS + 1))
    raw, generation = run_extraction(client, "hybrid", [DOCUMENTS[0], oversized])
    trace = generation.method_trace
    assert raw is None and not requests and not generation.calls
    assert trace["termination_reason"] == "embedding_input_too_large"
    assert trace["error"]["counted_input_tokens"] == 8193
    assert (trace["error"]["doc_id"], trace["error"]["node_id"], trace["error"]["paragraph_index"]) == ("2", "1", 0)
    assert not client.cache_dir.exists()


@pytest.mark.parametrize("during", ["document", "query", "query_budget"])
def test_embedding_failures_are_terminal_and_never_fall_back(tmp_path, mock_embeddings, during):
    requests, controls = mock_embeddings

    def failure(payload, body):
        query = len(payload["input"]) == 1
        if during == "document" or (during == "query" and query):
            return Response(503, json={"error": {"message": f"Unavailable {MOCK_KEY}"}})
        return Response(200, json=body)

    controls["respond"] = failure
    client = embedding_client(tmp_path, max_api_attempts=1 if during == "query_budget" else 24)
    _, generation = run_extraction(client, "hybrid", DOCUMENTS[:1])
    trace = generation.method_trace
    expected = "embedding_attempt_budget_exceeded" if during == "query_budget" else "embedding_provider_error"
    assert trace["termination_reason"] == expected
    assert MOCK_KEY not in json.dumps(trace)
    assert len(requests) == (2 if during == "query" else 1)
    assert not any(event["event"] == "tool_result" for event in trace["events"])
    assert client.summary()["query"]["input_tokens"] is None
    if during == "document":
        assert not client.cache_dir.exists() and not generation.calls


@pytest.mark.parametrize("mode", ["bm25", "vector", "hybrid"])
def test_dry_run_has_no_credentials_network_or_production_cache(tmp_path, local_encoding, monkeypatch, mode):
    def forbid(*args, **kwargs):
        pytest.fail("Dry-run accessed live inputs, credentials or the production vector cache")

    monkeypatch.setattr(benchmark, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(benchmark, "live_settings", forbid)
    monkeypatch.setattr(benchmark, "embedding_key", forbid)
    monkeypatch.setattr(embeddings, "_load_matrix", forbid)
    monkeypatch.setattr(embeddings, "_save_matrix", forbid)
    folder = benchmark.DATA / "relation_extraction"
    _, record = benchmark.select_records(folder, "id", "docred-dev-0244", None, False)[0]
    record.update(labels=[{"evidence": ["GOLD_SENTINEL"]}], sampling={"marker": "SAMPLING_SENTINEL"})
    monkeypatch.setattr(benchmark, "select_records", lambda *args: [("pilot", record)])

    assert benchmark.main([
        "--method", "deepread", "--dataset", "docred", "--instance", "docred-dev-0244", "--dry-run",
        "--retrieval", mode, "--provider", "openai",
    ]) == 0
    log = json.loads(next((tmp_path / "results").iterdir()).read_bytes())
    assert "SENTINEL" not in json.dumps(log)
    assert log["status"] == "dry_run" and log["prediction"] == {"relations": []}
    assert log["api_attempts"] == log["embedding_api_attempts"] == 0
    assert not (tmp_path / "cache").exists()
    assert {tool["name"] for tool in log["calls"][0]["request"]["tools"]} == {f"{mode}_search", "read_section"}
    assert log["method_trace"]["prompt_version"].startswith(f"deepread-{mode}-")
    if mode != "bm25":
        assert log["method_trace"]["embeddings"]["simulated_document_embeddings"] > 0


@pytest.mark.parametrize(("method", "options"), [
    ("vcl", ["--retrieval", "bm25"]),
    ("deepread", ["--embedding-model", "text-embedding-3-small"]),
    ("deepread", ["--retrieval", "hybrid", "--embedding-batch-size", "2049"]),
])
def test_cli_rejects_irrelevant_or_invalid_embedding_options(method, options):
    with pytest.raises(SystemExit) as error:
        benchmark.main(["--method", method, "--dataset", "docred", "--instance", "docred-dev-0244", *options])
    assert error.value.code == 2


def test_cli_gemini_with_openai_embeddings_keeps_usage_and_credentials_separate(tmp_path, monkeypatch, local_encoding):
    generation_key = "offline-test-generation-key"
    for name in (*llm.KEY_NAMES["gemini"], *llm.KEY_NAMES["openai"], "GEMINI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text(f"GEMINI_KEY={generation_key}\nOPEN_AI_KEY={MOCK_KEY}\n", encoding="utf-8")
    monkeypatch.setattr(benchmark, "ROOT", tmp_path)
    monkeypatch.setattr(benchmark, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path / "results")
    traffic = []
    rounds = 0

    def transport(request):
        nonlocal rounds
        body = json.loads(request.content)
        traffic.append(request.url.path)
        if request.url.path == "/v1/embeddings":
            assert request.headers["Authorization"] == f"Bearer {MOCK_KEY}"
            vector = [1.0] + [0.0] * (embeddings.EMBEDDING_MODELS[body["model"]] - 1)
            return Response(200, json={
                "object": "list", "model": body["model"],
                "data": [{"object": "embedding", "index": i, "embedding": vector}
                         for i, _ in enumerate(body["input"])],
                "usage": {"prompt_tokens": 10, "total_tokens": 10},
            })
        assert request.url.path == "/v1beta/openai/chat/completions"
        assert request.headers["Authorization"] == f"Bearer {generation_key}"
        rounds += 1
        assistant = {"role": "assistant", "content": None}
        if rounds == 1:
            name, arguments = "vector_search", {"query": "Charles", "scope": "full"}
        elif rounds == 2:
            name = "read_section"
            ref = json.loads(body["messages"][-1]["content"])["results"][0]["ref"]
            start, = ref["paragraph_indexes"]
            arguments = {"doc_id": ref["doc_id"], "node_id": ref["node_id"],
                         "start_paragraph": start, "end_paragraph": start + 1}
        else:
            assistant["content"] = '{"relations":[]}'
        if rounds < 3:
            assistant["tool_calls"] = [{"id": f"call_{rounds}", "type": "function",
                                        "function": {"name": name, "arguments": json.dumps(arguments)}}]
        return Response(200, json={
            "id": f"gemini_{rounds}", "model": llm.DEFAULT_GEMINI_MODEL,
            "choices": [{"message": assistant, "finish_reason": "tool_calls" if rounds < 3 else "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        })

    def sdk(**options):
        assert options["max_retries"] == 0
        return OpenAI(**options, http_client=Client(transport=MockTransport(transport)))

    monkeypatch.setattr(llm, "OpenAI", sdk)
    assert benchmark.main([
        "--method", "deepread", "--dataset", "docred", "--instance", "docred-dev-0244",
        "--provider", "gemini", "--retrieval", "vector", "--live",
    ]) == 0
    saved = next((tmp_path / "results").iterdir()).read_text(encoding="utf-8")
    log = json.loads(saved)
    assert MOCK_KEY not in saved and generation_key not in saved
    assert log["status"] == "success" and log["provider"] == "gemini" and log["embedding_provider"] == "openai"
    assert log["api_attempts"] == log["llm_calls"] == 3 and log["usage"]["input_tokens"] == 60
    assert log["embedding_api_attempts"] == 2 and log["embedding_usage"] == {"input_tokens": 20}
    assert traffic == [
        "/v1/embeddings", "/v1beta/openai/chat/completions", "/v1/embeddings",
        "/v1beta/openai/chat/completions", "/v1beta/openai/chat/completions",
    ]
