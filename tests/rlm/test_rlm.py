import json
from pathlib import Path
import sys

from httpx2 import Client, MockTransport, Response
from openai import OpenAI
import pytest

import benchmark
import llm
from methods import rlm_adapter
from methods.rlm_runtime import client as rlm_client, engine
from methods.rlm_runtime.client import RLMConfig
from methods.rlm_runtime.environment import DockerEnvironment, RLMStop


TASK = {"dataset": "aoe", "query": "Extract mentioned measurements.",
        "columns": [{"name": "measurement", "about": "Read the source unit."}]}
DOCS = [
    {"name": "café.md", "type": "markdown", "text": "| evidence |\n|---|\n| ONLY_SOURCE_SIGNAL 4 μg |"},
    {"name": "second.md", "type": "markdown", "text": "Second document."},
]


def block(code):
    return f"```repl\n{code}\n```"


def scripted(monkeypatch, *turns):
    monkeypatch.setattr(rlm_adapter, "_scripted_root", lambda _: turns)
    return llm.LLM(model="gpt-6-luna", simulated_response='{"rows":[]}')


def test_pinned_engine_loads_without_provider_modules_or_dotenv(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("A pinned RLM import tried to load credentials.")

    monkeypatch.setattr("dotenv.load_dotenv", forbidden)
    engine.load_upstream.cache_clear()
    before = {name for name in sys.modules if name == "rlm" or name.startswith("rlm.")}
    upstream = engine.load_upstream()
    assert before == {name for name in sys.modules if name == "rlm" or name.startswith("rlm.")}
    assert Path(upstream["rlm.core.rlm"].RLM.completion.__code__.co_filename) == engine.ROOT / "rlm/core/rlm.py"
    assert "rlm.clients.openai" not in upstream and "rlm.environments.local_repl" not in upstream


def test_changed_upstream_blob_is_rejected_before_execution(monkeypatch, tmp_path):
    path = tmp_path / "rlm/core/rlm.py"
    path.parent.mkdir(parents=True)
    path.write_text("raise AssertionError('unverified source must not execute')\n", encoding="utf-8")
    monkeypatch.setattr(engine, "ROOT", tmp_path)

    def git(command, **kwargs):
        if command[3] == "rev-parse":
            return engine.REVISION.encode() + b"\n"
        assert command[3] == "ls-tree"
        return b"100644 blob " + b"0" * 40 + b"\trlm/core/rlm.py\0"

    monkeypatch.setattr(engine.subprocess, "check_output", git)
    engine.load_upstream.cache_clear()
    with pytest.raises(RLMStop, match="differs from the pinned revision"):
        engine.load_upstream()


@pytest.mark.parametrize("args", [
    ["--method", "vcl", "--rlm-request-timeout", "5"],
    ["--method", "rlm", "--rlm-request-timeout", "0"],
    ["--method", "rlm", "--chunk-size", "5000"],
    ["--method", "rlm", "--retrieval", "vector"],
    ["--method", "rlm", "--model", "unknown-model"],
    ["--method", "rlm", "--rlm-sub-model", "gpt-6-luna"],
    ["--method", "rlm", "--live"],
])
def test_cli_rejects_unsupported_options_and_live_split(args, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid CLI must be rejected before credentials are accessed.")

    monkeypatch.setattr(benchmark, "live_settings", forbidden)
    selection = ["--split", "pilot"] if "--live" in args else ["--instance", "docred-dev-0244"]
    with pytest.raises(SystemExit) as caught:
        benchmark.main(["--dataset", "docred", *selection, *args])
    assert caught.value.code == 2


def test_real_loop_and_worker_integrate_and_keep_source_out_of_initial_payload(docker_ready, monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("RLM dry run touched credentials or constructed an SDK client.")

    monkeypatch.setattr(benchmark, "live_settings", forbidden)
    monkeypatch.setattr(llm, "OpenAI", forbidden)
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path)
    folder, id_key = benchmark.DATASETS["aoe"]
    _, record = benchmark.select_records(benchmark.DATA / folder, id_key, "academic_PMD_1_en", None, False)[0]
    record.update(answers=["PRIVATE_GOLD_SENTINEL"], sampling={"note": "PRIVATE_SAMPLING_SENTINEL"})
    monkeypatch.setattr(benchmark, "select_records", lambda *args: [("pilot", record)])
    code = engine.load_upstream()["rlm.core.rlm"].RLM.completion.__code__
    observed = []
    previous = sys.getprofile()

    def profile(frame, event, arg):
        if event == "call" and frame.f_code is code:
            observed.append(frame.f_code)

    sys.setprofile(profile)
    try:
        assert benchmark.main(["--method", "rlm", "--dataset", "aoe", "--instance", "academic_PMD_1_en"]) == 0
    finally:
        sys.setprofile(previous)
    assert observed == [code]
    raw_log = next(tmp_path.glob("*.jsonl")).read_bytes()
    assert b"PRIVATE_GOLD_SENTINEL" not in raw_log and b"PRIVATE_SAMPLING_SENTINEL" not in raw_log
    saved = json.loads(raw_log)
    assert saved["status"] == "dry_run" and saved["prediction"] == {"rows": []}
    assert saved["model_policy"] == "homogeneous" and saved["variant"] == "depth_1"
    assert saved["llm_calls"] == 5 and saved["api_attempts"] == 0 and saved["usage"] is None
    trace = saved["method_trace"]
    assert trace["initial_ipc_bytes"] == 79328 and trace["root_calls"] == 3 and trace["subcalls"] == 2
    first = saved["calls"][0]["messages"]
    assert "Finding one supported result is not sufficient" in first[0]["content"]
    assert "Table columns" in first[1]["content"] and "2 documents" in first[1]["content"]
    assert "<DOC source_ref=" not in json.dumps(first)
    assert trace["repl_executions"][1]["subcall_indices"] == [1, 2]
    assert trace["repl_executions"][-1]["final_submission"] is True


def test_worker_rolls_back_failed_answer_and_skips_later_blocks(docker_ready, monkeypatch):
    root = scripted(
        monkeypatch, block("answer['content'] = 'previous candidate'"),
        block("answer['content'] = '{\"rows\":[{\"measurement\": \"bad\"}]}'\n"
              "answer['ready'] = True\nraise ValueError('failed cell')"),
        block("assert answer['ready'] is False\nassert answer['content'] == 'previous candidate'\n"
              "answer['content'] = '{\"rows\":[]}'\nanswer['ready'] = True") + "\n"
        + block("llm_query('must never execute')\nanswer['content'] = 'wrong'"),
    )
    assert rlm_adapter.extract(TASK, DOCS, root) == '{"rows":[]}'
    trace = root.method_trace
    assert [cell["status"] for cell in trace["repl_executions"]] == [
        "completed", "recoverable_error", "completed", "skipped_after_submission",
    ]
    assert [cell.get("final_submission") for cell in trace["repl_executions"]] == [False, False, True, None]
    assert len(root.calls) == 3 and trace["subcalls"] == 0


def test_no_fallback_when_turns_end_or_submission_type_is_wrong(docker_ready, monkeypatch):
    for source, expected in [
        ("not a Python cell", "max_iterations_reached"),
        ("answer['content'] = {}\nanswer['ready'] = True", "invalid_submission"),
        ("answer['content'] = 'x' * 262145\nanswer['ready'] = True", "final_answer_too_large"),
    ]:
        root = scripted(monkeypatch, block(source))
        root.method_config = RLMConfig(max_iterations=1)
        assert rlm_adapter.extract(TASK, DOCS, root) is None
        assert root.method_trace["termination_reason"] == expected
        assert len(root.calls) == 1


def test_cleanup_failure_invalidates_accepted_submission(docker_ready, monkeypatch):
    original = DockerEnvironment.cleanup

    def cleanup_then_fail(self):
        original(self)
        raise RLMStop("sandbox_cleanup_error", "Synthetic cleanup failure after removing test container.")

    monkeypatch.setattr(DockerEnvironment, "cleanup", cleanup_then_fail)
    root = scripted(monkeypatch, block("answer['content'] = '{\"rows\":[]}'\nanswer['ready'] = True"))
    assert rlm_adapter.extract(TASK, DOCS, root) is None
    assert root.method_trace["termination_reason"] == "sandbox_cleanup_error"
    assert root.method_trace["repl_executions"][0]["final_submission"] is True
    assert "final_submission" not in root.method_trace and len(root.calls) == 1


def test_explicit_malformed_answer_is_validated_once_without_repair(docker_ready, monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path)
    monkeypatch.setattr(rlm_adapter, "_scripted_root", lambda _: (
        block('answer["content"] = "{\'rows\': []}"\nanswer["ready"] = True'),
    ))
    assert benchmark.main(["--method", "rlm", "--dataset", "aoe", "--instance", "academic_PMD_1_en"]) == 1
    saved = json.loads(next(tmp_path.glob("*.jsonl")).read_bytes())
    assert saved["status"] == "invalid_json" and saved["prediction"] is None
    assert saved["raw_response"] == "{'rows': []}" and saved["llm_calls"] == 1


class MockedSDKTransport:
    def __call__(self, provider, api_key, payload, deadline, call):
        call["api_attempts"] = 1
        return llm.request_text(provider, api_key, payload, deadline - rlm_client.perf_counter())

    def close(self):
        pass


def _reply(provider, model, text, terminal=None):
    if provider == "gemini":
        message = {"role": "assistant", "content": text, "extra_content": {"thought_signature": "SIGNATURE_SENTINEL"}}
        if terminal == "refused":
            message["refusal"] = "Could not answer."
        elif terminal == "unexpected_tool":
            message["tool_calls"] = [{"id": "test", "type": "function", "function": {"name": "unknown", "arguments": "{}"}}]
        return {
            "id": "test_gemini", "model": model,
            "choices": [{"message": message, "finish_reason": "length" if terminal == "incomplete" else "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
        }
    if terminal == "unexpected_tool":
        content = {"type": "function_call", "name": "unknown", "arguments": "{}", "call_id": "call_test"}
    else:
        part = ({"type": "refusal", "refusal": "Could not answer."} if terminal == "refused"
                else {"type": "output_text", "text": text, "annotations": []})
        content = {"id": "msg_test", "type": "message", "role": "assistant", "status": "completed", "content": [part]}
    return {
        "id": "resp_mock", "object": "response", "created_at": 0, "model": model,
        "status": "incomplete" if terminal == "incomplete" else "completed",
        "incomplete_details": {"reason": "max_output_tokens"} if terminal == "incomplete" else None,
        "output": [
            {"id": "rs_test", "type": "reasoning", "summary": [], "encrypted_content": "REASONING_SENTINEL"},
            content,
        ],
        "usage": {"input_tokens": 10, "output_tokens": 3, "total_tokens": 13},
    }


@pytest.mark.parametrize(("provider", "root_model", "leaf_model", "endpoint", "input_key", "limit_key"), [
    ("openai", "gpt-6.2-sol", "gpt-6-luna", "/v1/responses", "input", "max_output_tokens"),
    ("gemini", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite",
     "/v1beta/openai/chat/completions", "messages", "max_tokens"),
])
@pytest.mark.parametrize("terminal", [None, "provider_error", "refused", "incomplete", "unexpected_tool"])
def test_both_providers_execute_root_and_independent_leaf_with_mocked_sdk(
    docker_ready, monkeypatch, provider, root_model, leaf_model, endpoint, input_key, limit_key, terminal,
):
    requests = []
    replies = [
        block("finding = llm_query('Read a selected excerpt:\\n' + context[0:80])\nprint(finding)"),
        "Leaf semantic result.",
        block("assert finding == 'Leaf semantic result.'\nanswer['content'] = '{\"rows\":[]}'\nanswer['ready'] = True"),
    ]

    def respond(request):
        payload = json.loads(request.content)
        requests.append(payload)
        assert request.url.path == endpoint
        leaf_failure = terminal if len(requests) == 2 else None
        if leaf_failure == "provider_error":
            return Response(503, json={"error": {"message": "Unavailable."}})
        return Response(200, json=_reply(provider, payload["model"], replies[len(requests) - 1], leaf_failure))

    def mock_sdk(**options):
        assert options["max_retries"] == 0 and 0 < options["timeout"] <= 4
        return OpenAI(**options, http_client=Client(transport=MockTransport(respond)))

    monkeypatch.setattr(llm, "OpenAI", mock_sdk)
    monkeypatch.setattr(rlm_client, "SupervisedTransport", MockedSDKTransport)
    root = llm.LLM(model=root_model, provider=provider, api_key="fixture-only", max_rounds=30,
                   method_config=RLMConfig(sub_model=leaf_model, request_timeout=4, max_subcall_output_tokens=128))
    result = rlm_adapter.extract(TASK, DOCS, root)
    if terminal:
        assert root.method_trace["termination_reason"] == terminal and result is None
        assert len(requests) == 2
        assert llm.aggregate_usage(root.calls)["total_tokens"] == (None if terminal == "provider_error" else 26)
    else:
        assert root.method_trace["termination_reason"] == "final_answer" and result == '{"rows":[]}'
        assert len(requests) == 3 and llm.aggregate_usage(root.calls)["total_tokens"] == 39
        assert requests[2][input_key][3]["role"] == "assistant"
        assert "Leaf semantic result." in json.dumps(requests[2][input_key])
        assert "SENTINEL" not in json.dumps(requests)
    assert "ONLY_SOURCE_SIGNAL" not in json.dumps(requests[0])
    assert [message["role"] for message in requests[1][input_key]] == ["system", "user"]
    assert requests[1]["model"] == leaf_model and requests[1][limit_key] == 128
    assert all("tools" not in request and "previous_response_id" not in request for request in requests)
    assert root.calls[1]["parent_call_id"] == 1 and root.calls[1]["phase"] == "rlm_subcall"
    assert sum(call["api_attempts"] for call in root.calls) == len(requests)
