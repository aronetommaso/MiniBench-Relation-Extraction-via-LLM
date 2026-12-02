from dataclasses import replace
from io import BytesIO
from time import perf_counter, sleep

import pytest

from llm import LLM
from methods.rlm_runtime.client import Governor, RLMConfig, SupervisedTransport
from methods.rlm_runtime.environment import RLMStop
from methods.rlm_runtime.worker import FRAME_BYTES, FrameError, frame, read_frame


HISTORY = [{"role": "system", "content": "System"}, {"role": "user", "content": "Please inspect."}]
def cell():
    return {"cell": 1, "subcall_indices": []}


def governor(config=RLMConfig(), **limits):
    client = LLM(model="gpt-6-luna", simulated_response='{"rows":[]}', **limits)
    return Governor(client, config, {"root_iterations": []}, "Leaf", ("Root reply",) * 3)


@pytest.mark.parametrize(("config", "limits", "payloads", "status"), [
    (RLMConfig(max_subcalls=1), {}, ["first", "second"], "subcall_budget_exceeded"),
    (RLMConfig(), {"max_rounds": 2}, ["first", "second"], "max_rounds_reached"),
    (RLMConfig(), {"max_input_tokens": 100}, ["first", "x" * 1000], "input_too_large"),
    (RLMConfig(), {"max_total_input_tokens": 130}, ["x" * 100, "y" * 100], "total_input_budget_exceeded"),
])
def test_batch_preflight_rejects_all_calls_and_latches_error(config, limits, payloads, status):
    owner = governor(config, **limits)
    owner.root(HISTORY)
    with pytest.raises(RLMStop) as caught:
        owner.leaf(payloads, None, owner.deadline, "instance_timeout", cell())
    assert caught.value.status == status
    with pytest.raises(RLMStop) as again:
        owner.root(HISTORY)
    assert caught.value is again.value
    assert len(owner.llm.calls) == 1 and owner.subcalls == 0


def test_routing_is_homogeneous_by_default_and_rejects_worker_override():
    owner = governor()
    assert owner.sub_model == owner.llm.model
    with pytest.raises(RLMStop, match="outside its configured") as caught:
        owner.leaf(["question"], "gpt-6.2-sol", owner.deadline, "instance_timeout", cell())
    assert caught.value.status == "unauthorized_model"
    assert not owner.llm.calls


def test_sequential_leaf_batch_uses_global_ledger_and_alternate_model():
    owner = governor(RLMConfig(sub_model="gpt-6.2-sol", max_subcall_output_tokens=257))
    owner.root(HISTORY)
    event = {"cell": 4, "subcall_indices": []}
    out = owner.leaf(["one", "two"], owner.sub_model, owner.deadline, "instance_timeout", event)
    assert out == ["Synthetic finding 1.", "Synthetic finding 2."]
    first, second, third = owner.llm.calls
    assert first["requested_model"] == owner.llm.model
    assert [call["requested_model"] for call in (second, third)] == ["gpt-6.2-sol"] * 2
    assert [call["request"]["input"][-1]["content"] for call in (second, third)] == ["one", "two"]
    assert all(call["parent_call_id"] == 1 and call["cell_id"] == 4 for call in (second, third))
    assert all(call["request"]["max_output_tokens"] == 257 for call in (second, third))
    assert event["subcall_indices"] == [1, 2]
    assert sum(call["api_attempts"] for call in owner.llm.calls) == 0
    assert owner.llm.accepted_input_tokens == sum(call["estimated_input_tokens"] for call in owner.llm.calls)


def test_root_limit_and_expired_cell_prevent_dispatch():
    owner = governor(RLMConfig(max_iterations=1))
    owner.root(HISTORY)
    with pytest.raises(RLMStop) as caught:
        owner.root(HISTORY)
    assert caught.value.status == "max_iterations_reached"
    owner = governor()
    with pytest.raises(RLMStop) as caught:
        owner.leaf(["question"], None, perf_counter() - 0.1, "cell_timeout", cell())
    assert caught.value is owner.terminal and caught.value.status == "cell_timeout"
    assert not owner.llm.calls


def test_deadline_is_clamped_and_terminal_failure_prevents_partial_batch():
    deadlines = []

    def transport(provider, key, payload, deadline, call):
        deadlines.append(deadline)
        call["api_attempts"] = 1
        return {"status": "request_timeout", "error": {"message": "Provider did not finish."}}

    llm = LLM(model="gpt-6-luna")
    owner = Governor(llm, RLMConfig(request_timeout=60), {"root_iterations": []}, "Leaf", transport=transport)
    cell_deadline = perf_counter() + 2.5
    with pytest.raises(RLMStop) as caught:
        owner.leaf(["first", "second"], None, cell_deadline, "cell_timeout", cell())
    assert deadlines == [cell_deadline]
    assert caught.value.status == "cell_timeout" and owner.subcalls == 1
    assert len(llm.calls) == 1
    with pytest.raises(RLMStop, match="Provider did not finish"):
        owner.root(HISTORY)
    assert deadlines == [cell_deadline]


def _slow_mock_sdk(provider, key, payload, timeout):
    sleep(20)
    return {"status": "completed", "raw_response": "late"}


def test_supervised_provider_process_is_killed_at_deadline():
    transport = SupervisedTransport(send_request=_slow_mock_sdk)
    started = perf_counter()
    call = {"api_attempts": 0}
    try:
        outcome = transport("openai", "synthetic-credential", {}, started + 1.5, call)
        assert outcome["status"] == "request_timeout"
        assert perf_counter() - started < 5
        assert transport.process is transport.connection is None
    finally:
        transport.close()


@pytest.mark.parametrize("size", [0, FRAME_BYTES + 1, (1 << 32) - 1])
def test_frame_size_is_rejected_before_body_read(size):
    class PrefixOnly(BytesIO):
        def read(self, length):
            assert length == 4 and self.tell() == 0
            return super().read(length)

    with pytest.raises(FrameError, match="incoming IPC body length"):
        read_frame(PrefixOnly(size.to_bytes(4, "big")))


@pytest.mark.parametrize("body", [b'{"v":1,"v":2}', b'{"value":NaN}', b"{}", b"[]", b"\xff"])
def test_frame_codec_rejects_invalid_json_and_duplicates(body):
    packet = len(body).to_bytes(4, "big") + body
    if body == b"{}":
        assert read_frame(BytesIO(packet)) == {}
    else:
        with pytest.raises(FrameError):
            read_frame(BytesIO(packet))
    assert read_frame(BytesIO(frame({"context": "Table | café | μg"})))["context"] == "Table | café | μg"


@pytest.mark.parametrize("config", [replace(RLMConfig(), request_timeout=0),
                                  replace(RLMConfig(), sub_model="gemini-3.1-flash-lite")])
def test_invalid_model_or_timeout_is_rejected(config):
    with pytest.raises(ValueError):
        config.resolve("openai", "gpt-6-luna")
