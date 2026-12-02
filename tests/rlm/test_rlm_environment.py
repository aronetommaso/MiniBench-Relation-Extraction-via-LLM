import json
import subprocess
from time import perf_counter
from types import SimpleNamespace

import pytest

from llm import LLM
from methods.rlm_runtime.client import Governor, RLMConfig
from methods.rlm_runtime.environment import DockerEnvironment, RLMStop


@pytest.fixture
def worker_factory(docker_ready):
    workers = []

    def create(context="Source | value | μg", **settings):
        llm = LLM(model="gpt-6-luna", simulated_response='{"rows":[]}')
        owner = Governor(llm, RLMConfig(**settings), {"root_iterations": [], "repl_executions": []}, "Leaf")
        worker = DockerEnvironment(owner, SimpleNamespace)
        workers.append(worker)
        worker.setup()
        worker.load_context(context)
        return worker

    yield create
    for worker in workers:
        worker.cleanup()


def test_real_worker_has_no_host_access_and_applies_container_limits(worker_factory, monkeypatch, tmp_path):
    sentinel = tmp_path / "host-gold-sentinel.json"
    sentinel.write_text("synthetic host-only fixture", encoding="utf-8")
    monkeypatch.setenv("MINIBENCH_HOST_SENTINEL", "synthetic credential")
    worker = worker_factory()
    result = worker.execute_code(
        "import os, socket\n"
        "assert 'MINIBENCH_HOST_SENTINEL' not in os.environ\n"
        f"assert not os.path.exists({str(sentinel)!r})\n"
        "assert not os.path.exists('/workspace/.env')\n"
        "assert not os.path.exists('/workspace/data')\n"
        "assert not os.path.exists('/var/run/docker.sock')\n"
        "assert {name for _, name in socket.if_nameindex()} == {'lo'}\n"
        "assert os.geteuid() == 65532\n"
        "print(context)"
    )
    assert result.stderr == "" and result.stdout == "Source | value | μg\n"
    inspection = worker._command(["inspect", worker.name], perf_counter() + 5)
    container, = json.loads(inspection.stdout)
    host = container["HostConfig"]
    assert not container["Mounts"] or all(mount["Type"] == "tmpfs" for mount in container["Mounts"])
    assert host["NetworkMode"] == "none" and host["ReadonlyRootfs"]
    assert host["Memory"] == 2**30 and host["NanoCpus"] == 10**9 and host["PidsLimit"] == 64
    assert host["Binds"] is None and host["CapDrop"] == ["ALL"]
    assert any(option.startswith("no-new-privileges") for option in host["SecurityOpt"])


def test_real_worker_bounds_feedback_and_resets_state(worker_factory):
    first = worker_factory()
    output = first.execute_code("persisted = 7\nprint('x' * 25000)")
    assert len(output.stdout) == 8000
    assert first.governor.trace["repl_executions"][0]["discarded_characters"] == 17001
    assert "SyntaxError" in first.execute_code("def broken(").stderr
    assert first.execute_code("print(persisted)").stdout == "7\n"
    batch = first.execute_code("print('|'.join(llm_query_batched(['one', 'two'])))")
    assert batch.stdout == "Synthetic finding 1.|Synthetic finding 2.\n"
    assert [call["messages"][-1]["content"] for call in first.governor.llm.calls] == ["one", "two"]
    second = worker_factory("second source")
    assert second.execute_code("print('persisted' in globals()); print(context)").stdout == "False\nsecond source\n"


@pytest.mark.parametrize("timeout_status", ["cell_timeout", "instance_timeout"])
def test_real_worker_kills_an_infinite_cell_and_removes_container(worker_factory, timeout_status):
    worker = worker_factory(cell_timeout=1)
    if timeout_status == "instance_timeout":
        worker.governor.deadline = perf_counter() + 0.5
    started = perf_counter()
    with pytest.raises(RLMStop) as caught:
        worker.execute_code("while True:\n    pass")
    assert caught.value.status == timeout_status
    assert perf_counter() - started < 5
    docker = worker._docker_arguments()
    worker.cleanup()
    result = subprocess.run(docker[:1] + docker[3:] + ["inspect", worker.name], capture_output=True, timeout=5)
    assert result.returncode and b"no such" in result.stderr.lower()


def test_real_worker_rejects_an_oversized_ipc_prefix_and_latches_error(worker_factory):
    worker = worker_factory()
    with pytest.raises(RLMStop) as caught:
        worker.execute_code("import os\nos.write(1, (1048577).to_bytes(4, 'big'))")
    assert caught.value.status == "protocol_error"
    with pytest.raises(RLMStop) as again:
        worker.execute_code("print('must not run')")
    assert again.value is caught.value and not worker.governor.llm.calls
