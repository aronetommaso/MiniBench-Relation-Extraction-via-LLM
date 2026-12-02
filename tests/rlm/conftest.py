import os
import subprocess

import pytest

from methods.rlm_runtime.environment import IMAGE, DockerEnvironment


@pytest.fixture(scope="module")
def docker_ready():
    worker = DockerEnvironment(None, None)
    worker.setup()
    try:
        command = worker._docker_arguments() + ["image", "inspect", IMAGE, "--format", "{{.Os}}/{{.Architecture}}"]
        result = subprocess.run(command, env=worker._cli_environment(), capture_output=True, timeout=8)
        ready = result.returncode == 0 and result.stdout.strip() == b"linux/amd64"
    except (OSError, subprocess.SubprocessError):
        ready = False
    finally:
        worker.cleanup()
    if not ready:
        message = "A local Linux Docker engine and the pinned image are required for real RLM worker tests."
        if os.environ.get("MINIBENCH_REQUIRE_RLM_DOCKER") == "1":
            pytest.fail(message)
        pytest.skip(message)
