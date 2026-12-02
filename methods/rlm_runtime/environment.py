"""Host-side supervision for the networkless Docker REPL."""

import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import tempfile
from threading import Thread
from time import perf_counter
from uuid import uuid4

from .worker import ANSWER_BYTES, FEEDBACK_CHARS, VARIABLES, VERSION, FrameError, frame, init_frame, read_frame, write_packet


IMAGE = "docker.io/library/python@sha256:0f6686ddd2ccdb042d2b5b15f1cc6f015b2fdf5dc159fcccd9d4ad9d70904898"
WORKER = Path(__file__).with_name("worker.py")
STARTUP_SECONDS = 20
CLEANUP_SECONDS = 5


class RLMStop(RuntimeError):
    def __init__(self, status, message, **details):
        super().__init__(message)
        self.status = status
        self.details = {"message": message, **details}


def before(deadline, status):
    remaining = deadline - perf_counter()
    if remaining <= 0:
        raise RLMStop(status, "The execution deadline expired.")
    return remaining


def bounded_io(operation, deadline, status):
    """Wait for one pipe operation without letting a blocked pipe mask a deadline."""
    before(deadline, status)
    result = SimpleQueue()

    def perform():
        try:
            result.put((True, operation()))
        except Exception as error:
            result.put((False, error))

    Thread(target=perform, daemon=True).start()
    try:
        ok, value = result.get(timeout=before(deadline, status))
    except Empty as error:
        raise RLMStop(status, "The execution deadline expired.") from error
    before(deadline, status)
    if not ok:
        raise value
    return value


class DockerEnvironment:
    """Manage one isolated worker and expose the upstream BaseEnv methods."""

    def __init__(self, governor, result_type):
        self.governor = governor
        self.result_type = result_type
        self.run = uuid4().hex
        self.name = f"minibench-rlm-{self.run}"
        self.config = None
        self.process = None
        self.created = False
        self.final = None
        self.cell = 0

    def _docker_arguments(self):
        host = "npipe:////./pipe/docker_engine" if os.name == "nt" else "unix:///var/run/docker.sock"
        return ["docker", "--config", self.config.name, "--host", host]

    def _command(self, arguments, deadline):
        return subprocess.run(
            self._docker_arguments() + arguments, capture_output=True, timeout=before(deadline, "instance_timeout"),
            env=self._cli_environment(),
        )

    @staticmethod
    def _cli_environment():
        return {key: value for key, value in os.environ.items() if not key.upper().startswith("DOCKER_")}

    def setup(self):
        self.config = tempfile.TemporaryDirectory(prefix="minibench-rlm-docker-")

    def load_context(self, context_payload):
        try:
            packet = init_frame(self.run, context_payload)
        except FrameError as error:
            raise RLMStop("context_too_large", str(error)) from error
        self.governor.trace["initial_ipc_bytes"] = len(packet)
        deadline = min(self.governor.deadline, perf_counter() + STARTUP_SECONDS)
        observer = self.governor.llm.observer
        if observer is not None:
            observer.emit("sandbox_start", {"container": self.name, "image": IMAGE, "initial_ipc_bytes": len(packet)}, phase="sandbox")
        try:
            ready = self._command(["info", "--format", "{{.OSType}}/{{.Architecture}}"], deadline)
            if ready.returncode != 0 or ready.stdout.strip() not in {b"linux/x86_64", b"linux/amd64"}:
                raise RLMStop("sandbox_unavailable", "A reachable local Docker Linux/amd64 engine is required.")
            image = self._command(["image", "inspect", IMAGE, "--format", "{{.Os}}/{{.Architecture}}"], deadline)
            if image.returncode != 0 or image.stdout.strip() != b"linux/amd64":
                raise RLMStop("sandbox_unavailable", "Prepare the pinned Docker image using the README instructions.")
            self.created = True
            create = self._command([
                "create", "--pull=never", "--interactive", "--name", self.name, "--network=none",
                "--read-only", "--user=65532:65532", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                "--cpus=1", "--memory=1g", "--memory-swap=1g", "--pids-limit=64", "--ipc=none",
                "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m", "--log-driver=none",
                IMAGE, "python", "-I", "-B", "-u", "-c", WORKER.read_text(encoding="utf-8"),
            ], deadline)
            if create.returncode != 0:
                raise RLMStop("sandbox_unavailable", "Docker could not create the isolated REPL.")
            self.process = subprocess.Popen(
                self._docker_arguments() + ["start", "--attach", "--interactive", self.name],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
                env=self._cli_environment(),
            )
            self._write(packet, deadline, "sandbox_start_timeout")
            response = self._read(deadline, "sandbox_start_timeout")
            if response != self._envelope("ready"):
                raise FrameError("Unexpected REPL startup response.")
            if observer is not None:
                observer.emit("sandbox_ready", {"container": self.name}, phase="sandbox", status="completed")
        except subprocess.TimeoutExpired as error:
            raise RLMStop("sandbox_start_timeout", "Docker REPL startup timed out.") from error
        except (OSError, EOFError) as error:
            raise RLMStop("sandbox_unavailable", "The Docker REPL could not be started.") from error

    def _envelope(self, op, **fields):
        return {"v": VERSION, "op": op, "run": self.run, **fields}

    def _write(self, packet, deadline, status):
        bounded_io(lambda: write_packet(self.process.stdin, packet), deadline, status)

    def _read(self, deadline, status):
        message = bounded_io(lambda: read_frame(self.process.stdout), deadline, status)
        if type(message.get("v")) is not int or message["v"] != VERSION or message.get("run") != self.run:
            raise FrameError("Incorrect run identifier or IPC version.")
        return message

    def _result(self, message):
        fields = {"v", "op", "run", "cell", "ok", "stdout", "stderr", "discarded", "variables", "final", "final_error"}
        if message.keys() != fields:
            raise FrameError("Unexpected result fields.")
        ok, stdout, stderr = message["ok"], message["stdout"], message["stderr"]
        names, final, final_error = message["variables"], message["final"], message["final_error"]
        if (
            type(ok) is not bool or not isinstance(stdout, str) or not isinstance(stderr, str)
            or len(stdout) + len(stderr) > FEEDBACK_CHARS
            or type(message["discarded"]) is not int or message["discarded"] < 0
            or not isinstance(names, list) or len(names) > VARIABLES
            or any(not isinstance(name, str) or len(name) > 64 for name in names)
            or (final is not None and (not ok or type(final) is not str or len(final.encode("utf-8")) > ANSWER_BYTES))
        ):
            raise FrameError("Invalid worker result.")
        if final_error is not None:
            if not ok or final is not None or final_error not in ("invalid_submission", "final_answer_too_large"):
                raise FrameError("Invalid submission status.")
            raise RLMStop(final_error, "The answer must be a JSON string within the configured byte limit.")
        return ok, stdout, stderr, names, final

    def execute_code(self, code):
        self.governor.check()
        self.cell += 1
        event = {"cell": self.cell, "root_iteration": self.governor.root_calls, "code": code, "subcall_indices": []}
        self.governor.trace["repl_executions"].append(event)
        observer = self.governor.llm.observer
        parent = None if observer is None else observer.parents.get(("native_call", self.governor.root_call_id))
        if self.final is not None:
            event["status"] = "skipped_after_submission"
            if observer is not None:
                observer.emit("repl_execution", event, phase="repl", parent=parent, status=event["status"])
            return self.result_type(stdout="", stderr="", locals={})

        started = perf_counter()
        deadline = min(self.governor.deadline, started + self.governor.config.cell_timeout)
        timeout_status = "instance_timeout" if deadline == self.governor.deadline else "cell_timeout"
        expected = 1
        start = None
        if observer is not None:
            start = observer.emit("repl_cell_start", event, phase="repl", parent=parent, status="started")
            observer.parents["cell", self.cell] = start
        try:
            self._write(frame(self._envelope("execute", cell=self.cell, code=code)), deadline, timeout_status)
            while True:
                response = self._read(deadline, timeout_status)
                if type(response.get("cell")) is not int or response["cell"] != self.cell:
                    raise FrameError("An IPC frame is out of sequence.")
                if response.get("op") == "result":
                    break
                if (response.get("op") != "leaf" or response.keys() != {"v", "op", "run", "cell", "id", "prompts", "model"}
                        or type(response["id"]) is not int or response["id"] != expected):
                    raise FrameError("Invalid leaf request frame.")
                texts = self.governor.leaf(response["prompts"], response["model"], deadline, timeout_status, event)
                self._write(frame(self._envelope("leaf_reply", cell=self.cell, id=expected, texts=texts)),
                            deadline, timeout_status)
                expected += 1
            ok, stdout, stderr, names, final = self._result(response)
            before(deadline, timeout_status)
            self.governor.check()
            self.final = final
            event.update(status="completed" if ok else "recoverable_error", stdout=stdout, stderr=stderr,
                         discarded_characters=response["discarded"], variables=names, final_submission=final is not None)
            if observer is not None and final is not None:
                observer.emit("final_submission", {"cell": self.cell, "content": final}, phase="repl", parent=start, status="observed")
            return self.result_type(
                stdout=stdout, stderr=stderr, locals=dict.fromkeys(names, ""),
                final_answer=final, execution_time=perf_counter() - started,
            )
        except (FrameError, UnicodeError) as error:
            event["status"] = "protocol_error"
            raise self.governor.latch(RLMStop("protocol_error", str(error))) from error
        except (OSError, EOFError) as error:
            event["status"] = "sandbox_error"
            raise self.governor.latch(RLMStop("sandbox_error", "The isolated REPL stopped responding.")) from error
        except RLMStop as error:
            event["status"] = error.status
            raise self.governor.latch(error)
        finally:
            event["latency_seconds"] = perf_counter() - started
            if observer is not None:
                observer.emit("repl_execution", event, phase="repl", parent=start, duration=event["latency_seconds"],
                              status=event.get("status", "interrupted"))

    def cleanup(self):
        try:
            if self.created:
                result = self._command(["rm", "-f", self.name], perf_counter() + CLEANUP_SECONDS)
                if result.returncode and b"no such container" not in result.stderr.lower():
                    raise RLMStop("sandbox_cleanup_error", "Docker could not remove the REPL container.")
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RLMStop("sandbox_cleanup_error", "Docker could not remove the REPL container.") from error
        finally:
            process, config = self.process, self.config
            self.process = self.config = None
            self.created = False
            try:
                if process is not None:
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=CLEANUP_SECONDS)
                    process.stdin.close()
                    process.stdout.close()
            except (OSError, subprocess.SubprocessError) as error:
                raise RLMStop("sandbox_cleanup_error", "The Docker attachment could not be closed.") from error
            finally:
                if config is not None:
                    config.cleanup()
