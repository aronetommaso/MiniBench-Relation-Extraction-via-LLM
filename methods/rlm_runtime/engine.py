"""Load the verified upstream loop and replace its provider and environment factories."""

import builtins
from contextlib import contextmanager
from functools import cache
from hashlib import sha1
from pathlib import Path
import subprocess
from types import ModuleType

from llm import aggregate_usage

from .environment import DockerEnvironment, RLMStop
from .worker import FrameError


ROOT = Path(__file__).resolve().parents[2] / "external" / "RLM"
REVISION = "e11f1a8f8ee4490686e16dd6463233abe08a07eb"
MODULES = (
    "rlm.core.rlm", "rlm.core.lm_handler", "rlm.core.comms_utils", "rlm.core.types",
    "rlm.clients.base_lm", "rlm.environments.base_env", "rlm.logger.rlm_logger", "rlm.logger.verbose",
    "rlm.utils.exceptions", "rlm.utils.parsing", "rlm.utils.prompts", "rlm.utils.rlm_utils",
    "rlm.utils.token_utils", "rlm.utils.usage",
)


def _forbidden_factory(*args, **kwargs):
    raise RLMStop("upstream_error", "An upstream provider or environment factory was reached.")


@cache
def load_upstream():
    paths = {name: Path(*name.split(".")).with_suffix(".py") for name in MODULES}
    git = ["git", "-C", str(ROOT)]
    try:
        revision = subprocess.check_output([*git, "rev-parse", "HEAD"], stderr=subprocess.PIPE, timeout=10).decode().strip()
        if revision != REVISION:
            raise RLMStop("upstream_error", f"Expected RLM revision {REVISION}, found {revision}.")
        tree = subprocess.check_output(
            [*git, "ls-tree", "-r", "-z", REVISION, "--", *(path.as_posix() for path in paths.values())],
            stderr=subprocess.PIPE, timeout=10,
        )
        blobs = {}
        for entry in tree.split(b"\0"):
            if entry:
                metadata, path = entry.split(b"\t", 1)
                mode, kind, digest = metadata.split()
                if mode in {b"100644", b"100755"} and kind == b"blob":
                    blobs[path.decode("utf-8")] = digest.decode("ascii")
        sources = {}
        for name, relative in paths.items():
            path = (ROOT / relative).resolve()
            if not path.is_relative_to(ROOT.resolve()):
                raise RLMStop("upstream_error", f"Pinned RLM source is outside the submodule: {name}")
            data = path.read_bytes()
            for candidate in (data, data.replace(b"\r\n", b"\n")):
                digest = sha1(f"blob {len(candidate)}\0".encode("ascii") + candidate, usedforsecurity=False).hexdigest()
                if digest == blobs.get(relative.as_posix()):
                    sources[name] = path, candidate
                    break
            else:
                raise RLMStop("upstream_error", f"The required RLM file differs from the pinned revision: {relative}.")
    except (OSError, subprocess.SubprocessError) as error:
        raise RLMStop("upstream_error", "Initialize the pinned external/RLM submodule.") from error

    modules = {}

    def import_pinned(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "rlm" or name.startswith("rlm."):
            if level or not fromlist:
                raise ImportError(f"Unsupported internal RLM import: {name}")
            return load(name)
        return builtins.__import__(name, globals, locals, fromlist, level)

    def load(name):
        if name in modules:
            return modules[name]
        module = ModuleType(f"_minibench_{name}")
        if name == "rlm.clients":
            module.BaseLM = load("rlm.clients.base_lm").BaseLM
            module.get_client = _forbidden_factory
        elif name == "rlm.environments":
            base = load("rlm.environments.base_env")
            module.BaseEnv, module.SupportsPersistence = base.BaseEnv, base.SupportsPersistence
            module.get_environment = _forbidden_factory
        elif name == "rlm.logger":
            module.RLMLogger = load("rlm.logger.rlm_logger").RLMLogger
            module.VerbosePrinter = load("rlm.logger.verbose").VerbosePrinter
        else:
            if name not in paths:
                raise ImportError(f"Unexpected internal RLM import: {name}")
            path, data = sources[name]
            module.__file__ = str(path)
            module.__dict__["__builtins__"] = {**vars(builtins), "__import__": import_pinned}
            exec(compile(data, str(path), "exec"), module.__dict__)
        modules[name] = module
        return module

    load("rlm.core.rlm")
    return modules


def create_engine(governor, root_system, document_count):
    modules = load_upstream()
    upstream = modules["rlm.core.rlm"]
    types = modules["rlm.core.types"]
    cancellation = modules["rlm.utils.exceptions"].CancellationError

    def summary(calls):
        usage = aggregate_usage(calls)
        if usage is None or any(usage[field] is None for field in ("input_tokens", "output_tokens")):
            return None
        return types.ModelUsageSummary(sum(call["api_attempts"] for call in calls),
                                       usage["input_tokens"], usage["output_tokens"])

    class RootBridge(upstream.BaseLM):
        def completion(self, prompt):
            return governor.root(prompt)

        async def acompletion(self, prompt):
            return self.completion(prompt)

        def get_usage_summary(self):
            # The benchmark trace remains authoritative when upstream integer totals cannot represent missing usage.
            models = {call["requested_model"] for call in governor.llm.calls}
            return types.UsageSummary(model_usage_summaries={
                model: usage for model in models
                if (usage := summary([call for call in governor.llm.calls if call["requested_model"] == model]))
                is not None
            })

        def get_last_usage(self):
            return summary(governor.llm.calls[-1:])

    class IsolatedDocker(DockerEnvironment, upstream.BaseEnv):
        pass

    class BenchmarkRLM(upstream.RLM):
        @contextmanager
        def _spawn_completion_context(self, prompt):
            self.worker = IsolatedDocker(governor, types.REPLResult)
            try:
                governor.check()
                self.worker.setup()
                self.worker.load_context(prompt)
                handler = upstream.LMHandler(RootBridge(governor.llm.model))
                yield handler, self.worker
            except cancellation:
                if governor.llm.observer is None:
                    raise
                # The upstream loop wraps Ctrl+C while the campaign owns interruption recovery.
                raise KeyboardInterrupt from None
            except RLMStop as error:
                raise governor.latch(error)
            except FrameError as error:
                governor.fail("protocol_error", str(error))
            finally:
                try:
                    self.worker.cleanup()
                except RLMStop as error:
                    governor.trace["cleanup_error"] = error.details
                    raise governor.latch(error)

        def _setup_prompt(self, prompt, root_prompt=None):
            messages = super()._setup_prompt(prompt, root_prompt)
            messages[1]["content"] = (
                f"Answer the following: {root_prompt}\n\nContext metadata: Python string, {len(prompt)} characters, "
                f"{len(prompt.encode('utf-8'))} UTF-8 bytes, {document_count} documents."
            )
            return messages

        def _default_answer(self, message_history, lm_handler):
            governor.fail("max_iterations_reached", "RLM exhausted its iterations without an explicit submission.")

        def _fallback_answer(self, message, root_prompt=None):
            governor.fail("upstream_error", "RLM attempted an unsupported plain-model fallback.")

    return BenchmarkRLM(
        backend=governor.llm.provider, backend_kwargs={"model_name": governor.llm.model}, environment="docker",
        depth=0, max_depth=1, max_iterations=governor.config.max_iterations, max_concurrent_subcalls=1,
        custom_system_prompt=root_system, orchestrator=False, persistent=False, compaction=False, stream=False,
        logger=upstream.RLMLogger(), verbose=False,
    )
