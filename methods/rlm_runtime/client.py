"""Model routing, global accounting, and supervised provider requests."""

from dataclasses import dataclass
import json
import multiprocessing
from time import perf_counter

from llm import aggregate_usage, measure_request, request_text

from .environment import RLMStop, before, bounded_io


MODELS_BY_PROVIDER = {
    "openai": frozenset({"gpt-6-luna", "gpt-6.2-sol"}),
    "gemini": frozenset({"gemini-3.1-flash-lite", "gemini-3.5-flash-lite"}),
}
DEFAULT_MAX_ROUNDS = 30
PROVIDER_MESSAGE_BYTES = 4 << 20


@dataclass(frozen=True)
class RLMConfig:
    sub_model: str | None = None
    max_iterations: int = 10
    max_subcalls: int = 20
    max_subcall_output_tokens: int = 4096
    request_timeout: int = 60
    cell_timeout: int = 120
    timeout: int = 600

    def resolve(self, provider, root_model):
        supported = MODELS_BY_PROVIDER.get(provider, ())
        sub_model = root_model if self.sub_model is None else self.sub_model
        if root_model not in supported or sub_model not in supported:
            raise ValueError(f"RLM requires root and sub-models from the verified {provider} list: "
                             f"{', '.join(sorted(supported))}.")
        for value in (self.max_iterations, self.max_subcalls, self.max_subcall_output_tokens,
                      self.request_timeout, self.cell_timeout, self.timeout):
            if type(value) is not int or value < 1:
                raise ValueError("RLM limits must be positive integers.")
        return sub_model


def _provider_process(connection, provider, api_key, send_request):
    """Trusted subprocess. This private pipe is never exposed to the REPL."""
    with connection:
        while True:
            try:
                request = json.loads(connection.recv_bytes(PROVIDER_MESSAGE_BYTES))
            except EOFError:
                return
            remaining = request["deadline"] - perf_counter()
            if remaining <= 0:
                result = {"status": "request_timeout", "api_attempts": 0,
                          "error": {"message": "The request expired before dispatch."}}
            else:
                result = send_request(provider, api_key, request["payload"], remaining)
                result["api_attempts"] = 1
            connection.send_bytes(json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8"))


class SupervisedTransport:
    def __init__(self, send_request=request_text, observer=None):
        self.send_request = send_request
        self.process = None
        self.connection = None
        self.observer = observer

    def __call__(self, provider, api_key, payload, deadline, call):
        try:
            before(deadline, "request_timeout")
            if self.process is None:
                context = multiprocessing.get_context("spawn")
                self.connection, child = context.Pipe()
                try:
                    self.process = context.Process(
                        target=_provider_process, args=(child, provider, api_key, self.send_request), daemon=True,
                    )
                    self.process.start()
                finally:
                    child.close()
            message = json.dumps({"payload": payload, "deadline": deadline}, ensure_ascii=False,
                                 allow_nan=False).encode("utf-8")
            if len(message) > PROVIDER_MESSAGE_BYTES:
                return {"status": "input_too_large", "error": {"message": "The provider dispatch frame is too large."}}
            if self.observer is not None:
                deadline = self.observer.admit("generation", provider, call, payload, deadline=deadline)
                if deadline is None:
                    return {"status": "request_timeout", "error": {"message": "Request expired before dispatch."}}
                message = json.dumps({"payload": payload, "deadline": deadline}, ensure_ascii=False,
                                     allow_nan=False).encode("utf-8")

            def exchange():
                self.connection.send_bytes(message)
                return json.loads(self.connection.recv_bytes(PROVIDER_MESSAGE_BYTES))

            before(deadline, "request_timeout")
            call["api_attempts"] = 1
            result = bounded_io(exchange, deadline, "request_timeout")
            if self.observer is not None:
                error = result.get("error") or {}
                delivery = ("not_sent" if result.get("api_attempts") == 0 else "delivery_unknown"
                            if result.get("status") in {"provider_error", "request_timeout"} and not error.get("http_status")
                            and result.get("response_id") is None else "response_received")
                self.observer.finish(call, disposition=delivery, status=result["status"], usage=result.get("usage"),
                                     reported_model=result.get("reported_model"), response=result)
            return result
        except RLMStop as error:
            call["provider_delivery_unknown"] = bool(call["api_attempts"])
            self._uncertain(call, error.status, error.details)
            self.close()
            return {"status": error.status, "error": error.details}
        except (OSError, EOFError, ValueError):
            call["provider_delivery_unknown"] = bool(call["api_attempts"])
            self._uncertain(call, "provider_error", {"message": "The trusted provider process failed."})
            self.close()
            return {"status": "provider_error", "error": {"message": "The trusted provider process failed."}}

    def _uncertain(self, call, status, response):
        if self.observer is not None and call["observation_id"] in self.observer.ledger.intents:
            self.observer.finish(call, disposition="delivery_unknown" if call["api_attempts"] else "not_sent",
                                 status=status, response=response)

    def close(self):
        if self.process is not None and self.process.pid is not None:
            if self.process.is_alive():
                self.process.kill()
            self.process.join(timeout=3)
            if self.process.is_alive():
                raise RLMStop("provider_cleanup_error", "The trusted provider process could not be stopped.")
            self.process.close()
        if self.connection is not None:
            self.connection.close()
        self.process = self.connection = None


def usage_breakdown(calls):
    def groups(key):
        return {name: aggregate_usage([call for call in calls if (call.get(key) or "unknown") == name])
                for name in sorted({call.get(key) or "unknown" for call in calls})}

    return {
        "by_phase": groups("phase"), "by_requested_model": groups("requested_model"),
        "by_reported_model": groups("reported_model"),
    }


class Governor:
    """The host alone grants model calls and owns instance-wide termination."""

    def __init__(self, llm, config, trace, leaf_system, root_script=(), transport=None):
        self.llm = llm
        self.config = config
        self.trace = trace
        self.leaf_system = leaf_system
        self.root_script = root_script
        self.sub_model = config.resolve(llm.provider, llm.model)
        self.deadline = perf_counter() + config.timeout
        self.transport = transport if transport is not None else (
            SupervisedTransport(observer=llm.observer) if llm.observer is not None else SupervisedTransport())
        self.root_calls = self.subcalls = 0
        self.root_call_id = None
        self.terminal = None

    def latch(self, error):
        if self.terminal is None:
            self.terminal = error
        return self.terminal

    def fail(self, status, message, **details):
        raise self.latch(RLMStop(status, message, **details))

    def check(self):
        if self.terminal is not None:
            raise self.terminal
        if perf_counter() >= self.deadline:
            self.fail("instance_timeout", "The RLM instance deadline expired.")

    def _before(self, deadline, status):
        try:
            return before(deadline, status)
        except RLMStop as error:
            raise self.latch(error)

    def _plan(self, messages, model, output_limit):
        self.check()
        if len(self.llm.calls) + len(messages) > self.llm.max_rounds:
            self.fail("max_rounds_reached", "The total RLM generation-call budget would be exceeded.")
        estimates = [measure_request(self.llm.text_request(history, output_limit, model=model))[1]
                     for history in messages]
        if any(estimate > self.llm.max_input_tokens for estimate in estimates):
            self.fail("input_too_large", "An RLM request would exceed the per-request input estimate limit.",
                      estimated_input_tokens=max(estimates), limit=self.llm.max_input_tokens)
        total = self.llm.accepted_input_tokens + sum(estimates)
        if total > self.llm.max_total_input_tokens:
            self.fail("total_input_budget_exceeded", "The RLM cumulative input estimate budget would be exceeded.",
                      estimated_input_tokens=total, limit=self.llm.max_total_input_tokens)

    def _send(self, messages, model, output_limit, phase, simulated, deadline, timeout_status, **metadata):
        self.check()
        request_deadline = min(deadline, perf_counter() + self.config.request_timeout)
        request_status = timeout_status if request_deadline == deadline else "request_timeout"
        self._before(request_deadline, request_status)
        call_id = len(self.llm.calls) + 1
        raw = self.llm.generate_text(
            messages, max_output_tokens=output_limit, phase=phase, model=model, simulate=simulated,
            transport=self.transport, deadline=request_deadline,
            metadata={"call_id": call_id, "root_iteration": self.root_calls, **metadata},
        )
        call = self.llm.calls[-1]
        if call["status"] != "completed":
            status = request_status if call["status"] == "request_timeout" else call["status"]
            call["status"] = status
            details = {"message": "The provider did not complete the request.", **(call["error"] or {})}
            self.fail(status, **details)
        try:
            self._before(request_deadline, request_status)
        except RLMStop as error:
            call.update(status=error.status, error=error.details)
            raise
        if not isinstance(raw, str):
            details = {"message": "The provider returned no visible text."}
            call.update(status="provider_error", error=details)
            self.fail("provider_error", **details)
        return raw

    def root(self, history):
        self.check()
        if self.root_calls >= self.config.max_iterations:
            self.fail("max_iterations_reached", "The RLM root iteration limit was reached.")
        self._plan([history], self.llm.model, self.llm.max_output_tokens)
        self.root_calls += 1
        self.root_call_id = len(self.llm.calls) + 1
        event = {"iteration": self.root_calls, "call_id": self.root_call_id}
        self.trace["root_iterations"].append(event)
        if self.llm.observer is not None:
            self.llm.observer.emit("root_iteration", event, phase="rlm_root", status="started")
        simulated = None
        if self.llm.simulated_response is not None:
            if self.root_calls > len(self.root_script):
                self.fail("simulation_exhausted", "The offline root trajectory has no remaining steps.")
            simulated = self.root_script[self.root_calls - 1]
        try:
            return self._send(history, self.llm.model, self.llm.max_output_tokens, "rlm_root", simulated,
                              self.deadline, "instance_timeout", recursion_depth=0, parent_call_id=None)
        finally:
            if len(self.llm.calls) >= self.root_call_id:
                call = self.llm.calls[self.root_call_id - 1]
                if "status" in call:
                    event.update(status=call["status"], response=call.get("raw_response"))

    def leaf(self, prompts, model, deadline, timeout_status, cell):
        self.check()
        self._before(deadline, timeout_status)
        if model is not None and (type(model) is not str or model != self.sub_model):
            self.fail("unauthorized_model", "The REPL requested a model outside its configured leaf route.")
        if type(prompts) is not list or any(type(prompt) is not str for prompt in prompts):
            self.fail("protocol_error", "Leaf prompts must be a list of strings.")
        if self.subcalls + len(prompts) > self.config.max_subcalls:
            self.fail("subcall_budget_exceeded", "The RLM leaf-call budget would be exceeded.")
        messages = [[{"role": "system", "content": self.leaf_system}, {"role": "user", "content": prompt}]
                    for prompt in prompts]
        self._plan(messages, self.sub_model, self.config.max_subcall_output_tokens)
        texts = []
        for history in messages:
            self._before(deadline, timeout_status)
            self.subcalls += 1
            cell["subcall_indices"].append(self.subcalls)
            simulated = f"Synthetic finding {self.subcalls}." if self.llm.simulated_response is not None else None
            texts.append(self._send(
                history, self.sub_model, self.config.max_subcall_output_tokens, "rlm_subcall", simulated,
                deadline, timeout_status, recursion_depth=1, parent_call_id=self.root_call_id,
                subcall_index=self.subcalls, cell_id=cell["cell"],
            ))
        return texts
