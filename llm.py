"""Render extraction messages and record simulated or live API calls."""

from copy import deepcopy
import json
import os
from pathlib import Path
import re
from time import perf_counter

from dotenv import dotenv_values
from openai import APIError, APITimeoutError, OpenAI


DEFAULT_MAX_INPUT_TOKENS = 120_000
DEFAULT_MAX_OUTPUT_TOKENS = 4_096
DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
DEFAULT_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_MAX_ROUNDS = 10
DEFAULT_MAX_TOTAL_INPUT_TOKENS = 250_000
API_URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "openai": "https://api.openai.com/v1",
}
INPUT_ESTIMATOR = "ceil(UTF-8 bytes of all rendered message roles and content / 4)"
CHAT_INPUT_ESTIMATOR = "ceil(UTF-8 bytes of the complete serialized request payload / 4)"
USAGE_FIELDS = ("input_tokens", "output_tokens", "total_tokens", "cached_tokens", "reasoning_tokens")
KEY_NAMES = {"gemini": ("GEMINI_KEY",), "openai": ("OPENAI_API_KEY", "OPEN_AI_KEY")}


def _first_value(source, *keys):
    return next((source[key].strip() for key in keys if source.get(key) and source[key].strip()), None)


def provider_key(file_values, provider):
    names = KEY_NAMES[provider]
    key = _first_value(os.environ, *names) or _first_value(file_values, *names)
    if not key:
        raise ValueError(f"Configure {' or '.join(names)} for a live run.")
    return key


def embedding_key(env_path: Path):
    return provider_key(dotenv_values(env_path, interpolate=False), "openai")


def live_settings(env_path: Path, model_override=None, provider="openai"):
    """Resolve the selected provider's configuration without changing .env."""
    file_values = dotenv_values(env_path, interpolate=False)
    model_variable = "GEMINI_MODEL" if provider == "gemini" else "OPENAI_MODEL"
    default_model = DEFAULT_GEMINI_MODEL if provider == "gemini" else None
    model = model_override or _first_value(os.environ, model_variable) or _first_value(
        file_values, model_variable
    ) or default_model
    if not model or not model.strip():
        raise ValueError(f"Configure {model_variable} or pass --model for a live run.")
    return model.strip(), provider_key(file_values, provider)


def safe_error(message, api_key):
    if message is None:
        return None
    message = str(message)
    if api_key:
        message = message.replace(api_key, "[redacted]")
    return re.sub(r"\b(?:sk-|AIza)[^\s\"',;]+", "[redacted]", message)


def api_error_details(error, api_key):
    return {
        "type": type(error).__name__,
        "message": safe_error(getattr(error, "message", str(error)), api_key),
        "code": safe_error(getattr(error, "code", None), api_key),
        "http_status": getattr(error, "status_code", None),
        "request_id": safe_error(getattr(error, "request_id", None), api_key),
    }


def render_messages(prompt, state):
    templates, fixed, state_keys, output_type = prompt
    if output_type != "str":
        raise ValueError("The extraction client expects a raw string response.")
    parameters = {**fixed, **{key: state[key] for key in state_keys}}
    return [{"role": role, "content": template.format_map(parameters)} for role, template in templates]


def measure_input(messages):
    byte_count = sum(len(message[key].encode("utf-8")) for message in messages for key in ("role", "content"))
    return byte_count, (byte_count + 3) // 4


def measure_request(payload):
    byte_count = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return byte_count, (byte_count + 3) // 4


def _sampling_settings(model):
    if model is None:
        return {}
    snapshot = r"(?:-\d{4}-\d{2}-\d{2})?"
    if re.fullmatch(r"(?:gpt-4o(?:-mini)?|gpt-4\.1(?:-mini|-nano)?)" + snapshot, model):
        return {"temperature": 0}
    if re.fullmatch(r"gpt-5\.[12]" + snapshot, model):
        return {"temperature": 0, "reasoning": {"effort": "none"}}
    return {}


def _usage(response):
    usage = response.usage
    if usage is None:
        return None
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
        "cached_tokens": getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", None),
        "reasoning_tokens": getattr(getattr(usage, "output_tokens_details", None), "reasoning_tokens", None),
    }


def aggregate_usage(calls):
    """Aggregate reported usage while keeping any missing contribution unknown."""
    reports = [call.get("usage") for call in calls if call["api_attempts"]]
    if not any(report is not None for report in reports):
        return None
    totals = {}
    for field in USAGE_FIELDS:
        values = [report.get(field) if report else None for report in reports]
        totals[field] = sum(values) if all(value is not None for value in values) else None
    return totals


def _gemini_result(response, call, tools_enabled=False):
    usage = response.get("usage")
    call.update(
        reported_model=response.get("model"),
        response_id=response.get("id"),
        usage=None if not isinstance(usage, dict) else {
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        },
    )
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        call.update(status="provider_error", error={"message": "Gemini returned no completion choices."})
        return None

    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    call["response_status"] = finish_reason
    message = choice.get("message")
    if message is None and finish_reason in {"content_filter", "length"}:
        message = {}
    if not isinstance(message, dict) or (
        message.get("content") is not None and not isinstance(message["content"], str)
    ):
        call.update(status="provider_error", error={"message": "Gemini returned an invalid assistant message."})
        return None
    refusal = message.get("refusal")
    if refusal or finish_reason == "content_filter":
        call.update(status="refused", error={"reason": finish_reason, "refusals": [refusal] if refusal else []})
    elif finish_reason == "length":
        call.update(status="incomplete", error={"reason": "max_output_tokens"})
    elif tools_enabled and message.get("tool_calls") and finish_reason in {"tool_calls", "stop", None}:
        call["status"] = "tool_calls"
    elif finish_reason == "stop":
        call["status"] = "completed"
    else:
        call.update(status="provider_error", error={"reason": finish_reason})
    return message.get("content")


def _openai_result(response, call, api_key):
    call.update(
        reported_model=response.model,
        response_status=response.status,
        usage=_usage(response),
        response_id=response.id,
    )
    if response.status == "incomplete":
        call.update(status="incomplete", error={"reason": getattr(response.incomplete_details, "reason", None)})
    elif response.status != "completed":
        call.update(status="provider_error", error={
            "message": safe_error(getattr(response.error, "message", None), api_key)
                       or f"Response status {response.status}",
            "code": safe_error(getattr(response.error, "code", None), api_key),
        })
    else:
        refusals = [
            safe_error(content.refusal, api_key)
            for item in response.output if item.type == "message"
            for content in item.content if content.type == "refusal"
        ]
        call["status"] = "refused" if refusals else "completed"
        if refusals:
            call["error"] = {"refusals": refusals}
    return response.output_text


def request_payload(provider, api_key, payload, timeout=None):
    """Send one provider request. The caller owns accounting and deadlines."""
    options = {} if timeout is None else {"timeout": timeout}
    with OpenAI(api_key=api_key, base_url=API_URLS[provider], max_retries=0, **options) as client:
        if provider == "gemini":
            response = client.chat.completions.with_raw_response.create(**payload)
            body = response.http_response.json()
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object from Gemini.")
            return body
        return client.responses.create(**payload)


def _text_result(provider, response, call, api_key):
    if provider == "gemini":
        raw = _gemini_result(response, call)
        choices = response.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        message = choice.get("message")
        unexpected_tool = choice.get("finish_reason") in {"tool_calls", "function_call"} or (
            isinstance(message, dict) and (message.get("tool_calls") or message.get("function_call"))
        )
    else:
        raw = _openai_result(response, call, api_key)
        unexpected_tool = any(item.type not in {"message", "reasoning"} for item in response.output)
    if unexpected_tool and call["status"] not in {"refused", "incomplete"}:
        call.update(status="unexpected_tool", error={"message": "Text generation received a tool call."})
    call["raw_response"] = raw
    return raw if call["status"] == "completed" else None


def request_text(provider, api_key, payload, timeout):
    """One bounded SDK attempt for a trusted supervisor process."""
    result = {}
    try:
        response = request_payload(provider, api_key, payload, timeout)
        usage = _billable_usage(provider, response)
        try:
            _text_result(provider, response, result, api_key)
        finally:
            result["usage"] = usage
    except APIError as error:
        result.update(status="request_timeout" if isinstance(error, APITimeoutError) else "provider_error",
                      error=api_error_details(error, api_key))
    except (ValueError, TypeError, AttributeError) as error:
        result.update(status="provider_error", error={"message": safe_error(error, api_key)})
    return result


def _billable_usage(provider, response):
    """Preserve provider usage fields used by the campaign ledger."""
    if provider == "gemini":
        raw = response.get("usage")
        if not isinstance(raw, dict) or not raw:
            return None
        details = raw.get("prompt_tokens_details") or {}
        return {"input_tokens": raw.get("prompt_tokens"), "output_tokens": raw.get("completion_tokens"),
                "total_tokens": raw.get("total_tokens"), "cached_tokens": details.get("cached_tokens"),
                "cache_write_tokens": details.get("cache_write_tokens"),
                "reasoning_tokens": (raw.get("completion_tokens_details") or {}).get("reasoning_tokens")}
    usage = _usage(response)
    if usage is not None:
        usage["cache_write_tokens"] = getattr(getattr(response.usage, "input_tokens_details", None), "cache_write_tokens", None)
    return usage


def observed_response(provider, response):
    """Receipt data for the host journal before method-specific parsing."""
    usage = _billable_usage(provider, response)
    if provider == "gemini":
        return usage, response.get("model"), {k: response[k] for k in ("id", "choices", "error") if k in response}
    output = [item.model_dump(mode="json") for item in response.output]
    return usage, response.model, {"id": response.id, "status": response.status, "output": output}


def _openai_envelope(content, items):
    calls = [
        {"id": item["call_id"], "type": "function",
         "function": {"name": item["name"], "arguments": item["arguments"]}}
        for item in items if item["type"] == "function_call"
    ]
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {"choices": [{"message": message, "finish_reason": "tool_calls" if calls else "stop"}]}


def _simulated_response_items(envelope, round_number):
    message = envelope["choices"][0]["message"]
    items = [
        {"type": "function_call", "call_id": tool["id"], **tool["function"]}
        for tool in message.get("tool_calls", [])
    ]
    if message.get("content") is not None:
        items.append({
            "type": "message", "id": f"msg_dry_{round_number}", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": message["content"], "annotations": []}],
        })
    return items


class LLM:
    def __init__(
        self, *, model=None, api_key=None, simulated_response=None, provider="openai",
        max_input_tokens=DEFAULT_MAX_INPUT_TOKENS, max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
        max_rounds=DEFAULT_MAX_ROUNDS, max_total_input_tokens=DEFAULT_MAX_TOTAL_INPUT_TOKENS,
        method_config=None, observer=None,
    ):
        self.model = model
        self.provider = provider
        self._api_key = api_key
        self.simulated_response = simulated_response
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens = max_output_tokens
        self.max_rounds = max_rounds
        self.max_total_input_tokens = max_total_input_tokens
        self.accepted_input_tokens = 0
        self.calls = []
        self.method_trace = {}
        self.method_config = method_config
        self.observer = observer
        self._assistant_history = {}
        self._responses_history = {}

    def _record_call(self, messages, byte_count, estimate, *, max_output_tokens=None):
        call = {
            "messages": messages,
            "input_utf8_bytes": byte_count,
            "estimated_input_tokens": estimate,
            "max_input_tokens": self.max_input_tokens,
            "would_exceed_input_limit": estimate > self.max_input_tokens,
            "max_output_tokens": self.max_output_tokens if max_output_tokens is None else max_output_tokens,
            "provider": self.provider,
            "requested_model": self.model,
            "reported_model": None,
            "response_status": None,
            "api_attempts": 0,
            "latency_seconds": None,
            "usage": None,
            "error": None,
            "sampling_settings": {},
        }
        self.calls.append(call)
        return call

    def _request(self, call, payload):
        deadline = None
        if self.observer is not None:
            deadline = self.observer.admit("generation", self.provider, call, payload)
            if deadline is None:
                call.update(status="request_timeout", error={"message": "Request expired before dispatch."})
                return None
        print(
            f"Live {self.provider} request for {self.model} | {call['input_utf8_bytes']:,} rendered UTF-8 bytes | "
            f"{call['estimated_input_tokens']:,} estimated input tokens (limit {self.max_input_tokens:,}) | "
            f"maximum output {call['max_output_tokens']:,} tokens",
            flush=True,
        )
        if deadline is not None and perf_counter() >= deadline:
            call.update(status="request_timeout", error={"message": "Request expired before dispatch."})
            self.observer.finish(call, disposition="not_sent", status=call["status"])
            return None
        started = perf_counter()
        call["api_attempts"] = 1
        try:
            response = (request_payload(self.provider, self._api_key, payload) if deadline is None else
                        request_payload(self.provider, self._api_key, payload, max(0.001, deadline - perf_counter())))
        except APIError as error:
            call.update(status="provider_error", error=api_error_details(error, self._api_key))
            if self.observer is not None:
                call["latency_seconds"] = perf_counter() - started
                delivery = "response_received" if call["error"].get("http_status") is not None else "delivery_unknown"
                self.observer.finish(call, disposition=delivery, status="provider_error", response=call["error"])
            return None
        except ValueError as error:
            call.update(status="provider_error", error={"message": safe_error(error, self._api_key)})
            if self.observer is not None:
                call["latency_seconds"] = perf_counter() - started
                self.observer.finish(call, disposition="delivery_unknown", status="provider_error", response=call["error"])
            return None
        finally:
            call["latency_seconds"] = perf_counter() - started
        if self.observer is not None:
            try:
                usage, model, observed = observed_response(self.provider, response)
            except (TypeError, ValueError, AttributeError) as error:
                usage, model, observed = None, None, {"observation_error": safe_error(error, self._api_key)}
            self.observer.finish(call, disposition="response_received", status="received", usage=usage, reported_model=model, response=observed)
        return response

    def observe_request(self, call, payload, *, simulated=False, blocked=False):
        if self.observer is not None:
            self.observer.open("generation", self.provider, call, payload, simulated=simulated, blocked=blocked)

    def observe_result(self, call):
        if self.observer is not None:
            self.observer.result("generation", call)

    def _restore_assistant_history(self, messages):
        for index, message in enumerate(messages):
            original = self._assistant_history.get(index)
            if message.get("role") != "assistant" or not original:
                continue
            if "extra_content" in original:
                message["extra_content"] = deepcopy(original["extra_content"])
            by_id = {tool.get("id"): tool for tool in original.get("tool_calls") or []}
            for position, tool in enumerate(message.get("tool_calls") or []):
                if tool.get("id") in by_id:
                    message["tool_calls"][position] = deepcopy(by_id[tool["id"]])

    def _agent_payload(self, messages, tools):
        if self.provider == "gemini":
            self._restore_assistant_history(messages)
            payload = {"model": self.model, "messages": messages, "max_tokens": self.max_output_tokens}
            if tools is not None:
                payload.update(tools=deepcopy(tools), tool_choice="auto")
            return payload

        history = []
        for position, message in enumerate(messages):
            if message["role"] == "assistant":
                history.extend(deepcopy(self._responses_history[position]))
            elif message["role"] == "tool":
                history.append({
                    "type": "function_call_output", "call_id": message["tool_call_id"], "output": message["content"],
                })
            else:
                history.append(deepcopy(message))
        payload = {
            "model": self.model, "input": history, "max_output_tokens": self.max_output_tokens,
            "truncation": "disabled", "store": False, "include": ["reasoning.encrypted_content"],
            **_sampling_settings(self.model),
        }
        if tools is not None:
            payload.update(
                tools=[{"type": "function", **deepcopy(tool["function"]), "strict": False} for tool in tools],
                tool_choice="auto", parallel_tool_calls=True,
            )
        return payload

    def _agent_reply(self, response, sent, call, simulated):
        if self.provider == "gemini":
            call["raw_response"] = _gemini_result(response, call, tools_enabled="tools" in call["request"])
            choices = response.get("choices") or []
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                call["response_message"] = deepcopy(choices[0].get("message"))
            if call["status"] in {"completed", "tool_calls"}:
                self._assistant_history[len(sent)] = deepcopy(call["response_message"])
                return response
            return None

        if simulated:
            items = _simulated_response_items(response, call["round"])
            call.update(status="completed", response_status="completed",
                        raw_response=response["choices"][0]["message"].get("content"))
        else:
            call["raw_response"] = _openai_result(response, call, self._api_key)
            items = [item.to_dict() for item in response.output]
        call["response_output"] = deepcopy(items)
        if call["status"] != "completed":
            return None
        envelope = _openai_envelope(call["raw_response"], items)
        message = envelope["choices"][0]["message"]
        call["response_message"] = deepcopy(message)
        if message.get("tool_calls"):
            call["status"] = "tool_calls"
        self._responses_history[len(sent)] = items
        return envelope

    def _bounded_call(self, sent, payload, *, max_output_tokens, simulated):
        byte_count, estimate = measure_request(payload)
        call = self._record_call(sent, byte_count, estimate, max_output_tokens=max_output_tokens)
        proposed_total = self.accepted_input_tokens + estimate
        call.update(
            round=len(self.calls), request=payload, max_total_input_tokens=self.max_total_input_tokens,
            cumulative_estimated_input_tokens=self.accepted_input_tokens, requested_model=payload["model"],
        )
        if self.provider == "openai":
            call["sampling_settings"] = _sampling_settings(payload["model"])
        if call["round"] > self.max_rounds:
            call.update(status="max_rounds_reached", error={"message": "The maximum number of rounds was reached."})
        elif call["would_exceed_input_limit"]:
            call.update(status="input_too_large", error={
                "message": f"Estimated input of {estimate:,} exceeds the {self.max_input_tokens:,}-token request limit."
            })
        elif proposed_total > self.max_total_input_tokens:
            call.update(status="total_input_budget_exceeded", error={
                "message": f"Estimated cumulative input of {proposed_total:,} exceeds the "
                           f"{self.max_total_input_tokens:,}-token limit."
            })
        else:
            self.accepted_input_tokens = proposed_total
            call.update(input_accepted=True, cumulative_estimated_input_tokens=proposed_total,
                        simulated=simulated)
        return call

    def chat(self, messages, tools=None, *, simulate=None):
        """Send a bounded agent turn and return a Chat Completions envelope."""
        if self.simulated_response is not None and simulate is None:
            raise ValueError("A simulated chat requires scripted responses.")
        sent = deepcopy(messages)
        payload = self._agent_payload(sent, tools)
        call = self._bounded_call(
            sent, payload, max_output_tokens=self.max_output_tokens, simulated=simulate is not None,
        )
        if self.observer is not None:
            call["phase"] = "agent_generation"
        self.observe_request(call, payload, simulated=simulate is not None, blocked=not call.get("input_accepted"))
        try:
            if call.get("input_accepted"):
                response = simulate(sent) if simulate is not None else self._request(call, payload)
                if response is not None:
                    return self._agent_reply(response, sent, call, simulated=simulate is not None)
            return None
        finally:
            self.observe_result(call)

    def text_request(self, messages, max_output_tokens, *, model=None, response_schema=None):
        """Build the provider payload for an independent text request."""
        model = self.model if model is None else model
        if self.provider == "gemini":
            payload = {"model": model, "messages": messages, "max_tokens": max_output_tokens}
            if response_schema is not None:
                payload["response_format"] = {"type": "json_schema", "json_schema": response_schema}
            return payload
        payload = {
            "model": model, "input": messages, "max_output_tokens": max_output_tokens,
            "truncation": "disabled", "store": False, **_sampling_settings(model),
        }
        if response_schema is not None:
            payload["text"] = {"format": {"type": "json_schema", **response_schema}}
        return payload

    def generate(self, messages, *, max_output_tokens, phase, simulate=None, response_schema=None):
        """Send a bounded stateless turn and record the provider's visible text."""
        if [message["role"] for message in messages] != ["system", "user"]:
            raise ValueError("Stateless generation expects one system message and one user message.")
        return self.generate_text(messages, max_output_tokens=max_output_tokens, phase=phase, simulate=simulate,
                                  response_schema=response_schema)

    def generate_text(self, messages, *, max_output_tokens, phase, simulate=None, model=None,
                      transport=None, deadline=None, metadata=None, response_schema=None):
        """Bounded text generation with explicit visible history and no native tools."""
        if (
            len(messages) < 2 or messages[0].get("role") != "system" or messages[-1].get("role") != "user"
            or any(message.get("role") not in {"user", "assistant"} for message in messages[1:])
            or any(set(message) != {"role", "content"} or not isinstance(message["content"], str)
                   for message in messages)
        ):
            raise ValueError("Text generation requires a system message and plain-text user/assistant history.")
        if self.simulated_response is not None and simulate is None:
            raise ValueError("Simulated generation requires scripted text.")
        sent = deepcopy(messages)
        payload = self.text_request(sent, max_output_tokens, model=model, response_schema=response_schema)
        call = self._bounded_call(sent, payload, max_output_tokens=max_output_tokens, simulated=simulate is not None)
        call.update(phase=phase, **(metadata or {}))
        self.observe_request(call, payload, simulated=simulate is not None, blocked=not call.get("input_accepted"))
        try:
            return self._text_call(call, payload, simulate, transport, deadline)
        finally:
            self.observe_result(call)

    def _text_call(self, call, payload, simulate, transport, deadline):
        if not call.get("input_accepted"):
            return None
        if simulate is not None:
            call.update(status="completed", raw_response=simulate)
            return simulate
        if transport is not None:
            started = perf_counter()
            try:
                # The trusted transport marks the attempt at its dispatch boundary.
                call.update(transport(self.provider, self._api_key, payload, deadline, call))
            finally:
                call["latency_seconds"] = perf_counter() - started
            return call.get("raw_response") if call["status"] == "completed" else None
        response = self._request(call, payload)
        return _text_result(self.provider, response, call, self._api_key) if response is not None else None

    def invoke(self, prompt, state):
        messages = render_messages(prompt, state)
        byte_count, estimate = measure_input(messages)
        call = self._record_call(messages, byte_count, estimate)
        simulated = self.simulated_response is not None
        if self.observer is not None:
            call["phase"] = "full_document"
            self.observe_request(call, self.text_request(messages, self.max_output_tokens), simulated=simulated,
                                 blocked=estimate > self.max_input_tokens and not simulated)
        try:
            result = self._invoke(call, messages, estimate)
            if self.observer is not None:
                call["raw_response"] = result
            return result
        finally:
            self.observe_result(call)

    def _invoke(self, call, messages, estimate):
        if self.simulated_response is not None:
            call["status"] = "dry_run"
            return self.simulated_response

        if estimate > self.max_input_tokens:
            call["status"] = "input_too_large"
            call["error"] = {
                "message": f"Estimated input of {estimate:,} tokens exceeds the {self.max_input_tokens:,}-token limit."
            }
            return None

        if self.provider == "openai":
            call["sampling_settings"] = _sampling_settings(self.model)
        response = self._request(call, self.text_request(messages, self.max_output_tokens))
        if response is None:
            return None
        if self.provider == "gemini":
            return _gemini_result(response, call)
        return _openai_result(response, call, self._api_key)
