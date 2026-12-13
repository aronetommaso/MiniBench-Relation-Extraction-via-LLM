"""Host-side request admission and conservative campaign exposure accounting."""

from collections import Counter, defaultdict
from decimal import Decimal
from time import perf_counter

from evaluation.common import canonical, fingerprint


MILLION = Decimal(1_000_000)
USAGE_FIELDS = ("input_tokens", "output_tokens", "total_tokens", "cached_tokens", "cache_write_tokens", "reasoning_tokens")


class CampaignStop(BaseException):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def amount(value):
    if not isinstance(value, str):
        raise ValueError("money must be a decimal string")
    result = Decimal(value)
    if not result.is_finite() or result < 0:
        raise ValueError("money must be finite and nonnegative")
    return result


def pricing_table(config, *, live=False):
    if config is None:
        if live:
            raise ValueError("live execution requires a pricing profile")
        return {}
    if set(config) != {"schema_version", "currency", "pricing_date", "mode", "profiles"} or config["schema_version"] != "pricing-v1":
        raise ValueError("invalid pricing schema")
    from datetime import date

    date.fromisoformat(config["pricing_date"])
    if config["currency"] != "USD" or config["mode"] not in {"verified", "synthetic"} or (live and config["mode"] != "verified"):
        raise ValueError("live pricing requires verified USD rates")
    table = {}
    for row in config["profiles"]:
        fields = {"provider", "model", "kind", "source", "input_cap", "input_rate", "reported_models"}
        if row["kind"] == "embedding":
            fields.add("use_reference_tokens")
        if row["kind"] == "generation":
            fields |= {"output_cap", "request_caps_billed_output", "cached_input_rate", "cache_write_rate", "output_rate",
                       "reasoning_in_output"}
            if "long_context" in row:
                fields.add("long_context")
                band = row["long_context"]
                if (not isinstance(band, dict) or set(band) != {"threshold", "input_rate", "cached_input_rate", "cache_write_rate", "output_rate"}
                        or type(band["threshold"]) is not int or band["threshold"] <= 0):
                    raise ValueError("invalid long-context price band")
                for key in ("input_rate", "cached_input_rate", "cache_write_rate", "output_rate"):
                    amount(band[key])
        if (set(row) != fields or row["kind"] not in {"generation", "embedding"}
                or not isinstance(row["model"], str) or not row["model"]
                or row["provider"] not in ({"openai"} if row["kind"] == "embedding" else {"openai", "gemini"})
                or type(row["input_cap"]) is not int or row["input_cap"] <= 0
                or not isinstance(row["reported_models"], list)
                or not all(isinstance(model, str) and model for model in row["reported_models"])):
            raise ValueError("invalid pricing profile")
        from urllib.parse import urlparse

        reference = urlparse(row["source"])
        allowed = {"openai.com", "developers.openai.com", "platform.openai.com"} if row["provider"] == "openai" else {
            "ai.google.dev", "aistudio.google.com"}
        if live and (reference.scheme != "https" or reference.hostname not in allowed or reference.username or reference.password):
            raise ValueError("live prices must cite official provider documentation")
        if row["kind"] == "generation" and (type(row["output_cap"]) is not int or row["output_cap"] <= 0
                or any(type(row[name]) is not bool for name in ("request_caps_billed_output", "reasoning_in_output"))):
            raise ValueError("generation pricing must define its billing envelope")
        if row["kind"] == "embedding" and type(row["use_reference_tokens"]) is not bool:
            raise ValueError("embedding profile must declare whether local tokens match its billing basis")
        for field in (name for name in row if name.endswith("_rate")):
            amount(row[field])
        key = (row["provider"], row["model"], row["kind"])
        if key in table:
            raise ValueError("duplicate pricing profile")
        table[key] = row
    return table


def token(usage, field):
    count = usage.get(field) if usage else None
    if count is not None and (type(count) is not int or count < 0):
        raise ValueError(f"invalid reported {field}")
    return count


def cost(profile, usage):
    inputs = token(usage, "input_tokens")
    if inputs is None:
        return None
    band = profile.get("long_context")
    if band and inputs > band["threshold"]:
        profile = {**profile, **{k: v for k, v in band.items() if k != "threshold"}}
    standard = amount(profile["input_rate"])
    if profile["kind"] == "embedding":
        return inputs * standard / MILLION
    output = token(usage, "output_tokens")
    cached = token(usage, "cached_tokens")
    write = token(usage, "cache_write_tokens")
    reasoning = token(usage, "reasoning_tokens")
    read_rate, write_rate = (amount(profile[k]) for k in ("cached_input_rate", "cache_write_rate"))
    if (output is None or (cached is None and read_rate != standard) or (write is None and write_rate != standard)
            or (reasoning is None and not profile["reasoning_in_output"])):
        return None
    if (cached or 0) + (write or 0) > inputs or (profile["reasoning_in_output"] and (reasoning or 0) > output):
        raise ValueError("usage subsets exceed their totals")
    billed_out = output if profile["reasoning_in_output"] else output + reasoning
    weighted_inputs = inputs * standard + (cached or 0) * (read_rate - standard) + (write or 0) * (write_rate - standard)
    return (weighted_inputs + billed_out * amount(profile["output_rate"])) / MILLION


class Ledger:
    def __init__(self, limits, prices, *, deadline=None):
        self.limits, self.prices, self.deadline = limits, prices, deadline
        self.intents, self.outcomes = {}, {}
        self.attempts = Counter()
        self.held = self.reconciled = Decimal(0)
        self.unsafe = False

    def replay(self, event_type, payload):
        if event_type == "dispatch_intended":
            key = payload["call_id"]
            if key in self.intents:
                raise ValueError("duplicate dispatch intention")
            self.intents[key] = payload
            self.attempts[payload["kind"]] += 1
            self.held += amount(payload["reservation_usd"])
        elif event_type == "dispatch_outcome":
            key = payload["call_id"]
            if key in self.outcomes or key not in self.intents:
                raise ValueError("unexpected dispatch outcome")
            self.outcomes[key] = payload
            intent = self.intents[key]
            if payload["disposition"] == "not_sent":
                self.attempts[intent["kind"]] -= 1
            if payload["cost_usd"] is not None:
                self.held -= amount(intent["reservation_usd"])
                self.reconciled += amount(payload["cost_usd"])
            self.unsafe |= payload.get("out_of_envelope", False)

    def remaining(self):
        return amount(self.limits["max_cost_usd"]) - self.reconciled - self.held if "max_cost_usd" in self.limits else None

    def check_time(self, deadline=None):
        effective = min((value for value in (deadline, self.deadline) if value is not None), default=None)
        if effective is not None and perf_counter() >= effective:
            raise CampaignStop("campaign_deadline" if effective == self.deadline else "runner_instance_deadline", "runner deadline expired")
        return effective

    def reserve(self, kind, provider, payload, counted_input_tokens=None):
        if self.unsafe:
            raise CampaignStop("campaign_exposure_unknown", "observed billing data exceeded the configured envelope")
        cap = self.limits[f"max_{kind}_attempts"]
        if self.attempts[kind] >= cap:
            raise CampaignStop("campaign_attempt_limit", f"campaign {kind} limit exhausted")
        key = (provider, payload["model"], kind)
        if key not in self.prices:
            raise CampaignStop("campaign_pricing_unavailable", "a documented billing envelope is required")
        profile = self.prices[key]
        input_cap, output_cap = profile["input_cap"], None
        if kind == "embedding" and profile["use_reference_tokens"]:
            if type(counted_input_tokens) is not int or not 0 < counted_input_tokens <= input_cap:
                raise CampaignStop("campaign_pricing_unavailable", "embedding input exceeds the documented billing envelope")
            input_cap = counted_input_tokens
        rate = amount(profile["input_rate"])
        reservation = input_cap * rate
        if kind == "generation":
            band = profile.get("long_context", {})
            rate = max(rate, amount(profile["cached_input_rate"]), amount(profile["cache_write_rate"]),
                       *(amount(v) for k, v in band.items() if k.endswith("_rate") and k != "output_rate"))
            output_cap = profile["output_cap"]
            requested_cap = payload.get("max_output_tokens", payload.get("max_tokens"))
            if profile["request_caps_billed_output"] and type(requested_cap) is int and requested_cap > 0:
                output_cap = min(output_cap, requested_cap)
            reservation = input_cap * rate + output_cap * max(amount(profile["output_rate"]), amount(band.get("output_rate", "0")))
        reservation /= MILLION
        if self.remaining() is None or reservation > self.remaining():
            raise CampaignStop("campaign_cost_limit", "remaining budget cannot cover the required reservation")
        return str(reservation), input_cap, output_cap

    def outcome(self, call_id, *, disposition, usage, reported_model, status):
        intent = self.intents[call_id]
        profile = self.prices[intent["provider"], intent["requested_model"], intent["kind"]]
        reconciled = Decimal(0) if disposition == "not_sent" else None
        unsafe = False
        if disposition == "response_received":
            try:
                inputs = token(usage, "input_tokens")
                output = token(usage, "output_tokens")
                if output is not None and intent["kind"] == "generation" and not profile["reasoning_in_output"]:
                    reasoning = token(usage, "reasoning_tokens")
                    output = None if reasoning is None else output + reasoning
                estimate = cost(profile, usage)
                unsafe = (reported_model is not None and reported_model not in {profile["model"], *profile["reported_models"]}
                          or inputs is not None and inputs > intent["input_cap"]
                          or output is not None and intent["output_cap"] is not None and output > intent["output_cap"]
                          or estimate is not None and estimate > amount(intent["reservation_usd"]))
                if not unsafe:
                    reconciled = estimate
            except ValueError:
                unsafe = True
        return {"call_id": call_id, "disposition": disposition, "usage": usage, "reported_model": reported_model,
                "status": status, "cost_usd": None if reconciled is None else str(reconciled), "out_of_envelope": unsafe}


class Observer:
    def __init__(self, journal, ledger, run, *, live):
        self.journal, self.ledger, self.run, self.live = journal, ledger, run, live
        self.calls = 0
        self.parents = {}
        self.active_tool = None
        seconds = ledger.limits.get("instance_timeout_seconds")
        self.instance_deadline = None if seconds is None else perf_counter() + seconds

    def emit(self, *args, **kwargs):
        return self.journal.emit(*args, **kwargs)

    def open(self, kind, provider, call, payload, *, simulated=False, blocked=False):
        self.calls += 1
        call_id = fingerprint([self.run["run_id"], self.journal.attempt_id, self.calls])
        phase = call.get("phase") or ("generation" if kind == "generation" else "embedding")
        parent = self.parents.get(("cell", call.get("cell_id"))) or self.active_tool
        raw_size = len(canonical(payload))
        system = [message for message in call.get("messages", ()) if message.get("role") == "system"]
        event_id = self.emit(f"{kind}_request", {"request": payload, "provider": provider, "requested_model": payload.get("model"),
                             "native_estimate": call.get("estimated_input_tokens"), "request_bytes": raw_size,
                             "system_messages_sha256": fingerprint(system) if system else None,
                             "doc_id": call.get("doc_id"), "dimensions": call.get("dimensions"),
                             "analytical_input_estimate": (raw_size + 3) // 4 if kind == "generation" else call.get("counted_input_tokens")},
                             phase=phase, status="blocked" if blocked else "simulated" if simulated else "prepared", call_id=call_id,
                             parent=parent, sources=call.get("source_references", ()))
        call["observation_id"] = call_id
        self.parents[call_id] = event_id
        if call.get("call_id") is not None:
            self.parents["native_call", call["call_id"]] = event_id
        if call.get("round") is not None:
            self.parents["round", call["round"]] = event_id
        return call_id

    def admit(self, kind, provider, call, payload, *, deadline=None):
        if not self.live:
            raise CampaignStop("dispatch_in_simulation", "the simulated campaign cannot dispatch requests")
        call_id = call["observation_id"]
        phase = call.get("phase") or "generation"
        timeout = self.ledger.limits["request_timeout_seconds"]
        try:
            self.ledger.check_time(self.instance_deadline)
            effective = min(value for value in (self.ledger.deadline, self.instance_deadline, deadline, perf_counter() + timeout) if value is not None)
            reservation, input_cap, output_cap = self.ledger.reserve(kind, provider, payload, call.get("counted_input_tokens"))
        except CampaignStop as error:
            call.update(status=error.status, error={"message": str(error)})
            self.emit("dispatch_blocked", {"reason": str(error)}, status=error.status, phase=phase, call_id=call_id, parent=self.parents[call_id])
            raise
        intent = {"call_id": call_id, "kind": kind, "provider": provider, "requested_model": payload["model"],
                  "reservation_usd": reservation, "input_cap": input_cap, "output_cap": output_cap,
                  "deadline_remaining_seconds": max(0, effective - perf_counter())}
        self.emit("dispatch_intended", intent, status="dispatch_intended", phase=phase, call_id=call_id, parent=self.parents[call_id])
        self.ledger.replay("dispatch_intended", intent)
        if perf_counter() >= effective:
            self.finish(call, disposition="not_sent", status="request_timeout")
            self.ledger.check_time(self.instance_deadline)
            return None
        return effective

    def finish(self, call, *, disposition, status, usage=None, reported_model=None, response=None):
        call_id = call["observation_id"]
        outcome = self.ledger.outcome(call_id, disposition=disposition, usage=usage, reported_model=reported_model, status=status)
        outcome["response"] = response
        self.emit("dispatch_outcome", outcome, phase=call.get("phase") or "generation", status=disposition, call_id=call_id,
                  parent=self.parents[call_id], duration=call.get("latency_seconds"))
        self.ledger.replay("dispatch_outcome", outcome)

    def result(self, kind, call):
        call_id = call.get("observation_id")
        if call_id is not None:
            details = {k: v for k, v in call.items() if k not in {"messages", "request"}}
            self.emit(f"{kind}_response", details, phase=call.get("phase"), status=call.get("status"), call_id=call_id,
                      parent=self.parents[call_id], duration=call.get("latency_seconds"))


def summarize_resources(attempts, ledger):
    groups = defaultdict(list)
    attempt_rows = []
    for run, events in attempts:
        local = []
        requests = {event["call_id"]: (event, data) for event, data in events if event["event_type"] in {"generation_request", "embedding_request"}}
        for call_id, (event, data) in requests.items():
            intent = ledger.intents.get(call_id)
            result = ledger.outcomes.get(call_id)
            key = (run["dataset"], run["configuration_id"], data["provider"], data["requested_model"], event["phase"])
            item = (event, data, intent, result)
            groups[key].append(item)
            local.append(item)
        attempt_rows.append((run, events, local))

    def summarize(items):
        delivery = [result for _, _, intent, result in items if intent and (not result or result["disposition"] != "not_sent")]
        values = {name: [result["usage"].get(name) if result and result["usage"] else None for result in delivery]
                  for name in USAGE_FIELDS}
        return {"logical_calls": len(items), "simulated_calls": sum(event["status"] == "simulated" for event, *_ in items),
                "observed_attempts": sum(result is not None and result["disposition"] != "not_sent" for _, _, _, result in items),
                "unresolved_intentions": sum(intent is not None and result is None for _, _, intent, result in items),
                "delivery_unknown": sum(result is not None and result["disposition"] == "delivery_unknown" for _, _, _, result in items),
                "usage": {name: {"known_subtotal": sum(v for v in column if type(v) is int),
                                 "complete": bool(column) and all(type(v) is int for v in column)} for name, column in values.items()},
                "cost_complete": all(not intent or (result and result["cost_usd"] is not None) for _, _, intent, result in items),
                "estimated_cost_usd": str(sum((amount(result["cost_usd"]) for _, _, _, result in items
                                                if result and result["cost_usd"] is not None), Decimal(0))),
                "retained_reservations_usd": str(sum((amount(intent["reservation_usd"]) for _, _, intent, result in items
                                                     if intent and (not result or result["cost_usd"] is None)), Decimal(0)))}

    def kind(items, name):
        return summarize([item for item in items if item[0]["event_type"] == f"{name}_request"])

    totals = [item for rows in groups.values() for item in rows]
    return {"totals": summarize(totals),
            "generation": kind(totals, "generation"), "embedding": kind(totals, "embedding"),
            "embedding_cache_events": dict(Counter(event["status"] for _, events, _ in attempt_rows
                                                   for event, _ in events if event["event_type"] == "embedding_index_document")),
            "by_attempt": [{"run_id": run["run_id"], "attempt_id": events[0][0]["attempt_id"],
                            "elapsed_observed_seconds": events[-1][0]["relative_time_seconds"],
                            "generation": kind(items, "generation"), "embedding": kind(items, "embedding")}
                           for run, events, items in attempt_rows if events],
            "by_phase": [{**dict(zip(("dataset", "configuration_id", "provider", "model", "phase"), key)), **summarize(items)}
                         for key, items in groups.items()],
            "remaining_budget_usd": None if ledger.remaining() is None else str(ledger.remaining()), "unsafe_exposure": ledger.unsafe}
