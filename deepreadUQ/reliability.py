"""Versioned runtime recovery, durable observed prefixes and structural diagnostics."""

from collections import defaultdict

from evaluation.common import canonical, fingerprint, strict_json
from experiments.persistence import save
from .table_graph import ROW_KEYS
from aoe_sampling import OFFICIAL_NUMERIC
from evaluation.cells import scalar


VERSION = "reliability-v1"


def enabled(config):
    return config.get("runtime_protocol", "legacy") == VERSION


def error_category(call):
    error = call.get("error") or {}
    if not isinstance(error, dict):
        return "technical"
    message = str(error.get("message", "")).casefold()
    if call.get("status") in {"request_timeout", "embedding_request_timeout"}:
        return "temporary"
    if call.get("status") == "refused" or error.get("refusals"):
        return "provider_block"
    if error.get("http_status") == 400:
        if error.get("code") in {"invalid_prompt", "invalid_response"} and any(
                word in message for word in ("blocked", "flagged", "usage policy")):
            return "provider_block"
        return "bad_request"
    if error.get("http_status") in {401, 403}:
        return "authorization"
    if error.get("reason") == "max_output_tokens":
        return "output_limit"
    if error.get("http_status") in {408, 429, 500, 502, 503, 504, 520}:
        return "temporary"
    return "technical"


def can_retry(sample, store):
    if sample.get("prediction") is not None:
        return False
    calls = sample.get("calls") or []
    if not calls:
        return False
    call = calls[-1]
    if sample.get("status") in {"delivery_unknown", "interrupted"}:
        return False
    outcome = store.ledger.outcomes.get(call.get("observation_id"))
    if store.manifest["live"] and (not outcome or outcome.get("cost_usd") is None):
        return False
    if error_category(call) in {"provider_block", "bad_request", "authorization"}:
        return False
    return (sample["status"] in {"invalid_json", "invalid_schema"}
            or error_category(call) in {"temporary", "output_limit"})


def termination_kind(reason):
    if reason == "stop":
        return "natural"
    if "budget" in reason or reason in {"max_rounds_reached", "finalization_budget_reserved"}:
        return "budget"
    return "technical"


def snapshot_writer(location, observer, config):
    """Journal before publishing so a crash between the writes is recoverable."""
    previous = None

    def persist(state):
        nonlocal previous
        remaining = observer.ledger.remaining()
        body = {"version": VERSION, **state, "previous_sha256": previous,
                "remaining_cost_usd": None if remaining is None else str(remaining)}
        digest = fingerprint(body)
        envelope = {**body, "sha256": digest}
        observer.emit("runtime_snapshot", envelope, phase="exploration")
        number = sum(e["kind"] == "observation" for e in state["events"])
        save(location / "snapshots" / f"{number:04d}.json", envelope, immutable=True)
        previous = digest
    return persist


def recorded_calls(store, operation):
    """Recover receipts even if a crash preceded the parsed response event."""
    events = store.operation_events(operation)
    parsed = {p["observation_id"]: p for e, p in events
              if e["event_type"] == "generation_response" and p.get("observation_id")}
    calls = []
    for event, request in events:
        if event["event_type"] != "generation_request":
            continue
        key = event["call_id"]
        if key in parsed:
            calls.append(parsed[key])
            continue
        outcome = store.ledger.outcomes.get(key)
        if outcome is None:
            continue
        response = outcome.get("response") or {}
        status = response.get("status", outcome["status"])
        content = [part for item in response.get("output", []) if item.get("type") == "message"
                   for part in item.get("content", [])]
        refusals = [p for p in content if p.get("type") == "refusal"]
        if refusals:
            status = "refused"
        if outcome["disposition"] == "delivery_unknown":
            status = "delivery_unknown"
        error = response if status == "provider_error" else {"refusals": refusals} if refusals else None
        calls.append({"observation_id": key, "status": status, "response_status": status,
                      "raw_response": "".join(p.get("text", "") for p in content if p.get("type") == "output_text"),
                      "usage": outcome.get("usage"), "error": error, "api_attempts": 1})
    return calls


def restore_prefix(store, operation):
    """Rebuild only recorded observations, never re-execute a tool or policy call."""
    events = store.operation_events(operation)
    snapshots = [p for e, p in events if e["event_type"] == "runtime_snapshot"]
    if not snapshots:
        return None
    previous = None
    for snapshot in snapshots:
        body = {k: v for k, v in snapshot.items() if k != "sha256"}
        if fingerprint(body) != snapshot["sha256"] or snapshot["previous_sha256"] != previous:
            raise ValueError("runtime snapshot integrity failure")
        previous = snapshot["sha256"]
    state = dict(snapshots[-1])
    state["events"] = [p for e, p in events if e["event_type"] == "trajectory_event"]
    state["calls"] = recorded_calls(store, operation)
    state["actions"] = sum(e["kind"] == "action_intended" for e in state["events"])
    state["policy_calls"] = sum(e["event_type"] == "generation_request" for e, _ in events)
    from types import SimpleNamespace
    from .features import Evidence
    index = SimpleNamespace(nodes_by_doc={doc: {"root": {"paragraphs": [None] * v["total_paragraphs"]}}
                                         for doc, v in state["coverage"].items()})
    evidence = Evidence(index, state["directory"]["sources"], {})
    for event in state["events"]:
        if event["kind"] == "observation":
            evidence.observe(event["action"], event["result"])
    state.update(coverage=evidence.coverage(), evidence_references=evidence.evidence_references(),
                 exploration_resources=evidence.resources())
    return state


def integrity(prediction, task):
    """Describe anomalies without filtering, merging or rewriting the prediction."""
    rows = prediction["rows"] if prediction is not None else []
    keys = ROW_KEYS[task]
    exact, groups = {}, defaultdict(list)
    duplicates, missing, types, numbers = [], [], [], []
    for i, row in enumerate(rows):
        encoded = canonical(row)
        if encoded in exact:
            duplicates.append({"row": i, "duplicate_of": exact[encoded]})
        else:
            exact[encoded] = i
        absent = [key for key in keys if row.get(key) is None or row.get(key) == ""]
        if absent:
            missing.append({"row": i, "keys": absent})
        groups[canonical([row.get(k) for k in keys])].append(i)
        for column, value in row.items():
            if isinstance(value, dict) or isinstance(value, list) and any(isinstance(v, (dict, list)) for v in value):
                types.append({"row": i, "column": column, "type": type(value).__name__})
            if column in OFFICIAL_NUMERIC[task]:
                parsed = scalar(value) if isinstance(value, (str, int, float)) and not isinstance(value, bool) else None
                numbers.append({"row": i, "column": column, "literal_scalar": parsed is not None,
                                "unit": parsed[1] if parsed else None,
                                "interpretation": "declared literal unit; context equivalence requires evaluation"})
    conflicts = []
    for indices in groups.values():
        if len({canonical(rows[i]) for i in indices}) > 1:
            columns = sorted({c for i in indices for c in rows[i]})
            differing = [c for c in columns if len({canonical(rows[i].get(c)) for i in indices}) > 1]
            conflicts.append({"rows": indices, "differing_columns": differing,
                              "interpretation": "possible distinct settings or conflicting values; manual review"})
    return {"exact_duplicates": duplicates, "missing_keys": missing, "unexpected_value_types": types,
            "repeated_keys_with_different_values": conflicts, "numeric_values": numbers, "content_modified": False}


def selection(directory, trajectories, generations):
    original, fallback = None, None
    for t in range(1, trajectories + 1):
        for n in range(1, generations + 1):
            path = directory / "trajectories" / str(t) / f"sample-{n}.json"
            if not path.is_file():
                continue
            sample = strict_json(path.read_bytes())
            if t == n == 1:
                original = {"trajectory": t, "generation": n, "prediction": sample["prediction"]}
            if fallback is None and sample["prediction"] is not None:
                fallback = {"trajectory": t, "generation": n, "prediction": sample["prediction"]}
    return {"original": original, "fallback": fallback, "rule": "first usable in trajectory-generation order"}
