"""Index verified execution events and normalize the observable call ledger."""

from difflib import unified_diff
from decimal import Decimal
from hashlib import sha256

from evaluation.common import canonical, digest_bytes, fingerprint, strict_json
from .storage import checked, inside

TOKEN_FIELDS = ("input_tokens", "output_tokens", "total_tokens", "cached_tokens", "cache_write_tokens",
                "reasoning_tokens")
EVENT_PREVIEWS = {
    "inference_input": (),
    "document_index": ("nodes", "sources", "directory"),
    "retrieval_request": ("round", "tool", "args", "tool_call_id"),
    "retrieval_result": ("round", "tool", "ok"),
    "document_read": ("round", "tool", "ok"),
    "memory_plan": ("chunks",),
    "memory_update": ("chunk_id", "chunk", "status", "reference_tokens", "memory_capacity"),
    "root_iteration": ("iteration",),
    "repl_cell_start": ("cell", "root_iteration"),
    "repl_execution": ("cell", "root_iteration", "discarded_characters", "status", "final_submission"),
    "embedding_index_document": ("cache", "doc_id", "coordinates", "counted_input_tokens"),
    "termination": ("extraction_status", "error"),
    "dispatch_blocked": ("reason",),
}


def references(result):
    for row in result.get("results", [result]):
        ref = row.get("ref", {})
        if ref and "doc_id" in ref and "node_id" in ref:
            yield {"doc_id": str(ref["doc_id"]), "node_id": str(ref["node_id"]),
                   "paragraph_indexes": ref.get("paragraph_indexes", []),
                   "score": row.get("score"), "title": row.get("title")}


def request_text(request):
    for entry in request.get("messages", request.get("input", [])):
        if not isinstance(entry, dict):
            continue
        if entry.get("role") == "tool" or entry.get("type") == "function_call_output":
            possible = entry.get("output", entry.get("content"))
            if isinstance(possible, str):
                try:
                    value = strict_json(possible)
                except (ValueError, TypeError):
                    continue
                if isinstance(value, dict):
                    yield from references(value.get("result", value))


def read_trajectory(inputs, run_id, attempt_id, path, *, partial=False):
    """Keep compact events and one decoded payload in memory at a time."""
    events, calls, seen = [], {}, set()
    previous = None
    prepared = None
    serialized = None
    torn = False
    journal_hash = sha256()
    journal = inside(inputs.roots["experiment"], path)
    if journal.exists():
        target = inputs.reference("experiment", path)
        with journal.open("rb") as stream:
            for sequence, line in enumerate(stream, 1):
                journal_hash.update(line)
                if not line.endswith(b"\n"):
                    if not partial or prepared is not None:
                        raise ValueError(f"incomplete journal tail: {run_id}/{attempt_id}")
                    torn = True
                    break
                event = strict_json(line)
                digest = event.pop("sha256")
                identifier = fingerprint([run_id, attempt_id, sequence])
                if (event["schema_version"] != "event-v1" or event["event_id"] != identifier
                        or event["run_id"] != run_id or event["attempt_id"] != attempt_id
                        or event["sequence_number"] != sequence or event["previous_sha256"] != previous
                        or fingerprint(event) != digest or prepared is not None):
                    raise ValueError(f"journal hash chain mismatch: {run_id}/{attempt_id}")
                parent = event.get("parent_event_id")
                if parent is not None and parent not in seen:
                    raise ValueError(f"journal parent is unavailable: {identifier}")
                seen.add(identifier)
                previous = digest
                reference = event["payload_reference"]
                payload = {}
                if reference is not None:
                    payload, _ = inputs.json("experiment", f"payloads/sha256/{checked(reference)}.json",
                                             reference, content="payload")
                    if not isinstance(payload, dict):
                        raise ValueError(f"unexpected event payload: {identifier}")
                event_type = event["event_type"]
                preview = {k: payload[k] for k in EVENT_PREVIEWS.get(event_type, ()) if k in payload}
                if event_type in {"retrieval_result", "document_read"} and isinstance(payload.get("result"), dict):
                    preview["coordinates"] = list(references(payload["result"]))
                if event_type == "memory_plan" and isinstance(payload.get("serialized_context"), str):
                    serialized = payload["serialized_context"].encode("utf-8")
                if event_type == "memory_update":
                    before, after = payload.get("memory_before"), payload.get("accepted_memory")
                    preview.update(memory_before=before, accepted_memory=after)
                    if isinstance(before, str) and isinstance(after, str):
                        preview["memory_diff"] = "\n".join(unified_diff(before.splitlines(), after.splitlines(),
                                                                        "Previous", "Accepted", lineterm=""))
                    chunk = preview.get("chunk", {})
                    start, end = chunk.get("byte_start"), chunk.get("byte_end")
                    if serialized is not None and type(start) is int and type(end) is int and 0 <= start <= end <= len(serialized):
                        preview["chunk_text"] = serialized[start:end].decode("utf-8")
                call_id = event.get("call_id")
                if event_type in {"generation_request", "embedding_request"}:
                    if not call_id or call_id in calls:
                        raise ValueError("invalid or duplicate request identifier")
                    calls[call_id] = {"call_id": call_id, "kind": event_type.split("_")[0], "phase": event["phase"],
                                      "simulated": event["status"] == "simulated", "request_event": identifier,
                                      **{k: payload.get(k) for k in ("provider", "requested_model",
                                                                    "request_bytes", "analytical_input_estimate")}}
                    preview = {**calls[call_id]}
                    if event_type == "generation_request" and isinstance(payload.get("request"), dict):
                        preview["included_coordinates"] = list(request_text(payload["request"]))
                elif event_type in {"generation_response", "embedding_response", "dispatch_intended", "dispatch_outcome", "dispatch_blocked"}:
                    if call_id not in calls:
                        raise ValueError(f"call event without a request: {identifier}")
                    call = calls[call_id]
                    if event_type.endswith("_response"):
                        if "response_event" in call:
                            raise ValueError("duplicate logical response")
                        call.update(response_event=identifier, status=event["status"], latency_seconds=event["duration_seconds"],
                                    reported_model=payload.get("reported_model", payload.get("model")))
                    else:
                        name = event_type.removeprefix("dispatch_")
                        if f"{name}_event" in call or name == "outcome" and "intended_event" not in call:
                            raise ValueError("invalid dispatch lifecycle")
                        call[f"{name}_event"] = identifier
                        fields = ("reservation_usd", "input_cap", "output_cap") if name == "intended" else (
                            "disposition", "usage", "cost_usd", "reported_model", "out_of_envelope", "status") if name == "outcome" else ("reason",)
                        call[name] = {k: payload[k] for k in fields if k in payload}
                        if name == "outcome":
                            call["latency_seconds"] = event["duration_seconds"]
                if event_type == "prediction_prepared":
                    prepared = digest_bytes(canonical(payload) + b"\n")
                events.append({**event, "sha256": digest, "preview": preview})
        if journal_hash.hexdigest() != target:
            raise ValueError("journal changed during analysis")
    state = "delivery_unknown" if any(unknown(c) for c in calls.values()) else "interrupted"
    return {"events": events, "calls": list(calls.values()), "prepared": prepared, "state": state,
            "journal_head": previous, "torn_tail": torn}


def unknown(call):
    return "intended" in call and (
        "outcome" not in call or call["outcome"].get("disposition") == "delivery_unknown")


def call_totals(calls):
    observed = [c for c in calls if c.get("outcome") and c["outcome"].get("disposition") != "not_sent"]
    liable = [c for c in calls if "intended" in c and c.get("outcome", {}).get("disposition") != "not_sent"]
    exposure = [c for c in calls if "intended" in c]
    usage = {}
    for field in TOKEN_FIELDS:
        known = [v for c in liable if type(v := (c.get("outcome", {}).get("usage") or {}).get(field)) is int]
        usage[field] = {"subtotal": sum(known) if known else None, "recorded": len(known), "eligible": len(liable),
                        "complete": bool(liable) and len(known) == len(liable)}
    accounted = [c for c in exposure if c.get("outcome", {}).get("cost_usd") is not None]
    known_cost = sum((Decimal(c["outcome"]["cost_usd"]) for c in accounted), Decimal(0))
    reserved = sum((Decimal(c["intended"].get("reservation_usd", "0")) for c in exposure if c not in accounted), Decimal(0))
    return {"logical_calls": len(calls), "simulated_calls": sum(c["simulated"] for c in calls),
            "observed_attempts": len(observed), "unresolved": sum("outcome" not in c for c in exposure),
            "unknown_delivery": sum(unknown(c) for c in calls), "blocked": sum("blocked" in c for c in calls),
            "known_cost_usd": str(known_cost), "retained_usd": str(reserved),
            "cost_complete": len(accounted) == len(exposure), "usage": usage}


def resources(calls):
    phases = {}
    for call in calls:
        key = (call["kind"], call["phase"])
        phases.setdefault(key, []).append(call)
    return {"total": call_totals(calls), **{kind: call_totals([c for c in calls if c["kind"] == kind])
            for kind in ("generation", "embedding")},
            "phases": [{"kind": kind, "phase": phase, **call_totals(items)} for (kind, phase), items in phases.items()]}
