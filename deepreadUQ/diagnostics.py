"""Per-trajectory evidence, resource and conditional uncertainty reports."""

from decimal import Decimal

from .artifacts import load
from .sampling import build_sample_graphs
from .table_graph import ROW_KEYS
from .uncertainty import shannon


def costs(resources, prefix):
    attempts = [attempt for attempt in resources["by_attempt"]
                if attempt["run_id"] == prefix or attempt["run_id"].startswith(prefix + ".")]
    result = {}
    for kind in ("generation", "embedding"):
        profiles = [attempt[kind] for attempt in attempts]
        result[kind] = {"estimated_cost_usd": str(sum((Decimal(item["estimated_cost_usd"]) for item in profiles), Decimal(0))),
                        "retained_reservations_usd": str(sum((Decimal(item["retained_reservations_usd"]) for item in profiles), Decimal(0))),
                        "provider_attempts": sum(item["observed_attempts"] for item in profiles),
                        "cost_complete": all(item["cost_complete"] for item in profiles)}
    result["estimated_total_usd"] = str(sum(Decimal(item["estimated_cost_usd"]) for item in result.values()))
    return result


def trajectory_report(path, record, trajectories, generations, resources):
    groups, _, _ = build_sample_graphs(path, record, trajectories, generations)
    reports = []
    for i in range(1, trajectories + 1):
        location = path / "trajectories" / str(i)
        trace = load(location / "trace.json")
        samples = []
        for j in range(1, generations + 1):
            sample = load(location / f"sample-{j}.json")
            rows = None if sample["prediction"] is None else sample["prediction"]["rows"]
            samples.append({"generation_id": j, "status": sample["status"], "records": None if rows is None else [
                {key: row[key] for key in ROW_KEYS[record["task"]]} for row in rows]})
        uncertainty = {}
        for mode, grid in groups.items():
            summary = shannon([[graph["signature"] for graph in grid[i - 1]]])
            uncertainty[mode] = {"conditional_graph_entropy_bits": summary["u_gen"], "classes": summary["classes"],
                                 "samples": summary["samples"]}
        reports.append({"trajectory_id": i, "termination": trace["termination"], "termination_detail": trace.get("termination_detail"),
                        "policy_calls": trace["policy_calls"], "tool_actions": trace["actions"], "coverage": trace.get("coverage", {}),
                        "evidence_references": trace.get("evidence_references", []),
                        "documentary_incompleteness_risk": trace.get("documentary_incompleteness_risk"),
                        "stop_reviews": [event for event in trace.get("events", []) if event["kind"] == "stop_review"],
                        "kg_records_in_finalization": trace.get("kg_records_in_finalization", 0), "samples": samples,
                        "resources": costs(resources, f"{path.name}.t{i}"), "uncertainty": uncertainty})
    return {"instance_id": path.name, "shared_index_resources": costs(resources, f"{path.name}.index"), "trajectories": reports}

def checkpoint_timeline(location, record, generations, evaluation_config):
    """Join checkpoint artifacts, policy inputs and posthoc final outcomes."""
    import json

    from evaluation.aoe import DETERMINISTIC, evaluate
    from .pilot_analysis import received_text
    from .table_graph import normalize_prediction

    trace = load(location / "trace.json")
    quality = []
    for j in range(1, generations + 1):
        sample = load(location / f"sample-{j}.json")
        scores = {}
        for mode in ("raw", "normalized"):
            prediction = sample["prediction"]
            if mode == "normalized" and prediction is not None:
                prediction = normalize_prediction(prediction, record["task"], query=record["query"])
            metrics, _, _ = evaluate(record, prediction or {"rows": []}, f"checkpoint-final-{j}",
                                     evaluation_config, DETERMINISTIC)
            scores[mode] = {"row_f1": metrics["rows"]["f1"], "cell_f1": metrics["fixed_slot_cells"]["lower"]["f1"]}
        quality.append({"generation_id": j, "status": sample["status"], "scores": scores})
    checkpoints = trace.get("checkpoints", [])
    calls, events = trace.get("calls", []), trace["events"]
    final_evidence = received_text({"steps": [event for event in events
                                               if event["kind"] == "observation" and event["result"]["ok"]]})
    rows = []
    for index, current in enumerate(checkpoints):
        directory = location / "checkpoints" / str(current["checkpoint_id"])
        next_checkpoint = checkpoints[index + 1] if index + 1 < len(checkpoints) else None
        before = received_text(load(directory / "state.json"))
        if next_checkpoint:
            following = location / "checkpoints" / str(next_checkpoint["checkpoint_id"])
            after = received_text(load(following / "state.json"))
        else:
            after = final_evidence
        first = current["policy_calls_before_feedback"]
        last = next_checkpoint["policy_calls_before_feedback"] if next_checkpoint else len(calls)
        feedback = []
        for position, call in enumerate(calls[first:last], first + 1):
            payload = json.loads(call["messages"][-1]["content"]).get("checkpoint_feedback")
            feedback.append({"policy_call": position, "observation_id": call.get("observation_id"),
                             "status": call["status"], "provider_attempts": call.get("api_attempts", 0),
                             "simulated": call.get("simulated", False), "feedback": payload})
        interval = events[current["event_offset"]:next_checkpoint["event_offset"] if next_checkpoint else len(events)]
        change = None
        if next_checkpoint:
            prior_cells = {(cell["record_id"], cell["column"]): cell for cell in current["cells"]}
            later_cells = {(cell["record_id"], cell["column"]): cell for cell in next_checkpoint["cells"]}

            def difference(left, right):
                return {key: right[key] - left[key] if left[key] is not None and right[key] is not None else None
                        for key in ("entropy_bits", "entropy", "rarity")}

            change = {"next_checkpoint_id": next_checkpoint["checkpoint_id"],
                      "usable_generations": [current["valid_samples"], next_checkpoint["valid_samples"]],
                      "graph_delta": difference(current["graph"], next_checkpoint["graph"]),
                      "cell_deltas": [{"record_id": key[0], "column": key[1],
                                       **difference(prior_cells[key], later_cells[key])}
                                      for key in sorted(prior_cells.keys() & later_cells.keys())]}
        rows.append({"checkpoint_id": current["checkpoint_id"], "round": current["round"],
                     "state": (directory / "state.json").relative_to(location).as_posix(),
                     "evidence": (directory / "observed_evidence.json").relative_to(location).as_posix(),
                     "provisional_graphs": [file.relative_to(location).as_posix()
                                            for file in sorted(directory.glob("sample-*.graph.json"))],
                     "local_diagnostic": current, "policy_feedback": feedback,
                     "subsequent_actions": [e for e in interval if e["kind"] in {"plan","stop_review","observation",
                                                                               "tool_error","unaccepted_observation"}],
                     "new_evidence": [{"coordinate": list(ref), "text": after[ref]} for ref in sorted(after.keys() - before.keys())],
                     "change_to_next_checkpoint": change})
    return {"trajectory_id": trace["trajectory_id"], "termination": trace["termination"], "checkpoints": rows,
            "final_extraction_quality": quality}
