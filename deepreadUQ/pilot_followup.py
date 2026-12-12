"""Audit archived pilot failures, stratify uncertainty and preflight matched trials."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from experiments.accounting import pricing_table
from experiments.persistence import Journal, save

from .artifacts import load
from .assessment import evaluate_prediction, rank_metrics
from .exploration import parse_decision
from .main_UQ import OUTPUT, ROOT, configuration, data_contract, preflight, select
from .pilot import CONFIG, historical_runs, operational_cost
from .pilot_analysis import ENTROPIES, graph_saturation, resampling, score_fields
from .sampling import build_sample_graphs, final_validity
from .table_graph import normalize_prediction
from .uncertainty import analyze

BUDGET = {"action_budget", "policy_budget"}


def audit_case(run, name, cfg):
    traces, samples, read_errors, http_errors = {}, {}, [], []
    for i in range(1, cfg["trajectories"] + 1):
        folder = run / "instances" / name / "trajectories" / str(i)
        trace = traces[i] = load(folder / "trace.json")
        samples[i] = [load(folder / f"sample-{j}.json") for j in range(1, cfg["generations"] + 1)]
        calls = {call["round"]: call for call in trace["calls"] if call.get("round") is not None}
        for event in trace["events"]:
            if event["kind"] == "invalid_plan" and event["reason"].startswith("invalid READ bounds"):
                turn = event["round"]
                proposal, _ = parse_decision(calls[turn]["raw_response"])
                for action in proposal["actions"]:
                    if action["action"] != "READ":
                        continue
                    bounds = action["args"]
                    start, end = bounds["start_paragraph"], bounds["end_paragraph"]
                    if start < 0 or (end != -1 and end <= start):
                        read_errors.append({"instance": name, "trajectory": i, "round": turn, **bounds,
                                            "type": "negative_start" if start < 0 else "equal" if end == start else "reversed"})
        if (trace.get("termination_detail") or {}) and isinstance(trace["termination_detail"], dict) and trace["termination_detail"].get("http_status") == 400:
            events = Journal(run, f"{name}.t{i}", "a0001").read()
            req = None
            previous = None
            for event, payload in events:
                if event["event_type"] == "generation_request":
                    req = (event, payload)
                elif event["event_type"] == "generation_response":
                    if (payload.get("error") or {}).get("http_status") == 400:
                        source, metadata = req
                        request = metadata["request"]
                        body = json.loads(request["input"][1]["content"])
                        prev_body = json.loads(previous[1]["request"]["input"][1]["content"]) if previous else {}
                        schema = request.get("text", {}).get("format", {})
                        http_errors.append({"instance": name, "trajectory": i, "round": payload["round"],
                            "provider_error": payload["error"], "request_sha256": source["payload_reference"],
                            "bytes": metadata["request_bytes"], "estimated_input": metadata["analytical_input_estimate"],
                            "accepted_locally": payload["input_accepted"], "model": request["model"],
                            "format": schema.get("type"), "schema_same_as_previous_success": bool(previous and
                                request.get("text") == previous[1]["request"].get("text")),
                            "previous_success_payload_sha256": previous[0]["payload_reference"] if previous else None,
                            "appended_history": [{k: entry[k] for k in ("kind","round") if k in entry}
                                for entry in body["history"][len(prev_body.get("history", [])):]],
                            "previous_success_bytes": previous[1]["request_bytes"] if previous else None})
                    elif payload["status"] == "completed":
                        previous = req
    return traces, samples, read_errors, http_errors


def strata(run, manifest, records, output, replicates):
    cfg = manifest["config"]
    findings, reads, http = {}, [], []
    for record in records:
        name = record["record_id"]
        source = run / "instances" / name
        traces, samples, errors, failures = audit_case(run, name, cfg)
        reads.extend(errors)
        http.extend(failures)
        groups, _, _ = build_sample_graphs(source, record, cfg["trajectories"], cfg["generations"])
        findings[name] = {}
        for stratum, reasons in (("stop", {"stop"}), ("budget", BUDGET)):
            ids = [i for i, trace in traces.items() if trace["termination"] in reasons]
            statuses = Counter(final_validity(s, eligible=traces[i]["frozen"]) for i in ids for s in samples[i])
            result = {"trajectory_ids": ids, "budget_reasons": dict(Counter(traces[i]["termination"] for i in ids)),
                      "sample_support": dict(statuses), "attempted_slots": sum(statuses.values()), "representations": {}}
            for mode in ("raw","normalized"):
                grid = [groups[mode][i - 1] for i in ids]
                uq = analyze(grid)
                rows = []
                for i in ids:
                    for sample in samples[i]:
                        pred = sample["prediction"]
                        if pred is not None and mode == "normalized":
                            pred = normalize_prediction(pred, record["task"], query=record["query"])
                        value = evaluate_prediction(record, pred, uq, name, manifest["evaluation_config"], representation=mode)
                        rows.append({**score_fields(value), "error_examples": value["error_examples"]})
                scores = {}
                for scope, selected in (("all_slots", rows), ("schema_usable", [r for r in rows if r["format_valid"]])):
                    scores[scope] = {field: mean(values) if (values := [r[field] for r in selected if r[field] is not None])
                                     else None for field in ("row_f1","cell_f1")}
                projections = {"graph": [uq["graph"]], "row": uq["rows"].values(), "cell": uq["cells"],
                               "edge": uq["edges"].values(), "node": uq["nodes"].values(),
                               "neighborhood": uq["neighborhoods"].values()}
                entropy = {kind: {field: mean(values) if (values := [item[field] for item in values_by_kind if item[field] is not None])
                                  else None for field in ENTROPIES} for kind, values_by_kind in projections.items()}
                detection = {kind: {f: rank_metrics([cell for row in rows if row["format_valid"] for cell in row["error_examples"]
                                                    if cell["category"] == kind], f)
                                    for f in ENTROPIES if f != "beta"} for kind in ("produced_cell","missing_cell","omitted_row")}
                result["representations"][mode] = {"scores": scores, "entropy": entropy,
                    "saturation": graph_saturation(grid, uq["graph"]), "graph_disagreement": uq["graph_disagreement"],
                    "graph_variance": {f: uq["graph"][f] for f in ("v_tot","v_gen","v_exploration")},
                    "error_detection": detection}
                save(output / name / f"{stratum}.{mode}.json",
                     {"uq": uq, "resampling": resampling(grid, replicates, 42)}, immutable=True)
            findings[name][stratum] = result
    return {"by_instance": findings, "invalid_read_actions": reads, "http_400": http}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUTPUT)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=1000)
    args = parser.parse_args()
    roots = {arm: (args.source / f"aoe-scientific-live-{arm.lower()}").resolve()
             for arm in ("DR-BASE", "DR-REPLAY", "DR-UQ", "DR-STOP")}
    output = args.destination.resolve()
    if any(output == p or p in output.parents for p in roots.values()) or args.replicates < 0:
        parser.error("use a separate analysis directory and nonnegative replicates")
    conditions = {}
    for arm in ("DR-UQ", "DR-STOP"):
        run = roots[arm]
        manifest = load(run / "manifest.json")
        records = select(manifest["split"], manifest["instances"])
        if manifest["dataset"] != data_contract(manifest["split"], records):
            raise ValueError("AOE snapshot mismatch")
        conditions[arm] = strata(run, manifest, records, output / arm, args.replicates)
    replay = roots["DR-REPLAY"]
    replay_m = load(replay / "manifest.json")
    for record in records:
        _, _, reads, http = audit_case(replay, record["record_id"], replay_m["config"])
        conditions.setdefault("DR-REPLAY", {"invalid_read_actions": [], "http_400": []})["invalid_read_actions"].extend(reads)
        conditions["DR-REPLAY"]["http_400"].extend(http)
    historical = historical_runs(records)
    preflights = {}
    for arm in ("DR-UQ","DR-STOP","BMS-3","BMS-3-STOP"):
        cfg = configuration(CONFIG, arm)
        envelope = preflight(cfg, records, pricing_table(load(ROOT / cfg["pricing"])))
        estimate = operational_cost(args.source, historical, cfg, envelope)
        preflights[arm] = {"config": cfg, "envelope": envelope, "estimate": estimate}
    save(output / "preflight.json", preflights, immutable=True)
    save(output / "analysis.json", conditions, immutable=True)
    print(output)


if __name__ == "__main__":
    main()
