"""Analyze verified MiniBench experiment and evaluation artifacts offline."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys

from evaluation.common import fingerprint, strict_json
from experiments.persistence import writer_lock
from analysis.breakdowns import column_counts, relation_counts
from analysis.diagnostics import aoe_errors, candidate_terms, issue, lexical, operational, relation_errors, witnesses
from analysis.loader import evaluations, frozen, load_datasets, predictions, trajectories, unique
from analysis.statistics import FILTERS, METRICS, PRIMARY, compute, pack, summarize
from analysis.storage import Inputs, check_output, file_hash, inside, publish, write_json, write_rows

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "configs" / "analysis_v1.json"


def configuration(path):
    defaults = strict_json(DEFAULT.read_bytes())
    config = strict_json(path.read_bytes())
    mutable = {"baseline", "bootstrap_seed", "bootstrap_repetitions", "confidence_level", "minimum_independent_groups"}
    if (config.keys() != defaults.keys() or any(config[k] != defaults[k] for k in defaults.keys() - mutable)
            or config["baseline"] not in {"vcl", "deepread_bm25", "deepread_vector", "deepread_hybrid", "memagent", "rlm"}
            or type(config["bootstrap_seed"]) is not int or config["bootstrap_seed"] < 0
            or type(config["bootstrap_repetitions"]) is not int or not 1 <= config["bootstrap_repetitions"] <= 50_000
            or type(config["minimum_independent_groups"]) is not int or config["minimum_independent_groups"] < 2
            or not 0 < config["confidence_level"] < 1):
        raise ValueError("invalid analysis-config-v1")
    return config


def filters(arguments):
    out = {}
    for arg in arguments:
        key, sep, value = arg.partition("=")
        if not sep or key not in FILTERS or not value:
            raise ValueError(f"unknown statistics filter: {arg}")
        if key in {"minimum_length", "maximum_length", "repetition"}:
            value = int(value)
            if value < 0:
                raise ValueError(f"negative statistics filter: {arg}")
        out[key] = value
    return [out] if out else []


def summary(instances):
    return [{k: v for k, v in item.items() if k not in {"gold", "documents"}}
            | {"source_hashes": [d["sha256"] for d in item["documents"]]} for item in instances]


def valid_raw(item):
    return item and item["native_status"] in {"success", "dry_run"} and item["prediction"] is not None


def compute_aggregates(observations):
    groups = defaultdict(list)
    fields = ("dataset", "split", "protocol", "provider", "model", "experimental_regime", "repetition", "configuration_hash")
    for row in observations:
        groups[tuple(row[k] for k in fields)].append(row)
    result = []
    for key, rows in groups.items():
        end_to_end = {name: summarize([r["metrics"][name] for r in rows if name in r["metrics"]]) for name in METRICS[key[0]]}
        conditional = {name: summarize([r["metrics"][name] for r in rows if r["prediction_valid"] is True and name in r["metrics"]])
                       for name in METRICS[key[0]]}
        result.append({**dict(zip(fields, key, strict=True)), "configuration_id": rows[0]["configuration_id"],
                       "planned": len(rows), "valid": sum(r["prediction_valid"] is True for r in rows),
                       "fully_evaluated": sum(r["evaluation_status"] == "scored" for r in rows),
                       "execution_states": dict(Counter(r["execution_state"] for r in rows)),
                       "available_end_to_end": end_to_end, "available_conditional": conditional})
    return result


def trace_snippets(inputs, trace_index, staged):
    paths = staged / trace_index["trace_path"]
    trace = strict_json(paths.read_bytes())
    for event in trace["events"]:
        kind, phase = event["event_type"], event["phase"]
        fields = {"retrieval_result": ("result",), "document_read": ("result",),
                  "memory_update": ("accepted_memory", "memory_before"),
                  "repl_execution": ("stdout", "stderr"), "final_submission": ("content", "answer"),
                  "memory_final": ("final_memory",)}.get(kind)
        if kind == "generation_response" and phase in {"rlm_subcall", "full_document", "final_generation"}:
            fields = ("raw_response",)
        ref = event["payload_reference"]
        if not fields or not ref:
            continue
        payload, _ = inputs.json("experiment", f"payloads/sha256/{ref}.json", ref)
        for field in fields:
            value = payload.get(field)
            if isinstance(value, str):
                text = value
            elif isinstance(value, (list, dict)):
                text = visible_text(value)
            else:
                continue
            if text:
                yield event["event_id"], f"{kind} / {field}", text


def visible_text(value):
    hidden = {"encrypted_content", "thought_signature", "thoughtsignature", "reasoning", "api_key", "authorization"}
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(visible_text(v) for v in value)
    if isinstance(value, dict):
        if value.get("type") == "reasoning" or value.get("thought") is True:
            return ""
        return "\n".join(visible_text(v) for k, v in value.items() if k.lower() not in hidden)
    return ""


def diagnose(inputs, item, cases, staged):
    texts = []
    for doc in item["documents"]:
        text = inside(inputs.roots["dataset"], doc["path"]).read_text(encoding="utf-8")
        texts.append((doc["sha256"], doc["name"], text))
    results = []
    for case in cases:
        detail, attempt = case["detail"], case["attempts"][:1]
        ids = {e["reference"] for e in case["errors"] if e["unit"] in {"cell", "relation"}}
        cells = [c for c in detail["cells"] if c["cell_id"] in ids]
        relations = [r for r in detail["relations"] if r["relation_id"] in ids]
        terms = candidate_terms(cells, relations)
        if not terms:
            continue
        locations = [("candidate_source", ref, name, text) for ref, name, text in texts]
        if attempt:
            locations.extend(("observable_text", ref, name, text) for ref, name, text in trace_snippets(inputs, attempt[0], staged))
        for value, items in terms.items():
            for kind, ref, name, text in locations:
                for hit in lexical(value, text, limit=2):
                    results.append({"diagnostic_id": fingerprint([case["run"]["run_id"], case["protocol"],
                                                                 sorted(items), kind, ref, name, hit["start"]]),
                                    "run_id": case["run"]["run_id"], "protocol": case["protocol"], "kind": kind,
                                    "reference": ref, "field": name, "items": sorted(items), **hit})
    return results


def case_collections(rows, settings):
    groups = defaultdict(list)
    for row in rows:
        metric, _ = PRIMARY[row["dataset"]]
        counts = row["metrics"].get(metric)
        value = 2 * counts[2] / (counts[0] + counts[1]) if counts and counts[0] + counts[1] else None
        if row["dataset"] == "aoe" and row["protocol"] != settings["primary_aoe_protocol"]:
            continue
        group = (row["dataset"], row["split"], row["provider"], row["model"], row["experimental_regime"], row["repetition"])
        groups[group].append((row, value))
    result = []
    for key, observations in groups.items():
        kinds = defaultdict(list)
        members = defaultdict(list)
        for row, value in observations:
            members[row["instance_key"]].append((row, value))
            if value is not None:
                kinds["Worst scores"].append((value, row))
            if row["alignment_sensitivity"]:
                kinds["Alignment sensitivity"].append((-row["alignment_sensitivity"], row))
            if row["execution_state"] in {"failed", "interrupted", "delivery_unknown"}:
                kinds["Operational outcomes"].append((0, row))
            if row["latency_seconds"] is not None:
                kinds["Longest observed runs"].append((-row["latency_seconds"], row))
            if row["cost_usd"] is not None and row["cost_complete"]:
                kinds["Highest known costs"].append((-float(row["cost_usd"]), row))
        for pairs in members.values():
            if len(pairs) > 1 and all(v is not None and v <= 0.25 for _, v in pairs):
                kinds["All planned methods at or below 0.25"].extend((v, r) for r, v in pairs)
            perfect = [r for r, v in pairs if v == 1]
            if len(pairs) > 1 and len(perfect) == 1 and all(v is not None for _, v in pairs):
                kinds["Unique perfect scores"].append((-1, perfect[0]))
            baseline = next((v for r, v in pairs if r["configuration_id"] == settings["baseline"]), None)
            if baseline is not None:
                for r, v in pairs:
                    if v is not None and v != baseline:
                        kinds["Largest paired gains" if v > baseline else "Largest paired losses"].append((-abs(v - baseline), r))
        for title, items in kinds.items():
            values = sorted(items, key=lambda x: (x[0], x[1]["run_id"]))
            cutoff = values[min(9, len(values) - 1)][0]
            result.append({"title": title, "scope": key,
                           "runs": [row["run_id"] for value, row in values if value <= cutoff]})
    return result


def analyze(inputs, stage, settings, custom_filters, partial):
    manifest, manifest_sha, plan, campaign, runs = frozen(inputs)
    instances, snapshots, dataset_desc, vocabulary, gold_refs = load_datasets(inputs, manifest)
    raw, provenance = predictions(inputs, manifest, runs)
    status, _ = inputs.json("experiment", "execution_status.json")
    preflight, _ = inputs.json("experiment", "preflight.json")
    execution, _ = inputs.json("experiment", "execution_summary.json")
    accounting, _ = inputs.json("experiment", "accounting/resource_summary.json")
    if accounting != execution["resources"] or set(preflight["runs"]) != set(runs):
        raise ValueError("execution or resource projections differ from frozen plan")
    by_state = unique(status["runs"], lambda r: r["run_id"])
    if by_state.keys() != runs.keys():
        raise ValueError("status projection differs from frozen plan")

    def stage_trace(index, trace):
        index["trace_path"] = f"traces/{index['run_id']}-{index['attempt_id']}.json"
        write_json(stage / index["trace_path"], {**trace, "run_id": index["run_id"], "attempt_id": index["attempt_id"]})

    attempts, events = trajectories(inputs, runs, raw, stage_trace, partial=partial)
    if not partial and any(
            row["attempts"] != [{"attempt_id": a["attempt_id"], "state": a["execution_state"]} for a in attempts[r]]
            or row["state"] != (attempts[r][0]["execution_state"] if attempts[r] else "planned")
            for r, row in by_state.items()):
        raise ValueError("attempts differ from execution status projection")
    evals, evaluation_meta = evaluations(inputs, manifest, manifest_sha, snapshots, runs, raw, provenance,
                                         instances, gold_refs, partial=partial)
    primary = settings["primary_aoe_protocol"]
    if any(run["dataset"] == "aoe" for run in runs.values()) and primary not in evals and not partial:
        raise ValueError("primary deterministic AOE evaluation is required")
    base_protocol = primary if primary in evals else next(iter(evals))
    cases = defaultdict(list)
    records, all_errors, diagnostics = [], [], []
    for run_id, run in runs.items():
        identity = tuple(run[k] for k in ("dataset", "split", "instance_id"))
        item = instances[identity]
        run_attempts = attempts[run_id]
        first = run_attempts[0] if run_attempts else {}
        state = first.get("execution_state", by_state[run_id]["state"])
        latency = first.get("latency_seconds")
        ledger = first.get("resources", {}).get("total", {})
        for protocol, (scores, details) in evals.items():
            if run["dataset"] == "docred" and protocol != base_protocol:
                continue
            score = scores.get(run_id)
            display_protocol = protocol if run["dataset"] == "aoe" else "docred-v1"
            case_details = details.get(score["assessment_id"], {}) if score else {}
            detail = {k: case_details.get(k, default) for k, default in
                      (("relations", []), ("groups", []), ("cells", []), ("judges", {}))}
            error_scope = score or {"assessment_id": fingerprint([run_id, display_protocol]), "run_id": run_id,
                                    "attempt_id": first.get("attempt_id")}
            if run["dataset"] == "aoe" and score:
                detail["witnesses"] = witnesses(score, detail["groups"], detail["cells"])
                errors = aoe_errors(score, detail["groups"], detail["cells"], detail["witnesses"])
            else:
                errors = relation_errors(error_scope, detail["relations"])
            if state in {"failed", "interrupted", "delivery_unknown"} or score and score.get("prediction_validation_error"):
                native = first.get("native_status") if state == "failed" else state
                category = "invalid_schema" if score and score.get("prediction_validation_error") else operational(native)
                errors.append(issue(error_scope, category, "attempt", first.get("attempt_id"), native_status=native))
            breakdowns = {}
            if run["dataset"] == "aoe" and score:
                breakdowns = {"columns": column_counts(detail["groups"], detail["cells"], detail["witnesses"]),
                              "missing_categories": score.get("missing_categories")}
            elif run["dataset"] == "docred":
                breakdowns = relation_counts(detail["relations"])
            evaluation_status = score["evaluation_status"] if score else "not_evaluated"
            row = {**{k: run[k] for k in ("split", "dataset", "configuration_id", "provider", "model", "experimental_regime",
                                         "repetition", "configuration_hash", "run_id", "sub_model", "embedding_model")},
                   **{k: item[k] for k in ("task", "length_stratum", "sampling_group", "estimated_tokens", "source_component")},
                   "instance_key": item["key"], "protocol": display_protocol, "execution_state": state,
                   "attempt_id": first.get("attempt_id"), "assessment_id": score.get("assessment_id") if score else None,
                   "native_status": first.get("native_status"), "evaluation_status": evaluation_status,
                   "prediction_valid": score.get("prediction_valid") if score else bool(valid_raw(first)) if first else None,
                   "metrics": pack(score) if score else {}, "breakdowns": breakdowns,
                   "error_categories": sorted({e["category"] for e in errors}),
                   "latency_seconds": latency, "cost_usd": ledger.get("known_cost_usd"),
                   "cost_complete": ledger.get("cost_complete", False), "resources": first.get("resources"),
                   "alignment_sensitivity": ((score or {}).get("informative_cells") or {}).get("alignment_sensitivity")}
            if run["dataset"] == "aoe" and score and (counts := (score.get("informative_cells") or {}).get("gold")) is not None:
                item["informative_cells"] = counts
            cases[identity].append({"run": run, "observation": row, "protocol": display_protocol, "score": score,
                                    "detail": detail, "attempts": run_attempts, "errors": errors,
                                    "preflight": preflight["runs"][run_id]})
            all_errors.extend({**e, "instance_key": item["key"], "dataset": run["dataset"], "protocol": display_protocol}
                              for e in errors)
            records.append(row)
    for identity, current in cases.items():
        item = instances[identity]
        for doc in item["documents"]:
            inputs.reference("dataset", doc["path"], doc["sha256"], content="source")
        links = diagnose(inputs, item, current, stage)
        diagnostics.extend(links)
        write_json(stage / f"instances/{item['key']}.json", {"instance": item, "cases": current, "diagnostics": links,
                                                            "vocabulary": vocabulary.get(identity[0])})
    checks = [
        ("Evaluation is filtered or the primary protocol is unavailable",
         primary not in evals and any(r["dataset"] == "aoe" for r in records) or any(m["selection"] for m in evaluation_meta.values())),
        ("Some primary runs remain unstarted or interrupted",
         any(r["execution_state"] not in {"success", "failed"} for r in records)),
        ("Some attempt journals are available only as verified prefixes",
         any(a["torn_tail"] or not a["prediction_ref"] for rows in attempts.values() for a in rows)),
    ]
    notices = [label for label, active in checks if active]
    if notices and not partial:
        raise ValueError("partial report requires --allow-partial: " + notices[0])
    write_rows(stage / "instance_metrics.jsonl", records)
    write_rows(stage / "errors.jsonl", all_errors)
    write_rows(stage / "diagnostic_events.jsonl", diagnostics)
    write_json(stage / "aggregate_metrics.json", compute_aggregates(records))
    write_json(stage / "statistical_results.json", compute(records, settings, custom_filters))
    write_json(stage / "case_collections.json", case_collections(records, settings))
    write_json(stage / "trajectory_index.json", [{"run_id": run_id, "attempts": [
        {k: v for k, v in a.items() if k not in {"prediction", "error", "resources"}} for a in values]}
        for run_id, values in attempts.items()])
    write_json(stage / "dataset.json", {"metadata": dataset_desc, "instances": summary(instances.values())})
    write_json(stage / "resources.json", {"accounting": accounting, "limits": plan["resource_limits"],
                                          "pricing": plan["pricing"], "campaign_elapsed_seconds": execution["elapsed_seconds"],
                                          "pause_reason": execution["pause_reason"]})
    inputs.verify()
    files = {f.relative_to(stage).as_posix(): file_hash(f) for f in sorted(stage.rglob("*")) if f.is_file()}
    code = [Path(__file__), *sorted((ROOT / "analysis").glob("*.py"))]
    metadata = {"schema_version": "analysis-v1", "experiment_id": manifest["experiment_id"], "run_mode": manifest["run_mode"],
                "experiment_manifest_sha256": manifest_sha, "plan_sha256": plan["execution_plan_hash"],
                "dataset_snapshots": manifest["dataset_snapshots"], "provenance": plan["provenance"], "sandbox": plan["sandbox"],
                "cache_policy": manifest["embedding_cache_policy"], "settings": settings, "settings_sha256": fingerprint(settings),
                "statistics_filters": custom_filters, "evaluations": evaluation_meta, "partial_notices": notices,
                "synthetic": manifest["run_mode"] == "dry-run" or any(m["synthetic"] for m in evaluation_meta.values()),
                "counts": {"planned_runs": len(runs), "events": events, "attempts": sum(map(len, attempts.values())),
                           "errors": len(all_errors), "lexical_observations": len(diagnostics)},
                "implementation": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in code},
                "inputs": inputs.references, "derived_artifacts": files}
    identifier = fingerprint(metadata)
    write_json(stage / "analysis_manifest.json", {**metadata, "analysis_id": identifier,
                                                   "input_roots": {k: str(v) for k, v in inputs.roots.items()}})
    return len(runs), events


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, action="append", required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--statistics-filter", action="append", default=[], metavar="FIELD=VALUE")
    args = parser.parse_args(argv)
    try:
        roots = {"experiment": args.experiment, "dataset": args.dataset_root,
                 **{f"evaluation{i}": value for i, value in enumerate(args.evaluation)}}
        source = Inputs(roots)
        check_output(args.output, source.roots)
        with writer_lock(source.roots["experiment"], create=False), publish(args.output) as stage:
            n, events = analyze(source, stage, configuration(args.config), filters(args.statistics_filter), args.allow_partial)
        print(f"Analysis written to {args.output} ({n} planned runs, {events} verified events)")
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, AttributeError) as error:
        print(f"analysis: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
