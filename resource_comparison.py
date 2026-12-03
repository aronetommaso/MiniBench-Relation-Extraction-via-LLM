"""Compare matched MiniBench runs across explicitly labelled resource conditions."""

from collections import Counter, defaultdict
from decimal import Decimal
from html import escape
from pathlib import Path
from statistics import mean, median
from urllib.parse import quote, urlencode
import os

import benchmark
import evaluate
from analysis.loader import unique
from analysis.storage import Inputs
from evaluation.aoe import DETERMINISTIC
from evaluation.common import canonical, digest_bytes, fingerprint, metrics, strict_json
from experiments.accounting import Ledger, pricing_table
from experiments.runner import campaign_deadline, load_frozen, projections, restore


TERMINAL = {"success", "failed"}
BASELINE = "resource_constrained_baseline"
RELAXED = "relaxed_resource_limits"
FAILURES = {
    "embedding_attempt_budget_exceeded", "embedding_input_budget_exceeded", "embedding_input_too_large",
    "memory_limit_exceeded", "max_iterations_reached", "max_rounds_reached", "total_input_budget_exceeded",
    "input_budget_exceeded", "input_too_large", "max_subcalls_reached", "request_timeout", "instance_timeout",
    "cell_timeout", "provider_timeout", "incomplete_max_output_tokens",
}


def register(sub):
    parser = sub.add_parser("compare", help="Compare archived deterministic evaluations, with an offline HTML entry point.")
    for arg in ("baseline", "baseline-evaluation", "relaxed", "relaxed-evaluation", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path)
    parser.add_argument("--relaxed-report", type=Path)
    design = parser.add_mutually_exclusive_group()
    design.add_argument("--embedding-control", action="store_true", help="Use a study campaign as the 64-request/100k control.")
    design.add_argument("--combined", action="store_true", help="Compare the complete matrix for the combined resource study.")
    parser.set_defaults(handler=compare)


def scores(directory, manifest, manifest_sha):
    inputs = Inputs({"evaluation": directory})
    metadata, _ = inputs.json("evaluation", "evaluation_manifest.json")
    if (metadata["experiment_manifest_sha256"] != manifest_sha or metadata["protocol"] != DETERMINISTIC
            or metadata["selection"] or metadata["synthetic"]
            or metadata["config_sha256"] != digest_bytes((benchmark.ROOT / "configs/evaluation_v1.json").read_bytes())
            or {k: v["snapshot_sha256"] for k, v in metadata["datasets"].items()} != manifest["dataset_snapshots"]):
        raise ValueError("the evaluation must be the full primary deterministic evaluation of the selected campaign")
    inputs.reference("evaluation", "instance_scores.jsonl", metadata["derived_artifacts"]["instance_scores.jsonl"])
    return unique((row for _, row in inputs.rows("evaluation", "instance_scores.jsonl")), lambda row: row["run_id"])


def failure(raw, state):
    if state != "failed":
        return None
    status = raw["status"]
    if status == "incomplete":
        incomplete = [call for call in raw.get("calls", []) if call.get("status") == "incomplete"]
        details = incomplete[-1].get("error") if incomplete else raw.get("error")
        if isinstance(details, dict) and details.get("reason") == "max_output_tokens":
            return "incomplete_max_output_tokens"
    return status


def observations(path, evaluation):
    from resource_study import load_campaign
    plan, manifest, sha, runs, raw = load_campaign(path)
    score_rows = scores(evaluation, manifest, sha)
    _, campaign = load_frozen(path)
    ledger = Ledger(plan["resource_limits"], pricing_table(plan["pricing"], live=True),
                    deadline=campaign_deadline(campaign))
    attempts = restore(path, plan, campaign, ledger, repair=False)
    resources = projections(path, plan, campaign, attempts, ledger, write=False)["resources"]["by_attempt"]
    resource_rows = unique(resources, lambda row: (row["run_id"], row["attempt_id"]))
    if score_rows.keys() != runs.keys():
        raise ValueError("evaluation does not cover the planned run matrix")
    for run_id, attempt_id, raw_result, ref in raw:
        run = runs[run_id]
        score = score_rows[run_id]
        primary = attempts.get(run_id, [])
        state = primary[0]["state"] if primary else "planned"
        if score["attempt_id"] != attempt_id or score["raw_reference"] != ref:
            raise ValueError("evaluation refers to a different raw prediction")
        count = (score.get("informative_cells") or {}).get("lower") if run["dataset"] == "aoe" else score.get("relations")
        actual = resource_rows.get((run_id, attempt_id), {})
        per_run = {key: run[key] for key in ("run_id", "configuration_hash", "configuration_id", "dataset", "split", "instance_id",
                                            "repetition", "model", "provider", "sub_model", "embedding_model",
                                            "method_revision", "prompt_version")}
        yield per_run | {"regime": run["experimental_regime"], "experiment_id": manifest["experiment_id"],
                         "effective_configuration": run["effective_configuration"],
                         "valid": score["prediction_valid"] is True, "state": state, "counts": count,
                         "failure": failure(raw_result, state), "latency_seconds": raw_result.get("latency_seconds"),
                         "resources": {k: actual.get(k) for k in ("generation", "embedding")}}


def quality(rows, dataset):
    counts = [row["counts"] for row in rows if row["counts"] and row["counts"]["f1"] is not None]
    if not counts:
        return {"n": 0, "f1": None}
    if dataset == "aoe":
        value = mean(row["f1"] for row in counts)
    else:
        value = metrics(*(sum(row[k] for row in counts) for k in ("gold", "predicted", "credit")))["f1"]
    return {"n": len(counts), "f1": value}


def aggregate(rows, dataset):
    terminal = [row for row in rows if row["state"] in TERMINAL]
    valid = [row for row in terminal if row["valid"]]
    failure_counts = Counter(row["failure"] for row in terminal if row["failure"])
    latencies = [row["latency_seconds"] for row in terminal if row["latency_seconds"] is not None]
    result = {"planned": len(rows), "terminal": len(terminal), "valid": len(valid),
              "completion": len(valid) / len(rows) if rows else None,
              "end_to_end": quality(terminal, dataset), "conditional": quality(valid, dataset),
              "failures": {name: {"count": n, "rate": n / len(terminal), "resource_specific": name in FAILURES}
                           for name, n in sorted(failure_counts.items())},
              "latency": {"n": len(latencies), "median_seconds": median(latencies) if latencies else None}}
    for kind in ("generation", "embedding"):
        found = [row["resources"][kind] for row in rows if row["resources"][kind]]
        result[kind] = {"observed_attempts": sum(row["observed_attempts"] for row in found)}
        for field in ("estimated_cost_usd", "retained_reservations_usd"):
            result[kind][field] = str(sum((Decimal(row[field]) for row in found), Decimal(0)))
        fields = sorted({key for row in found for key in row["usage"]})
        result[kind]["usage"] = {key: {
            "known_subtotal": sum(row["usage"][key]["known_subtotal"] for row in found if key in row["usage"]),
            "complete": found != [] and all(row["usage"].get(key, {}).get("complete", False)
                                            for row in found if row["observed_attempts"] or row["unresolved_intentions"]),
        } for key in fields}
        result[kind]["unresolved_intentions"] = sum(row["unresolved_intentions"] for row in found)
    return result


def pairing(baseline, relaxed, *, combined=False):
    match = ("dataset", "split", "instance_id", "configuration_id", "repetition")
    left = unique(baseline, lambda row: tuple(row[k] for k in match))
    right = unique(relaxed, lambda row: tuple(row[k] for k in match))
    if not right.keys() <= left.keys():
        raise ValueError("some relaxed runs lack an identical baseline instance and method")
    if combined and (left.keys() != right.keys() or any(row["state"] not in TERMINAL for row in [*baseline, *relaxed])):
        raise ValueError("the combined comparison requires both complete terminal matrices")
    fields = ("provider", "model", "sub_model", "embedding_model", "method_revision", "prompt_version")
    groups = defaultdict(list)
    pairs = []
    for key in sorted(right):
        a, b = left[key], right[key]
        if (any(a[k] != b[k] for k in fields) or a["configuration_hash"] == b["configuration_hash"]
                or a["experiment_id"] == b["experiment_id"] or
                fixed_configuration(a["effective_configuration"], combined) != fixed_configuration(b["effective_configuration"], combined)):
            raise ValueError(f"incompatible or identical paired conditions: {key}")
        pairs.append({"key": list(key), "baseline": a, "relaxed": b})
        groups[(key[0], key[1], key[3])].append((a, b))
    result = []
    for (dataset, split, method), rows in sorted(groups.items()):
        shared = [(a, b) for a, b in rows if a["state"] in TERMINAL and b["state"] in TERMINAL and
                  a["valid"] and b["valid"] and all(r["counts"] and r["counts"]["f1"] is not None for r in (a, b))]
        control, candidate = [aggregate([row[index] for row in rows], dataset) for index in (0, 1)]
        left_q, right_q = [quality([row[index] for row in shared], dataset) for index in (0, 1)]
        result.append({"dataset": dataset, "split": split, "method": method, "baseline": control, "relaxed": candidate,
                       "completion_delta": candidate["completion"] - control["completion"],
                       "end_to_end_f1_delta": delta(control["end_to_end"]["f1"], candidate["end_to_end"]["f1"]),
                       "conditional_f1_delta": delta(control["conditional"]["f1"], candidate["conditional"]["f1"]),
                       "recovered": sum(not a["valid"] and b["valid"] for a, b in rows if a["state"] in TERMINAL and b["state"] in TERMINAL),
                       "lost": sum(a["valid"] and not b["valid"] for a, b in rows if a["state"] in TERMINAL and b["state"] in TERMINAL),
                       "paired": {"n": len(shared), "baseline_f1": left_q["f1"], "relaxed_f1": right_q["f1"],
                                  "f1_delta": delta(left_q["f1"], right_q["f1"])}})
    return result, pairs


def delta(left, right):
    return right - left if left is not None and right is not None else None


def fixed_configuration(effective, combined=False):
    fixed = {key: value for key, value in effective.items() if key not in {"max_output_tokens", "memory_size"}}
    if combined and "memory_size" in effective:
        fixed.pop("max_memory_output_tokens", None)
    if fixed.get("embeddings"):
        fixed["embeddings"] = {key: value for key, value in fixed["embeddings"].items()
                               if key not in {"max_input_tokens", "max_api_attempts"}}
    if "rlm" in fixed:
        fixed.pop("max_total_input_tokens", None)
        if combined:
            fixed.pop("max_rounds", None)
        fixed["rlm"] = {key: value for key, value in fixed["rlm"].items()
                        if key not in {"max_iterations", "max_subcall_output_tokens"}}
    return fixed


def format_number(value):
    return "—" if value is None else f"{value:.3f}"


def usage_count(resources, field):
    usage = (resources or {}).get("usage", {}).get(field)
    if not usage:
        return "—"
    return f"{usage['known_subtotal']:,}" + ("" if usage["complete"] else "*")


def table(headings, rows):
    head = "".join(f"<th scope='col'>{escape(label)}</th>" for label in headings)
    body = "".join("<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>" for row in rows)
    return f"<section><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></section>"


def html_report(summary, output, reports, pairs=(), *, combined=False):
    def report_url(path):
        return quote(Path(os.path.relpath(path.resolve(), output.resolve())).as_posix()) if path else None

    links = []
    for label, path in reports:
        if path:
            href = report_url(path)
            links.append(f'<a href="{href}">{escape(label)} experiment report</a>')
    records = []
    for group in summary["groups"]:
        for key in ("baseline", "relaxed"):
            item = group[key]
            failures = ", ".join(f"{name} ({rec['count']}, {rec.get('rate', 0):.0%})" if "rate" in rec else
                                 f"{name} ({rec['count']})" for name, rec in item["failures"].items()) or "—"
            kinds = [item["generation"], item["embedding"]]
            generation, embedding = kinds
            cost, held = (sum(Decimal(kind[field]) for kind in kinds) for field in ("estimated_cost_usd", "retained_reservations_usd"))
            paired = group["paired"]
            values = [group["dataset"], group["method"], summary["regimes"][key], f"{item['valid']}/{item['planned']}",
                      f"{format_number(item['end_to_end']['f1'])} ({item['end_to_end']['n']})",
                      f"{format_number(item['conditional']['f1'])} ({item['conditional']['n']})",
                      f"{format_number(paired['f1_delta'])} ({paired['n']})",
                      str(generation.get("observed_attempts", 0)), str(embedding.get("observed_attempts", 0)),
                      *(usage_count(generation, field) for field in ("input_tokens", "output_tokens", "reasoning_tokens")),
                      usage_count(embedding, "input_tokens"), f"{cost:.4f}", f"{held:.4f}",
                      format_number(item["latency"]["median_seconds"]), failures]
            records.append(list(map(escape, values)))
    per_instance = []
    for pair in pairs:
        dataset, split, instance_id, method, _ = pair["key"]
        row = list(map(escape, (dataset, instance_id, method)))
        for field, (_, path) in zip(("baseline", "relaxed"), reports, strict=True):
            run = pair[field]
            observed = run["failure"] or ("valid" if run["valid"] else run["state"])
            f1 = (run["counts"] or {}).get("f1")
            row.extend((escape(observed), format_number(f1), format_number(run["latency_seconds"])))
            href = report_url(path)
            state = urlencode({"view": "query-explorer", "instance": fingerprint([dataset, split, instance_id]),
                               "run": run["run_id"], "tab": "traces"})
            row.append(f'<a href="{href}#{state.replace("&", "&amp;")}">Trace</a>' if href else "—")
        per_instance.append(row)
    detail = ("<h2>Paired instances</h2>" + table(
        ("Dataset", "Instance", "Method", "Baseline status", "Baseline F1", "Baseline seconds", "Baseline trace",
         "Relaxed status", "Relaxed F1", "Relaxed seconds", "Relaxed trace"), per_instance)) if per_instance else ""
    design = ("Post-hoc combined resource sensitivity study. The contrast changes several limits jointly."
              if combined else "Post-hoc resource sensitivity comparison.")
    return ("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
            "<title>MiniBench resource sensitivity</title><style>body{font:16px system-ui;margin:clamp(16px,4vw,48px);"
            "color:#182534;background:#f4f7fb}section{overflow:auto}table{border-collapse:collapse;background:white;width:100%}"
            "td,th{padding:.75rem;text-align:left;border-bottom:1px solid #d5deeb}th{background:#162b43;color:white}a{color:#174a88}"
            "</style><h1>MiniBench resource sensitivity</h1><p>" + design + " F1 uses the original deterministic protocol. "
            "The paired difference is relaxed minus reference on jointly valid instances. An asterisk marks incomplete usage.</p><p>"
            + escape(" → ".join(summary["experiment_ids"])) + "</p><p>"
            + " · ".join([*links, '<a href="summary.json">Summary with usage totals</a>', '<a href="pairs.jsonl">Per-instance pairs</a>'])
            + "</p>" + table(("Dataset", "Method", "Regime", "Completed", "End-to-end F1 (n)", "Conditional F1 (n)",
                              "Paired ΔF1 (n)", "Generation attempts", "Embedding attempts", "Generation input tokens",
                              "Output tokens", "Reasoning tokens", "Embedding input tokens", "Estimated USD",
                              "Reserved USD", "Median seconds", "Terminal failures"), records) + detail + "</html>").encode("utf-8")


def compare(args):
    from resource_study import BASELINE as ARCHIVED, output_directory
    output = output_directory(args.output)
    baseline_manifest = strict_json((args.baseline / "experiment_manifest.json").read_bytes())
    relaxed_manifest = strict_json((args.relaxed / "experiment_manifest.json").read_bytes())
    if (any(baseline_manifest[key] != relaxed_manifest[key] for key in ("split", "pricing_sha256", "sandbox", "embedding_cache_policy"))
            or any(baseline_manifest["dataset_snapshots"].get(k) != v for k, v in relaxed_manifest["dataset_snapshots"].items())
            or relaxed_manifest["embedding_cache_policy"] != "cold_per_attempt"):
        raise ValueError("paired campaigns require matching snapshots, split, pricing, sandbox and cold caches")
    label = BASELINE
    if args.embedding_control:
        if (baseline_manifest["experiment_id"] != "sensitivity_v1_embed100k_control" or
                relaxed_manifest["experiment_id"] != "sensitivity_v1_embed150k"):
            raise ValueError("the matched embedding control is available only for the 100k/150k pilot pair")
        label = "relaxed_resource_limits_64_requests_100k_tokens"
    elif baseline_manifest["experiment_id"] != ARCHIVED.get(baseline_manifest["split"]):
        raise ValueError("the reference is not the archived resource-constrained baseline")
    baseline = list(observations(args.baseline, args.baseline_evaluation))
    relaxed = list(observations(args.relaxed, args.relaxed_evaluation))
    if any(row["regime"] != "ablation" for row in relaxed):
        raise ValueError("the relaxed comparison requires a dedicated ablation campaign")
    groups, pairs = pairing(baseline, relaxed, combined=args.combined)
    design = "post_hoc_combined_resource_sensitivity" if args.combined else "post_hoc_resource_sensitivity"
    summary = {"schema_version": "resource-comparison-v1", "design": design,
               "regimes": {"baseline": label, "relaxed": RELAXED},
               "experiment_ids": [baseline_manifest["experiment_id"], relaxed_manifest["experiment_id"]],
               "groups": groups}
    evaluate.publish(output, {"summary.json": canonical(summary) + b"\n",
                              "pairs.jsonl": b"".join(canonical(row) + b"\n" for row in pairs),
                              "report.html": html_report(summary, output, ((label, args.baseline_report), (RELAXED, args.relaxed_report)),
                                                         pairs, combined=args.combined)})
