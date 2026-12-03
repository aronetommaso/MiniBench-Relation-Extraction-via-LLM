"""Prepare and audit the post-hoc MiniBench resource study offline."""

import argparse
import ast
from collections import Counter
from decimal import Decimal
from hashlib import file_digest
from pathlib import Path
import sys

import audit_aoe
import benchmark
import evaluate
from analysis.storage import Inputs
from analysis.loader import frozen
from embeddings import EmbeddingSettings, Embeddings
from evaluation.common import canonical, digest_bytes, strict_json
from experiments.planning import configuration_id, validate_config
from tokenization import VOCABULARY_FILE, load_tokenizer


ROOT = benchmark.ROOT
SPEC_PATH = ROOT / "configs" / "resource_sensitivity_v1.json"
OUTPUT = benchmark.RESULTS / "resource_sensitivity_v1"
BASELINE = {"pilot": "pilot_openai_luna_v2", "test": "benchmark_openai_luna_v2"}
PIPELINE = benchmark.RESULTS / "pipelines" / "minibench_openai_luna_v2"
TOKENIZER = benchmark.CACHE / "tokenizers" / VOCABULARY_FILE
ELIGIBLE_LIMITS = (24, 64, 128)
TOKEN_LIMITS = (100_000, 150_000)
ARCHIVE_ROOTS = [*(benchmark.RESULTS / name for name in BASELINE.values()), PIPELINE]
TARGET_STATUSES = {
    "embed64": "embedding_attempt_budget_exceeded",
    "output8192_bm25": "incomplete", "output8192_rlm": "incomplete",
    "memory2048": "memory_limit_exceeded", "rlm_iter16": "max_iterations_reached",
    "rlm_input400k": "total_input_budget_exceeded",
}


def spec():
    return strict_json(SPEC_PATH.read_bytes())


def snapshot():
    inventory = {}
    for root in ARCHIVE_ROOTS:
        if not root.is_dir():
            raise ValueError(f"baseline directory is unavailable: {root}")
        for path in sorted(root.rglob("*")):
            if path.is_file():
                with path.open("rb") as stream:
                    inventory[path.relative_to(ROOT).as_posix()] = file_digest(stream, "sha256").hexdigest()
    return inventory


def immutable_file(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"output already contains different bytes: {path}")
        return
    with path.open("xb") as stream:
        stream.write(data)


def output_directory(path):
    path = path.resolve()
    if any(path.is_relative_to(root.resolve()) for root in ARCHIVE_ROOTS):
        raise ValueError("study outputs must be outside archived campaigns")
    return path


def budget(condition):
    methods = condition["methods"]
    count = len(condition["instances"])
    overrides = condition["overrides"]
    result = {"max_cost_usd": condition["spend_usd"], "campaign_timeout_seconds": 7200, "max_embedding_attempts": 1}
    if "deepread_vector" in methods:
        result["max_embedding_attempts"] = count * len(methods) * overrides["max_embedding_api_attempts"]
        result["max_generation_attempts"] = count * len(methods) * 10
    elif methods == ["memagent"]:
        result["max_generation_attempts"] = 20  # 10, 2 and 5 chunks, each followed by a final request.
    else:
        result["max_generation_attempts"] = count * {"vcl": 1, "deepread_bm25": 10, "rlm": 30}[methods[0]]
    return result


def screening_configs():
    study = spec()
    template = strict_json((ROOT / study["pilot_template"]).read_bytes())
    for condition in study["conditions"]:
        methods = [method | condition["overrides"] for method in template["methods"]
                   if configuration_id(method) in condition["methods"]]
        datasets = sorted({"docred" if item.startswith("docred-") else "aoe" for item in condition["instances"]})
        config = template | {
            "experiment_id": "sensitivity_v1_" + condition["id"], "regime": "ablation",
            "datasets": datasets, "methods": methods, "instance_ids": condition["instances"],
            "limits": budget(condition),
        }
        yield condition, validate_config(config)


def combined_config(args):
    template = strict_json((ROOT / spec()[f"{args.split}_template"]).read_bytes())
    methods = []
    for method in template["methods"]:
        options = {"max_output_tokens": args.output_tokens}
        name = configuration_id(method)
        if name in {"deepread_hybrid", "deepread_vector"}:
            options.update(max_embedding_api_attempts=args.embedding_attempts,
                           max_embedding_input_tokens=args.embedding_tokens)
        elif name == "memagent":
            options.update(memory_size=args.memory_size, max_memory_output_tokens=args.memory_update_output_tokens)
        elif name == "rlm":
            options.update(rlm_max_subcall_output_tokens=args.output_tokens, rlm_max_iterations=args.rlm_iterations,
                           max_rounds=args.rlm_total_generation_calls, max_total_input_tokens=args.rlm_input_tokens)
        methods.append(method | options)
    if not args.experiment_id.startswith("relaxed_resource_limits_"):
        raise ValueError("use a distinct experiment ID starting with relaxed_resource_limits_")
    limits = {"max_cost_usd": args.max_cost_usd, "max_generation_attempts": args.max_generation_attempts,
              "max_embedding_attempts": args.max_embedding_attempts, "campaign_timeout_seconds": args.deadline}
    return validate_config(template | {"experiment_id": args.experiment_id, "regime": "ablation",
                                       "methods": methods, "limits": limits})


def load_campaign(path):
    inputs = Inputs({"experiment": path})
    manifest, sha, plan, campaign, runs = frozen(inputs)
    if campaign["mode"] != "live":
        raise ValueError("the resource study requires archived live observations")
    args = argparse.Namespace(experiment=path, synthetic=False, method=None, instance_id=None, run_id=None)
    raw, _, _, loaded_sha, _ = evaluate.load_runs(args)
    if loaded_sha != sha:
        raise ValueError("the experiment manifest changed while it was read")
    return plan, manifest, sha, runs, raw


def embedding_candidates(index_tokens, batches, problems):
    return [{"requests": r, "tokens": t, "eligible": not problems and batches <= r and index_tokens <= t,
             "remaining_requests": r - batches, "remaining_tokens": t - index_tokens}
            for r in ELIGIBLE_LIMITS for t in TOKEN_LIMITS]


def embedding_audit(tokenizer):
    client = Embeddings(EmbeddingSettings(), api_key=None, simulated=True, cache_dir=benchmark.CACHE,
                        tokenizer_path=TOKENIZER)
    for dataset, (folder, key) in benchmark.DATASETS.items():
        directory = benchmark.DATA / folder
        for split in ("pilot", "test"):
            for record in benchmark.read_records(directory, split):
                task, docs = benchmark.prepare_input(dataset, record, directory)
                result = audit_aoe.inspect_deepread(task, docs, tokenizer, client)
                limits = embedding_candidates(result["cold_indexing_tokens"], result["cold_indexing_batches"],
                                              result["embedding_input_problems"])
                yield {"dataset": dataset, "split": split, "instance_id": record[key],
                       **result, "candidate_budgets": limits}


def memory_updates(base, trace, tokenizer):
    chunks = trace["chunks"]
    capacity = trace["configuration"]["memory_size"]
    active_context = sum(chunk["reference_tokens"] for chunk in chunks)
    for step in trace["memory_updates"]:
        raw_count = step["reference_tokens"]
        chunk = chunks[step["chunk_id"] - 1]
        remaining = active_context - chunk["reference_tokens"]
        accepted = step["status"] == "completed"
        yield {**base, **step, "chunk": chunk, "chunk_count": len(chunks), "capacity": capacity,
               "previous_tokens": len(tokenizer.encode_ordinary(step["memory_before"])),
               "utilization": raw_count / capacity if raw_count is not None else None,
               "excess": max(0, raw_count - capacity) if raw_count is not None else None,
               "remaining_after_attempt": remaining, "remaining_after_accepted_updates": remaining if accepted else active_context}
        active_context = remaining


def rlm_diagnostics(base, trace, calls):
    cells = trace["repl_executions"]
    codes = Counter(cell["code"].strip() for cell in cells if cell["code"].strip())
    submitted = [c["cell"] for c in cells if c.get("final_submission") is True]
    errored = [c["cell"] for c in cells if c["status"] != "completed"]
    inspectors, answer_mentions = [], []
    for cell in cells:
        try:
            nodes = list(ast.walk(ast.parse(cell["code"])))
        except SyntaxError:
            continue
        names = {node.id for node in nodes if isinstance(node, ast.Name)}
        if {"context", "print"} <= names and codes[cell["code"].strip()] > 1:
            inspectors.append(cell["cell"])
        if "answer" in names:
            answer_mentions.append(cell["cell"])
    status = base["status"]
    return {**base, "root_calls": trace["root_calls"], "leaf_calls": trace["subcalls"],
            "iterations": len(trace["root_iterations"]), "repl_cells": len(cells), "errored_cells": errored,
            "repeated_code_executions": sum(count - 1 for count in codes.values()),
            "repeated_print_context_cell_ids": inspectors, "answer_variable_mention_cell_ids": answer_mentions,
            "accepted_submission_cells": submitted, "terminal_error": trace.get("error"),
            "iteration_limit_reached": status == "max_iterations_reached",
            "generation_incomplete": status == "incomplete", "cumulative_input_limit_reached": status == "total_input_budget_exceeded",
            "root_generation_calls": [generation_call(call) for call in calls if call["phase"] != "rlm_subcall"]}


def generation_call(call):
    usage = call.get("usage") or {}
    output, reasoning = usage.get("output_tokens"), usage.get("reasoning_tokens")
    visible = call.get("raw_response")
    return {key: call.get(key) for key in ("phase", "status", "response_status", "max_output_tokens", "estimated_input_tokens",
                                          "cumulative_estimated_input_tokens", "api_attempts", "latency_seconds", "error")} | {
        "usage": usage, "visible_response_utf8_bytes": len(visible.encode("utf-8")) if isinstance(visible, str) else None,
        "output_tokens_excluding_reported_reasoning": output - reasoning if output is not None and reasoning is not None else None,
    }


def audit(output, experiments=None):
    tokenizer = load_tokenizer(TOKENIZER)
    feasibility = list(embedding_audit(tokenizer))
    observed, memory, rlm, generation = [], [], [], []
    for path in experiments or [benchmark.RESULTS / name for name in BASELINE.values()]:
        _, manifest, _, runs, rows = load_campaign(path)
        for run_id, attempt_id, raw, _ in rows:
            run = runs[run_id]
            base = {key: run[key] for key in ("dataset", "split", "instance_id", "configuration_id", "configuration_hash")} | {
                "run_id": run_id, "attempt_id": attempt_id, "experiment_id": manifest["experiment_id"], "status": raw["status"]}
            trace = raw.get("method_trace") or {}
            calls = raw.get("calls") or []
            generation.extend({**base, "call_index": index, **generation_call(call)} for index, call in enumerate(calls))
            if "embeddings" in trace:
                details = trace["embeddings"]
                observed.append({**base, **{key: details[key] for key in ("document", "query", "max_input_tokens", "max_api_attempts")},
                                 "error": raw.get("error")})
            if "memory_updates" in trace:
                memory.extend(memory_updates(base, trace, tokenizer))
            if "repl_executions" in trace:
                rlm.append(rlm_diagnostics(base, trace, calls))

    static = [row for row in feasibility if not row["embedding_input_problems"]]
    study = spec()
    summary = {"schema_version": study["schema_version"], "study_sha256": digest_bytes(SPEC_PATH.read_bytes()),
               "instances": len(feasibility), "max_eligible_index_batches": max(row["cold_indexing_batches"] for row in static),
               "max_eligible_index_tokens": max(row["cold_indexing_tokens"] for row in static), "groups": {},
               "observed_embedding": len(observed), "memory_updates": len(memory),
               "memory_limit_failures": sum(item["status"] == "memory_limit_exceeded" for item in memory),
               "maximum_iteration_failures": dict(Counter(item["split"] for item in rlm if item["iteration_limit_reached"])),
               "test_max_iteration_with_repeated_code": sum(item["split"] == "test" and item["iteration_limit_reached"] and
                                                             item["repeated_code_executions"] > 0 for item in rlm)}
    for split in ("pilot", "test"):
        for dataset in benchmark.DATASETS:
            source = [r for r in feasibility if (r["split"], r["dataset"]) == (split, dataset)]
            actual = [r for r in observed if (r["split"], r["dataset"]) == (split, dataset)]
            summary["groups"][f"{split}/{dataset}"] = {
                "instances": len(source), "invalid_indexes": sum(bool(r["embedding_input_problems"]) for r in source),
                "max_observed_query_requests": max((r["query"]["api_attempts"] for r in actual), default=None),
                "max_observed_query_tokens": max((r["query"]["counted_input_tokens"] for r in actual), default=None),
                "minimum_query_slots_at_64": min(64 - r["cold_indexing_batches"] for r in source if not r["embedding_input_problems"]),
                "minimum_query_tokens_at_100k": min(100_000 - r["cold_indexing_tokens"] for r in source if not r["embedding_input_problems"]),
                "minimum_query_tokens_at_150k": min(150_000 - r["cold_indexing_tokens"] for r in source if not r["embedding_input_problems"]),
                "eligible_index_tokens": sum(r["cold_indexing_tokens"] for r in source if not r["embedding_input_problems"]),
            }
    files = {f"{name}.jsonl": b"".join(canonical(row) + b"\n" for row in rows) for name, rows in (
        ("embedding_feasibility", feasibility), ("embedding_observed", observed),
        ("memory_trajectories", memory), ("rlm_trajectories", rlm), ("generation_usage", generation))}
    if experiments is None:
        audit_v1 = baseline_methodology()
        summary["methodology_decisions_v1"] = {
            "runs": len(audit_v1), "valid": sum(row["prediction_valid"] for row in audit_v1),
            "zero_informative_f1": sum(row["informative_cells"]["lower"]["f1"] == 0 for row in audit_v1),
            "row_credit": sum(row["rows"]["credit"] for row in audit_v1),
        }
        files["methodology_baseline_v1.jsonl"] = b"".join(canonical(row) + b"\n" for row in audit_v1)
    files["summary.json"] = canonical(summary) + b"\n"
    evaluate.publish(output, files)
    return summary


def baseline_methodology():
    from resource_comparison import scores
    experiment = benchmark.RESULTS / BASELINE["test"]
    directory = experiment / "evaluations" / "minibench_openai_luna_v2" / "a0001"
    manifest_data = (experiment / "experiment_manifest.json").read_bytes()
    score_rows = scores(directory, strict_json(manifest_data), digest_bytes(manifest_data))
    inputs = Inputs({"evaluation": directory})
    metadata, _ = inputs.json("evaluation", "evaluation_manifest.json")
    for name in ("cell_scores.jsonl", "row_alignment.jsonl"):
        inputs.reference("evaluation", name, metadata["derived_artifacts"][name])
    index = {row["assessment_id"]: row for row in score_rows.values() if row["dataset"] == "aoe" and row["task"] == "academic_1"}
    details = {key: {"row_statuses": Counter(), "cell_statuses": Counter()} for key in index}
    for _, row in inputs.rows("evaluation", "row_alignment.jsonl"):
        if row["assessment_id"] in details:
            details[row["assessment_id"]]["row_statuses"][row["status"]] += 1
    for _, row in inputs.rows("evaluation", "cell_scores.jsonl"):
        if row["assessment_id"] in details:
            label = f"{row['column']}/{row['classification']}"
            details[row["assessment_id"]]["cell_statuses"][label] += 1
    return [index[key] | details[key] for key in sorted(index)]


def screening_reference(path):
    _, manifest, _, runs, raw = load_campaign(path)
    if manifest["experiment_id"] != BASELINE["pilot"]:
        raise ValueError("the screening reference requires the archived pilot")
    statuses = {(runs[run_id]["configuration_id"], row["instance_id"]): row for run_id, _, row, _ in raw}
    checks = []
    for condition, _ in screening_configs():
        rows = []
        for method in condition["methods"]:
            for record in condition["instances"]:
                observed = statuses[method, record]
                embeddings = (observed.get("method_trace") or {}).get("embeddings")
                rows.append({"method": method, "instance_id": record, "status": observed["status"],
                             "embedding_attempts": embeddings["api_attempts"] if embeddings is not None else None,
                             "embedding_query_attempts": embeddings["query"]["api_attempts"] if embeddings is not None else None})
        targeted = TARGET_STATUSES.get(condition["id"])
        if targeted and not any(row["status"] == targeted for row in rows):
            raise ValueError(f"{condition['id']} lacks the targeted archived pilot failure")
        checks.append({"condition": condition["id"], "targeted_status": targeted, "cases": rows})
    return checks


def prepare(output):
    conditions = list(screening_configs())
    files = {f"pilot_{condition['id']}.json": canonical(config) + b"\n" for condition, config in conditions}
    budgets = [{"condition": c["id"], "runs": len(c["methods"]) * len(c["instances"]),
                "optional": c.get("optional"), **conf["limits"]} for c, conf in conditions]
    core = [row for row in budgets if row["condition"] not in {"embed150k", "embed100k_control"}]
    files["budget_summary.json"] = canonical({"conditions": budgets, "25_run_envelope": {
        key: sum(b[key] for b in core) for key in ("runs", "max_generation_attempts")
    } | {"max_embedding_attempts": sum(b["max_embedding_attempts"] for b in core if b["condition"].startswith("embed")),
         "max_cost_usd": str(sum(Decimal(b["max_cost_usd"]) for b in core))}}) + b"\n"
    evaluate.publish(output, files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "audit", "inventory", "screening-reference"):
        command = subs.add_parser(name)
        default = {"inventory": "archive.json", "prepare": "configs", "screening-reference": "screening_reference.json"}
        command.add_argument("--output", type=Path, default=OUTPUT / default.get(name, name))
        if name == "audit":
            command.add_argument("--experiment", type=Path, action="append")
        if name == "inventory":
            command.add_argument("--verify", action="store_true")
    combined = subs.add_parser("combined-config")
    combined.add_argument("--output", type=Path, required=True)
    combined.add_argument("--split", choices=("pilot", "test"), required=True)
    combined.add_argument("--experiment-id", required=True)
    for name, values in {"output-tokens": (4096, 8192, 16384), "embedding-attempts": ELIGIBLE_LIMITS,
                         "embedding-tokens": TOKEN_LIMITS, "memory-size": (1024, 2048, 4096),
                         "rlm-iterations": (10, 16, 20), "rlm-input-tokens": (250000, 400000)}.items():
        combined.add_argument(f"--{name}", type=int, choices=values, required=True)
    combined.add_argument("--memory-update-output-tokens", type=int, choices=(4096, 8192, 16384), default=4096)
    combined.add_argument("--rlm-total-generation-calls", type=int, choices=(30, 40), default=30)
    for name in ("max-generation-attempts", "max-embedding-attempts", "deadline"):
        combined.add_argument(f"--{name}", type=int, required=True)
    combined.add_argument("--max-cost-usd", required=True)
    freeze = subs.add_parser("freeze")
    for name in ("pilot", "test-config", "pricing", "evaluation", "analysis", "output"):
        freeze.add_argument(f"--{name}", type=Path, required=True)
    import methodology_audit
    import resource_comparison
    resource_comparison.register(subs)
    methodology_audit.register(subs)
    args = parser.parse_args(argv)
    try:
        if args.action == "prepare":
            prepare(output_directory(args.output))
        elif args.action == "audit":
            summary = audit(output_directory(args.output), args.experiment)
            print(f"Audited {summary['instances']} instances offline.")
        elif args.action == "screening-reference":
            destination = output_directory(args.output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            reference = screening_reference(benchmark.RESULTS / BASELINE["pilot"])
            immutable_file(destination, canonical({"schema_version": spec()["schema_version"], "conditions": reference}) + b"\n")
        elif args.action == "inventory":
            inventory = snapshot()
            destination = output_directory(args.output)
            if args.verify:
                saved = strict_json(destination.read_bytes())
                changed = sorted(key for key in saved.keys() | inventory.keys() if saved.get(key) != inventory.get(key))
                if changed:
                    raise ValueError(f"archive contents changed: {len(changed)} files, starting with {changed[:3]}")
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                immutable_file(destination, canonical(inventory) + b"\n")
            print(f"{'Verified' if args.verify else 'Hashed'} {len(inventory)} archive files.")
        elif args.action == "combined-config":
            destination = output_directory(args.output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            immutable_file(destination, canonical(combined_config(args)) + b"\n")
        elif args.action == "freeze":
            from experiments.freeze import build_freeze
            from experiments.planning import build_plan
            output = output_directory(args.output)
            pilot = output_directory(args.pilot)
            config = strict_json(args.test_config.read_bytes())
            if (not pilot.name.startswith("relaxed_resource_limits_") or config["split"] != "test"
                    or config["regime"] != "ablation" or not config["experiment_id"].startswith("relaxed_resource_limits_")):
                raise ValueError("the resource-study freeze requires a distinct relaxed pilot and test")
            plan, _ = build_plan(config, benchmark.DATA, pricing=strict_json(args.pricing.read_bytes()))
            review = {"evaluation": args.evaluation / "evaluation_manifest.json",
                      "analysis": args.analysis / "analysis_manifest.json"}
            artifact = build_freeze(pilot, plan, review, ROOT / "configs/evaluation_v1.json", ROOT / "configs/analysis_v1.json")
            output.parent.mkdir(parents=True, exist_ok=True)
            immutable_file(output, canonical(artifact) + b"\n")
        else:
            args.handler(args)
        print(f"Artifacts: {args.output}")
        return 0
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        print(f"resource study: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
