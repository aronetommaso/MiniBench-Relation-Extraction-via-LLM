"""Run and reproduce DeepRead UQ experiments on the existing MiniBench AOE snapshot."""

import argparse
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
from time import perf_counter
from uuid import uuid4

from benchmark import CACHE, DATA, RESULTS, ROOT, benchmark_git_state, prepare_input, read_records
from embeddings import EmbeddingError
from evaluation.common import digest_bytes, fingerprint
from experiments.accounting import Ledger, amount, pricing_table
from experiments.persistence import PersistenceFailure, atomic, now, save, writer_lock
from llm import embedding_key, live_settings
from methods.deepread_adapter import DEEPREAD_REVISION, RETRIEVAL_MODES, load_upstream

from .artifacts import FinalizationLedger, RunStore, annotate, load
from .assessment import evaluate_prediction, summarize
from .exploration import PROMPT_VERSION
from .sampling import build_sample_graphs, retrieval, run_instance
from .table_graph import VERSION as GRAPH_VERSION, graph_to_table
from .uncertainty import analyze, sampling_diagnostics


AOE = DATA / "table_extraction"
OUTPUT = RESULTS / "phase2_aoe"
PILOT_CONFIG = Path(__file__).parent / "configs" / "pilot.json"
EVALUATION_CONFIG = ROOT / "configs" / "evaluation_v1.json"
REGRESSIONS = {"academic_TimeQuestions_1_en"}
DEFAULTS = {
    "condition": "DR-UQ", "retriever": "bm25", "retrieval_top_k": 2, "provider": "openai", "model": "gpt-6-luna",
    "trajectories": 2, "generations": 2, "concurrency": 1, "max_actions_per_block": 1, "max_elementary_actions": 10,
    "max_policy_calls": 11, "max_input_tokens": 120000, "max_output_tokens": 4096, "max_policy_input_tokens": 250000,
    "embedding_model": "text-embedding-3-small", "embedding_batch_size": 32, "max_embedding_tokens": 100000,
    "max_embedding_attempts": 24, "request_timeout_seconds": 120, "campaign_timeout_seconds": 7200,
    "instance_timeout_seconds": 600, "pricing": "configs/pricing_openai_luna_v1.json", "coverage": False,
    "base_match_action_budget": False,
    "diversity": False, "discovery": False, "adaptive_stop": False, "diversity_coverage_weight": 0.2,
    "diversity_redundancy_weight": 0.2, "intermediate_kg": False, "evidence_proxies": False, "online_uq": False,
    "blind_online_uq": False, "checkpoint_samples": 3, "max_checkpoints": 2,
    "checkpoint_triggers": ["stop", "conflict", "new_record", "unsupported", "stagnation"],
}
PRESETS = {
    "DR-BASE": {"trajectories": 1, "generations": 1, "max_policy_calls": 10, "concurrency": 1,
                "max_actions_per_block": 1, "coverage": False, "diversity": False, "discovery": False,
                "adaptive_stop": False, "intermediate_kg": False, "evidence_proxies": False, "online_uq": False,
                "blind_online_uq": False},
    "DR-REPLAY": {"trajectories": 1, "generations": 1}, "DR-UQ": {}, "DR-ASYNC": {"concurrency": 5},
    "BMS-2": {"max_actions_per_block": 2}, "BMS-3": {"max_actions_per_block": 3}, "BMS-5": {"max_actions_per_block": 5},
    "BMS-ADAPTIVE": {"max_actions_per_block": 5}, "DR-COVERAGE": {"coverage": True},
    "DR-DIVERSE": {"diversity": True}, "DR-DISCOVERY": {"discovery": True}, "DR-STOP": {"adaptive_stop": True},
    "DR-KG": {"intermediate_kg": True}, "DR-KG-PROXY": {"intermediate_kg": True, "evidence_proxies": True},
    "DR-KG-UQ": {"intermediate_kg": True, "evidence_proxies": True, "online_uq": True},
    "DR-KG-UQ-BLIND": {"intermediate_kg": True, "evidence_proxies": True, "online_uq": True, "blind_online_uq": True},
    "DR-FULL": {"coverage": True, "diversity": True, "discovery": True, "adaptive_stop": True, "intermediate_kg": True,
                "evidence_proxies": True, "online_uq": True, "max_actions_per_block": 3, "concurrency": 5},
}


def identifier(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", value) or value.endswith("."):
        raise ValueError(f"invalid identifier: {value}")
    return value


def configuration(path, condition=None):
    supplied = load(path) if path else {}
    if not isinstance(supplied, dict) or set(supplied) - DEFAULTS.keys():
        raise ValueError("configuration must be a JSON object with supported keys")
    condition = condition or supplied.get("condition", "DR-UQ")
    if not isinstance(condition, str) or condition not in PRESETS:
        raise ValueError("unknown experiment condition")
    config = {**DEFAULTS, **supplied, **PRESETS[condition], "condition": condition}
    for key, default in DEFAULTS.items():
        value = config[key]
        if isinstance(default, bool) and type(value) is not bool:
            raise ValueError(f"{key} must be Boolean")
        if type(default) is int and (type(value) is not int or value < 1):
            raise ValueError(f"{key} must be a positive integer")
        if type(default) is float and (type(value) not in {int, float} or value < 0):
            raise ValueError(f"{key} must be nonnegative")
        if type(default) is str and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{key} must be nonempty text")
    if config["provider"] not in {"openai", "gemini"} or config["retriever"] not in RETRIEVAL_MODES:
        raise ValueError("unknown provider or retriever")
    if config["max_actions_per_block"] not in {1, 2, 3, 5}:
        raise ValueError("max_actions_per_block must be 1, 2, 3, or 5")
    triggers = config["checkpoint_triggers"]
    if not isinstance(triggers, list) or not all(isinstance(item, str) and item in DEFAULTS["checkpoint_triggers"] for item in triggers):
        raise ValueError("invalid checkpoint triggers")
    if config["checkpoint_samples"] < 2 or (config["blind_online_uq"] and not config["online_uq"]):
        raise ValueError("online uncertainty requires at least two samples and an enabled sampler")
    if config["evidence_proxies"] and not config["intermediate_kg"]:
        raise ValueError("evidence-risk signals require intermediate_kg")
    return config


def select(split, instances):
    records = read_records(AOE, split)
    by_id = {record["record_id"]: record for record in records}
    ids = list(dict.fromkeys(instances or by_id))
    if missing := set(ids) - by_id.keys():
        raise ValueError(f"unknown {split} AOE instances: {', '.join(sorted(missing))}")
    if not ids:
        raise ValueError("select at least one AOE instance")
    return [by_id[identifier(instance_id)] for instance_id in ids]


def data_contract(split, records):
    manifest = load(AOE / "manifest.json")
    documents = sorted({item["path"] for record in records for item in record["documents"]})
    root = (AOE / "documents").resolve()
    paths = {path: (AOE / path).resolve() for path in documents}
    if any(not path.is_relative_to(root) for path in paths.values()):
        raise ValueError("AOE document reference must resolve inside the dataset's documents directory")
    return {"revision": manifest["revision"], "manifest_sha256": digest_bytes((AOE / "manifest.json").read_bytes()),
            "split_sha256": digest_bytes((AOE / f"{split}.jsonl").read_bytes()),
            "documents": {name: digest_bytes(path.read_bytes()) for name, path in paths.items()}}


def freeze_holdout(config, development):
    regressions = REGRESSIONS | set(development)
    pilot = select("pilot", None)
    test = select("test", None)
    known_ids = {row["record_id"] for row in pilot + test}
    if regressions - known_ids:
        raise ValueError("development IDs must belong to this AOE snapshot")
    if config["condition"] == "DR-BASE":
        sets = [config]
    else:
        sets = [config, {**config, **PRESETS["DR-BASE"], "condition": "DR-BASE"}]
    excluded = [row for row in pilot + test if row["record_id"] in regressions or row in pilot]
    entries = {item["record_id"]: item for split in ("pilot", "test")
               for item in load(AOE / "manifest.json")["instances"][split]}

    def sources(record):
        group = entries[record["record_id"]].get("source_group")
        return ({("path", item["source_path"]) for item in record["documents"]}
                | {("content", item["path"]) for item in record["documents"]}
                | ({("group", group)} if group else set()))

    blocked = set().union(*(sources(row) for row in excluded))
    heldout = [row for row in test if row["record_id"] not in regressions and not sources(row) & blocked]
    if not heldout:
        raise ValueError("no held-out AOE instances remain")
    return {"schema_version": "aoe-phase2-freeze-v1", "configs": sorted(fingerprint(item) for item in sets),
            "data": data_contract("test", heldout), "excluded_development_ids": sorted(row["record_id"] for row in excluded),
            "ids": [row["record_id"] for row in heldout]}


def preflight(config, records, prices):
    t, n = config["trajectories"], config["generations"]
    baseline = config["condition"] == "DR-BASE"
    checkpoints = config["checkpoint_samples"] * config["max_checkpoints"] if config["online_uq"] else 0
    per_instance = t * (config["max_policy_calls"] + (0 if baseline else n + checkpoints))
    calls = len(records) * per_instance
    generation = prices.get((config["provider"], config["model"], "generation"))
    embedding = prices.get(("openai", config["embedding_model"], "embedding"))
    index = []
    if config["retriever"] != "bm25":
        from methods.deepread_adapter import build_index

        extract_inputs = load_upstream()["index.embedding"].extract_embedding_inputs
        client = retrieval({**config, "live": False}, None, None).embeddings
        for record in records:
            try:
                task, documents = prepare_input("aoe", record, AOE)
                corpus, _ = build_index(task, documents)
                counts, batches = 0, 0
                for doc_id, nodes in corpus.nodes_by_doc.items():
                    texts, locations = extract_inputs({"nodes": list(nodes.values())})
                    sizes = client._count(texts, [dict(item, doc_id=doc_id) for item in locations])
                    counts += sum(sizes)
                    batches += sum(1 for _ in client._batches(texts, sizes))
                client._check_budget(counts, batches)
                index.append({"instance_id": record["record_id"], "cold_index_tokens": counts, "cold_index_batches": batches})
            except EmbeddingError as error:
                index.append({"instance_id": record["record_id"], "status": error.status, "error": str(error)})
    cold_tokens = sum(row.get("cold_index_tokens", 0) for row in index)
    cold_batches = sum(row.get("cold_index_batches", 0) for row in index)
    search_cap = config["max_elementary_actions"] if not baseline or config["base_match_action_budget"] else config["max_embedding_attempts"]
    max_queries = len(records) * t * search_cap
    max_queries = max_queries if config["retriever"] != "bm25" else 0
    generation_reserve = final_headroom = None
    if generation:
        ledger = Ledger({"max_generation_attempts": calls, "max_cost_usd": "10000000"}, prices)
        reservation, _, _ = ledger.reserve("generation", config["provider"], {"model": config["model"],
                                             "max_output_tokens": config["max_output_tokens"]})
        generation_reserve = amount(reservation) * calls
        final_headroom = str(amount(reservation) * t * n) if not baseline else "0"
    embedding_bound = None
    if embedding and config["retriever"] != "bm25":
        tokens = cold_tokens + max_queries * 8192
        embedding_bound = Decimal(tokens) * amount(embedding["input_rate"]) / 1000000
    combined = None if generation_reserve is None or (max_queries and embedding_bound is None) else str(
        generation_reserve + (embedding_bound or Decimal(0)))
    return {"instances": len(records), "max_generation_calls": calls, "max_embedding_queries": max_queries,
            "cold_index": index, "cold_index_batches": cold_batches, "cold_index_tokens": cold_tokens,
            "generation_billing_reservation_upper_usd": None if generation_reserve is None else str(generation_reserve),
            "finalization_headroom_per_instance_usd": final_headroom,
            "embedding_projection_upper_usd": None if embedding_bound is None else str(embedding_bound),
            "combined_projection_upper_usd": combined, "paid_evaluation": False}


def publish_instance(root, record, evaluation_config, trajectories, generations):
    groups, statuses, first_graph = build_sample_graphs(root, trajectories, generations)
    prediction = graph_to_table(first_graph) if first_graph is not None else None
    analysis = analyze(groups, first_graph)
    requested = trajectories * generations
    accepted = sum(map(len, groups))
    analysis["sampling"] = {"requested_trajectories": trajectories, "requested_samples": requested,
                            "accepted_samples": accepted, "completion_rate": accepted / requested,
                            "failure_rate": 1 - accepted / requested, "by_status": dict(statuses)}
    annotate(root, analysis)
    assessed = evaluate_prediction(record, prediction, analysis, root.name, evaluation_config)
    save(root / "prediction.json", prediction)
    save(root / "evaluation.json", assessed)
    return analysis["sampling"], assessed


def run(args):
    smoke = args.command == "smoke"
    config = configuration(None if smoke else args.config, None if smoke else args.condition)
    split = "pilot" if smoke else args.split
    live = args.command == "run" and args.live
    freeze_path = getattr(args, "freeze", None)
    frozen = load(freeze_path) if freeze_path else None
    ids = ["academic_PMD_1_en"] if smoke else args.instance
    if live and split == "test":
        if frozen is None or fingerprint(config) not in frozen["configs"]:
            raise ValueError("live test runs require a freeze covering this exact configuration")
        official = freeze_holdout(config, frozen["excluded_development_ids"])
        if official["data"] != frozen["data"] or official["ids"] != frozen["ids"]:
            raise ValueError("held-out AOE split does not match the freeze")
        if ids and set(ids) - set(frozen["ids"]):
            raise ValueError("test IDs must be covered by the freeze")
        ids = ids or frozen["ids"]
    records = select(split, ids)
    pricing = load(ROOT / config["pricing"])
    prices = pricing_table(pricing, live=live)
    if live and ((config["provider"], config["model"], "generation") not in prices
                 or (config["retriever"] != "bm25" and ("openai", config["embedding_model"], "embedding") not in prices)):
        raise ValueError("no verified billing profile for the selected models")
    estimate = preflight(config, records, prices)
    if args.command == "preflight":
        if args.output:
            save(args.output, estimate)
        return estimate
    authorized = getattr(args, "max_cost_usd", None)
    if live and (authorized is None or amount(authorized) <= 0):
        raise ValueError("live execution requires a positive --max-cost-usd")
    api_key = vector_key = None
    if live:
        _, api_key = live_settings(ROOT / ".env", model_override=config["model"], provider=config["provider"])
        vector_key = embedding_key(ROOT / ".env") if config["retriever"] != "bm25" else None
        if not api_key or (config["retriever"] != "bm25" and not vector_key):
            raise ValueError("missing credentials for the selected provider or embedding model")
    experiment_id = identifier(args.experiment_id or f"{config['condition'].lower()}-{uuid4().hex[:12]}")
    root = args.output_root / experiment_id
    revision, dirty = benchmark_git_state()
    files = sorted(Path(__file__).parent.glob("*.py")) + [ROOT / path for path in ("llm.py", "benchmark.py", "prompts.py",
                   "embeddings.py", "methods/deepread_adapter.py", "experiments/accounting.py", "evaluation/aoe.py")]
    config_eval = load(EVALUATION_CONFIG)
    manifest = {"schema_version": "aoe-phase2-experiment-v1", "experiment_id": experiment_id, "config": config,
                "live": live, "max_cost_usd": authorized, "split": split, "instances": [r["record_id"] for r in records],
                "code": {"git_revision": revision, "dirty": dirty, "files": {p.relative_to(ROOT).as_posix(): digest_bytes(p.read_bytes()) for p in files}},
                "dataset": data_contract(split, records), "evaluation_config": config_eval, "pricing": pricing,
                "holdout_freeze_sha256": None if frozen is None else fingerprint(frozen),
                "deepread_revision": DEEPREAD_REVISION, "prompt_version": PROMPT_VERSION, "graph_version": GRAPH_VERSION,
                "sampling": {"provider_default_decoding": True, "seed_control": False, "selection": [1, 1]}}
    generation_cap = estimate["max_generation_calls"]
    embedding_cap = len(records) * (1 + config["trajectories"]) * config["max_embedding_attempts"]
    limits = {"max_generation_attempts": generation_cap, "max_embedding_attempts": embedding_cap,
              "request_timeout_seconds": config["request_timeout_seconds"], "instance_timeout_seconds": config["instance_timeout_seconds"]}
    if live:
        limits["max_cost_usd"] = authorized
    ledger = FinalizationLedger(limits, prices, deadline=perf_counter() + config["campaign_timeout_seconds"])
    if live and config["condition"] != "DR-BASE":
        ledger.final_reservation = amount(estimate["finalization_headroom_per_instance_usd"]) / (config["trajectories"] * config["generations"])
    with writer_lock(root):
        store = RunStore(root, manifest, ledger, (api_key, vector_key))
        save(root / "preflight.json", estimate, immutable=True)
        summaries, evaluations = [], []
        for record in records:
            directory = root / "instances" / record["record_id"]
            task, documents = prepare_input("aoe", record, AOE)
            store.start_instance()
            run_instance(task, documents, record["task"], {**config, "live": live}, store, directory, api_key, vector_key)
            sampling, assessed = publish_instance(directory, record, config_eval, config["trajectories"], config["generations"])
            trace_root = directory / "trajectories"
            traces = [load(path) for path in sorted(trace_root.glob("*/trace.json"))]
            if config["condition"] == "DR-BASE":
                base_sample = load(trace_root / "1" / "sample-1.json")
                base_trace = base_sample["trace"]
                tool_actions = sum(event["event"] == "tool_call" for event in base_trace.get("events", []))
                policy_calls = len(base_sample["calls"])
                terminations = [base_trace.get("termination_reason") or base_sample["status"]]
            else:
                tool_actions = sum(trace["actions"] for trace in traces)
                policy_calls = sum(trace["policy_calls"] for trace in traces)
                terminations = [trace["termination"] for trace in traces]
            summaries.append({"instance_id": record["record_id"], "sampling": sampling, "tool_actions": tool_actions,
                              "policy_inferences": policy_calls, "termination": terminations,
                              "coverage_by_trajectory": [trace.get("coverage", {}) for trace in traces]})
            evaluations.append(assessed)
        resources = store.resources()
        save(root / "resources.json", resources)
        result = {"experiment_id": experiment_id, "path": str(root), "live": live, "instances": summaries,
                  "evaluation": summarize(evaluations), "resources": {"generation": resources["generation"],
                  "embedding": resources["embedding"], "remaining_budget_usd": resources["remaining_budget_usd"]}}
        save(root / "summary.json", result)
        body = (f"# {experiment_id}\n\nAOE {split} · {config['condition']} · {'live' if live else 'simulated'}\n\n"
                f"- Macro Row F1: {result['evaluation']['macro_row_f1']}\n"
                f"- Macro Cell F1 (lower alignment bound): {result['evaluation']['macro_cell_f1']}\n"
                f"- Generation request records: {resources['generation']['logical_calls']}\n"
                f"- Estimated reconciled cost (USD): {resources['totals']['estimated_cost_usd']}\n"
                "- See `resources.json` for retained reservations and incomplete provider usage.\n")
        atomic(root / "report.md", body.encode("utf-8"))
        return {"experiment_id": experiment_id, "path": str(root), "live": live, "instances": len(summaries),
                "samples": sum(item["sampling"]["accepted_samples"] for item in summaries),
                "generation_requests": resources["generation"]["logical_calls"],
                "provider_attempts": resources["totals"]["observed_attempts"]}


def reanalyze(args):
    root = args.output_root / identifier(args.experiment_id)
    manifest = load(root / "manifest.json")
    t, n = args.trajectories, args.generations
    if not (1 <= t <= manifest["config"]["trajectories"] and 1 <= n <= manifest["config"]["generations"]):
        raise ValueError("requested T and N must be within the archived sample grid")
    if args.diagnostic_replicates < 0:
        raise ValueError("diagnostic replicates must be nonnegative")
    records = select(manifest["split"], manifest["instances"])
    if data_contract(manifest["split"], records) != manifest["dataset"]:
        raise ValueError("AOE snapshot does not match the archived experiment")
    path = root / "analyses" / f"t{t}-n{n}-{uuid4().hex[:8]}"
    for record in records:
        instance_id = record["record_id"]
        groups, statuses, first = build_sample_graphs(root / "instances" / instance_id, t, n)
        analysis = analyze(groups, first)
        if args.diagnostic_replicates:
            analysis["sampling_diagnostics"] = sampling_diagnostics(groups, args.diagnostic_replicates, args.diagnostic_seed)
        analysis["sampling"] = {"requested_samples": t * n, "accepted_samples": sum(map(len, groups)), "by_status": dict(statuses)}
        annotate(path / instance_id, analysis)
        assessment = evaluate_prediction(record, graph_to_table(first) if first else None, analysis, instance_id, manifest["evaluation_config"])
        save(path / instance_id / "evaluation.json", assessment)
    result = {"experiment_id": args.experiment_id, "path": str(path), "trajectories": t, "generations": n,
              "diagnostic_replicates": args.diagnostic_replicates, "diagnostic_seed": args.diagnostic_seed, "created_at": now()}
    save(path / "manifest.json", result, immutable=True)
    return result


def compare(args):
    baseline = args.output_root / identifier(args.baseline)
    trial = args.output_root / identifier(args.trial)
    left, right = load(baseline / "manifest.json"), load(trial / "manifest.json")
    if any(left[key] != right[key] for key in ("live", "split", "dataset", "instances", "evaluation_config")) or any(
            left["config"][key] != right["config"][key] for key in ("provider", "model", "retriever", "retrieval_top_k")):
        raise ValueError("paired comparison requires equal AOE instances, evaluator, model and retrieval settings")
    foundation, candidate = [load(path / "summary.json")["evaluation"] for path in (baseline, trial)]
    fields = ("macro_row_f1", "macro_cell_f1", "format_valid_rate")
    deltas = {key: None if candidate[key] is None or foundation[key] is None else candidate[key] - foundation[key] for key in fields}
    baseline_summary, trial_summary = [load(path / "summary.json")["resources"] for path in (baseline, trial)]
    return {"baseline": args.baseline, "trial": args.trial, "delta": deltas,
            "review_replay": any(deltas[key] is not None and deltas[key] < -0.05 for key in fields[:2]),
            "cost_caps_match": left["max_cost_usd"] == right["max_cost_usd"],
            "resources": {"baseline": baseline_summary, "trial": trial_summary},
            "action_caps_match": (left["config"]["condition"] != "DR-BASE" or left["config"]["base_match_action_budget"]) and
                                         left["config"]["max_elementary_actions"] == right["config"]["max_elementary_actions"]}


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("smoke", "preflight", "run", "reanalyze", "compare", "freeze"):
        command = commands.add_parser(name)
        if name != "freeze":
            command.add_argument("--output-root", type=Path, default=OUTPUT)
        if name in {"smoke", "run", "reanalyze"}:
            command.add_argument("--experiment-id", required=name == "reanalyze")
        if name in {"preflight", "run", "freeze"}:
            command.add_argument("--config", type=Path, default=PILOT_CONFIG)
            command.add_argument("--condition", choices=PRESETS)
        if name in {"preflight", "run"}:
            command.add_argument("--split", choices=("pilot", "test"), default="pilot")
            command.add_argument("--instance", action="append")
        if name == "run":
            command.add_argument("--live", action="store_true")
            command.add_argument("--max-cost-usd")
            command.add_argument("--freeze", type=Path)
        if name in {"preflight", "freeze"}:
            command.add_argument("--output", type=Path, required=name == "freeze")
        if name == "freeze":
            command.add_argument("--development-instance", action="append", default=[])
        if name == "reanalyze":
            command.add_argument("--trajectories", type=int, required=True)
            command.add_argument("--generations", type=int, required=True)
            command.add_argument("--diagnostic-replicates", type=int, default=0)
            command.add_argument("--diagnostic-seed", type=int, default=42)
        if name == "compare":
            command.add_argument("--baseline", required=True)
            command.add_argument("--trial", required=True)
    return root


def main(argv=None):
    from json import dumps

    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.command == "reanalyze":
            result = reanalyze(args)
        elif args.command == "compare":
            result = compare(args)
        elif args.command == "freeze":
            result = freeze_holdout(configuration(args.config, args.condition), args.development_instance)
            save(args.output, result, immutable=True)
        else:
            result = run(args)
    except (OSError, ValueError, InvalidOperation, PersistenceFailure) as error:
        cli.error(str(error))
    print(dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
