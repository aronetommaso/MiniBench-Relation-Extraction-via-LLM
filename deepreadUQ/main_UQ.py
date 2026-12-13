"""Run and reproduce DeepRead UQ experiments on the existing MiniBench AOE snapshot."""

import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
from time import perf_counter
from uuid import uuid4

from benchmark import CACHE, DATA, RESULTS, ROOT, benchmark_git_state, prepare_input, read_records
from embeddings import EmbeddingError
from evaluation.common import digest_bytes, fingerprint
from experiments.accounting import Ledger, CampaignStop, amount, pricing_table
from experiments.persistence import PersistenceFailure, atomic, now, save, writer_lock
from llm import embedding_key, live_settings
from methods.deepread_adapter import DEEPREAD_REVISION, RETRIEVAL_MODES, load_upstream

from .artifacts import FinalizationLedger, RunStore, annotate, load
from .assessment import evaluate_prediction, summarize
from .campaign import campaign_contract, campaign_limit
from .diagnostics import checkpoint_timeline, trajectory_report
from .exploration import PROMPT_VERSION
from .pilot_analysis import all_sample_evaluations, paired_metrics, scientific_diagnostics, summarize_samples
from .sampling import build_sample_graphs, retrieval, run_instance, graph_path
from .reliability import enabled, selection
from .table_graph import NORMALIZATION_VERSION, VERSION as GRAPH_VERSION, graph_to_table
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
    "blind_online_uq": False, "kg_in_finalization": False, "checkpoint_samples": 3, "max_checkpoints": 2,
    "checkpoint_triggers": ["stop", "conflict", "new_record", "unsupported", "stagnation"],
}
PRESETS = {
    "DR-BASE": {"trajectories": 1, "generations": 1, "max_policy_calls": 10, "concurrency": 1,
                "max_actions_per_block": 1, "coverage": False, "diversity": False, "discovery": False,
                "adaptive_stop": False, "intermediate_kg": False, "evidence_proxies": False, "online_uq": False,
                "blind_online_uq": False, "kg_in_finalization": False},
    "DR-REPLAY": {"trajectories": 1, "generations": 1}, "DR-UQ": {}, "DR-ASYNC": {"concurrency": 5},
    "BMS-2": {"max_actions_per_block": 2}, "BMS-3": {"max_actions_per_block": 3, "concurrency": 5}, "BMS-5": {"max_actions_per_block": 5},
    "BMS-ADAPTIVE": {"max_actions_per_block": 5}, "DR-COVERAGE": {"coverage": True},
    "BMS-3-STOP": {"max_actions_per_block": 3, "concurrency": 5, "adaptive_stop": True},
    "DR-DIVERSE": {"diversity": True}, "DR-DISCOVERY": {"discovery": True}, "DR-STOP": {"adaptive_stop": True},
    "DR-KG": {"intermediate_kg": True}, "DR-KG-PROXY": {"intermediate_kg": True, "evidence_proxies": True},
    "DR-KG-FINAL": {"intermediate_kg": True, "kg_in_finalization": True},
    "DR-KG-UQ": {"intermediate_kg": True, "evidence_proxies": True, "online_uq": True},
    "DR-KG-UQ-BLIND": {"intermediate_kg": True, "evidence_proxies": True, "online_uq": True, "blind_online_uq": True},
    "DR-KG-RARITY": {"intermediate_kg": True, "evidence_proxies": True, "online_uq": True, "online_feedback_signal": "rarity"},
    "DR-FULL": {"coverage": True, "diversity": True, "discovery": True, "adaptive_stop": True, "intermediate_kg": True,
                "evidence_proxies": True, "online_uq": True, "max_actions_per_block": 3, "concurrency": 5},
}


def identifier(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", value) or value.endswith("."):
        raise ValueError(f"invalid identifier: {value}")
    return value


OUTPUT_CAPS = {"max_policy_output_tokens", "max_final_output_tokens"}


def configuration(path, condition=None):
    supplied = load(path) if path else {}
    if not isinstance(supplied, dict) or set(supplied) - DEFAULTS.keys() - OUTPUT_CAPS - {"checkpoint_union_shadow", "runtime_protocol"}:
        raise ValueError("configuration must be a JSON object with supported keys")
    condition = condition or supplied.get("condition", "DR-UQ")
    if not isinstance(condition, str) or condition not in PRESETS:
        raise ValueError("unknown experiment condition")
    config = {**DEFAULTS, **supplied, **PRESETS[condition], "condition": condition}
    if config.get("runtime_protocol", "legacy") not in {"legacy", "reliability-v1"}:
        raise ValueError("unsupported runtime protocol")
    if enabled(config):
        if condition not in {"DR-UQ", "DR-REPLAY", "BMS-3"} or any(config[k] for k in (
                "online_uq", "intermediate_kg", "adaptive_stop", "discovery", "diversity")):
            raise ValueError("reliability-v1 requires isolated DR-UQ, DR-REPLAY or BMS-3 without adaptive STOP or KG")
        config.setdefault("max_policy_output_tokens", 4096)
        config.setdefault("max_final_output_tokens", 8192)
    if condition == "DR-BASE" and config["base_match_action_budget"]:
        config["max_policy_calls"] = supplied.get("max_policy_calls", config["max_policy_calls"])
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
    for key in OUTPUT_CAPS.intersection(config):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if "checkpoint_union_shadow" in config and type(config["checkpoint_union_shadow"]) is not bool:
        raise ValueError("checkpoint_union_shadow must be Boolean")
    if condition == "DR-BASE" and "max_final_output_tokens" in config:
        raise ValueError("DR-BASE uses a shared native request loop with no separate final output cap")
    if config["provider"] not in {"openai", "gemini"} or config["retriever"] not in RETRIEVAL_MODES:
        raise ValueError("unknown provider or retriever")
    if config["max_actions_per_block"] not in {1, 2, 3, 5}:
        raise ValueError("max_actions_per_block must be 1, 2, 3, or 5")
    triggers = config["checkpoint_triggers"]
    if not isinstance(triggers, list) or not all(isinstance(item, str) and item in DEFAULTS["checkpoint_triggers"] for item in triggers):
        raise ValueError("invalid checkpoint triggers")
    if config["checkpoint_samples"] < 2 or (config["blind_online_uq"] and not config["online_uq"]):
        raise ValueError("online uncertainty requires at least two samples and an enabled sampler")
    if (config["evidence_proxies"] or config["kg_in_finalization"]) and not config["intermediate_kg"]:
        raise ValueError("evidence-risk signals and KG finalization require intermediate_kg")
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
        baseline = {**config, **PRESETS["DR-BASE"], "condition": "DR-BASE"}
        if baseline["base_match_action_budget"]:
            baseline["max_policy_calls"] = config["max_policy_calls"]
        sets = [config, baseline]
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
    final_attempts = 2 if enabled(config) else 1
    per_instance = t * (config["max_policy_calls"] + (0 if baseline else n * final_attempts + checkpoints))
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
    generation_reserve = final_headroom = concurrent_headroom = None
    if generation:
        ledger = Ledger({"max_generation_attempts": calls, "max_cost_usd": "10000000"}, prices)
        reservations = {}
        for phase in ("policy", "final"):
            reservation, _, _ = ledger.reserve("generation", config["provider"], {
                "model": config["model"],
                "max_output_tokens": config.get(f"max_{phase}_output_tokens", config["max_output_tokens"]),
            })
            reservations[phase] = amount(reservation)
        generation_reserve = len(records) * t * (reservations["policy"] * config["max_policy_calls"] +
                             (0 if baseline else reservations["final"] * (n * final_attempts + checkpoints)))
        final_headroom = str(reservations["final"] * t * n * final_attempts) if not baseline else "0"
        worker_reserve = max(reservations.values()) if checkpoints else reservations["policy"]
        concurrent_headroom = str(amount(final_headroom) + worker_reserve * min(config["concurrency"], t))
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
            "finalization_and_concurrent_policy_headroom_per_instance_usd": concurrent_headroom,
            "embedding_projection_upper_usd": None if embedding_bound is None else str(embedding_bound),
            "combined_projection_upper_usd": combined, "paid_evaluation": False}


def instance_results(source, record, evaluation_config, trajectories, generations, *, replicates=0, seed=42, graphs_output=None,
                     with_fallback=False):
    groups, statuses, selected = build_sample_graphs(source, record, trajectories, generations, graphs_output=graphs_output)
    requested = trajectories * generations
    accepted = sum(map(len, groups["raw"]))
    sampling = {"requested_trajectories": trajectories, "requested_samples": requested,
                "accepted_samples": accepted, "completion_rate": accepted / requested,
                "failure_rate": 1 - accepted / requested, "by_status": dict(statuses)}
    if with_fallback:
        sampling["effective_samples_per_trajectory"] = [len(g) for g in groups["raw"]]
        sampling["effective_trajectories"] = sum(bool(g) for g in groups["raw"])
    results = {}
    for name, grid in groups.items():
        graph = selected[name]
        prediction = graph_to_table(graph) if graph is not None else None
        analysis = {**analyze(grid, graph), "representation": name, "sampling": sampling}
        if name == "normalized":
            analysis["normalization_version"] = NORMALIZATION_VERSION
        if replicates:
            analysis["sampling_diagnostics"] = sampling_diagnostics(grid, replicates, seed)
        assessed = evaluate_prediction(record, prediction, analysis, source.name, evaluation_config, representation=name)
        results[name] = {"analysis": analysis, "prediction": prediction, "evaluation": assessed}
        if with_fallback:
            picked = selection(source, trajectories, generations)
            fallback = picked["fallback"]
            fallback_graph = None
            if fallback is not None:
                sample_path = source / "trajectories" / str(fallback["trajectory"]) / f"sample-{fallback['generation']}.json"
                fallback_graph = load(graph_path(sample_path, name))
            fallback_prediction = graph_to_table(fallback_graph) if fallback_graph is not None else None
            fallback_analysis = analyze(grid, fallback_graph)
            results[name]["fallback"] = {"selection": picked, "prediction": fallback_prediction,
                "evaluation": evaluate_prediction(record, fallback_prediction, fallback_analysis, source.name,
                                                  evaluation_config, representation=name)}
    return sampling, results


def publish_instance(root, results):
    for name, scoped in results.items():
        suffix = "" if name == "raw" else ".normalized"
        annotate(root, scoped["analysis"], suffix=suffix)
        save(root / f"prediction{suffix}.json", scoped["prediction"])
        save(root / f"evaluation{suffix}.json", scoped["evaluation"])
        if "fallback" in scoped:
            save(root / f"fallback{suffix}.json", scoped["fallback"])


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
    campaign_path = getattr(args, "campaign_plan", None)
    if live and config["online_uq"] and not campaign_path:
        raise ValueError("online feedback requires a cumulative --campaign-plan")
    if campaign_path and (not live or not args.experiment_id):
        raise ValueError("a campaign plan requires live mode and an explicit experiment ID")
    campaign = campaign_contract(campaign_path) if campaign_path else None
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
    cache_mode = "cold_run_local" if getattr(args, "cold_embedding_cache", False) else "shared"
    manifest = {"schema_version": "aoe-phase2-experiment-v1", "experiment_id": experiment_id, "config": config,
                "live": live, "max_cost_usd": authorized, "split": split, "instances": [r["record_id"] for r in records],
                "embedding_cache_mode": cache_mode,
                "code": {"git_revision": revision, "dirty": dirty, "files": {p.relative_to(ROOT).as_posix(): digest_bytes(p.read_bytes()) for p in files}},
                "dataset": data_contract(split, records), "evaluation_config": config_eval, "pricing": pricing,
                "holdout_freeze_sha256": None if frozen is None else fingerprint(frozen),
                "deepread_revision": DEEPREAD_REVISION, "prompt_version": PROMPT_VERSION, "graph_version": GRAPH_VERSION,
                "normalization_version": NORMALIZATION_VERSION,
                "sampling": {"provider_default_decoding": True, "seed_control": False, "selection": [1, 1]}}
    if getattr(args, "defer_finalization", False):
        manifest["execution_protocol"] = "exploration-only/responses-batch-finals-v1"
    if (enabled(config) or getattr(args, "cumulative_resume", False)) and (root / "manifest.json").exists():
        if not getattr(args, "resume", False):
            raise ValueError("reliability executions require explicit --resume")
        existing = load(root / "manifest.json")
        approvals = [load(p)["phase_budget_usd"] for p in (root / "authorizations").glob("*.json")]
        if amount(authorized or "0") < max([amount(existing["max_cost_usd"] or "0"), *map(amount, approvals)]):
            raise ValueError("resume requires the same or higher cumulative phase budget")
        manifest["max_cost_usd"] = existing["max_cost_usd"]
    elif (enabled(config) or getattr(args, "cumulative_resume", False)) and getattr(args, "resume", False):
        raise ValueError("cannot resume a missing reliability execution")
    if config["online_uq"]:
        manifest["checkpoint_protocol"] = "aoe-current-state-feedback-v2"
    if campaign:
        manifest["campaign"] = {"id": campaign["campaign_id"], "sha256": fingerprint(campaign)}
    generation_cap = estimate["max_generation_calls"]
    embedding_cap = len(records) * (1 + config["trajectories"]) * config["max_embedding_attempts"]
    limits = {"max_generation_attempts": generation_cap, "max_embedding_attempts": embedding_cap,
              "request_timeout_seconds": config["request_timeout_seconds"], "instance_timeout_seconds": config["instance_timeout_seconds"]}
    with campaign_limit(args.output_root, experiment_id, authorized, campaign) as ceiling, writer_lock(root):
        effective = getattr(args, "effective_cost_usd", None)
        if enabled(config) and effective is not None:
            ceiling = str(min(amount(ceiling), amount(effective)))
        if live:
            limits["max_cost_usd"] = ceiling
        if live and enabled(config) and not getattr(args, "defer_finalization", False) and not (root / "manifest.json").exists() and amount(ceiling) < amount(
                estimate["finalization_and_concurrent_policy_headroom_per_instance_usd"]):
            raise ValueError("phase or remaining campaign budget cannot cover the declared concurrent finalization reserves")
        ledger = FinalizationLedger(limits, prices, deadline=perf_counter() + config["campaign_timeout_seconds"])
        if live and config["condition"] != "DR-BASE" and not getattr(args, "defer_finalization", False):
            ledger.final_reservation = amount(estimate["finalization_headroom_per_instance_usd"]) / (
                config["trajectories"] * config["generations"] * (2 if enabled(config) else 1))

        store = RunStore(root, manifest, ledger, (api_key, vector_key))
        if enabled(config) and live:
            approval = {"phase_budget_usd": authorized, "effective_budget_usd": ceiling}
            save(root / "authorizations" / f"{fingerprint(approval)}.json", approval, immutable=True)
        save(root / "preflight.json", estimate, immutable=True)
        summaries, raw_evaluations, normalized_evaluations = [], [], []
        runtime = {**config, "live": live, "defer_finalization": bool(getattr(args, "defer_finalization", False))}
        if cache_mode == "cold_run_local":
            runtime["embedding_cache_dir"] = root / "embedding-cache"
        for record in records:
            directory = root / "instances" / record["record_id"]
            task, documents = prepare_input("aoe", record, AOE)
            store.start_instance()
            run_instance(task, documents, record["task"], runtime, store, directory, api_key, vector_key)
            if runtime["defer_finalization"]:
                summaries.append({"instance_id": record["record_id"], "finalization": "deferred-to-responses-batch"})
                continue
            sampling, results = instance_results(directory, record, config_eval, config["trajectories"], config["generations"],
                                                 with_fallback=enabled(config))
            publish_instance(directory, results)
            trace_root = directory / "trajectories"
            traces = [load(path) for path in sorted(trace_root.glob("*/trace.json"))]
            if config["condition"] == "DR-BASE":
                base_sample = load(trace_root / "1" / "sample-1.json")
                base_trace = base_sample["trace"]
                tool_actions = sum(event["event"] == "tool_call" for event in base_trace.get("events", []))
                turns = base_sample["calls"]
                terminations = [base_trace.get("termination_reason") or base_sample["status"]]
                final_turns = []
            else:
                tool_actions = sum(trace["actions"] for trace in traces)
                turns = [call for trace in traces for call in trace.get("calls", [])]
                terminations = [trace["termination"] for trace in traces]
                final_turns = [call for path in trace_root.glob("*/sample-*.json") if not path.name.endswith(".graph.json")
                               for call in load(path).get("calls", [])]
            summaries.append({"instance_id": record["record_id"], "sampling": sampling, "tool_actions": tool_actions,
                              "policy_requests": len(turns), "policy_inferences": inference_count(turns), "termination": terminations,
                              "separate_finalization_requests": len(final_turns),
                              "separate_finalization_inferences": inference_count(final_turns),
                              "native_finalization_in_policy_request": config["condition"] == "DR-BASE" and terminations == ["final_answer"],
                              "coverage_by_trajectory": [trace.get("coverage", {}) for trace in traces],
                              **policy_event_counts(traces)})
            raw_evaluations.append(results["raw"]["evaluation"])
            normalized_evaluations.append(results["normalized"]["evaluation"])
        resources = store.resources()
        save(root / "resources.json", resources)
        if runtime["defer_finalization"]:
            result = {"experiment_id": experiment_id, "path": str(root), "live": live, "instances": summaries,
                      "resources": resources, "finalization": "deferred-to-responses-batch"}
            save(root / "exploration-summary.json", result)
            return result
        if config["condition"] != "DR-BASE":
            for record in records:
                path = root / "instances" / record["record_id"]
                report = trajectory_report(path, record, config["trajectories"], config["generations"], resources)
                save(path / "trajectory_report.json", report)
                if config["online_uq"]:
                    for location in sorted((path / "trajectories").iterdir()):
                        save(location / "checkpoint_timeline.json",
                             checkpoint_timeline(location, record, config["generations"], config_eval), immutable=True)
        result = {"experiment_id": experiment_id, "path": str(root), "live": live, "instances": summaries,
                  "evaluation": summarize(raw_evaluations), "evaluation_normalized": summarize(normalized_evaluations),
                  "resources": {"generation": resources["generation"],
                  "embedding": resources["embedding"], "remaining_budget_usd": resources["remaining_budget_usd"]}}
        save(root / "summary.json", result)
        body = (f"# {experiment_id}\n\nAOE {split} · {config['condition']} · {'live' if live else 'simulated'}\n\n"
                f"- Macro Row F1: {result['evaluation']['macro_row_f1']}\n"
                f"- Macro Cell F1 (lower alignment bound): {result['evaluation']['macro_cell_f1']}\n"
                f"- Normalized Macro Row F1: {result['evaluation_normalized']['macro_row_f1']}\n"
                f"- Normalized Macro Cell F1 (lower alignment bound): {result['evaluation_normalized']['macro_cell_f1']}\n"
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
    sample_rows = []
    for record in records:
        instance_id = record["record_id"]
        output = path / instance_id
        _, results = instance_results(root / "instances" / instance_id, record, manifest["evaluation_config"], t, n,
                                      replicates=0 if args.all_samples else args.diagnostic_replicates, seed=args.diagnostic_seed,
                                      graphs_output=output / "graphs")
        publish_instance(output, results)
        if args.all_samples:
            source = root / "instances" / instance_id
            sample_rows.extend(all_sample_evaluations(source, output, record, manifest["evaluation_config"], t, n, results))
            grids = [(t, n), *([(3, 3), (5, 3)] if t >= 5 and n >= 5 else [])]
            scientific_diagnostics(source, output, record, grids, args.diagnostic_replicates, args.diagnostic_seed)
    result = {"experiment_id": args.experiment_id, "path": str(path), "trajectories": t, "generations": n,
              "diagnostic_replicates": args.diagnostic_replicates, "diagnostic_seed": args.diagnostic_seed,
              "all_samples": args.all_samples, "created_at": now()}
    if args.all_samples:
        save(path / "all_samples_summary.json", summarize_samples(sample_rows))
    save(path / "manifest.json", result, immutable=True)
    return result


def inference_count(calls):
    return sum(bool(call.get("api_attempts") or call.get("simulated")) for call in calls)


def policy_event_counts(traces):
    events = [event for trace in traces for event in trace.get("events", [])]
    return {"invalid_policy_decisions": sum(event["kind"] == "invalid_plan" for event in events),
            "recovered_policy_decisions": sum(any(event.get("parsing", {}).values()) for event in events if event["kind"] == "plan"),
            "structured_policy_decisions": sum(event.get("format") == "json_schema" for event in events if event["kind"] == "plan")}


def comparison_snapshot(directory, manifest):
    summaries = load(directory / "summary.json")["instances"]
    resources = load(directory / "resources.json")
    records = select(manifest["split"], manifest["instances"])
    if data_contract(manifest["split"], records) != manifest["dataset"]:
        raise ValueError("AOE snapshot does not match the compared experiments")
    fields = ("u_tot", "u_gen", "u_exploration", "beta", "classes")
    instances = []
    for record, summary in zip(records, summaries, strict=True):
        source = directory / "instances" / record["record_id"]
        _, results = instance_results(source, record, manifest["evaluation_config"],
                                      manifest["config"]["trajectories"], manifest["config"]["generations"])
        metrics = {}
        for name, result in results.items():
            archived = source / "evaluation.json"
            score = load(archived) if name == "raw" and archived.exists() else result["evaluation"]
            fixed = score["metrics"]["fixed_slot_cells"]["lower"]
            metrics[name] = {"row_f1": score["metrics"]["rows"]["f1"], "cell_f1": fixed["f1"] if fixed else None,
                             "graph_uncertainty": {k: result["analysis"]["graph"][k] for k in fields}}
        traces = [load(path) for path in sorted((source / "trajectories").glob("*/trace.json"))]
        instances.append({key: summary[key] for key in ("instance_id", "sampling", "policy_inferences", "tool_actions", "termination")} |
                         policy_event_counts(traces) | {"representations": metrics})
    totals = resources["totals"]
    return {"estimated_cost_usd": totals["estimated_cost_usd"], "retained_reservations_usd": totals["retained_reservations_usd"],
            "cost_complete": totals["cost_complete"], "instances": instances}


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
    snapshots = {"baseline": comparison_snapshot(baseline, left), "trial": comparison_snapshot(trial, right)}
    result = {"baseline": args.baseline, "trial": args.trial, "delta": deltas,
            "review_replay": any(deltas[key] is not None and deltas[key] < -0.05 for key in fields[:2]),
            "cost_caps_match": left["max_cost_usd"] == right["max_cost_usd"],
            "resources": {"baseline": baseline_summary, "trial": trial_summary}, "comparison": snapshots,
            "normalization_version": NORMALIZATION_VERSION,
            "policy_caps_match": left["config"]["max_policy_calls"] == right["config"]["max_policy_calls"],
            "action_caps_match": (left["config"]["condition"] != "DR-BASE" or left["config"]["base_match_action_budget"]) and
                                         left["config"]["max_elementary_actions"] == right["config"]["max_elementary_actions"]}
    if args.baseline_analysis and args.trial_analysis:
        result["all_sample_comparison"] = paired_metrics(baseline, trial, args.baseline_analysis, args.trial_analysis)
    elif args.baseline_analysis or args.trial_analysis:
        raise ValueError("supply both all-sample analysis paths")
    if args.output:
        save(args.output, result)
    return result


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
            command.add_argument("--campaign-plan", type=Path)
            command.add_argument("--freeze", type=Path)
            command.add_argument("--resume", action="store_true")
            command.add_argument("--cold-embedding-cache", action="store_true", help="Use an isolated embedding cache for the experiment.")
        if name in {"preflight", "freeze"}:
            command.add_argument("--output", type=Path, required=name == "freeze")
        if name == "freeze":
            command.add_argument("--development-instance", action="append", default=[])
        if name == "reanalyze":
            command.add_argument("--trajectories", type=int, required=True)
            command.add_argument("--generations", type=int, required=True)
            command.add_argument("--diagnostic-replicates", type=int, default=0)
            command.add_argument("--diagnostic-seed", type=int, default=42)
            command.add_argument("--all-samples", action="store_true", help="Score archived samples and report statistical sensitivity.")
        if name == "compare":
            command.add_argument("--baseline", required=True)
            command.add_argument("--trial", required=True)
            command.add_argument("--output", type=Path)
            command.add_argument("--baseline-analysis", type=Path)
            command.add_argument("--trial-analysis", type=Path)
    recovery = commands.add_parser("recover-finals", help="Plan or recover only failed final calls.")
    recovery.add_argument("--output-root", type=Path, default=OUTPUT)
    recovery.add_argument("--experiment-id", required=True)
    recovery.add_argument("--destination", type=Path, required=True)
    recovery.add_argument("--max-final-output-tokens", type=int)
    mode = recovery.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--simulate", action="store_true")
    recovery.add_argument("--max-cost-usd")
    recovery.add_argument("--campaign-plan", type=Path)
    sese = commands.add_parser("sese", help="Hard SeSE and final-answer-only pilot commands.")
    sese.add_argument("arguments", nargs=argparse.REMAINDER)
    decisions = commands.add_parser("decisions", help="Decisions calibration and isolated BMS pilot.")
    decisions.add_argument("arguments", nargs=argparse.REMAINDER)
    reliability = commands.add_parser("reliability", help="Prepare, run and audit the isolated runtime reliability study.")
    reliability.add_argument("action", choices=("prepare", "preflight", "run", "resume", "status", "analyze", "semantic-preflight"))
    reliability.add_argument("--workspace", type=Path, default=OUTPUT / "runtime-reliability-preparation-v2")
    reliability.add_argument("--output-root", type=Path, default=OUTPUT / "runtime-reliability-live-v1")
    reliability.add_argument("--phase", choices=("recovery", "micro-pilot"), default="recovery")
    reliability.add_argument("--approve-plan")
    reliability.add_argument("--max-cost-usd")
    reliability.add_argument("--campaign-max-cost-usd")
    return root


def main(argv=None):
    from json import dumps

    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.command == "decisions":
            from .decisions_pilot import main as decisions_main
            decisions_main(args.arguments)
            return 0
        elif args.command == "sese":
            from .sese_pilot import main as sese_main
            result = sese_main(args.arguments)
            return 0
        elif args.command == "reliability":
            from .reliability_study import main as reliability_main
            result = reliability_main(args)
        elif args.command == "recover-finals":
            from .recovery import recover

            result = recover(args)
        elif args.command == "reanalyze":
            result = reanalyze(args)
        elif args.command == "compare":
            result = compare(args)
        elif args.command == "freeze":
            result = freeze_holdout(configuration(args.config, args.condition), args.development_instance)
            save(args.output, result, immutable=True)
        else:
            result = run(args)
    except CampaignStop as error:
        cli.error(f"{error.status}: {error}. Pending reliability slots can be resumed with explicit budget approval.")
    except (OSError, ValueError, InvalidOperation, PersistenceFailure) as error:
        cli.error(str(error))
    print(dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
