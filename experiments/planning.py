"""Deterministic experiment plans and offline preflight."""

from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import platform
import re
import subprocess
from tempfile import TemporaryDirectory

import audit_aoe
import benchmark
from embeddings import Embeddings
from evaluation.common import dataset_artifact_hashes, digest_bytes, fingerprint, strict_json
from methods.rlm_runtime.client import MODELS_BY_PROVIDER
from methods.rlm_runtime.environment import IMAGE, DockerEnvironment
from tokenization import VOCABULARY_FILE, load_tokenizer

from .accounting import amount, pricing_table


METHOD_OPTIONS = {"max_input_tokens", "max_output_tokens", "max_rounds", "max_total_input_tokens"}
EXTRA_OPTIONS = {"vcl": set(),
                 "deepread": {"retrieval", "retrieval_top_k", "embedding_model", "embedding_batch_size",
                              "max_embedding_input_tokens", "max_embedding_api_attempts"},
                 "memagent": {"chunk_size", "memory_size", "max_memory_output_tokens"},
                 "rlm": {"rlm_sub_model", "rlm_max_iterations", "rlm_max_subcalls", "rlm_max_subcall_output_tokens",
                         "rlm_request_timeout", "rlm_cell_timeout", "rlm_timeout"}}
LIMITS = {"max_generation_attempts", "max_embedding_attempts", "request_timeout_seconds", "campaign_timeout_seconds",
          "instance_timeout_seconds", "max_cost_usd"}
REQUEST_TIMEOUT = 60
CONFIGURATION_IDS = {"vcl", "deepread_bm25", "deepread_vector", "deepread_hybrid", "memagent", "rlm"}
SANDBOX = {"image": IMAGE, "network": "none", "read_only": True, "cpu": 1, "memory_bytes": 1 << 30,
           "pids": 64, "user": "65532:65532", "ipc": "none", "container_pull": "never"}


def validate_id(value):
    reserved = {"con", "prn", "aux", "nul", *(f"{name}{i}" for name in ("com", "lpt") for i in range(10))}
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value) or value.lower() in reserved:
        raise ValueError("unsafe experiment ID")
    return value


def configuration_id(method):
    return f"deepread_{method.get('retrieval', 'bm25')}" if method["method"] == "deepread" else method["method"]


def validate_config(config):
    required = {"schema_version", "experiment_id", "split", "datasets", "backbones", "methods", "seed", "repetitions",
                "concurrency", "embedding_cache_policy", "regime"}
    if required - config.keys() or config.keys() - (required | {"instance_ids", "method_ids", "limits"}):
        raise ValueError("unknown or missing configuration fields")
    validate_id(config["experiment_id"])
    if config["schema_version"] != "experiment-config-v1" or config["split"] not in {"pilot", "test"}:
        raise ValueError("unsupported configuration version or split")
    if type(config["concurrency"]) is not int or config["concurrency"] != 1:
        raise ValueError("only sequential execution is supported")
    if type(config["seed"]) is not int or type(config["repetitions"]) is not int or config["repetitions"] <= 0:
        raise ValueError("invalid seed or repetition count")
    if config["regime"] not in {"native_workflow", "ablation"} or config["embedding_cache_policy"] not in {
        "cold_per_attempt", "shared_per_experiment",
    }:
        raise ValueError("unsupported regime or cache policy")
    if config["regime"] == "native_workflow" and (config["repetitions"] != 1 or config["embedding_cache_policy"] != "cold_per_attempt"):
        raise ValueError("the native regime requires one repetition and isolated cold caches")
    for field in ("datasets", "backbones", "methods"):
        if not isinstance(config[field], list) or not config[field]:
            raise ValueError(f"{field} must be a nonempty array")
    ds = config["datasets"]
    if len(set(ds)) != len(ds) or set(ds) - benchmark.DATASETS.keys():
        raise ValueError("unknown or duplicate dataset")
    for model in config["backbones"]:
        if set(model) != {"provider", "model"} or model["model"] not in MODELS_BY_PROVIDER.get(model["provider"], ()):
            raise ValueError("explicit locally supported provider/model pair required")
    if len({(b["provider"], b["model"]) for b in config["backbones"]}) != len(config["backbones"]):
        raise ValueError("duplicate backbone")
    for method in config["methods"]:
        name = method["method"]
        if name not in EXTRA_OPTIONS or set(method) - ({"method"} | METHOD_OPTIONS | EXTRA_OPTIONS[name]):
            raise ValueError("unknown or incompatible method options")
        for field, value in method.items():
            if field in {"method", "retrieval", "embedding_model", "rlm_sub_model"}:
                if not isinstance(value, str) or not value:
                    raise ValueError(f"invalid method field {field}")
            elif type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be a positive integer")
        if configuration_id(method) not in CONFIGURATION_IDS:
            raise ValueError("unsupported extraction configuration")
        if configuration_id(method) in {"deepread_vector", "deepread_hybrid"} and "embedding_model" not in method:
            raise ValueError("Vector and Hybrid require an explicit embedding model")
    ids = {configuration_id(method) for method in config["methods"]}
    if len(ids) != len(config["methods"]):
        raise ValueError("one effective configuration per comparison group is required")
    if len({m["embedding_model"] for m in config["methods"] if "embedding_model" in m}) > 1:
        raise ValueError("Vector and Hybrid must use the same embedding model")
    for field in ("instance_ids", "method_ids"):
        if field in config:
            values = config[field]
            if not isinstance(values, list) or not values or not all(isinstance(item, str) for item in values) or len(set(values)) != len(values):
                raise ValueError(f"invalid {field} filter")
    if "method_ids" in config and set(config["method_ids"]) - ids:
        raise ValueError("unknown method in method_ids")
    limits = config.get("limits", {})
    if not isinstance(limits, dict) or set(limits) - LIMITS:
        raise ValueError("unknown campaign limit")
    for key, value in limits.items():
        if key == "max_cost_usd":
            if amount(value) <= 0:
                raise ValueError("positive cost limit required")
        elif type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
    return config


def resolved(method, backbone, dataset, instance, *, live=False):
    parser = benchmark.benchmark_parser()
    args = ["--method", method["method"], "--dataset", dataset, "--instance", instance,
            "--provider", backbone["provider"], "--model", backbone["model"]]
    args.extend(part for name, value in method.items() if name != "method" for part in ("--" + name.replace("_", "-"), str(value)))
    if live:
        args.append("--live")
    try:
        parsed = benchmark.resolve_options(parser.parse_args(args))
    except SystemExit as error:
        raise ValueError("invalid benchmark configuration") from error
    if parsed.method == "rlm":
        parsed.rlm_config.resolve(parsed.provider, backbone["model"])
    return parsed


def effective(args):
    settings = {key: getattr(args, key) for key in sorted(METHOD_OPTIONS)}
    if args.method == "memagent":
        settings.update({key: getattr(args, key) for key in sorted(EXTRA_OPTIONS["memagent"])})
    if args.method == "deepread":
        settings.update(retrieval=args.retrieval, retrieval_top_k=args.retrieval_top_k,
                        embeddings=None if args.embedding_settings is None else asdict(args.embedding_settings))
    if args.method == "rlm":
        settings.update(rlm=asdict(args.rlm_config) | {"sub_model": args.rlm_config.resolve(args.provider, args.model)})
    return settings


def git(*args):
    return subprocess.check_output(["git", *args], cwd=benchmark.ROOT, stderr=subprocess.PIPE).decode("utf-8").strip()


def provenance():
    names = git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0")
    paths = {name for name in names if name.endswith(".py") or name == "requirements.txt"}
    code = {name: digest_bytes((benchmark.ROOT / name).read_bytes()) for name in sorted(paths) if (benchmark.ROOT / name).is_file()}
    submodules, dirty_sources = {}, {}
    for line in git("submodule", "status").splitlines():
        revision, path, *_ = line.split()
        if revision.startswith("-") or revision.startswith("U"):
            raise ValueError(f"submodule unavailable: {path}")
        submodules[path] = revision.lstrip("+")
        status = git("-C", path, "status", "--porcelain", "--untracked-files=normal")
        if status:
            dirty_sources[path] = fingerprint([status, git("-C", path, "diff", "--binary", "HEAD")])
    packages = [line.split("==", 1)[0] for line in (benchmark.ROOT / "requirements.txt").read_text().splitlines() if "==" in line]
    return {"benchmark_git_revision": git("rev-parse", "HEAD"),
            "benchmark_dirty_state": bool(git("status", "--porcelain", "--ignore-submodules=none")),
            "source_sha256": fingerprint(code), "submodule_revisions": submodules, "dirty_submodule_sha256": dirty_sources,
            "python_version": platform.python_version(), "dependencies": {package: version(package) for package in packages}}


def dataset_info(config, data_root):
    snapshots, revisions, records = {}, {}, {}
    requested = set(config.get("instance_ids", []))
    for dataset in config["datasets"]:
        directory, id_key = benchmark.DATASETS[dataset]
        path = data_root / directory
        hashes = dataset_artifact_hashes(path)
        manifest = strict_json((path / "manifest.json").read_bytes())
        if dataset == "aoe" and any(hashes.get(item["path"]) != item["sha256"] for item in manifest["documents"]):
            raise ValueError("AOE source document digest mismatch")
        snapshots[dataset] = fingerprint(hashes)
        revisions[dataset] = manifest["revision"]
        rows = benchmark.read_records(path, config["split"])
        metadata = {item[id_key]: item for item in manifest["instances"][config["split"]]}
        if set(metadata) != {row[id_key] for row in rows} or len(rows) != len(metadata):
            raise ValueError(f"dataset manifest mismatch for {dataset}")
        for row in rows:
            if not requested or row[id_key] in requested:
                records[dataset, row[id_key]] = path, id_key, row, metadata[row[id_key]]
    if requested - {identifier for _, identifier in records}:
        raise ValueError("instance filter includes an ID absent from the selected split")
    return snapshots, revisions, records


def docker_ready():
    worker = DockerEnvironment(None, None)
    with TemporaryDirectory(prefix="minibench-plan-docker-") as empty:
        # DockerEnvironment uses a private config and the local engine, as in execution.
        from types import SimpleNamespace

        worker.config = SimpleNamespace(name=empty)
        try:
            args = worker._docker_arguments()
            info = subprocess.run([*args, "info", "--format", "{{.OSType}}/{{.Architecture}}"],
                                  capture_output=True, timeout=5, env=worker._cli_environment())
            image = subprocess.run([*args, "image", "inspect", IMAGE, "--format", "{{.Os}}/{{.Architecture}}"],
                                   capture_output=True, timeout=5, env=worker._cli_environment())
            return info.returncode == image.returncode == 0 and info.stdout.strip() in {b"linux/amd64", b"linux/x86_64"} and image.stdout.strip() == b"linux/amd64"
        except (OSError, subprocess.SubprocessError):
            return False


def preflight(plan, records):
    token_file = benchmark.CACHE / "tokenizers" / VOCABULARY_FILE
    tokenizer, token_error, mem_upstream = None, False, None
    if any(run["method"] == "memagent" or run["embedding_model"] for run in plan["planned_runs"]):
        try:
            tokenizer = load_tokenizer(token_file)
        except (ValueError, OSError):
            token_error = True
        else:
            if any(run["method"] == "memagent" for run in plan["planned_runs"]):
                mem_upstream = benchmark.memagent_adapter.load_upstream()
    checks = {}
    generation_slots = embedding_slots = 0
    for run in plan["planned_runs"]:
        p, _, record, metadata = records[run["dataset"], run["instance_id"]]
        inputs = benchmark.prepare_input(run["dataset"], record, p)
        args = resolved(run["method_options"], run, run["dataset"], run["instance_id"])
        method, provider, model = args.method, args.provider, args.model
        limits = {name: getattr(args, name) for name in METHOD_OPTIONS}
        if method == "vcl":
            info = audit_aoe.inspect_full(*inputs, provider, model, **limits)
        elif method == "rlm":
            info = audit_aoe.inspect_rlm(*inputs, provider, model, args.rlm_config, **limits)
        elif method == "memagent" and tokenizer is not None:
            settings = benchmark.memagent_adapter.MemAgentConfig(chunk_size=args.chunk_size, memory_size=args.memory_size,
                         max_memory_output_tokens=args.max_memory_output_tokens, tokenizer_path=token_file)
            info = audit_aoe.inspect_memory(*inputs, provider, model, tokenizer, settings, mem_upstream, **limits)
        elif args.embedding_settings is not None and tokenizer is not None:
            embeddings = Embeddings(args.embedding_settings, api_key=None, simulated=True, cache_dir=benchmark.CACHE,
                                    tokenizer_path=token_file)
            info = audit_aoe.inspect_deepread(*inputs, tokenizer, embeddings)
            info["status"] = info[f"{args.retrieval}_status"]
            if plan["configuration"]["embedding_cache_policy"] == "shared_per_experiment" and info["status"] == audit_aoe.VIOLATION and not info["embedding_input_problems"]:
                info["status"] = audit_aoe.RISK
        else:
            info = {"status": audit_aoe.UNKNOWN, "trajectory": "unknown_before_execution"}
        status = {audit_aoe.COMPATIBLE: "compatible_with_known_static_limits", audit_aoe.VIOLATION: "known_static_incompatibility",
                  audit_aoe.RISK: "potential_runtime_risk", audit_aoe.UNKNOWN: "unknown_before_execution"}
        checks[run["run_id"]] = {**info, "status": status[info["status"]], "source_estimated_tokens": metadata["estimated_tokens"]}
        generation_slots += (1 if method == "vcl" else min(args.max_rounds, args.rlm_config.max_iterations + args.rlm_config.max_subcalls)
                             if method == "rlm" else info.get("planned_generation_calls", args.max_rounds))
        if args.embedding_settings is not None:
            embedding_slots += args.embedding_settings.max_api_attempts
    return {"runs": checks, "tokenizer_ready": not token_error,
            "docker_ready": docker_ready() if any(run["method"] == "rlm" for run in plan["planned_runs"]) else None,
            "generation_call_upper_bound": generation_slots, "embedding_call_upper_bound": embedding_slots,
            "maximum_authorized_cost_usd": plan["resource_limits"].get("max_cost_usd"),
            "trajectory": "unknown_before_execution"}


def build_plan(config, data_root, *, pricing=None, freeze=None):
    validate_config(config)
    pricing_table(pricing)
    snapshots, revisions, records = dataset_info(config, data_root)
    conditions = []
    for backbone in config["backbones"]:
        for method in config["methods"]:
            method_id = configuration_id(method)
            if method_id not in config.get("method_ids", CONFIGURATION_IDS):
                continue
            dataset = config["datasets"][0]
            args = resolved(method, backbone, dataset, "plan")
            settings = effective(args)
            if config["regime"] == "native_workflow":
                original = {key: value for key, value in method.items() if key in {"method", "retrieval", "embedding_model"}}
                if effective(resolved(original, backbone, dataset, "plan")) != settings:
                    raise ValueError("native regime requires default method limits and homogeneous RLM")
            revision, prompt = benchmark.METHODS[args.method][1:]
            if args.method == "deepread":
                prompt = benchmark.deepread_adapter.RetrievalConfig(mode=args.retrieval, top_k=args.retrieval_top_k).prompt_version
            conditions.append({**backbone, "method": args.method, "configuration_id": method_id, "method_options": method,
                               "effective_configuration": settings, "retrieval": args.retrieval if args.method == "deepread" else None,
                               "sub_model": settings["rlm"]["sub_model"] if args.method == "rlm" else None,
                               "embedding_model": args.embedding_settings.model if args.embedding_settings else None,
                               "variant": "without_rl" if args.method == "memagent" else "depth_1" if args.method == "rlm" else None,
                               "method_revision": revision, "prompt_version": prompt})
    plan = {"schema_version": "execution-plan-v1", "experiment_id": config["experiment_id"], "configuration": config,
            "provenance": provenance(), "dataset_snapshots": snapshots, "dataset_source_revisions": revisions,
            "pricing": pricing, "pricing_sha256": fingerprint(pricing) if pricing else None, "pilot_freeze": freeze,
            "conditions_sha256": fingerprint([conditions, config["regime"], config["embedding_cache_policy"], config["repetitions"]]),
            "resource_limits": {"request_timeout_seconds": REQUEST_TIMEOUT, **config.get("limits", {})}, "sandbox": SANDBOX}
    runs = []
    for dataset, instance in sorted(records, key=lambda key: (key[0], fingerprint([config["seed"], *key]), key[1])):
        for repetition in range(1, config["repetitions"] + 1):
            for condition in conditions:
                identity = {**condition, "dataset": dataset, "instance_id": instance, "split": config["split"],
                            "dataset_snapshot": snapshots[dataset], "repetition": repetition, "experimental_regime": config["regime"],
                            "embedding_cache_policy": config["embedding_cache_policy"], "resource_limits": plan["resource_limits"]}
                configuration_hash = fingerprint([condition, plan["resource_limits"], config["regime"], config["embedding_cache_policy"]])
                runs.append({**identity, "run_id": fingerprint([config["experiment_id"], identity]), "configuration_hash": configuration_hash,
                             "execution_order": len(runs) + 1})
    plan["planned_runs"] = runs
    token_file = benchmark.CACHE / "tokenizers" / VOCABULARY_FILE
    plan["tokenizer_sha256"] = digest_bytes(token_file.read_bytes()) if token_file.is_file() else None
    return {**plan, "execution_plan_hash": fingerprint(plan)}, records
