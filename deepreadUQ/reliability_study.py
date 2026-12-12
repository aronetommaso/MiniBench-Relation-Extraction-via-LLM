"""Offline preparation and explicitly budgeted execution of runtime reliability studies."""

from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

from evaluation.common import digest_bytes, fingerprint
from experiments.accounting import amount, pricing_table
from experiments.persistence import save, atomic, writer_lock, Journal
from .artifacts import FinalizationLedger, RunStore, load
from .campaign import campaign_contract, campaign_limit, committed
from .exploration import final_messages
from .reliability import VERSION, error_category, integrity
from .sampling import generate_sample, get_client, graph_path
from .table_graph import table_to_graph, REPRESENTATIONS


def implementation():
    from .main_UQ import ROOT
    files = list((ROOT / "deepreadUQ").glob("*.py")) + [ROOT / f for f in (
        "llm.py", "experiments/accounting.py", "experiments/persistence.py", "methods/deepread_adapter.py")]
    return {str(p.relative_to(ROOT)): digest_bytes(p.read_bytes()) for p in sorted(files)}


def journal_summary(root):
    outcomes, responses = {}, {}
    for path in (root / "attempts").glob("*/*/events.jsonl"):
        journal = Journal(root, path.parent.parent.name, path.parent.name)
        for event, payload in journal.read():
            if event["event_type"] == "dispatch_outcome":
                outcomes[payload["call_id"]] = payload
            if event["event_type"] in {"generation_response", "embedding_response"}:
                responses[event["call_id"]] = payload
    commitment = committed(root)
    known = sum((amount(v["cost_usd"]) for v in outcomes.values() if v.get("cost_usd") is not None), Decimal(0))
    latencies = sorted(v["latency_seconds"] for v in responses.values() if v.get("latency_seconds") is not None)
    tokens = {}
    for name in ("input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens"):
        values = [(v.get("usage") or {}).get(name) for v in responses.values()]
        tokens[name] = {"known_subtotal": sum(v for v in values if type(v) is int),
                        "complete": bool(values) and all(type(v) is int for v in values)}
    return {"committed_usd": str(commitment), "known_spend_usd": str(known),
            "retained_reservations_usd": str(commitment - known), "tokens": tokens,
            "response_records": len(responses), "latency_seconds": {
                "median": median(latencies) if latencies else None,
                "p90": latencies[int(.9 * (len(latencies) - 1))] if latencies else None}}


def prepare(workspace):
    from .main_UQ import OUTPUT, ROOT, configuration, preflight, select, data_contract
    source = OUTPUT / "expanded-refinement-live-v1" / "nested-expanded-v1"
    reference = OUTPUT / "aoe-scientific-live-dr-uq"
    prefixes = OUTPUT / "failure-diagnosis-v1" / "recovery-prefixes" / "manifest.json"
    original, old = load(source / "manifest.json"), load(reference / "manifest.json")
    config = configuration(None, "DR-UQ")
    config.update(old["config"])
    config.update(runtime_protocol=VERSION, max_policy_output_tokens=4096, max_final_output_tokens=8192)
    config = configuration_from_data(config)
    prices = pricing_table(old["pricing"], live=True)
    records = select("pilot", old["instances"])
    estimate = preflight(config, records, prices)
    inputs = {}

    def pin(path):
        path = path.resolve()
        inputs[str(path)] = digest_bytes(path.read_bytes())
        return str(path)

    pin(prefixes)
    pin(source / "manifest.json")
    pin(reference / "manifest.json")
    jobs, excluded = [], []
    prefix_items = {(r["instance"], r["trajectory"]): r for r in load(prefixes)["states"]}
    for case in original["instances"]:
        for t in range(1, 6):
            folder = source / "instances" / case / "trajectories" / str(t)
            trace = load(folder / "trace.json")
            pin(folder / "trace.json")
            entry = prefix_items.get((case, t))
            for n in range(1, 6):
                path = folder / f"sample-{n}.json"
                sample = load(path)
                pin(path)
                if sample["prediction"] is not None:
                    continue
                row = {"instance": case, "trajectory": t, "generation": n,
                       "original_sample": str(path.resolve()), "termination": trace["termination"]}
                call = (trace.get("calls") or [{}])[-1]
                category = error_category(call)
                if entry is None and not (folder / "terminal_state.json").is_file():
                    excluded.append({**row, "reason": "no_observed_state", "provider_category": category})
                    continue
                if category in {"provider_block", "authorization", "bad_request"}:
                    excluded.append({**row, "reason": category})
                    continue
                snapshot = Path(entry["snapshot"]) if entry else folder / "terminal_state.json"
                if not snapshot.is_absolute():
                    snapshot = ROOT / snapshot
                if not snapshot.is_file():
                    excluded.append({**row, "reason": "no_observed_state"})
                    continue
                state = load(snapshot)
                if not any(step["result"].get("ok") for step in state["steps"]):
                    excluded.append({**row, "reason": "no_observed_evidence"})
                    continue
                if entry:
                    if digest_bytes(snapshot.read_bytes()) != entry["sha256"]:
                        raise ValueError("reconstructed prefix changed")
                    source_trace = Path(entry["source_trace"])
                    if not source_trace.is_absolute():
                        source_trace = ROOT / source_trace
                    if digest_bytes(source_trace.read_bytes()) != entry["source_trace_sha256"]:
                        raise ValueError("prefix source trace changed")
                prior_attempts = len(sample.get("calls") or [])
                if sample["status"] in {"delivery_unknown", "interrupted"}:
                    excluded.append({**row, "reason": "unresolved_original_attempt"})
                    continue
                jobs.append({**row, "state": pin(snapshot), "attempt_allowance": max(0, 2 - prior_attempts),
                             "state_sha256": digest_bytes(snapshot.read_bytes())})

    profile = prices[config["provider"], config["model"], "generation"]
    reserve = FinalizationLedger({"max_generation_attempts": 10000, "max_cost_usd": "10000000"}, prices).reserve(
        "generation", config["provider"], {"model": config["model"], "max_output_tokens": 8192})[0]
    from llm import measure_request
    recover_estimate = Decimal(0)
    for job in jobs:
        state = Path(job["state"]).read_bytes()
        client = get_client(config, None, None, final=True)
        tokens = measure_request(client.text_request(final_messages(state), 8192))[1]
        if tokens > config["max_input_tokens"]:
            raise ValueError("recovery state exceeds final input limit")
        recover_estimate += job["attempt_allowance"] * (tokens * amount(profile["input_rate"]) +
                                                       8192 * amount(profile["output_rate"])) / 1000000
    historical = {"policy": [], "final": []}
    for path in (reference / "instances").glob("*/trajectories/*/trace.json"):
        for call in load(path).get("calls", []):
            usage = call.get("usage") or {}
            if usage.get("input_tokens") is not None and usage.get("output_tokens") is not None:
                historical["policy"].append((usage["input_tokens"] * amount(profile["input_rate"]) +
                                             usage["output_tokens"] * amount(profile["output_rate"])) / 1000000)
    for path in (reference / "instances").glob("*/trajectories/*/sample-[1-5].json"):
        for call in load(path).get("calls", []):
            usage = call.get("usage") or {}
            if usage.get("input_tokens") is not None and usage.get("output_tokens") is not None:
                historical["final"].append((usage["input_tokens"] * amount(profile["input_rate"]) +
                                            usage["output_tokens"] * amount(profile["output_rate"])) / 1000000)
    def p90(values):
        return sorted(values)[int(.9 * (len(values) - 1))]

    output_increment = 4096 * amount(profile["output_rate"]) / 1000000
    economy = {"recovery": {"eligible_slots": len(jobs), "excluded_slots": len(excluded),
        "max_final_requests": sum(j["attempt_allowance"] for j in jobs),
        "operational_full_output_usd": str(recover_estimate),
        "contractual_upper_usd": str(sum(j["attempt_allowance"] for j in jobs) * amount(reserve)),
        "concurrent_admission_headroom_usd": str(2 * amount(reserve))},
        "micro-pilot": {**estimate,
        "historical_operational_generation_usd": str(630 * median(historical["policy"]) +
                                                     150 * (median(historical["final"]) + output_increment)),
        "historical_cautious_generation_usd": str(630 * p90(historical["policy"]) +
                                                  300 * (p90(historical["final"]) + output_increment))},
        "semantic": {"live_enabled": False, "new_logical_outputs_upper": len(jobs) + 150,
                     "requests_and_cost": "Compute from realized comparisons after extraction; cache compatibility is exact-payload based."}}
    for path in (reference / "instances").glob("*/trajectories/*/*.json"):
        if path.name == "trace.json" or path.name.startswith("sample-") and not path.name.endswith(".graph.json"):
            pin(path)
    prior = {}
    for label, root in (("original-development", reference), ("original-expanded", source)):
        prior[label] = {**journal_summary(root), "scope": str(root)}
    body = {"version": VERSION, "config": config, "refinement_output_tokens": 8192,
            "workspace": str(workspace.resolve()), "source": str(source), "reference": str(reference),
            "development_ids": old["instances"], "dataset": data_contract("pilot", records),
            "jobs": jobs, "excluded": excluded, "inputs": inputs, "implementation": implementation(),
            "pricing": old["pricing"], "evaluation_config": old["evaluation_config"],
            "preflight": economy, "prior_commitments": prior}
    plan = {**body, "plan_sha256": fingerprint(body)}
    with writer_lock(workspace):
        save(workspace / "plan.json", plan, immutable=True)
        save(workspace / "runtime.json", config, immutable=True)
        save(workspace / "preflight.json", economy, immutable=True)
        write_instructions(workspace, plan)
    return plan


def configuration_from_data(config):
    from .main_UQ import DEFAULTS, OUTPUT_CAPS
    # Validate through the normal entry point using only supported, resolved values.
    if set(config) - DEFAULTS.keys() - OUTPUT_CAPS - {"runtime_protocol"}:
        raise ValueError("unexpected archived configuration")
    if config["condition"] != "DR-UQ" or any(config[k] for k in ("online_uq", "adaptive_stop", "intermediate_kg")):
        raise ValueError("reliability study must preserve the plain DR-UQ policy")
    return config


def verify(workspace):
    plan = load(workspace / "plan.json")
    if fingerprint({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]:
        raise ValueError("reliability plan changed")
    if plan["workspace"] != str(workspace.resolve()) or plan["implementation"] != implementation():
        raise ValueError("workspace or implementation changed; prepare a new version")
    for path, digest in plan["inputs"].items():
        if digest_bytes(Path(path).read_bytes()) != digest:
            raise ValueError(f"archived input changed: {path}")
    return plan


def execute(args, plan):
    from .main_UQ import ROOT, run as run_micro, select
    from llm import live_settings
    if args.approve_plan != plan["plan_sha256"] or not args.max_cost_usd or not args.campaign_max_cost_usd:
        raise ValueError("live execution requires plan hash, phase budget and cumulative campaign budget")
    root = args.output_root.resolve()
    for protected in (args.workspace.resolve(), Path(plan["source"]), Path(plan["reference"])):
        if root == protected or root in protected.parents or protected in root.parents:
            raise ValueError("execution root must be separate from preparation and archived sources")
    campaign = {"campaign_id": "runtime-reliability-v1", "arms": ["recovery", "micro-pilot"],
                "max_cost_usd": args.campaign_max_cost_usd}
    root.mkdir(parents=True, exist_ok=True)
    campaign_path = root / "campaign.json"
    save(campaign_path, campaign, immutable=True)
    campaign = campaign_contract(campaign_path)
    destination = root / args.phase
    if destination.exists() and (destination / "manifest.json").exists() and args.action != "resume":
        raise ValueError("existing execution requires explicit resume")
    if args.action == "resume" and not (destination / "manifest.json").is_file():
        raise ValueError("no existing execution to resume")
    if args.phase == "recovery" and not (destination / "manifest.json").exists() and amount(args.max_cost_usd) < amount(
            plan["preflight"]["recovery"]["concurrent_admission_headroom_usd"]):
        raise ValueError("recovery phase budget cannot cover the protected finalization attempts")
    if args.phase == "micro-pilot":
        return run_micro(SimpleNamespace(command="run", config=args.workspace / "runtime.json", condition="DR-UQ",
            split="pilot", live=True, freeze=None, instance=plan["development_ids"], max_cost_usd=args.max_cost_usd,
            campaign_plan=campaign_path, experiment_id="micro-pilot", output_root=root, cold_embedding_cache=True,
            resume=args.action == "resume"))
    config = {**plan["config"], "live": True}
    manifest = {"schema_version": "aoe-runtime-recovery-v1", "config": plan["config"], "live": True,
                "plan_sha256": plan["plan_sha256"], "jobs": plan["jobs"], "excluded": plan["excluded"],
                "campaign": {"id": campaign["campaign_id"], "sha256": fingerprint(campaign)}}
    with campaign_limit(root, "recovery", args.max_cost_usd, campaign) as ceiling, writer_lock(destination):
        if not (destination / "manifest.json").exists() and amount(ceiling) < amount(
                plan["preflight"]["recovery"]["concurrent_admission_headroom_usd"]):
            raise ValueError("remaining campaign budget cannot cover recovery reservations")
        approvals = [load(p)["phase_budget_usd"] for p in (destination / "authorizations").glob("*.json")]
        if approvals and amount(args.max_cost_usd) < max(map(amount, approvals)):
            raise ValueError("phase budget cannot decrease on resume")
        approval = {"phase_budget_usd": args.max_cost_usd, "effective_budget_usd": ceiling}
        save(destination / "authorizations" / f"{fingerprint(approval)}.json", approval, immutable=True)
        ledger = FinalizationLedger({"max_generation_attempts": plan["preflight"]["recovery"]["max_final_requests"],
            "max_cost_usd": ceiling, "request_timeout_seconds": config["request_timeout_seconds"],
            "instance_timeout_seconds": config["instance_timeout_seconds"]}, pricing_table(plan["pricing"], live=True),
            deadline=perf_counter() + config["campaign_timeout_seconds"])
        ledger.final_reservation = amount(plan["preflight"]["recovery"]["concurrent_admission_headroom_usd"]) / 2
        _, key = live_settings(ROOT / ".env", model_override=config["model"], provider=config["provider"])
        if not key:
            raise ValueError("missing generation credentials")
        store = RunStore(destination, manifest, ledger, (key,))
        schemas = {r["record_id"]: r["task"] for r in select("test", sorted({j["instance"] for j in plan["jobs"]}))}
        for job in plan["jobs"]:
            case, t, n = job["instance"], job["trajectory"], job["generation"]
            state = Path(job["state"]).read_bytes()
            if digest_bytes(state) != job["state_sha256"]:
                raise ValueError("recovery state changed")
            task = load(Path(job["state"]))["task"]
            location = destination / "instances" / case / "trajectories" / str(t)
            op = f"{case}.t{t}.g{n}"
            run_config = {**config, "columns": [c["name"] for c in task["columns"]],
                          "final_attempt_allowance": job["attempt_allowance"]}
            store.start_instance()
            if not (location / f"sample-{n}.json").exists():
                store.reserve_final_slots({f"{op}.a{a}" for a in range(1, job["attempt_allowance"] + 1)
                    if not (location / "final-attempts" / str(n) / f"attempt-{a}.json").exists()})
            sample = generate_sample(location / f"sample-{n}.json", op, store, run_config, key, task, schemas[case],
                state, t, n, partial=job["termination"] != "stop", phase="recovered_final_generation",
                exploration_termination=job["termination"])
            save(location / f"sample-{n}.provenance.json", job, immutable=True)
        save(destination / "resources.json", store.resources())
    return status(root)


def status(root):
    result = {}
    for phase in ("recovery", "micro-pilot"):
        path = root / phase
        files = list(path.glob("instances/*/trajectories/*/sample-[1-5].json"))
        result[phase] = {"samples": len(files), "statuses": dict(Counter(load(f)["status"] for f in files)),
                         **journal_summary(path)}
    result["cumulative_commitment_usd"] = str(sum(amount(v["committed_usd"]) for v in result.values()))
    return result


def analyze_study(plan, root):
    from .main_UQ import select, instance_results, publish_instance
    from .assessment import summarize
    from .pilot_analysis import all_sample_evaluations, summarize_samples
    output = root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    report = {"version": VERSION, "accounting": status(root), "conditions": {}}
    for phase, source, split, ids in (
        ("original-development", Path(plan["reference"]), "pilot", plan["development_ids"]),
        ("micro-pilot", root / "micro-pilot", "pilot", plan["development_ids"]),
        ("original-expanded", Path(plan["source"]), "test", load(Path(plan["source"]) / "manifest.json")["instances"]),
    ):
        if not (source / "manifest.json").exists():
            continue
        results = {}
        for record in select(split, ids):
            directory = source / "instances" / record["record_id"]
            if not all((directory / "trajectories" / str(t) / f"sample-{n}.json").exists()
                       for t in range(1, 6) for n in range(1, 6)):
                results[record["record_id"]] = {"status": "pending"}
                continue
            sample, values = instance_results(directory, record, plan["evaluation_config"], 5, 5,
                                              graphs_output=output / phase / record["record_id"] / "trajectories",
                                              with_fallback=True)
            publish_instance(output / phase / record["record_id"], values)
            all_samples = all_sample_evaluations(directory, output / phase / record["record_id"],
                record, plan["evaluation_config"], 5, 5, values)
            omissions = load(output / phase / record["record_id"] / "failure_audit.json")["omissions"]
            traces = [load(p) for p in (directory / "trajectories").glob("*/trace.json")]
            results[record["record_id"]] = {"sampling": sample,
                "terminations": dict(Counter(t["termination"] for t in traces)),
                "invalid_plans": sum(e["kind"] == "invalid_plan" for t in traces for e in t["events"]),
                "coverage": [t.get("coverage") for t in traces],
                "all_samples": summarize_samples(all_samples), "omission_events": len(omissions),
                "structural_integrity": [integrity(load(p).get("prediction"), record["task"])
                    for p in (directory / "trajectories").glob("*/sample-[1-5].json")],
                "metrics": {mode: {"original": v["evaluation"], "fallback": v["fallback"]["evaluation"]}
                            for mode, v in values.items()}}
        report["conditions"][phase] = results
    # Materialize a distinct, provenance-bound grid for recovery analysis.
    original = Path(plan["source"])
    manifest = load(original / "manifest.json")
    overlay_root = output / "recovered-expanded"
    expanded_records = {r["record_id"]: r for r in select("test", manifest["instances"])}
    for case in manifest["instances"]:
        for t in range(1, 6):
            for n in range(1, 6):
                relative = Path("instances") / case / "trajectories" / str(t) / f"sample-{n}.json"
                replacement = root / "recovery" / relative
                old = original / relative
                row = load(replacement) if replacement.exists() and load(replacement)["prediction"] is not None else load(old)
                record = expanded_records[case]
                target = overlay_root / relative
                save(target, row)
                if row["prediction"] is not None:
                    for mode in REPRESENTATIONS:
                        graph = table_to_graph(row["prediction"], record["task"],
                            [c["name"] for c in record["table_schema"]["columns"]],
                            representation=mode, query=record["query"])
                        save(graph_path(target, mode), graph)
                save((overlay_root / relative).with_suffix(".provenance.json"),
                     {"source": str(replacement if replacement.exists() and load(replacement)["prediction"] is not None else old)})
            original_trajectory = original / "instances" / case / "trajectories" / str(t)
            effective_trajectory = overlay_root / "instances" / case / "trajectories" / str(t)
            if (original_trajectory / "terminal_state.json").exists():
                save(effective_trajectory / "terminal_state.json", load(original_trajectory / "terminal_state.json"))
            for job in plan["jobs"]:
                if (job["instance"], job["trajectory"]) == (case, t):
                    candidate = root / "recovery" / "instances" / case / "trajectories" / str(t) / f"sample-{job['generation']}.json"
                    if candidate.exists() and load(candidate)["prediction"] is not None:
                        save(effective_trajectory / "terminal_state.json", load(Path(job["state"])))
                        break
    recovered = {}
    for record in select("test", manifest["instances"]):
        directory = overlay_root / "instances" / record["record_id"]
        sample, values = instance_results(directory, record, plan["evaluation_config"], 5, 5, with_fallback=True)
        publish_instance(directory, values)
        all_samples = all_sample_evaluations(directory, directory, record, plan["evaluation_config"], 5, 5, values)
        recovered[record["record_id"]] = {"sampling": sample,
            "all_samples": summarize_samples(all_samples),
            "structural_integrity": [integrity(load(p).get("prediction"), record["task"])
                                      for p in (directory / "trajectories").glob("*/sample-[1-5].json")],
            "metrics": {mode: {"original": v["evaluation"], "fallback": v["fallback"]["evaluation"]}
                        for mode, v in values.items()}}
    report["conditions"]["recovered-expanded"] = recovered
    report["aggregate"] = {}
    for phase, cases in report["conditions"].items():
        report["aggregate"][phase] = {mode: {picked: summarize([v["metrics"][mode][picked] for v in cases.values()
            if "metrics" in v]) for picked in ("original", "fallback")}
            for mode in ("raw", "normalized") if any("metrics" in v for v in cases.values())}
    save(output / "report.json", report)
    lines = ["# Runtime reliability comparison", "", "All analysis is offline. Original experiments remain immutable.", "",
             "| Condition | Representation | Selection | Row F1 | Cell F1 |", "|---|---|---|---:|---:|"]
    for phase, modes in report["aggregate"].items():
        for mode, selections in modes.items():
            for picked, scores in selections.items():
                lines.append(f"| {phase} | {mode} | {picked} | {scores['macro_row_f1']:.4f} | {scores['macro_cell_f1']:.4f} |")
    lines += ["", "Per-instance uncertainty files preserve all six granularities. The JSON includes sample coverage, "
              "termination causes, invalid plans, document coverage, structural anomalies and all-sample results.",
              "The archived and corrected development runs are separate stochastic executions. Recovery changes the "
              "available trajectory distribution and is reported as a separate condition.", ""]
    atomic(output / "report.md", "\n".join(lines).encode())
    return {"report": str(output / "report.json")}


def semantic_preflight(plan, root):
    """Plan the existing forced judge on realized outputs, with exact receipt reuse."""
    from .main_UQ import OUTPUT, select
    from evaluation.aoe_semantic_posthoc.runner import make_slot, tables, plan_requests, budget_plan, SETTINGS
    from evaluation.aoe_semantic_posthoc.protocol import request, validate
    from evaluation.aoe_study.judge import Ledger
    from evaluation.common import strict_json
    slots = []
    for phase, split, ids in (("micro-pilot", "pilot", plan["development_ids"]),
                             ("recovery", "test", sorted({j["instance"] for j in plan["jobs"]}))):
        for record in select(split, ids):
            for p in (root / phase / "instances" / record["record_id"] / "trajectories").glob("*/sample-[1-5].json"):
                sample = load(p)
                slots.append(make_slot(record, "development" if split == "pilot" else "new", "nested",
                    int(p.parent.name), sample["generation_id"], sample["prediction"], sample["status"]))
    requests = plan_requests(list(tables(slots, plan["evaluation_config"]))) if slots else {}
    cache_hits = {}
    sources = [OUTPUT / "expanded-refinement-semantic-v1" / "semantic-judge.sqlite3",
               OUTPUT / "expanded-refinement-semantic-audit-v2" / "completion.sqlite3"]
    wanted = {}
    for key, item in requests.items():
        wanted.setdefault((fingerprint(request(item["context"], SETTINGS)), item["replica"]), []).append(key)
    for path in sources:
        if not path.is_file():
            continue
        if path.name == "semantic-judge.sqlite3":
            original = load(path.parent / "plan.json")
            replicas = {fingerprint([original["plan_sha256"], key]): value["replica"]
                        for key, value in original["requests"].items()}
        else:
            original = load(path.parent / "completion-plan.json")
            replicas = {key: value["replica"] for key, value in original["jobs"].items()}
        with Ledger(path, read_only=True) as db:
            for row in db.db.execute("SELECT key,request,receipt,decision FROM attempts WHERE state='completed' AND stage IN ('generate','retry')"):
                payload = strict_json(row["request"])
                for key in wanted.get((fingerprint(payload), replicas.get(row["key"])), []):
                    item = requests[key]
                    if key in cache_hits:
                        continue
                    receipt = strict_json(row["receipt"])
                    if receipt.get("status") != "completed" or receipt.get("model") != SETTINGS["model"]:
                        continue
                    try:
                        decision = validate(strict_json(receipt["text"]), item["context"])
                    except (ValueError, KeyError, TypeError, ArithmeticError):
                        continue
                    if decision == strict_json(row["decision"]):
                        cache_hits[key] = {"source": str(path), "key": row["key"], "decision": decision}
    unmatched = {k: v for k, v in requests.items() if k not in cache_hits}
    result = {"live_enabled": False, "model": SETTINGS["model"], "settings": SETTINGS,
              "realized_tables": len(slots), "candidate_contexts_upper": len(requests), "cache_hits": cache_hits,
              "new_contexts_upper": len(unmatched), "cost_upper_by_namespace": budget_plan(unmatched) if unmatched else {},
              "note": "Row-conditioned comparisons are an upper bound. Recompute after new outputs. No semantic API dispatch is implemented here."}
    save(root / "semantic-preflight.json", result)
    return result


def write_instructions(workspace, plan):
    lines = ["# DeepRead runtime reliability preparation", "", "No live calls were made during preparation.", "",
             f"Plan SHA256 `{plan['plan_sha256']}`.", "", "The corrected micro-pilot uses the archived six-instance reference.", "",
             "| Phase | Planned slots | Maximum generation requests |", "|---|---:|---:|",
             f"| Recovery | {len(plan['jobs'])} | {plan['preflight']['recovery']['max_final_requests']} |",
             "| Corrected micro-pilot | 150 | 930 including policy |", "",
             "Seven provider-blocked prefixes remain excluded. The initial recovery can reach at most 410/450 usable slots.",
             "No content correction or automatic deduplication is enabled. UQ estimators remain unchanged.", "",
             "Detailed cost scenarios, historical commitments and required concurrent reservations are in preflight.json and plan.json.",
             "Historical scenarios are estimates. Provider wallet balance cannot be verified offline. The campaign budget is an additional explicit ceiling.",
             "The cumulative campaign ceiling is frozen when execution starts. A resumed phase may increase its own ceiling within that campaign cap.",
             "API calls require the approved plan hash, a phase budget and a campaign budget. Semantic evaluation has a separate offline preflight.", ""]
    recovery, micro = plan["preflight"]["recovery"], plan["preflight"]["micro-pilot"]
    lines += ["## Cost scenarios", "", "| Item | USD |", "|---|---:|",
              f"| Recovery, estimated inputs and full output for all allowed attempts | {recovery['operational_full_output_usd']} |",
              f"| Recovery, contractual upper bound | {recovery['contractual_upper_usd']} |",
              f"| Recovery, initial admission headroom | {recovery['concurrent_admission_headroom_usd']} |",
              f"| Micro-pilot, historical operational generation scenario | {micro['historical_operational_generation_usd']} |",
              f"| Micro-pilot, historical cautious generation scenario | {micro['historical_cautious_generation_usd']} |",
              f"| Micro-pilot, embedding upper projection | {micro['embedding_projection_upper_usd']} |",
              f"| Micro-pilot, contractual combined upper bound | {micro['combined_projection_upper_usd']} |",
              f"| Micro-pilot, initial concurrent admission headroom | {micro['finalization_and_concurrent_policy_headroom_per_instance_usd']} |", "",
              "Initial headroom protects prospective calls and is not an expenditure forecast. Maintain additional margin for "
              "costs incurred before later instances. For example, a micro-pilot phase ceiling of USD 20 leaves headroom "
              "above the historical cautious scenario and initial reserves; completion still depends on observed usage.", "",
              "## Previous commitments", "", "| Archived scope | Known USD | Held USD |", "|---|---:|---:|"]
    for label, scope in plan["prior_commitments"].items():
        lines.append(f"| {label} | {scope['known_spend_usd']} | {scope['retained_reservations_usd']} |")
    lines += ["", "These archived commitments are reported separately from the newly authorized campaign and are not cleared by recovery.", ""]
    atomic(workspace / "report.md", "\n".join(lines).encode())
    commands = r'''# Run from the repository root. Preparation and inspection are offline.
$py = '.\.venv\Scripts\python.exe'
$prep = 'results/phase2_aoe/runtime-reliability-preparation-v2'
$out = 'results/phase2_aoe/runtime-reliability-live-v1'
& $py -B -m deepreadUQ.main_UQ reliability preflight --workspace $prep
$hash = (Get-Content "$prep/plan.json" -Raw | ConvertFrom-Json).plan_sha256
$campaign = Read-Host 'Approved NEW cumulative campaign ceiling in USD'
$recovery = Read-Host 'Approved cumulative recovery phase ceiling in USD'
& $py -B -m deepreadUQ.main_UQ reliability run --phase recovery --workspace $prep --output-root $out --approve-plan $hash --max-cost-usd $recovery --campaign-max-cost-usd $campaign

# Corrected six-instance micro-pilot, launched separately after reviewing recovery.
# $micro = Read-Host 'Approved cumulative micro-pilot phase ceiling in USD'
# & $py -B -m deepreadUQ.main_UQ reliability run --phase micro-pilot --workspace $prep --output-root $out --approve-plan $hash --max-cost-usd $micro --campaign-max-cost-usd $campaign

# Resume the requested phase with the same or higher phase ceiling.
# & $py -B -m deepreadUQ.main_UQ reliability resume --phase recovery --workspace $prep --output-root $out --approve-plan $hash --max-cost-usd $recovery --campaign-max-cost-usd $campaign
# & $py -B -m deepreadUQ.main_UQ reliability resume --phase micro-pilot --workspace $prep --output-root $out --approve-plan $hash --max-cost-usd $micro --campaign-max-cost-usd $campaign

# Offline monitoring, comparison and optional semantic preflight.
# & $py -B -m deepreadUQ.main_UQ reliability status --workspace $prep --output-root $out
# & $py -B -m deepreadUQ.main_UQ reliability analyze --workspace $prep --output-root $out
# & $py -B -m deepreadUQ.main_UQ reliability semantic-preflight --workspace $prep --output-root $out
'''
    commands = commands.replace("results/phase2_aoe/runtime-reliability-preparation-v2", workspace.resolve().as_posix().replace("'", "''"))
    atomic(workspace / "commands.ps1", commands.encode("utf-8-sig"))


def main(args):
    if args.action == "prepare":
        plan = prepare(args.workspace)
        return {"plan_sha256": plan["plan_sha256"], "workspace": str(args.workspace), "preflight": plan["preflight"]}
    plan = verify(args.workspace)
    if args.action == "preflight":
        return plan["preflight"]
    if args.action in {"run", "resume"}:
        return execute(args, plan)
    if args.action == "status":
        return status(args.output_root)
    if args.action == "analyze":
        return analyze_study(plan, args.output_root)
    if args.action == "semantic-preflight":
        return semantic_preflight(plan, args.output_root)
    raise ValueError("unsupported reliability action")
