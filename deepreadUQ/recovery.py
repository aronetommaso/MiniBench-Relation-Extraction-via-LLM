"""Plan or retry only failed final calls with an archived exploration snapshot."""

from pathlib import Path
from time import perf_counter

from evaluation.common import digest_bytes, fingerprint, strict_json
from experiments.accounting import Ledger, amount, pricing_table
from experiments.persistence import save, writer_lock
from llm import live_settings

from .artifacts import RunStore, load
from .campaign import campaign_contract, campaign_limit
from .sampling import generate_sample


def recovery_plan(source, manifest):
    jobs, excluded = [], []
    for case in manifest["instances"]:
        for i in range(1, manifest["config"]["trajectories"] + 1):
            folder = source / "instances" / case / "trajectories" / str(i)
            snapshot = folder / "terminal_state.json"
            trace_path = folder / "trace.json"
            termination = load(trace_path)["termination"] if trace_path.is_file() else None
            for j in range(1, manifest["config"]["generations"] + 1):
                sample_path = folder / f"sample-{j}.json"
                sample = load(sample_path)
                if sample["prediction"] is not None:
                    continue
                row = {"instance": case, "trajectory": i, "generation": j, "status": sample["status"],
                       "termination": termination, "original_sample_sha256": digest_bytes(sample_path.read_bytes())}
                error = sample.get("error")
                http = error.get("http_status") if isinstance(error, dict) else None
                if not snapshot.is_file():
                    excluded.append({**row, "reason": "no_frozen_state"})
                elif sample["status"] in {"delivery_unknown", "interrupted"} or http in {400, 401, 403}:
                    excluded.append({**row, "reason": "requires_manual_review"})
                else:
                    jobs.append({**row, "state": snapshot.relative_to(source).as_posix(),
                                 "state_sha256": digest_bytes(snapshot.read_bytes())})
    return jobs, excluded


def recover(args):
    from .main_UQ import ROOT, data_contract, identifier, select

    source = (args.output_root / identifier(args.experiment_id)).resolve()
    destination = args.destination.resolve()
    if destination == source or source in destination.parents or destination in source.parents:
        raise ValueError("recovery requires a directory disjoint from the original experiment")
    original = load(source / "manifest.json")
    records = select(original["split"], original["instances"])
    if data_contract(original["split"], records) != original["dataset"]:
        raise ValueError("AOE snapshot does not match the recovery source")
    schemas = {record["record_id"]: record["task"] for record in records}
    jobs, excluded = recovery_plan(source, original)
    config = {**original["config"], "live": args.live}
    if args.max_final_output_tokens is not None:
        if args.max_final_output_tokens < 1:
            raise ValueError("final output cap must be positive")
        config["max_final_output_tokens"] = args.max_final_output_tokens
    if args.live and args.simulate:
        raise ValueError("choose live or simulated recovery")
    if args.live and (not args.max_cost_usd or amount(args.max_cost_usd) <= 0):
        raise ValueError("live recovery requires a positive --max-cost-usd")
    limits = {"max_generation_attempts": len(jobs), "request_timeout_seconds": config["request_timeout_seconds"],
              "instance_timeout_seconds": config["instance_timeout_seconds"]}
    campaign_path = getattr(args, "campaign_plan", None)
    if campaign_path and not args.live:
        raise ValueError("a campaign plan requires live recovery")
    campaign = campaign_contract(campaign_path) if campaign_path else None
    prices = pricing_table(original["pricing"], live=args.live)
    output_cap = config.get("max_final_output_tokens", config["max_output_tokens"])
    estimate = Ledger({**limits, "max_cost_usd": "10000000"}, prices)
    reserve = estimate.reserve("generation", config["provider"], {"model": config["model"],
                               "max_output_tokens": output_cap})[0] if jobs else "0"
    manifest = {"schema_version": "aoe-final-recovery-v1", "source": str(source), "live": args.live,
                "mode": "live" if args.live else "simulated" if args.simulate else "plan",
                "source_manifest_sha256": digest_bytes((source / "manifest.json").read_bytes()),
                "config": config, "jobs": jobs, "excluded": excluded, "cost_per_call_reserve_usd": reserve,
                "reserve_upper_usd": str(len(jobs) * amount(reserve)), "max_cost_usd": args.max_cost_usd}
    if campaign:
        manifest["campaign"] = {"id": campaign["campaign_id"], "sha256": fingerprint(campaign)}
    key = None
    if args.live and jobs:
        _, key = live_settings(ROOT / ".env", model_override=config["model"], provider=config["provider"])
        if not key:
            raise ValueError("missing generation provider credentials")
    with campaign_limit(destination.parent, destination.name, args.max_cost_usd, campaign) as ceiling, writer_lock(destination):
        if args.live:
            limits["max_cost_usd"] = ceiling
        if not (destination / "manifest.json").exists() and any(
                item.name != ".writer.lock" for item in destination.iterdir()):
            raise ValueError("use a new recovery directory")
        save(destination / "manifest.json", manifest, immutable=True)
        if args.live or args.simulate:
            store = RunStore(destination, manifest, Ledger(limits, prices, deadline=perf_counter() +
                             config["campaign_timeout_seconds"]), (key,))
            for job in jobs:
                snapshot = (source / Path(job["state"])).read_bytes()
                if digest_bytes(snapshot) != job["state_sha256"]:
                    raise ValueError("source snapshot changed")
                task = strict_json(snapshot)["task"]
                i, j, case = job["trajectory"], job["generation"], job["instance"]
                store.start_instance()
                location = destination / "instances" / case / "trajectories" / str(i)
                run_config = {**config, "columns": [column["name"] for column in task["columns"]]}
                generate_sample(location / f"sample-{j}.json", f"{case}.t{i}.g{j}", store, run_config, key, task, schemas[case],
                                snapshot, i, j, phase="recovered_final_generation", partial=job["termination"] != "stop",
                                exploration_termination=job["termination"])
            save(destination / "resources.json", store.resources())
    return {"path": str(destination), "mode": manifest["mode"], "eligible": len(jobs), "excluded": len(excluded),
            "reserve_upper_usd": manifest["reserve_upper_usd"]}
