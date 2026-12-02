"""Plan, execute and recover an authorized MiniBench experiment."""

import argparse
from decimal import DecimalException
from importlib.metadata import PackageNotFoundError
from pathlib import Path
import subprocess
import sys

import benchmark
from evaluation.common import canonical, strict_json
from experiments.accounting import Ledger, pricing_table
from experiments.persistence import PersistenceFailure, writer_lock
from experiments.planning import build_plan, preflight
from experiments.runner import (authorize, campaign_deadline, execute, experiment_root, initial_files,
                                load_frozen, locate, projections, restore)


def load_optional(path):
    return strict_json(path.read_bytes()) if path is not None else None


def show_plan(plan, checks, machine):
    if machine:
        print(canonical({"plan": plan, "preflight": checks}).decode("utf-8"))
        return
    print(f"{plan['experiment_id']} | {len(plan['planned_runs'])} runs | plan SHA-256 {plan['execution_plan_hash']}")
    print(f"Tokenizer ready: {checks['tokenizer_ready']} | Docker ready: {checks['docker_ready']}")
    print(f"Native call ceilings: {checks['generation_call_upper_bound']} generation, {checks['embedding_call_upper_bound']} embedding")
    print(f"Campaign limits: {plan['resource_limits']}")
    if plan["pricing"] is None:
        print("Monetary exposure remains unknown without a verified pricing profile.")
    for run in plan["planned_runs"]:
        status = checks["runs"][run["run_id"]]["status"]
        print(f"{run['execution_order']:3}. {run['dataset']} {run['instance_id']} {run['configuration_id']} "
              f"{run['provider']}/{run['model']} | {status}")


def show_summary(summary, machine):
    if machine:
        print(canonical(summary).decode("utf-8"))
        return
    states = ", ".join(f"{status}={count}" for status, count in summary["states"].items())
    resources = summary["resources"]
    overall = resources["totals"]
    print(f"{summary['experiment_id']} | {summary['run_mode']} | {summary['planned_runs']} planned | {states}")
    print(f"Attempts: {resources['generation']['observed_attempts']} generation, {resources['embedding']['observed_attempts']} embedding "
          f"| unresolved intentions: {overall['unresolved_intentions']}")
    print(f"Reconciled estimate: USD {overall['estimated_cost_usd']} | retained reservations: USD {overall['retained_reservations_usd']} "
          f"| remaining budget: {resources['remaining_budget_usd'] or 'unknown'}")
    print(f"Elapsed: {summary['elapsed_seconds']:.1f} seconds")
    if summary.get("pause_reason"):
        print(f"Paused: {summary['pause_reason']}")


def require_local_prerequisites(checks):
    if not checks["tokenizer_ready"] or checks["docker_ready"] is False:
        raise ValueError("required local tokenizer or isolated Docker image is unavailable; see README setup")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", type=Path)
    source.add_argument("--resume", type=Path)
    source.add_argument("--status", type=Path)
    mode = parser.add_mutually_exclusive_group()
    for name in ("plan", "dry-run", "live"):
        mode.add_argument(f"--{name}", action="store_true")
    parser.add_argument("--pricing", type=Path)
    parser.add_argument("--pilot-freeze", type=Path)
    parser.add_argument("--approve-plan")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--retry")
    parser.add_argument("--ack-previous-attempt")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.config is not None and (not (args.plan or args.dry_run or args.live) or args.retry or args.ack_previous_attempt):
        parser.error("--config requires --plan, --dry-run or --live")
    if args.config is None and (args.plan or args.dry_run or args.live or args.pricing or args.pilot_freeze):
        parser.error("resume and status use the saved mode, plan and prices")
    if args.status and (args.approve_plan or args.allow_test or args.retry or args.ack_previous_attempt):
        parser.error("--status only inspects the campaign")
    if args.plan and (args.approve_plan or args.allow_test):
        parser.error("planning does not authorize dispatch")
    try:
        if args.config:
            config = strict_json(args.config.read_bytes())
            plan, records = build_plan(config, benchmark.DATA, pricing=load_optional(args.pricing), freeze=load_optional(args.pilot_freeze))
            checks = preflight(plan, records)
            if args.plan:
                show_plan(plan, checks, args.json)
                return 0
            prices = authorize(plan, live=args.live, approved_hash=args.approve_plan, allow_test=args.allow_test)
            require_local_prerequisites(checks)
            root = experiment_root(plan["experiment_id"])
            with writer_lock(root):
                campaign = initial_files(root, plan, checks, live=args.live)
                summary = execute(root, plan, campaign, records, prices)
        elif args.status:
            root = locate(args.status)
            plan, campaign = load_frozen(root)
            ledger = Ledger(plan["resource_limits"], pricing_table(plan["pricing"]), deadline=campaign_deadline(campaign))
            try:
                with writer_lock(root, create=False):
                    attempts = restore(root, plan, campaign, ledger, repair=False)
                    summary = projections(root, plan, campaign, attempts, ledger, write=False)
            except ValueError as error:
                if str(error) != "experiment already has a writer":
                    raise
                summary = strict_json((root / "execution_summary.json").read_bytes())
            show_summary(summary, args.json)
            return 0
        else:
            root = locate(args.resume)
            with writer_lock(root):
                plan, campaign = load_frozen(root)
                current, records = build_plan(plan["configuration"], benchmark.DATA, pricing=plan["pricing"], freeze=plan["pilot_freeze"])
                if current != plan:
                    raise ValueError("code, datasets, settings or submodules differ from the frozen plan")
                live = campaign["mode"] == "live"
                prices = authorize(plan, live=live, approved_hash=args.approve_plan, allow_test=args.allow_test)
                require_local_prerequisites(preflight(plan, records))
                summary = execute(root, plan, campaign, records, prices, retry=args.retry, acknowledge=args.ack_previous_attempt)
        show_summary(summary, args.json)
        print(f"Artifacts saved to {root}", file=sys.stderr if args.json else sys.stdout)
        return 1 if summary.get("pause_reason") or any(state != "success" for state in summary["states"]) else 0
    except KeyboardInterrupt:
        print("campaign interrupted; resume recovers the durable journal", file=sys.stderr)
        return 130
    except (OSError, ValueError, TypeError, KeyError, DecimalException, PackageNotFoundError,
            subprocess.SubprocessError, PersistenceFailure) as error:
        print(f"experiment: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
