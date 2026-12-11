"""Guide the existing AOE evaluation from calibration to an offline HTML report."""

import argparse
from pathlib import Path
import sqlite3
import sys

from evaluation import aoe_study as aoe
from evaluation.aoe_study.judge import Ledger, StructuredJudge, convert_cost, money
from evaluation.common import fingerprint


def prepare_plan(study, phase, *, partition=None, freeze=None):
    plan = study.format_plan(phase, partition, freeze, None)
    path = aoe.artifact(study.workspace, "plans", plan["plan_sha256"], "plan.json")
    aoe.sealed(path, plan)
    return plan


def prepare_calibration_plan(study, partition):
    for path in sorted((study.workspace / "plans").glob("*/plan.json")):
        data = aoe.read(path)
        if (data.get("phase") != "calibration" or data.get("partition") != partition
                or data.get("fixture_sha256") is not None):
            continue
        try:
            plan = aoe.plan_at(study, data["plan_sha256"], allow_saved_calibration=True)
        except (ValueError, sqlite3.Error):
            continue
        if completed_calibration(study, plan) == len(plan["requests"]):
            return plan
    return prepare_plan(study, "calibration", partition=partition)


def live_run(study, plan, *, development=None):
    identity = plan["plan_sha256"]
    path = aoe.budget_path(study, None)
    previous = None
    if path.exists():
        with Ledger(path, read_only=True) as ledger:
            row = ledger.db.execute("SELECT budget FROM approvals WHERE plan=?", (identity,)).fetchone()
            if row:
                previous = row["budget"]
                spent, reserved = ledger.totals(identity)
                print(f"Recorded estimate USD {money(spent)} | reserved USD {money(reserved)}")
    name = plan.get("partition", plan["phase"])
    print(f"\n{name.capitalize()} | {sum(plan['counts'].values())} candidate judge requests")
    print(f"Model: {study.judge['model']} | estimated generation USD {plan['generation_estimate_usd']}")
    if previous is not None:
        print(f"Previously approved cap: USD {money(previous)}")
    print(f"Plan SHA-256: {identity}")
    cap = input("Spending cap for this plan in USD (Enter for HTML only): ").strip()
    if not cap:
        return False
    budget = convert_cost(cap)
    if budget <= 0 or previous is not None and budget < previous:
        raise ValueError("use a positive cap at least as large as any previous approval for this plan")
    if input(f"Type YES to approve this exact plan with a cap of USD {money(budget)}: ").strip() != "YES":
        print("Plan approval declined.")
        return False
    aoe.run_plan(study, argparse.Namespace(approve_plan=identity, max_cost_usd=cap, fixture=None,
                                          development_plan=development, resume=previous is not None))
    return True


def completed_calibration(study, plan):
    path = aoe.budget_path(study, None)
    if not path.exists():
        return 0
    with Ledger(path, read_only=True) as ledger:
        judge = StructuredJudge(ledger, study.judge, aoe.namespace_for(plan))
        return sum(judge.observed(item["context"], item["replica"]) is not None for item in plan["requests"])


def calibration_stage(study, plan, *, development=None):
    count = completed_calibration(study, plan)
    total = len(plan["requests"])
    print(f"{plan['partition'].capitalize()} calibration: {count}/{total} validated.")
    if count == total:
        return True
    if not live_run(study, plan, development=development):
        return False
    count = completed_calibration(study, plan)
    print(f"{plan['partition'].capitalize()} calibration: {count}/{total} validated.")
    if count != total:
        aoe.execute(study, argparse.Namespace(command="status", plan=plan["plan_sha256"]))
    return count == total


def current_artifacts(study, folder, filename, **fields):
    for path in sorted((study.workspace / folder).glob(f"*/{filename}")):
        data = aoe.read(path)
        if data.get("study_id") == study.study_id and all(data.get(k) == v for k, v in fields.items()):
            yield data


def current_freeze(study):
    freezes = list(current_artifacts(study, "freezes", "freeze.json", fixture_sha256=None))
    if not freezes:
        return None
    if len(freezes) == 1:
        return aoe.frozen_at(study, freezes[0]["freeze_sha256"])
    print("Approved freezes with these settings:")
    for index, freeze in enumerate(freezes, 1):
        print(f"  {index}. {freeze['freeze_sha256']}")
    choice = input("Choose an existing freeze by number (Enter for deterministic HTML): ").strip()
    if not choice:
        raise EOFError
    if not choice.isdecimal() or not 1 <= int(choice) <= len(freezes):
        raise ValueError("choose a freeze number from the list")
    return aoe.frozen_at(study, freezes[int(choice) - 1]["freeze_sha256"])


def review_and_freeze(study, heldout_hash, development_hash):
    paths = {}
    for key, name in (("review_a", "first reviewer"), ("review_b", "second reviewer"),
                      ("adjudication", "held-out adjudication")):
        value = input(f"Path to {name} JSON (Enter to pause): ").strip().strip('"')
        if not value:
            return None
        paths[key] = Path(value)
    annotations = [fingerprint(aoe.read(path)) for path in paths.values()]
    aoe.execute(study, argparse.Namespace(command="calibration-report", plan=heldout_hash,
                                           development_plan=development_hash, **paths))
    [review] = current_artifacts(study, "calibration-results", "report.json", plan_sha256=heldout_hash,
                                 development_plan_sha256=development_hash, review_hashes=annotations)
    if not review["gate_passed"]:
        print("The held-out calibration gate did not pass. Generating the deterministic report.")
        return None
    identity = review["review_sha256"]
    if input(f"Type YES to approve calibration report {identity} and freeze the judge: ").strip() != "YES":
        return None
    aoe.execute(study, argparse.Namespace(command="freeze", approve_review=identity))
    [freeze] = current_artifacts(study, "freezes", "freeze.json", review_sha256=identity, fixture_sha256=None)
    return aoe.frozen_at(study, freeze["freeze_sha256"])


def workflow(study, *, report_only=False, exploratory=False):
    selected = None
    result = 0
    try:
        if exploratory:
            print("Exploratory LLM-as-a-judge evaluation without human review.", flush=True)
            plan = prepare_plan(study, aoe.EXPLORATORY)
        else:
            frozen = current_freeze(study)
            if frozen is None and not report_only:
                aoe.execute(study, argparse.Namespace(command="calibration-export"))
                development = prepare_calibration_plan(study, "development")
                if calibration_stage(study, development):
                    heldout = prepare_calibration_plan(study, "heldout")
                    development_hash = development["plan_sha256"]
                    if calibration_stage(study, heldout, development=development_hash):
                        frozen = review_and_freeze(study, heldout["plan_sha256"], development_hash)
            plan = prepare_plan(study, "reevaluation", freeze=frozen) if frozen is not None else None
        if plan is not None:
            selected = plan["plan_sha256"]
            if not report_only:
                live_run(study, plan)
    except (EOFError, KeyboardInterrupt):
        print("\nPaused. Generating the HTML report from the saved results.")
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, sqlite3.Error) as exc:
        print(f"AOE evaluation paused: {exc}", file=sys.stderr)
        result = 1

    # Reporting reads the persisted ledger so partial results are visible after a pause.
    aoe.execute(study, argparse.Namespace(command="report", plan=selected))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=aoe.ROOT / "configs/aoe_study_v1.json")
    parser.add_argument("--report-only", action="store_true", help="Build HTML from results already on disk.")
    parser.add_argument("--exploratory", action="store_true", help="Run the separate, uncalibrated judge study.")
    args = parser.parse_args(argv)
    try:
        return workflow(aoe.Study(args.config), report_only=args.report_only, exploratory=args.exploratory)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, sqlite3.Error) as exc:
        print(f"AOE evaluator: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
