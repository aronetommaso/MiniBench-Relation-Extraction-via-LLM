"""Plan, run and review the isolated phase II AOE semantic judge."""

import argparse
import json
from pathlib import Path

from deepreadUQ.main_UQ import OUTPUT, ROOT
from experiments.persistence import writer_lock
from ..aoe_study.judge import Ledger, OpenAITransport, convert_cost, money
from .report import build_report
from .runner import ForcedJudge, SETTINGS, dispatch, expanded_inputs, load_plan, prepare, tables


def entries_for(plan):
    slots,inputs,config=expanded_inputs(Path(plan["source"]))
    if inputs!=plan["inputs"]:
        raise ValueError("frozen case inventory changed")
    return list(tables(slots,config)),config


def run(workspace,args):
    from llm import API_URLS, live_settings
    from openai import OpenAI

    plan=load_plan(workspace)
    budget=convert_cost(args.max_cost_usd)
    if args.approve_plan!=plan["plan_sha256"] or budget<=0:
        raise ValueError("live dispatch requires the exact plan hash and a positive authorized budget")
    entries,config=entries_for(plan)
    _,key=live_settings(ROOT/".env",model_override=SETTINGS["model"],provider="openai")
    if not key:
        raise ValueError("OpenAI judge credentials missing")
    path=workspace/"semantic-judge.sqlite3"
    if args.resume and not path.is_file():
        raise ValueError("judge ledger does not exist")
    with writer_lock(workspace), Ledger(path) as ledger:
        ledger.authorize(plan["plan_sha256"],budget,args.resume)
        with OpenAI(api_key=key,base_url=API_URLS["openai"],max_retries=0,timeout=SETTINGS["timeout_seconds"]) as client:
            judge=ForcedJudge(ledger,plan,OpenAITransport(client,key,SETTINGS))
            try:
                dispatch(entries,plan,judge)
            except ValueError as exc:
                if "budget is exhausted" not in str(exc):
                    raise
                print("Budget reached; completed judgments and unknown reservations are retained.")
        print(build_report(workspace,plan,entries,ForcedJudge(ledger,plan),config))


def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="command",required=True)
    for name in ("prepare","run","report","status"):
        step=sub.add_parser(name)
        step.add_argument("--workspace",type=Path,required=True)
        if name=="prepare":
            step.add_argument("--source",type=Path,default=OUTPUT/"expanded-refinement-live-v1")
        if name=="run":
            step.add_argument("--approve-plan",required=True)
            step.add_argument("--max-cost-usd",required=True)
            step.add_argument("--resume",action="store_true")
    args=cli.parse_args(argv)
    workspace=args.workspace.resolve()
    try:
        if args.command=="prepare":
            print(json.dumps(prepare(args.source,workspace),indent=2))
        elif args.command=="run":
            run(workspace,args)
        else:
            plan=load_plan(workspace)
            ledger_path=workspace/"semantic-judge.sqlite3"
            if not ledger_path.is_file():
                raise ValueError("judge ledger does not yet exist; use preflight.json for the offline plan")
            with Ledger(ledger_path,read_only=True) as ledger:
                if args.command=="status":
                    spent,held=ledger.totals(plan["plan_sha256"])
                    print(json.dumps({"ceiling_accounted_usd":money(spent),"retained_reservations_usd":money(held),
                          "attempts":[{"stage":s,"status":o,"count":n} for s,o,n in ledger.db.execute(
                              "SELECT stage,state,COUNT(*) FROM attempts WHERE plan=? GROUP BY stage,state",(plan["plan_sha256"],))]},indent=2))
                else:
                    entries,config=entries_for(plan)
                    print(build_report(workspace,plan,entries,ForcedJudge(ledger,plan),config))
    except (ValueError,OSError) as exc:
        cli.error(str(exc))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
