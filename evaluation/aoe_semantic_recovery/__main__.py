"""Audit a finished judge offline and resume only its missing comparisons in a new ledger."""

import argparse
from collections import Counter
import json
from pathlib import Path

from deepreadUQ.main_UQ import ROOT
from experiments.persistence import atomic, save, writer_lock
from ..aoe_semantic_posthoc.report import build_report
from ..aoe_semantic_posthoc.runner import ForcedJudge, SETTINGS, contained, dispatch, load, load_plan
from ..aoe_study import judge as billing
from ..common import digest_bytes, fingerprint
from .completion import VERSION, OverlayJudge, freeze_candidates, residual_cost
from .inventory import coverage_summary, inventory
from .statistics import bootstrap_auroc, coverage_associations, matched_f1, shared_loto, uncertainty_by_label


def signatures():
    return {p.name:digest_bytes(p.read_bytes()) for p in sorted(Path(__file__).parent.glob("*.py"))}


def protected(source,workspace,plan):
    source,workspace=source.resolve(),workspace.resolve()
    roots = [source, Path(plan["source"]), *(Path(p).parent for p in plan["inputs"] if Path(p).name=="manifest.json")]
    return source,contained(workspace,*roots)


def base_fingerprint(source,id_):
    with billing.Ledger(source/"semantic-judge.sqlite3",read_only=True) as db:
        return fingerprint([tuple(row) for row in db.db.execute(
            "SELECT key,stage,state,reserved,spent,hex(request),hex(receipt),hex(decision) "
            "FROM attempts WHERE plan=? ORDER BY key,stage",(id_,))])


def read_analysis(source,workspace):
    plan,entries,report,by_key,by_slot,accounting=inventory(source)
    source,workspace=protected(source,workspace,plan)
    summaries=coverage_summary(entries,report,by_key,by_slot)
    associations=coverage_associations(entries,summaries)
    comparable=shared_loto(source,entries,report)
    expected=report["loto_error_detection"]["by_scope"]["new"]["produced"]["dynamic"]["support"]["eligible"]
    if len(comparable)!=expected:
        raise ValueError(f"offline reconstruction differs from archived common support: {len(comparable)} vs {expected}")
    jobs=freeze_candidates(plan,by_key)
    economics=residual_cost(jobs)
    hashed=base_fingerprint(source,plan["plan_sha256"])
    body={"version":VERSION,"base_plan_sha256":plan["plan_sha256"],"base_ledger_sha256":hashed,
          "source":str(source),"workspace":str(workspace),"implementation":signatures(),"jobs":jobs,
          "economic_preflight":economics}
    sealed={**body,"completion_sha256":fingerprint(body)}
    repeat=Counter((r["context"]["task"],r["context"]["kind"]) for r in plan["requests"].values() if r["replica"]==1)
    available=Counter((r["context"]["task"],r["context"]["kind"]) for r in plan["requests"].values()
                      if r["replica"]==0 and set(r["stages"]) & {"row","fixed_cell"})
    all_requests=Counter((stage,meta["status"]) for meta in by_key.values() for stage in [meta["stage"]])
    causes=Counter((meta["validation_error"],meta["output_incomplete"]) for meta in by_key.values()
                   if meta["status"]=="invalid_response")
    diagnosis={"base_plan_sha256":plan["plan_sha256"],"completion_sha256":sealed["completion_sha256"],
               "coverage":summaries,"coverage_associations":associations,
               "request_status":[{"stage":s,"status":o,"count":n} for (s,o),n in sorted(all_requests.items())],
               "invalid_causes":[{"reason":r,"output_incomplete":i,"count":n} for (r,i),n in causes.most_common()],
               "repeatability":{"planned_ideal":72,"frozen":sum(repeat.values()),
                    "strata":[{"task":task,"kind":kind,"eligible_before_selection":available[task,kind],
                               "sampled":repeat[task,kind]} for task in ("academic_0","academic_1","medical_0") for kind in ("row","cell")],
                    "completed_pairs":report["audit"]["repeatability"]["paired"]},
               "deterministic_same_semantic_pairs":{r:matched_f1(entries,report,r) for r in ("raw","normalized")},
               "semantic_endpoint":report["semantic_endpoint"],"loto_bootstrap":bootstrap_auroc(comparable),
               "uncertainty_by_label":uncertainty_by_label(comparable),
               "original_accounting":{k:billing.money(v) for k,v in accounting.items()},
               "economic_preflight":economics}
    with writer_lock(workspace):
        save(workspace/"completion-plan.json",sealed,immutable=True)
        save(workspace/"diagnosis.json",diagnosis,immutable=True)
    return diagnosis,workspace


def run_completion(source,workspace,args):
    from llm import API_URLS, live_settings
    from openai import OpenAI
    from ..aoe_semantic_posthoc.__main__ import entries_for

    plan=load_plan(source)
    source,workspace=protected(source,workspace,plan)
    seal=load(workspace/"completion-plan.json")
    key=seal["completion_sha256"]
    if (fingerprint({k:v for k,v in seal.items() if k!="completion_sha256"})!=key or args.approve_plan!=key or
            seal["source"]!=str(source) or seal["workspace"]!=str(workspace) or
            seal["base_plan_sha256"]!=plan["plan_sha256"] or seal["implementation"]!=signatures() or
            seal["base_ledger_sha256"]!=base_fingerprint(source,plan["plan_sha256"])):
        raise ValueError("approved completion plan or original ledger changed")
    budget=billing.convert_cost(args.max_cost_usd)
    if budget<=0:
        raise ValueError("explicit positive budget required for completion")
    entries,config=entries_for(plan)
    _,api_key=live_settings(ROOT/".env",model_override=SETTINGS["model"],provider="openai")
    if not api_key:
        raise ValueError("judge credentials unavailable")
    path=workspace/"completion.sqlite3"
    if args.resume and not path.is_file():
        raise ValueError("no prior completion ledger exists")
    with writer_lock(workspace), billing.Ledger(source/"semantic-judge.sqlite3",read_only=True) as old, billing.Ledger(path) as ledger:
        ledger.authorize(key,budget,args.resume)
        base=ForcedJudge(old,plan)
        with OpenAI(api_key=api_key,base_url=API_URLS["openai"],max_retries=0,timeout=SETTINGS["timeout_seconds"]) as client:
            overlay=OverlayJudge(base,ledger,seal,billing.OpenAITransport(client,api_key,SETTINGS))
            try:
                dispatch(entries,plan,overlay)
            except ValueError as exc:
                if "budget is exhausted" not in str(exc):
                    raise
                print("Completion budget reached. Cached judgments and retained reservations are preserved.")
        report=build_report(workspace/"overlay-review",plan,entries,OverlayJudge(base,ledger,seal),config)
        atomic(report,("# Recovery overlay using cached v1 verdicts and constrained-format completions\n\n"
                       "The original semantic study was left unchanged. Accounting covers only the additional completion ledger.\n\n"
                       +report.read_text(encoding="utf-8")).encode("utf-8"))
        print(report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("audit","run"))
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--approve-plan")
    parser.add_argument("--max-cost-usd")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    try:
        if args.command=="audit":
            diag,target=read_analysis(args.source,args.workspace)
            print(json.dumps({"completion_sha256":diag["completion_sha256"],"diagnosis":str(target/"diagnosis.json"),
                              "cost":diag["economic_preflight"]},indent=2))
        elif args.approve_plan and args.max_cost_usd:
            run_completion(args.source,args.workspace,args)
        else:
            parser.error("run requires completion hash and explicitly approved additional budget")
    except (ValueError,OSError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
