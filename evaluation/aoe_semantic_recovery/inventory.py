"""Identify exactly which original comparisons are needed after row matching."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from ..aoe_semantic_posthoc.__main__ import entries_for
from ..aoe_semantic_posthoc.runner import ARMS, ForcedJudge, load, load_plan
from ..aoe_semantic_posthoc.protocol import accepted, anchored, edit_context
from ..aoe_study.judge import Ledger
from ..common import fingerprint, strict_json


def inventory(source):
    plan=load_plan(source)
    entries,config=entries_for(plan)
    report=load(source/"report.json")
    if report["plan_sha256"]!=plan["plan_sha256"]:
        raise ValueError("the archived semantic report does not match the ledger plan")
    requested={}
    by_slot={}
    row_gaps=set()
    with Ledger(source/"semantic-judge.sqlite3",read_only=True) as db:
        ledger={(k,s):dict(row) for row in db.db.execute("SELECT * FROM attempts WHERE plan=?",(plan["plan_sha256"],))
                for k,s in [(row["key"],row["stage"])]}
        spent,held=db.totals(plan["plan_sha256"])
        authorization=db.db.execute("SELECT budget FROM approvals WHERE plan=?",(plan["plan_sha256"],)).fetchone()[0]
        judge=ForcedJudge(db,plan)
        baselines={}
        for key,item in plan["requests"].items():
            if item["replica"]:
                requested[key]="audit"
            elif "row" in item["stages"]:
                requested[key]="row"
            elif "fixed_cell" in item["stages"]:
                requested[key]="fixed_cell"
        for slot,table,*_ in entries:
            used=set()
            def optimistic(context):
                key=fingerprint([context,0])
                requested.setdefault(key,"conditional_cell")
                used.add(key)
                decision=judge.compare(context)
                if decision is not None:
                    return decision
                if context["kind"]=="row":
                    row_gaps.add(key)
                    return None
                # With resolved row edges, positive credit is only a placeholder to expose dependency paths.
                return {"verdict":"equivalent","credit":100}
            result=accepted(table,optimistic,slot["slot"])
            before=report["tables"][slot["slot"]]
            by_slot[slot["slot"]]={"required":sorted(used),"rows":len(table.pred),"reference_rows":len(table.gold),
                 "task":slot["record"]["task"],"cohort":slot["cohort"],"arm":slot["arm"],
                 "status":before["semantic_status"],"extraction_status":slot["status"],
                 "det_cell":before["deterministic_normalized"]["fixed_slot_cells"]["lower"]["f1"]}
            case=slot["record"]["record_id"]
            if slot["arm"]=="DR-UQ":
                baselines[case]=table,result
            if slot["arm"] in ARMS and slot["prediction"] is not None:
                old_t,old_r=baselines[case]
                if old_r["status"]==result["status"]=="scored":
                    left,right=anchored(old_r),anchored(result)
                    for g in sorted(left.keys()&right.keys()):
                        for column in table.targets:
                            context=edit_context(old_t,table,g,left[g],right[g],column)
                            if context:
                                requested.setdefault(fingerprint([context,0]),"edit")
    if row_gaps:
        raise ValueError("row decisions still unresolved; exact residual inventory requires all row verdicts")
    by_key={}
    for key,stage in requested.items():
        local=fingerprint([plan["plan_sha256"],key])
        first=ledger.get((local,"generate"))
        retry=ledger.get((local,"retry"))
        entry=retry or first
        category=entry["state"] if entry else "never_dispatched"
        receipt=strict_json(entry["receipt"]) if entry and entry["receipt"] else {}
        counted=ledger.get((local,"count"))
        tokens=strict_json(counted["receipt"]).get("input_tokens") if counted and counted["receipt"] else None
        by_key[key]={"stage":stage,"status":category,"retry_exhausted":bool(retry and category=="invalid_response"),
                     "validation_error":receipt.get("validation_error"),"output_incomplete":receipt.get("status")=="incomplete",
                     "original_counted_tokens":tokens}
    for row in by_slot.values():
        missing=[key for key in row["required"] if by_key[key]["status"]!="completed"]
        row["missing"]=missing
    return plan,entries,report,by_key,by_slot,{"accounted":spent,"held":held,"approved":authorization}


def coverage_summary(entries, report, by_key, by_slot):
    instances=defaultdict(list)
    by_task=defaultdict(Counter)
    blockers=defaultdict(set)
    for slot,*_ in entries:
        name=slot["slot"]
        row=by_slot[name]
        if row["arm"] not in ARMS:
            continue
        cohort,task=row["cohort"],row["task"]
        case=slot["record"]["record_id"]
        instances[cohort,case].append(row)
        stat=by_task[cohort,task]
        stat["slots"]+=1
        scored=row["status"]=="scored"
        stat["semantic_scored"]+=scored
        if slot["prediction"] is None:
            stat["empty_due_to_extraction"]+=1
        blockers[cohort,case].update(row["missing"])
    by_cohort=defaultdict(Counter)
    outcome=[]
    for (cohort,case),rows in sorted(instances.items()):
        complete=all(r["status"]=="scored" for r in rows)
        by_cohort[cohort]["planned"]+=1
        by_cohort[cohort]["paired_complete"]+=complete
        d=by_task[cohort,rows[0]["task"]]
        d["instances"]+=1
        d["paired_complete"]+=complete
        keys=sorted(blockers[cohort,case])
        outcome.append({"cohort":cohort,"case":case,"task":rows[0]["task"],"complete":complete,
                        "rows_per_output":mean(r["rows"] for r in rows),
                        "gold_rows":rows[0]["reference_rows"],
                        "judge_contexts_per_output":mean(len(r["required"]) for r in rows),
                        "deterministic_cell_f1":mean(r["det_cell"] for r in rows),
                        "blockers":keys,"blocker_causes":dict(Counter(by_key[k]["validation_error"] or by_key[k]["status"] for k in keys))})
    return {"by_cohort":by_cohort,"by_task":{f"{c}/{t}":x for (c,t),x in by_task.items()},"per_instance":outcome}
