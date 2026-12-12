"""Semantic metrics, paired endpoint, LOTO ranking and refinement edit audit."""

from collections import Counter, defaultdict
from random import Random
from statistics import mean

from deepreadUQ.assessment import rank_metrics
from deepreadUQ.pilot_validation import cell_keys, fits, interval
from experiments.persistence import atomic, save
from ..aoe import DETERMINISTIC, evaluate as deterministic
from ..aoe_study.judge import money
from .protocol import accepted, anchored, edit_context, scored_cells
from .runner import ARMS, ENDPOINT, stratum_tables

SIGNALS = ("u_tot","u_gen","u_exploration","v_tot","v_gen","v_exploration","value_rarity")


def label_cells(table, resolved):
    cells = {}
    if resolved["status"]!="scored":
        return cells
    # Retain omission/extra-row labels only if that node has no ambiguous alternative assignment.
    ambiguous = [set(),set()]
    for group in resolved["groups"]:
        if group["ambiguous"]:
            for edge in group["edges"]:
                ambiguous[0].add(edge["gold_row_index"])
                ambiguous[1].add(edge["predicted_row_index"])
    for cell in scored_cells(resolved):
        cells["prediction",cell["predicted_row_index"],cell["column"]] = {
            "gold_index":cell["gold_row_index"],"credit":cell["units"]["fixed"],"rule":cell["rule"],"state":cell["state"]}
    for index,name in enumerate(("gold","prediction")):
        for i in resolved["unmatched"][name+"_witness"]:
            if i not in ambiguous[index]:
                for col in table.targets:
                    cells[name,i,col]={"gold_index":i if index==0 else None,"credit":0,
                                       "state":"omitted_row" if index==0 else "unmatched_prediction"}
    return cells


def uqdetection(entries, evaluations):
    cases=defaultdict(list)
    for entry in entries:
        if entry[0]["arm"]=="nested":
            cases[entry[0]["record"]["record_id"]].append(entry)
    all_rows=[]
    coverage=Counter()
    for case,group in cases.items():
        record=group[0][0]["record"]
        fixed=set(cell_keys(record,{"rows":record["answers"]},"normalized"))
        grid,labels={},{}
        for slot,table,_,groups,det_cells in group:
            coord=slot["trajectory"],slot["generation"]
            coverage["nested_slots"]+=1
            if slot["prediction"] is None:
                continue
            coverage["usable_nested"]+=1
            grid[coord]=slot["graph"]
            sem=label_cells(table,evaluations[slot["slot"]])
            coverage["semantic_labeled_cells"]+=len(sem)
            ambiguous={g["group_id"] for g in groups if g["status"]=="ambiguous"}
            det={}
            for c in det_cells:
                if c["group_id"] not in ambiguous:
                    p,g=c["predicted_row_index"],c["gold_row_index"]
                    det[("gold",g,c["column"]) if p is None else ("prediction",p,c["column"])]=c["fixed_units"]*50
            pkeys=cell_keys(record,{"rows":table.pred},"normalized")
            gkeys=cell_keys(record,{"rows":table.gold},"normalized")
            labels[coord]=[]
            for target in sorted(sem.keys() & det.keys()):
                side,i,col=target
                labels[coord].append({"key": (pkeys if side=="prediction" else gkeys)[i], "column":col,
                    "category":"produced" if side=="prediction" else "omitted", "cohort":slot["cohort"],
                    "instance":case,"trajectory":coord[0],"generation":coord[1],
                    "semantic":sem[target]["credit"],"deterministic":det[target]})
        all_rows.extend(fits(grid,labels,fixed,"loto"))
    result={}
    for cohort in ("development","new","all"):
        result[cohort]={}
        for pop in ("all","produced","omitted"):
            data=[r for r in all_rows if (cohort=="all" or r["cohort"]==cohort) and (pop=="all" or r["category"]==pop)]
            result[cohort][pop]={}
            for universe in ("dynamic","fixed","intersection"):
                common=[r for r in data if r[universe] and all(r[s] is not None for s in SIGNALS)]
                support={"same_labeled_targets":len(data),"eligible":len(common),
                         "coverage":len(common)/len(data) if data else None}
                result[cohort][pop][universe]={"support":support,
                    "thresholds":{str(th):{kind:{signal:rank_metrics(
                        [{**r,"error":r[kind]<th} for r in common],signal) for signal in SIGNALS}
                        for kind in ("semantic","deterministic")} for th in (100,50)}}
    return {"by_scope":result,"initial_coverage":dict(coverage)}


def duplicate_candidates(result):
    allowed = defaultdict(set)
    for group in result["groups"]:
        for pair in group["edges"]:
            allowed[pair["predicted_row_index"]].add(pair["gold_row_index"])
    unmatched = result["unmatched"]
    available = set(unmatched["gold_witness"])
    return [{"prediction_row":p, "competing_gold_rows":sorted(allowed[p])}
            for p in unmatched["prediction_witness"]
            if allowed[p] and not (allowed[p] & available)]


def edit_audit(entries,evaluations,judge):
    baseline={slot["record"]["record_id"]:slot["slot"] for slot,*_ in entries if slot["arm"]=="DR-UQ"}
    result={}
    for slot,before,after in stratum_tables(entries):
        old=evaluations[baseline[slot["record"]["record_id"]]]
        new=evaluations[slot["slot"]]
        if old["status"]!="scored" or new["status"]!="scored":
            result[slot["slot"]]={"status":"pending_semantic"}
            continue
        left,right=anchored(old),anchored(new)
        a={(c["gold_row_index"],c["column"]):c for c in scored_cells(old)}
        b={(c["gold_row_index"],c["column"]):c for c in scored_cells(new)}
        edits=[]
        for g in sorted(left.keys() & right.keys()):
            for col in after.targets:
                context=edit_context(before,after,g,left[g],right[g],col)
                if context is None:
                    continue
                verdict=judge.compare(context)
                first,second=a[g,col]["units"]["fixed"],b[g,col]["units"]["fixed"]
                edits.append({"gold_row_index":g,"column":col,"before":context["gold"],"after":context["prediction"],
                              "before_credit":first/100,"after_credit":second/100,
                              "gold_credit_change":"corrected" if second>first else "new_error" if second<first else "unchanged",
                              "semantic_equivalence":None if verdict is None else verdict["credit"]==100})
        old_unmatched=set(old["unmatched"]["gold_witness"])
        new_unmatched=set(new["unmatched"]["gold_witness"])
        ambiguous={edge["gold_row_index"] for result in (old,new) for group in result["groups"] if group["ambiguous"]
                   for edge in group["edges"]}
        result[slot["slot"]]={"status":"scored","cell_edits":edits,
                             "recovered_rows":sorted((old_unmatched-new_unmatched)-ambiguous),
                             "wrongly_removed_rows":sorted((new_unmatched-old_unmatched)-ambiguous),
                             "omissions":sorted(new_unmatched-ambiguous),
                             "ambiguous_alignment_gold_rows":sorted(ambiguous),
                             "unmatched_prediction_rows":new["unmatched"]["prediction_witness"],
                             "exact_duplicates":new["unmatched"]["duplicate_predictions"],
                             "semantic_duplicate_candidates":duplicate_candidates(new)}
    for slot,*_ in entries:
        if slot["arm"] in ARMS and slot["prediction"] is None:
            result[slot["slot"]]={"status":"no_usable_refinement","extraction_status":slot["status"]}
    return result


def paired_endpoint(entries, evaluations):
    by_instance=defaultdict(lambda:defaultdict(list))
    for slot,*_ in entries:
        if slot["arm"] not in ARMS:
            continue
        by_instance[slot["cohort"],slot["record"]["task"],slot["record"]["record_id"]][slot["arm"]].append(
                    evaluations[slot["slot"]]["fixed"]["lower"])
    out={}
    for cohort in ("new","development"):
        eligible=defaultdict(list)
        for (split,task,_), values in by_instance.items():
            if split!=cohort:
                continue
            pair=[values[a] for a in ARMS]
            if all(len(x)==3 and all(c is not None and c["f1"] is not None for c in x) for x in pair):
                eligible[task].append([[c["f1"] for c in arm] for arm in pair])
        pairs=[p for group in eligible.values() for p in group]
        n=sum(split==cohort for split,_,_ in by_instance)
        if not pairs:
            out[cohort]={"eligible_instances":0,"planned_instances":n,"delta":None}
            continue
        rng=Random(ENDPOINT["seed"])
        samples=[]
        for _ in range(ENDPOINT["bootstrap_replicates"]):
            delta=[]
            for group in eligible.values():
                for a,b in rng.choices(group,k=len(group)):
                    delta.append(mean(rng.choices(b,k=3))-mean(rng.choices(a,k=3)))
            samples.append(mean(delta))
        out[cohort]={"eligible_instances":len(pairs),"planned_instances":n,
                     "delta":mean(mean(b)-mean(a) for a,b in pairs),"interval95":interval(samples)}
    return out


def audit(plan,judge):
    groups=defaultdict(list)
    for entry in plan["requests"].values():
        if entry["replica"] not in (1,2):
            continue
        ctx=entry["context"]
        result=judge.compare(ctx,entry["replica"])
        baseline=judge.compare(ctx) if entry["replica"]==1 else None
        row={"task":ctx["task"],"kind":ctx["kind"],"verdict":result["verdict"] if result else None,
             "expected_credit":entry.get("expected_credit"),"observed_credit":result["credit"] if result else None,
             "baseline_verdict":baseline["verdict"] if baseline else None,
             "baseline_credit":baseline["credit"] if baseline else None}
        groups["repeatability" if entry["replica"]==1 else "controlled"].append(row)
    summary={}
    for label,rows in groups.items():
        pairs=[r for r in rows if r["observed_credit"] is not None and r[
               "baseline_credit" if label=="repeatability" else "expected_credit"] is not None]
        reference="baseline_credit" if label=="repeatability" else "expected_credit"
        summary[label]={"planned":len(rows),"paired":len(pairs),
                        "credit_agreement":mean(r["observed_credit"]==r[reference] for r in pairs) if pairs else None,
                        "mean_absolute_credit_error":mean(abs(r["observed_credit"]-r[reference])/100 for r in pairs) if pairs else None,
                        "verdict_changes":dict(Counter(f"{r['baseline_verdict']} -> {r['verdict']}" for r in pairs
                                                       if label=="repeatability")),"items":rows}
    return summary


def build_report(workspace,plan,entries,judge,config):
    evaluations={}
    manifest={}
    for slot,table,normalized,*_ in entries:
        name=slot["slot"]
        evaluations[name]=accepted(table,judge.compare,name)
        raw,_,_=deterministic(slot["record"],slot["prediction"] if slot["prediction"] is not None else {"rows":[]},
                              name+".raw",config,DETERMINISTIC)
        manifest[name]={"arm":slot["arm"],"instance":slot["record"]["record_id"],"cohort":slot["cohort"],
                        "extraction_status":slot["status"],"deterministic_raw":raw,"deterministic_normalized":normalized,
                        "semantic_status":evaluations[name]["status"]}
    for name,value in evaluations.items():
        path=workspace/"tables"/(name.replace("/","--")+".json")
        save(path,value)
        manifest[name]["semantic_table"]=str(path.relative_to(workspace))
        manifest[name]["semantic_row"]=value["rows"]
        manifest[name]["semantic_cell"]=value["fixed"]
    coverage=Counter((v["arm"],v["cohort"],v["semantic_status"]) for v in manifest.values())
    result={"plan_sha256":plan["plan_sha256"],"tables":manifest,
            "coverage":[{"arm":a,"cohort":c,"status":s,"count":n} for (a,c,s),n in sorted(coverage.items())],
            "semantic_endpoint":paired_endpoint(entries,evaluations),"loto_error_detection":uqdetection(entries,evaluations),
            "refinement_interventions":edit_audit(entries,evaluations,judge),"audit":audit(plan,judge)}
    result["disagreements"]=disagreements(entries,evaluations)
    comparison=[]
    for arm,cohort in sorted({(m["arm"],m["cohort"]) for m in manifest.values()}):
        group=[m for m in manifest.values() if m["arm"]==arm and m["cohort"]==cohort]
        shared=[m for m in group if m["semantic_cell"]["lower"] is not None and
                m["semantic_cell"]["lower"]["f1"] is not None]
        def macro(extract):
            cases=defaultdict(list)
            for item in shared:
                cases[item["instance"]].append(extract(item))
            return mean(mean(x) for x in cases.values()) if cases else None
        comparison.append({"arm":arm,"cohort":cohort,"planned_slots":len(group),"common_scored_slots":len(shared),
                           "raw_cell_f1":macro(lambda m:m["deterministic_raw"]["fixed_slot_cells"]["lower"]["f1"]),
                           "normalized_cell_f1":macro(lambda m:m["deterministic_normalized"]["fixed_slot_cells"]["lower"]["f1"]),
                           "semantic_cell_f1":macro(lambda m:m["semantic_cell"]["lower"]["f1"])})
    result["matched_score_comparison"]=comparison
    movements=Counter((manifest[row["slot"]]["arm"],manifest[row["slot"]]["cohort"],
                       "row_alignment" if row["deterministic_gold_index"]!=row["semantic"]["gold_index"] else "cell_credit")
                      for row in result["disagreements"])
    result["disagreement_counts"]=[{"arm":a,"cohort":c,"reason":r,"count":n} for (a,c,r),n in sorted(movements.items())]
    result["ledger_states"]=[{"stage":s,"state":state,"count":n} for s,state,n in judge.ledger.db.execute(
        "SELECT stage,state,COUNT(*) FROM attempts WHERE plan=? GROUP BY stage,state",(judge.id,))]
    spent,held=judge.ledger.totals(judge.id)
    result["accounting"]={"ceiling_accounted_usd":money(spent),"retained_reservations_usd":money(held)}
    save(workspace/"report.json",result)
    lines=["# Phase II AOE semantic judge","","Secondary endpoint: normalized fixed-slot semantic Cell F1 (lower bound).",
           "Coverage is explicit. Invalid extraction slots are scored as empty tables; unresolved judge requests remain pending.",
           "", "| Cohort | Completed paired instances | Planned | DECOMP minus BLIND | 95% interval |",
           "|---|---:|---:|---:|---|"]
    for cohort,row in result["semantic_endpoint"].items():
        bounds=row.get("interval95")
        text="pending" if bounds is None else f"{bounds['p025']:.4f} to {bounds['p975']:.4f}"
        delta="pending" if row["delta"] is None else f"{row['delta']:.4f}"
        lines.append(f"| {cohort} | {row['eligible_instances']} | {row['planned_instances']} | {delta} | {text} |")
    def number(x):
        return "undefined" if x is None else f"{x:.3f}"
    lines += ["", "## Common scored slots", "",
              "| Arm | Cohort | Semantic coverage | Deterministic raw | Deterministic normalized | Semantic |",
              "|---|---|---:|---:|---:|---:|"]
    for row in comparison:
        lines.append(f"| {row['arm']} | {row['cohort']} | {row['common_scored_slots']}/{row['planned_slots']} | "
                     f"{number(row['raw_cell_f1'])} | {number(row['normalized_cell_f1'])} | {number(row['semantic_cell_f1'])} |")
    lines += ["", "## Leave-one-trajectory-out on new produced cells", "",
              "| Labels | Signal | Shared coverage | AUROC | AUPRC | AURC |", "|---|---|---:|---:|---:|---:|"]
    ranking = result["loto_error_detection"]["by_scope"]["new"]["produced"]["dynamic"]
    for kind, by_signal in ranking["thresholds"]["100"].items():
        for signal, score in by_signal.items():
            support = ranking["support"]
            lines.append(f"| {kind} | {signal} | {support['eligible']}/{support['same_labeled_targets']} | "
                         f"{number(score['auroc'])} | {number(score['auprc'])} | {number(score['aurc'])} |")
    lines += ["", "## Audit and accounting", ""]
    for name,value in result["audit"].items():
        lines.append(f"- {name} has {value['paired']}/{value['planned']} comparable pairs and credit agreement {number(value['credit_agreement'])}.")
    lines.append(f"- Ceiling-accounted cost USD {money(spent)} and retained reservations USD {money(held)}.")
    lines+=["","The structured report contains coverage, common-support LOTO metrics, disagreements, intervention audit, "
            "repeatability, controlled cases, costs and per-table links. [Structured report](report.json)",""]
    atomic(workspace/"report.md","\n".join(lines).encode("utf-8"))
    return workspace/"report.md"


def disagreements(entries,evaluations):
    result=[]
    for slot,table,_,groups,cells in entries:
        sem=label_cells(table,evaluations[slot["slot"]])
        ambiguous={g["group_id"] for g in groups if g["status"]=="ambiguous"}
        for c in cells:
            if c["group_id"] in ambiguous:
                continue
            p,g=c["predicted_row_index"],c["gold_row_index"]
            key=("gold",g,c["column"]) if p is None else ("prediction",p,c["column"])
            other=sem.get(key)
            if other and (c["fixed_units"]*50!=other["credit"] or g!=other["gold_index"]):
                result.append({"slot":slot["slot"],"target":key,"deterministic_gold_index":g,
                               "deterministic_credit":c["fixed_units"]/2,"semantic":other,
                               "prediction":c["predicted_value"],"deterministic_gold":c["gold_value"]})
    return result
