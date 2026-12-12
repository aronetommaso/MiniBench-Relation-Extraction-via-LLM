"""Matched offline diagnostics for coverage, paired F1 and LOTO AUROC."""

from collections import defaultdict
from itertools import combinations
from random import Random
from statistics import mean, median

import numpy as np

from deepreadUQ.pilot_validation import cell_keys, fits, group_graphs, ranks
from deepreadUQ.uncertainty import analyze
from ..aoe_semantic_posthoc.report import label_cells, paired_endpoint
from ..aoe_semantic_posthoc.runner import ARMS, load


SIGNALS=("u_gen","u_tot","u_exploration","v_gen","value_rarity")
MATCHED_SIGNALS=(*SIGNALS,"v_tot","v_exploration")


def matched_f1(entries,report,representation="normalized"):
    evaluations={}
    for slot,*_ in entries:
        name=slot["slot"]
        old=report["tables"][name]
        evaluations[name]={"fixed":{"lower":old["deterministic_"+representation]["fixed_slot_cells"]["lower"]
             if old["semantic_cell"]["lower"] is not None and old["semantic_cell"]["lower"]["f1"] is not None else None}}
    return paired_endpoint(entries,evaluations)


def coverage_associations(entries, summary):
    grouped=defaultdict(dict)
    for slot,*_ in entries:
        if slot["arm"]=="nested" and slot.get("graph"):
            grouped[slot["record"]["record_id"]][slot["trajectory"],slot["generation"]]=slot["graph"]
    for row in summary["per_instance"]:
        data=analyze(group_graphs(grouped[row["case"]]),include_pairwise=False)
        row["usable_nested"]=data["graph"]["samples"]
        for field in ("u_tot","u_gen","u_exploration"):
            values=[c[field] for c in data["cells"] if c[field] is not None]
            row[field+"_cell_mean"]=mean(values) if values else None
    numeric=("rows_per_output","gold_rows","judge_contexts_per_output","deterministic_cell_f1","usable_nested",
             "u_tot_cell_mean","u_gen_cell_mean","u_exploration_cell_mean")
    result={}
    for cohort in ("new","development"):
        instances=[r for r in summary["per_instance"] if r["cohort"]==cohort]
        result[cohort]={}
        for field in numeric:
            train=[r for r in instances if r[field] is not None]
            a=[r[field] for r in train if r["complete"]]
            b=[r[field] for r in train if not r["complete"]]
            values=ranks([r[field] for r in train]) if train else []
            flags=[int(r["complete"]) for r in train]
            rho=float(np.corrcoef(values,flags)[0,1]) if len(set(values))>1 and len(set(flags))>1 else None
            result[cohort][field]={"complete_n":len(a),"incomplete_n":len(b),
                                   "complete_median":median(a) if a else None,"incomplete_median":median(b) if b else None,
                                   "spearman_with_completion":rho}
    return result


def shared_loto(source,entries,report):
    cases=defaultdict(list)
    for entry in entries:
        if entry[0]["arm"]=="nested" and entry[0]["cohort"]=="new":
            cases[entry[0]["record"]["record_id"]].append(entry)
    result=[]
    task_by_id={}
    for case,group in cases.items():
        record=group[0][0]["record"]
        task_by_id[case]=record["task"]
        goldkeys=cell_keys(record,{"rows":record["answers"]},"normalized")
        grid,labels={},{}
        for slot,table,_,groups,det_cells in group:
            coord=slot["trajectory"],slot["generation"]
            if not slot.get("graph"):
                continue
            grid[coord]=slot["graph"]
            meta=report["tables"][slot["slot"]]
            judged=load(source/meta["semantic_table"])
            sem=label_cells(table,judged)
            ambiguous={g["group_id"] for g in groups if g["status"]=="ambiguous"}
            pkeys=cell_keys(record,{"rows":table.pred},"normalized")
            labels[coord]=[]
            for c in det_cells:
                p=c["predicted_row_index"]
                if p is None or c["group_id"] in ambiguous:
                    continue
                target=("prediction",p,c["column"])
                if target not in sem:
                    continue
                labels[coord].append({"key":pkeys[p],"column":c["column"],"instance":case,"trajectory":coord[0],
                     "generation":coord[1],"semantic":sem[target]["credit"],"deterministic":c["fixed_units"]*50})
        result.extend({**r,"task":task_by_id[case]} for r in fits(grid,labels,set(goldkeys),"loto")
                      if r["dynamic"] and all(r[s] is not None for s in MATCHED_SIGNALS))
    return result


def bootstrap_auroc(rows,replicates=1000,seed=42):
    rng=Random(seed)
    units=defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:defaultdict(list))))
    for i,r in enumerate(rows):
        units[r["task"]][r["instance"]][r["trajectory"]][r["generation"]].append(i)
    groups={s:np.unique([r[s] for r in rows],return_inverse=True)[1] for s in SIGNALS}

    def area(g,weights,labels):
        positive=np.bincount(g,weights=weights*labels)
        negative=np.bincount(g,weights=weights*(1-labels),minlength=len(positive))
        if not positive.sum() or not negative.sum():
            return None
        return float(np.sum(positive*(np.cumsum(negative)-.5*negative))/(positive.sum()*negative.sum()))

    masks={key:np.array([r[key]<100 for r in rows],dtype=int) for key in ("semantic","deterministic")}
    pairs=list(combinations(SIGNALS,2))
    draws=defaultdict(list)
    for _ in range(replicates):
        indices=[]
        for cases in units.values():
            for case in rng.choices(list(cases),k=len(cases)):
                traj=cases[case]
                for t in rng.choices(list(traj),k=len(traj)):
                    generations=traj[t]
                    for j in rng.choices(list(generations),k=len(generations)):
                        indices.extend(generations[j])
        weights=np.bincount(indices,minlength=len(rows))
        for kind,flags in masks.items():
            aucs={s:area(g,weights,flags) for s,g in groups.items()}
            for a,b in pairs:
                if aucs[a] is not None and aucs[b] is not None:
                    draws[kind,a,b].append(aucs[a]-aucs[b])
    return {"support":len(rows),"replicates":replicates,"seed":seed,"cohort":"new","universe":"dynamic",
            "results":{kind:[{"first":a,"second":b,
                         "delta":area(groups[a],np.ones(len(rows)),flags)-area(groups[b],np.ones(len(rows)),flags),
                         "p025":float(np.quantile(draws[kind,a,b],.025)),"p975":float(np.quantile(draws[kind,a,b],.975)),
                         "defined_replicates":len(draws[kind,a,b])}
                         for a,b in pairs] for kind,flags in masks.items()}}


def uncertainty_by_label(rows):
    groups=defaultdict(list)
    for r in rows:
        classification=("rescued_by_semantics" if r["deterministic"]<100<=r["semantic"] else
                        "both_wrong" if max(r["deterministic"],r["semantic"])<100 else
                        "both_correct" if min(r["deterministic"],r["semantic"])==100 else "semantic_only_error")
        groups[classification].append(r)
    return {name:{"cells":len(data),"by_signal":{signal:{"mean":mean(r[signal] for r in data),
                 "quartiles":list(map(float,np.quantile([r[signal] for r in data],[.25,.5,.75])))}
                 for signal in SIGNALS}} for name,data in groups.items()}
