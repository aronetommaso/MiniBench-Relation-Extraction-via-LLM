"""Offline evaluation and telemetry for the paired refinement experiment."""

from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from random import Random
import re
from statistics import mean, median
import unicodedata

from experiments.accounting import amount
from experiments.persistence import Journal, atomic, save

from .artifacts import load
from .assessment import rank_metrics
from .expanded_refinement import ARMS, NESTED, REP
from .main_UQ import select
from .pilot_analysis import graph_saturation
from .pilot_validation import fits, group_graphs, interval, load_case
from .refinement_review import edits, evaluate_table, graph_key, scores

METRICS = ("row_f1","cell_f1")
SIGNALS = ("u_tot","u_gen","u_exploration","value_rarity")
EDIT_FIELDS = ("corrected_cells","new_cell_errors","recovered_rows","incorrectly_removed_rows",
               "changed_values","new_extra_or_duplicate_rows")


def journal_usage(root):
    intents,outcomes={},{}
    latency=defaultdict(list)
    for path in (root/"attempts").glob("*/*/events.jsonl"):
        for event,row in Journal(root,path.parent.parent.name,path.parent.name).read():
            if event["event_type"]=="dispatch_intended":
                intents[row["call_id"]]=amount(row["reservation_usd"])
            elif event["event_type"]=="dispatch_outcome":
                outcomes[row["call_id"]]=row
                if event.get("duration_seconds") is not None:
                    latency[event["phase"]].append(event["duration_seconds"])
    settled=Decimal(0)
    held=Decimal(0)
    for key,reserve in intents.items():
        charge=outcomes.get(key,{}).get("cost_usd")
        if charge is None:
            held+=reserve
        else:
            settled+=amount(charge)
    return {"dispatched":len(intents),"known_cost_usd":str(settled),"held_usd":str(held),
            "unsafe_provider_exposure":any(e.get("out_of_envelope") for e in outcomes.values()),
            "latency_seconds":{phase:{"median":median(v),"max":max(v)} for phase,v in latency.items()}}


def monitor(output,plan):
    nested=output/NESTED
    pre=output/"launch-plan.json"
    baseline={"nested":{"planned_slots":len(plan["new_ids"])*25,
                        "status_records":sum(not f.name.endswith(".graph.json") for f in nested.glob("instances/*/trajectories/*/sample-*.json")),
                        "summary_present":(nested/"summary.json").is_file(),**journal_usage(nested)}}
    for arm in ARMS:
        path=output/arm.lower()
        samples=[load(p) for p in path.glob("instances/*/sample-*.json")]
        baseline[arm]={"planned_slots":(len(plan["development_ids"])+len(plan["new_ids"]))*REP,
                       "status_records":len(samples),"statuses":dict(Counter(x["status"] for x in samples)),**journal_usage(path)}
    exposed=sum(amount(v["known_cost_usd"])+amount(v["held_usd"]) for v in baseline.values())
    ceiling=amount(load(pre)["max_cost_usd"]) if pre.is_file() else None
    return {"stages":baseline,"combined_commitment_usd":str(exposed),
            "remaining_campaign_usd":str(ceiling-exposed) if ceiling is not None else None}


def paired_bootstrap(instances,scope,replicates=1000,seed=42):
    """Resample instance pairs within task, then independent final draws within arms."""
    if not instances:
        return None
    rng=Random(seed)
    groups=defaultdict(list)
    for case in instances:
        groups[case["task"]].append(case)
    fields={(mode,k) for mode in ("raw","normalized") for k in METRICS}
    point = {(m,k):mean(mean(x[m][k] for x in case[ARMS[1]])-
                         mean(x[m][k] for x in case[ARMS[0]]) for case in instances) for m,k in fields}
    sampled=defaultdict(list)
    for _ in range(replicates):
        sums=defaultdict(list)
        for group in groups.values():
            for case in rng.choices(group,k=len(group)):
                left=rng.choices(case[ARMS[0]],k=len(case[ARMS[0]]))
                right=rng.choices(case[ARMS[1]],k=len(case[ARMS[1]]))
                for m,k in fields:
                    sums[m,k].append(mean(x[m][k] for x in right)-mean(x[m][k] for x in left))
        for field in fields:
            sampled[field].append(mean(sums[field]))
    return {"scope":scope,"instances":len(instances),"replicates":replicates,"seed":seed,
            "delta_decomp_minus_blind":{m:{k:{"point":point[m,k],**interval(sampled[m,k])} for k in METRICS}
                                        for m in ("raw","normalized")}}


def lexical(value):
    return " ".join(unicodedata.normalize("NFC",str(value)).casefold().split())


def cite_audit(audit,bundle):
    texts={e["id"]:lexical(e["text"]) for e in bundle["common"]["evidence"]}
    counts=Counter()
    for change in audit["changed_values"]:
        if change["refined_row"] is None or change["after"] is None or not lexical(change["after"]):
            continue
        counts["edits_with_value"]+=1
        refs=change["evidence_ids"]
        counts["edits_with_cited_passage"]+=bool(refs)
        term=lexical(change["after"])
        pattern=rf"(?<!\w){re.escape(term)}(?!\w)"
        counts["exact_value_in_cited_passage"]+=any(re.search(pattern,texts.get(ref,"")) is not None for ref in refs)
    return dict(counts)


def heldout_uq(nested,records,manifest):
    results={}
    for mode in ("raw","normalized"):
        rows=[]
        saturation={}
        suffix="" if mode=="raw" else ".normalized"
        for record in records:
            case=record["record_id"]
            grid,labels,fixed=load_case(nested,record,manifest,mode)
            rows.extend(fits(grid,labels,fixed,"loto"))
            uq=load(nested/"instances"/case/f"uncertainty{suffix}.json")
            sat=graph_saturation(group_graphs(grid),uq["graph"])
            fields={"graph":[uq["graph"]],"row":list(uq["rows"].values()),"cell":uq["cells"],
                    "edge":list(uq["edges"].values()),"node":list(uq["nodes"].values()),
                    "neighborhood":list(uq["neighborhoods"].values())}
            limits=sat["limits_bits"]
            sat["projection_saturation"]={}
            for kind,estimates in fields.items():
                counts={}
                for component in ("u_tot","u_gen","u_exploration"):
                    bound=limits.get(component)
                    if bound and kind in {"edge","node"}:
                        bound=min(bound,1)
                    values=[e[component]/bound for e in estimates if bound and e[component] is not None]
                    counts[component]={"shares_defined":len(values),"mean_fraction":mean(values) if values else None,
                                       "near_ceiling":sum(v>=.95 for v in values)}
                sat["projection_saturation"][kind]=counts
            saturation[case]=sat
        by_scope={}
        for scope in ("all_labeled_cells","produced_cells"):
            base=[x for x in rows if scope=="all_labeled_cells" or x["category"]=="produced_cell"]
            by_scope[scope]={}
            for universe in ("dynamic","fixed","intersection"):
                common=[x for x in base if x[universe] and all(x[s] is not None for s in SIGNALS)]
                by_scope[scope][universe]={"total_labeled":len(base),"eligible":len(common),
                    "coverage":len(common)/len(base) if base else None,
                    "metrics":{signal:rank_metrics(common,signal) for signal in SIGNALS}}
        results[mode]={"loto":by_scope,"saturation":saturation}
    return results


def review(output,plan):
    bundles=load(output/"matched-packets.json")
    records=select("pilot",plan["development_ids"])
    new_ids=[i for i in plan["new_ids"] if i in bundles]
    if new_ids:
        records.extend(select("test",new_ids))
    cfg=plan["evaluator"]
    rows={}
    for record in records:
        case=record["record_id"]
        entry=bundles[case]
        source=entry["source"]
        folder=Path(source)/"instances"/case
        bundle=entry.get("bundle")
        raw=load(folder/"prediction.json")
        old={m:evaluate_table(record,raw,cfg,m,case+".archive."+m) for m in ("raw","normalized")}
        results={"task":record["task"],"cohort":"development" if case in plan["development_ids"] else "new",
                 "DR-UQ":{m:scores(load(folder/("evaluation.json" if m=="raw" else "evaluation.normalized.json"))["metrics"])
                          for m in old},"evidence_omitted_during_packing":entry.get("excluded_evidence_ids",[])}
        archive_candidates={c["record_id"] for c in bundle["common"]["sampled_graph_candidates"]} if bundle else set()
        for arm in ARMS:
            samples=[]
            any_keys=set()
            aligned_any=set()
            unresolved=set()
            usable=0
            status_count=Counter()
            for j in range(1,REP+1):
                path=output/arm.lower()/"instances"/case/f"sample-{j}.json"
                sample=load(path)
                pred=sample["prediction"]
                status_count[sample["status"]]+=1
                row={"generation":j,"status":sample["status"],"latency_seconds":[c["latency_seconds"] for c in sample["calls"]
                     if c.get("latency_seconds") is not None],"invalid_annotations":sample.get("invalid_annotations")}
                if pred is not None:
                    usable+=1
                    keys=Counter(graph_key(bundle,r) for r in pred["rows"])
                    any_keys.update(keys)
                    row["duplicate_key_surplus_rows"]=sum(n-1 for n in keys.values())
                for m in old:
                    evaluated=evaluate_table(record,pred,cfg,m,f"{case}.{arm}.{j}.{m}")
                    row[m]=scores(evaluated[0])
                    audit=edits(record,bundle,old[m],sample,cfg,m,f"{case}.{arm}.{j}.{m}.edits") if pred is not None else None
                    row[m]["edits"]=audit
                    if audit is not None:
                        row[m]["edit_counts"]={field:len(audit[field]) for field in EDIT_FIELDS}
                        changed=len(audit["changed_values"])
                        row[m]["corrected_share_of_evaluable_changes"]=len(audit["corrected_cells"])/changed if changed else None
                        row[m]["citation_audit"]=cite_audit(audit,bundle)
                    if m=="normalized" and pred is not None:
                        aligned_any.update(evaluated[1])
                        unresolved.update(evaluated[2])
                samples.append(row)
            results[arm]=samples
            results[f"{arm}_audit"]={"statuses":dict(status_count),"usable_finalizations":usable,
                "reference_rows_omitted_in_every_usable_generation":sorted(set(range(len(record["answers"])))-aligned_any-unresolved) if usable else None,
                "archived_candidate_keys_never_returned":sorted(archive_candidates-any_keys) if usable else None}
        rows[case]=results
    scope={}
    for label in ("new","development","all"):
        data=[v for v in rows.values() if label=="all" or v["cohort"]==label]
        scope[label]={"paired_bootstrap":paired_bootstrap(data,label),
                      "macro_all_slots":{arm:{m:{k:mean(mean(g[m][k] for g in x[arm]) if arm in ARMS else x[arm][m][k] for x in data)
                        for k in METRICS} for m in ("normalized","raw")} for arm in ("DR-UQ",*ARMS)} if data else None}
    relation={}
    for arm in ARMS:
        relation[arm]={}
        for cohort in ("development","new"):
            edits_by_type=defaultdict(list)
            for x in rows.values():
                if x["cohort"]!=cohort:
                    continue
                for sample in x[arm]:
                    audit=sample["normalized"]["edits"]
                    if audit is not None:
                        for category in ("changed_values","unchanged_aligned_cells","corrected_cells","new_cell_errors"):
                            edits_by_type[category].extend(audit[category])
            relation[arm][cohort]={}
            for category,group in edits_by_type.items():
                by_component=Counter()
                accum=defaultdict(list)
                for event in group:
                    u=event["uncertainty"]
                    if not u:
                        continue
                    a,b=u["u_gen"],u["u_exploration"]
                    if a is not None and b is not None:
                        by_component["balanced" if abs(a-b)<1e-10 else "generation" if a>b else "exploration"]+=1
                    for k in ("u_tot","u_gen","u_exploration"):
                        if u[k] is not None:
                            accum[k].append(u[k])
                relation[arm][cohort][category]={"count":len(group),"dominant_component":dict(by_component),
                                                 "means":{k:mean(v) for k,v in accum.items() if v}}
    edit_summary={}
    for cohort in ("development","new","all"):
        data=[v for v in rows.values() if cohort=="all" or v["cohort"]==cohort]
        edit_summary[cohort]={}
        for arm in ARMS:
            samples=[sample for case in data for sample in case[arm]]
            for mode in ("raw","normalized"):
                usable=[sample for sample in samples if sample[mode]["edits"] is not None]
                counts=Counter()
                citations=Counter()
                for sample in usable:
                    counts.update(sample[mode]["edit_counts"])
                    citations.update(sample[mode]["citation_audit"])
                edit_summary[cohort].setdefault(arm,{})[mode]={
                    "requested_slots":len(samples),"usable_slots":len(usable),"counts":dict(counts),
                    "duplicate_key_surplus_rows":sum(sample["duplicate_key_surplus_rows"] for sample in usable),
                    "statuses":dict(Counter(sample["status"] for sample in samples)),
                    "corrected_share_of_evaluable_changes":counts["corrected_cells"]/counts["changed_values"]
                    if counts["changed_values"] else None,"citation_audit":dict(citations)}
    nested=output/NESTED
    is_live=(output/"launch-plan.json").is_file()
    uq_new=heldout_uq(nested,[r for r in records if r["record_id"] in plan["new_ids"]],load(nested/"manifest.json")) if is_live else None
    resources={}
    for name in (NESTED,*[arm.lower() for arm in ARMS]):
        file=output/name/"resources.json"
        if file.is_file():
            r=load(file)
            resources[name]={"totals":r["totals"],"by_phase":r["by_phase"],"telemetry":journal_usage(output/name)}
    result={"simulated":not is_live,"cohorts":scope,"instances":rows,"condition_relationships":relation,
            "heldout_loto":uq_new,"edit_summary_by_cohort":edit_summary,"resources":resources,"campaign":monitor(output,plan)}
    save(output/"review.json",result)
    lines=["# Expanded paired refinement review","",
           "Primary endpoint is normalized Cell F1 on new instances. Each eligible instance contributes three finalization slots per arm. "
           "Failures score as empty tables. Bootstrap pairs instances within task and resamples finalizations within each arm conditional on the instance. "
           "No best-of-three selection is used.","",
           "| Cohort | Condition | Raw Row / Cell | Normalized Row / Cell |","|---|---|---:|---:|"]
    for cohort,item in scope.items():
        if not item["macro_all_slots"]:
            continue
        for arm,values in item["macro_all_slots"].items():
            scores_by_mode=[" / ".join(f"{values[m][k]:.3f}" for k in METRICS) for m in ("raw","normalized")]
            lines.append(f"| {cohort} | {arm} | {' | '.join(scores_by_mode)} |")
    lines+=["","## Paired normalized Cell F1 difference",""]
    for cohort,item in scope.items():
        if item["paired_bootstrap"]:
            diff=item["paired_bootstrap"]["delta_decomp_minus_blind"]["normalized"]["cell_f1"]
            lines.append(f"- {cohort}: {diff['point']:.4f}, percentile interval [{diff['p025']:.4f}, {diff['p975']:.4f}].")
    if uq_new:
        lines+=["","## Held-out UQ on new instances","",
                "| Representation | Dynamic produced-cell support | Signal | AUROC | AUPRC | AURC |",
                "|---|---:|---|---:|---:|---:|"]
        for mode,item in uq_new.items():
            support=item["loto"]["produced_cells"]["dynamic"]
            for signal,score in support["metrics"].items():
                metrics=" | ".join("undefined" if score[k] is None else f"{score[k]:.3f}" for k in ("auroc","auprc","aurc"))
                lines.append(f"| {mode} | {support['eligible']}/{support['total_labeled']} | {signal} | {metrics} |")
    lines+=["","The JSON includes omissions, ignored candidate keys, duplicate-key rows, edited-cell correctness, validated citation "
             "provenance, lexical value matches, condition-specific edit associations, per-phase resources and graph saturation. A lexical "
             "match is a diagnostic rather than verification of entailment. [Structured results](review.json)",""]
    atomic(output/"review.md","\n".join(lines).encode("utf-8"))
    return str(output/"review.md")
