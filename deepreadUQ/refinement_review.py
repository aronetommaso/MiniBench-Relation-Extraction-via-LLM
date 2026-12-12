"""Posthoc edit and accuracy review for the archived finalization experiment."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from evaluation.aoe import DETERMINISTIC, evaluate
from evaluation.common import canonical
from experiments.persistence import atomic, save

from .artifacts import load
from .main_UQ import data_contract, select
from .table_graph import normalize_prediction, table_to_graph


def evaluate_table(record, table, config, mode, label):
    prediction = table or {"rows":[]}
    if mode == "normalized":
        prediction = normalize_prediction(prediction,record["task"],query=record["query"])
    summary, groups, cells = evaluate(record,prediction,label,config,DETERMINISTIC)
    aligned = {}
    unavailable = set()
    for group in groups:
        if group["status"] == "ambiguous":
            unavailable.update(group["gold"])
        elif group["status"] == "aligned":
            aligned[group["gold"][0]] = group["predicted"][0]
    by_cell = {(c["gold_row_index"],c["column"]):c for c in cells
               if c["gold_row_index"] is not None and c["gold_row_index"] not in unavailable}
    return summary,aligned,unavailable,by_cell,groups


def scores(metrics):
    return {"row_f1":metrics["rows"]["f1"],"cell_f1":metrics["fixed_slot_cells"]["lower"]["f1"]}


def graph_key(bundle, row):
    columns = [c["name"] for c in bundle["task"]["columns"]]
    graph = table_to_graph({"rows":[row]},bundle["schema"],columns,query=bundle["task"]["query"],representation="normalized")
    return next(iter(graph["records"]))


def edits(record,bundle,before,after,config,mode,label):
    old_rows = bundle["common"]["original_table"]["rows"]
    new_rows = after["prediction"]["rows"]
    _,old,old_ambiguous,old_cells,old_groups = before
    _,new,new_ambiguous,new_cells,new_groups = evaluate_table(record,after["prediction"],config,mode,label)
    unresolved = old_ambiguous | new_ambiguous
    evidence = defaultdict(set)
    removals = defaultdict(set)
    for entry in after.get("citations",[]):
        evidence[entry["row"],entry["column"]].update(entry["evidence_ids"])
    for entry in after.get("removal_citations",[]):
        removals[entry["row"]].update(entry["evidence_ids"])

    def annotation(old_index,new_index):
        old_key = graph_key(bundle,old_rows[old_index]) if old_index is not None else None
        new_key = graph_key(bundle,new_rows[new_index]) if new_index is not None else None
        chosen = old_key if old_key in bundle["annotations"]["rows"] else new_key
        return {"draft_row":old_index,"refined_row":new_index,"record_id":chosen,
                "row_uncertainty":bundle["annotations"]["rows"].get(chosen)}

    def trace(old_index,new_index,column=None):
        output = annotation(old_index,new_index)
        output["evidence_ids"] = sorted(evidence[new_index,column] | evidence[new_index,None] | removals[old_index])
        if column is not None:
            output["uncertainty"] = bundle["annotations"]["cells"].get(output["record_id"],{}).get(column)
        return output

    draft_identity, refined_identity = defaultdict(list), defaultdict(list)
    for i, row in enumerate(old_rows):
        draft_identity[graph_key(bundle,row)].append(i)
    for i, row in enumerate(new_rows):
        refined_identity[graph_key(bundle,row)].append(i)
    table_edits = []
    for key in sorted(draft_identity.keys() | refined_identity.keys()):
        old_indices, new_indices = draft_identity.get(key,[]), refined_identity.get(key,[])
        before_variants, after_variants = [old_rows[i] for i in old_indices], [new_rows[i] for i in new_indices]
        if Counter(map(canonical,before_variants)) == Counter(map(canonical,after_variants)):
            continue
        table_edits.append({"record_id":key,"draft_indices":old_indices,"refined_indices":new_indices,
                            "before":before_variants,"after":after_variants,
                            "cited_fields":[entry for entry in after.get("citations",[]) if entry["row"] in new_indices],
                            "removal_evidence_ids":sorted({ref for i in old_indices for ref in removals[i]}),
                            "row_uncertainty":bundle["annotations"]["rows"].get(key)})

    recovered = [{"reference_row_index":g,**trace(None,new[g])} for g in sorted(new.keys()-old.keys()-unresolved)]
    removed = [{"reference_row_index":g,**trace(old[g],None)} for g in sorted(old.keys()-new.keys()-unresolved)]
    changes, corrected, introduced, unchanged = [], [], [], []
    for key in sorted(old_cells.keys() & new_cells.keys()):
        g,col = key
        a,b = old_cells[key],new_cells[key]
        i,j = old.get(g),new.get(g)
        if g in unresolved or (i is None and j is None):
            continue
        old_value = a["predicted_value"]
        new_value = b["predicted_value"]
        if canonical(old_value) == canonical(new_value) and i is not None and j is not None:
            key_info = annotation(i,j)
            u = bundle["annotations"]["cells"].get(key_info["record_id"],{}).get(col)
            unchanged.append({"reference_row_index":g,"column":col,"uncertainty":u})
            continue
        event = {"reference_row_index":g,"column":col,"before":old_value,"after":new_value,
                 "credit_before":a["fixed_units"],"credit_after":b["fixed_units"],**trace(i,j,col)}
        changes.append(event)
        if a["fixed_units"] < 2 and b["fixed_units"] == 2:
            corrected.append(event)
        elif a["fixed_units"] == 2 and b["fixed_units"] < 2:
            introduced.append(event)

    def unmatched(groups):
        return [i for group in groups if group["status"] in {"extra_row","duplicate_row"} for i in group["predicted"]]

    old_extra = unmatched(old_groups)
    new_extra = unmatched(new_groups)

    def unpaired(a,b,a_rows,b_rows):
        matching = Counter(canonical(b_rows[i]) for i in b)
        unique = []
        for i in a:
            key = canonical(a_rows[i])
            if matching[key]:
                matching[key] -= 1
            else:
                unique.append(i)
        return unique

    extra = [{**trace(None,i),"values":new_rows[i],"cited_fields":[entry for entry in after.get("citations",[])
                  if entry["row"]==i]} for i in unpaired(new_extra,old_extra,new_rows,old_rows)]
    removed_extra = [{**trace(i,None),"values":old_rows[i]} for i in unpaired(old_extra,new_extra,old_rows,new_rows)]
    return {"table_edits_by_identity":table_edits,"recovered_rows":recovered,"incorrectly_removed_rows":removed,"changed_values":changes,
            "corrected_cells":corrected,"new_cell_errors":introduced,"unchanged_aligned_cells":unchanged,
            "new_extra_or_duplicate_rows":extra,
            "removed_extra_or_duplicate_rows":removed_extra,"unresolved_reference_rows":sorted(unresolved),
            "all_validated_output_citations":after.get("citations",[]),
            "all_validated_removal_citations":after.get("removal_citations",[])}


def review(prepared,output):
    from .refinement import ARMS

    plan = load(prepared/"manifest.json")
    source = Path(plan["source"])
    archived = load(source/"manifest.json")
    records = select(archived["split"],plan["instances"])
    if data_contract(archived["split"],records) != archived["dataset"]:
        raise ValueError("AOE evaluator snapshot differs from the original pilot")
    cfg = archived["evaluation_config"]
    contrasts = {}
    for record in records:
        case = record["record_id"]
        bundle = load(prepared/"bundles"/f"{case}.json")
        before_table = bundle["common"]["original_table"]
        baselines = {mode:evaluate_table(record,before_table,cfg,mode,f"{case}.archive.{mode}") for mode in ("raw","normalized")}
        instance = {"DR-UQ": {mode:scores(load(source/"instances"/case/f"evaluation{suffix}.json")["metrics"])
                              for mode,suffix in (("raw",""),("normalized",".normalized"))}}
        for arm in ARMS:
            outcome = load(output/arm.lower()/"instances"/case/"refinement.json")
            data = {"status":outcome["status"],"invalid_annotations":outcome.get("invalid_annotations"),
                    "latency_seconds": [c["latency_seconds"] for c in outcome["calls"] if c.get("latency_seconds") is not None]}
            for mode,before in baselines.items():
                label = f"{case}.{arm}.{mode}"
                summary,*_ = evaluate_table(record,outcome["prediction"],cfg,mode,label)
                data[mode] = scores(summary)
                data[mode]["edits"] = None if outcome["prediction"] is None else edits(
                    record,bundle,before,outcome,cfg,mode,label)
            instance[arm] = data
        contrasts[case] = instance
    resources = {arm:load(output/arm.lower()/"resources.json") for arm in ARMS}
    macro = {}
    for arm in ("DR-UQ",*ARMS):
        macro[arm] = {}
        for scope in ("all","without_pmd"):
            cases = [x[arm] for key,x in contrasts.items() if scope=="all" or key!="academic_PMD_1_en"]
            macro[arm][scope] = {m:{k:mean(values) if (values := [x[m][k] for x in cases if x[m][k] is not None]) else None
                                    for k in ("row_f1","cell_f1")} for m in ("raw","normalized")}
    relation = {}
    categories = ("changed_values","corrected_cells","new_cell_errors","unchanged_aligned_cells")
    for arm in ARMS:
        relation[arm] = {}
        for mode in ("raw","normalized"):
            summary = {}
            rows = [instance[arm][mode]["edits"] for instance in contrasts.values() if instance[arm][mode]["edits"] is not None]
            for category in categories:
                entries = [item for audit in rows for item in audit[category]]
                known = [r["uncertainty"] for r in entries if r["uncertainty"] is not None]
                dominant = Counter()
                for row in known:
                    gen, exp = row["u_gen"], row["u_exploration"]
                    if gen is not None and exp is not None:
                        dominant["balanced" if abs(gen-exp)<1e-10 else "generation" if gen>exp else "exploration"] += 1
                summary[category] = {"events":len(entries),"events_with_uq":len(known),
                                     "dominant_component":dict(dominant), "means":{key:mean(vals) if (vals := [r[key] for r in known if r[key] is not None]) else None
                                              for key in ("u_tot","u_gen","u_exploration","rarity")}}
            relation[arm][mode] = summary
    campaign = output/"launch-plan.json"
    if campaign.is_file():
        from .campaign import committed
        from experiments.accounting import amount

        exposure = sum(committed(output/arm.lower()) for arm in ARMS)
        if exposure > amount(load(campaign)["max_cost_usd"]):
            raise ValueError("journal commitments exceed the cumulative refinement budget")
    else:
        exposure = None
    report = {"cumulative_commitments_usd":str(exposure) if exposure is not None else None,"simulated":not load(output/next(iter(ARMS)).lower()/"manifest.json")["live"],"per_instance":contrasts,
              "macro_all_slots":macro,"uncertainty_by_edit_type":relation,"resources":resources}
    save(output/"review.json",report)
    lines = ["# Archived DR-UQ finalization review", "",
             "Archived DR-UQ uses its original selected table. Refinement conditions use one new final call per instance. "
             "All-slot means include failed calls as empty tables for scoring, with no attributed edits for invalid responses. "
             "Citations identify observed evidence passages. They do not independently establish that a claim is supported.", "",
             "| Condition | Raw Row / Cell | Normalized Row / Cell | Valid outputs | Costs USD |",
             "|---|---:|---:|---:|---:|"]
    for arm,values in macro.items():
        def pair(mode):
            return " / ".join("undefined" if values["all"][mode][f] is None else f"{values['all'][mode][f]:.3f}"
                              for f in ("row_f1","cell_f1"))
        total = resources.get(arm,{}).get("totals",{})
        valid = sum(x[arm]["raw"]["edits"] is not None for x in contrasts.values()) if arm in ARMS else "archived"
        lines.append(f"| {arm} | {pair('raw')} | {pair('normalized')} | {valid} | {total.get('estimated_cost_usd','archived')} |")
    lines += ["", "The JSON includes per-instance accuracy, results without PMD, cell-level interventions with evidence IDs and "
              "baseline uncertainty, row changes, unresolved evaluator alignments, and billing, latency and failure detail.",
              "[Structured result](review.json)", ""]
    atomic(output/"review.md","\n".join(lines).encode("utf-8"))
    return {"review":str(output/"review.md"),"simulated":report["simulated"],"conditions":list(macro)}
