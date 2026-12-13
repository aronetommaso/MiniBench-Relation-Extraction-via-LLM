"""Evaluate uncertainty on final answers only, reusing historical correctness verdicts offline."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from evaluation.common import canonical, digest_bytes, fingerprint
from experiments.persistence import save, atomic
from deepreadUQ.main_UQ import OUTPUT, EVALUATION_CONFIG, select
from deepreadUQ.sampling import graph_path
from deepreadUQ.table_graph import table_to_graph, project_cell
from deepreadUQ.uncertainty import analyze
from deepreadUQ.refinement import empirical_rarity
from deepreadUQ.semantic_uncertainty import associate_final
from .aoe import DETERMINISTIC, evaluate as deterministic
from .aoe_semantic_posthoc.runner import expanded_inputs, tables, SETTINGS
from .aoe_semantic_posthoc.report import label_cells
from .final_answer_metrics import aggregate_queries, evaluate as rank_evaluate, paired_final_quality


VERSION = "aoe-final-answer-evaluation-v1"
BASE_SIGNALS = ("structural_u_tot", "structural_u_gen", "structural_u_exploration",
                "structural_v_gen", "structural_v_tot", "structural_v_exploration", "structural_rarity")
SEMANTIC_SIGNALS = ("semantic_u_tot", "semantic_u_gen", "semantic_u_exploration", "semantic_rarity")


def load(path):
    import json
    return json.loads(path.read_bytes())


def estimate(groups):
    return {mode: analyze(grid) for mode, grid in groups.items()}


def target_scores(record, prediction, groups, estimates, semantic=None):
    """Gold is never used to define candidates or assign uncertainty scores."""
    query = {}
    local = {}
    for mode in ("raw", "normalized"):
        graph = table_to_graph(prediction or {"rows": []}, record["task"],
            [c["name"] for c in record["table_schema"]["columns"]], representation=mode, query=record["query"])
        uq = estimates[mode]
        prefix = "raw_" if mode == "raw" else ""
        query.update({prefix + "structural_" + k: uq["graph"].get(k) for k in ("u_tot", "u_gen", "u_exploration", "v_gen", "v_tot", "v_exploration")})
        query[prefix + "structural_disagreement"] = uq.get("graph_disagreement", {}).get("marginal")
        query[prefix + "structural_rarity"] = empirical_rarity(uq["graph"], graph["signature"])
        cells = {(c["record_id"], c["column"]): c for c in uq["cells"]}
        for i, row in enumerate((prediction or {"rows": []})["rows"]):
            single = table_to_graph({"rows": [row]}, record["task"], graph["columns"], representation=mode, query=record["query"])
            key = next(iter(single["records"]))
            for col in graph["columns"]:
                c = cells.get((key, col))
                entry = local.setdefault((i, col), {"scores": {}, "supported_candidate": False})
                entry["scores"].update({prefix + "structural_" + k: c.get(k) if c else None
                                        for k in ("u_tot", "u_gen", "u_exploration", "v_gen", "v_tot", "v_exploration")})
                entry["scores"][prefix + "structural_rarity"] = empirical_rarity(c, project_cell(graph["records"].get(key), col)) if c else 1.0
                if mode == "normalized":
                    entry.update(record_id=key, value=row.get(col), supported_candidate=c is not None,
                                 projected_value=project_cell(graph["records"].get(key), col))
        if mode == "normalized" and semantic:
            final, mapped = associate_final(graph, semantic, decisions=semantic.get("association_decisions"))
            query.update({"semantic_" + k: semantic["semantic"]["graph"].get(k) for k in ("u_tot", "u_gen", "u_exploration")})
            query["semantic_rarity"] = empirical_rarity(semantic["semantic"]["graph"], final["signature"])
            for (i, col), entry in local.items():
                data = mapped.get((entry.get("record_id"), col))
                if data:
                    for kind in ("structural", "semantic"):
                        entry["scores"].update({kind + "_" + k: (data[kind] or {}).get(k) if data["supported_candidate"] else None
                                                for k in ("u_tot", "u_gen", "u_exploration")})
                    entry["scores"].update({"structural_" + k: (data["structural"] or {}).get(k) if data["supported_candidate"] else None
                                            for k in ("v_gen", "v_tot", "v_exploration")})
                    entry["scores"]["structural_rarity"] = data["structural_rarity"]
                    entry["scores"]["semantic_rarity"] = data["semantic_rarity"]
                    entry["semantic_record"] = data["semantic_record"]
                    entry["semantic_class"] = data.get("projection")
                    entry["semantic_assignment"] = data["assignment"]
                    entry["row_uncertainty"] = data["row_components"]
                    entry["supported_candidate"] = data["supported_candidate"]
    return query, local


def final_record(slot, table, normalized, det_groups, det_cells, resolved, groups, estimates, *, semantic=None):
    record = slot["record"]
    query_scores, local = target_scores(record, slot["prediction"], groups, estimates, semantic)
    sem_score = resolved["fixed"]["lower"] if resolved and resolved["status"] == "scored" else None
    # Evaluate raw and normalized deterministically only after the inference frame is frozen.
    raw_metrics = deterministic(record, slot["prediction"] or {"rows": []}, slot["slot"], load(EVALUATION_CONFIG), DETERMINISTIC)[0]
    metadata = {"instance": record["record_id"], "task": record["task"], "cohort": slot["cohort"],
                "arm": slot["arm"], "replica": slot["generation"], "final_answer_reference": slot["slot"]}
    query_row = {**metadata, "scores": query_scores, "loss": 1 - sem_score["f1"] if sem_score and sem_score["f1"] is not None else None,
        "semantic_cell_f1": sem_score["f1"] if sem_score else None,
        "semantic_row_f1": resolved["rows"]["f1"] if resolved and resolved["status"] == "scored" else None,
        "raw_row_f1": raw_metrics["rows"]["f1"], "raw_cell_f1": raw_metrics["fixed_slot_cells"]["lower"]["f1"],
        "normalized_row_f1": normalized["rows"]["f1"],
        "normalized_cell_f1": normalized["fixed_slot_cells"]["lower"]["f1"],
        "extraction_status": slot["status"], "judge_coverage": sem_score is not None,
        "uq_coverage": {m: {"samples": estimates[m]["graph"]["samples"],
                            "trajectories": estimates[m]["graph"]["trajectories"]} for m in estimates}}
    labels = label_cells(table, resolved) if resolved else {}
    ambiguous = {g["group_id"] for g in det_groups if g["status"] == "ambiguous"}
    det_labels = {(c["predicted_row_index"], c["column"]): c["fixed_units"] / 2 for c in det_cells
                  if c["predicted_row_index"] is not None and c["group_id"] not in ambiguous}
    cells = []
    for (i, col), entry in local.items():
        target_cell = col in table.targets
        label = labels.get(("prediction", i, col)) if target_cell else None
        credit = label["credit"] / 100 if label else None
        cells.append({**metadata, "predicted_row": i, "column": col, **entry,
                      "evaluation_role": "target_cell" if target_cell else "identity_column",
                      "deterministic_credit": det_labels.get((i, col)) if target_cell else None, "semantic_credit": credit,
                      "loss": 1 - credit if credit is not None else None})
    query_row["diagnostics"] = {"produced_cells": len(cells), "target_cells": sum(c["evaluation_role"] == "target_cell" for c in cells),
        "identity_cells": sum(c["evaluation_role"] == "identity_column" for c in cells),
        "unaligned_cells": sum(c["loss"] is None and c["evaluation_role"] == "target_cell" for c in cells),
        "unsupported_candidate_cells": sum(not c["supported_candidate"] for c in cells),
        "omitted_rows": resolved["unmatched"]["gold_witness"] if resolved else None,
        "duplicates": resolved["unmatched"]["duplicate_predictions"] if resolved else None}
    final_graph = table_to_graph(slot["prediction"] or {"rows": []}, record["task"],
        [c["name"] for c in record["table_schema"]["columns"]], representation="normalized", query=record["query"])
    candidates = set(estimates["normalized"]["rows"])
    query_row["candidate_omissions"] = {"pre_finalization_frame": "sampled graph keys",
        "sampled_keys_not_returned": sorted(candidates - set(final_graph["records"])),
        "interpretation": "potential omissions only; discovered candidates may be wrong or aliases"}
    return query_row, cells


def summary(query_rows, cells, *, replicates=1000):
    output = {}
    for cohort in ("development", "new", "all"):
        output[cohort] = {}
        arms = sorted({r["arm"] for r in query_rows})
        for arm in arms:
            selected = [r for r in query_rows if r["arm"] == arm and (cohort == "all" or r["cohort"] == cohort)]
            local = [r for r in cells if r["arm"] == arm and r.get("evaluation_role", "target_cell") == "target_cell"
                     and (cohort == "all" or r["cohort"] == cohort)]
            expected = 1 if arm == "DR-UQ" else 3
            aggregated = aggregate_queries(selected, expected)
            signals = [*BASE_SIGNALS, *["raw_" + s for s in BASE_SIGNALS]]
            if any("semantic_u_tot" in r["scores"] for r in selected):
                signals += list(SEMANTIC_SIGNALS)
            if any("deterministic_semantic_u_tot" in r["scores"] for r in selected):
                signals += ["deterministic_" + s for s in SEMANTIC_SIGNALS]
            output[cohort][arm] = {"planned_queries": len({r["instance"] for r in selected}),
                "evaluated_queries": len(aggregated),
                "query": rank_evaluate(aggregated, signals, replicates=replicates),
                "cells": rank_evaluate(local, signals, cell=True, replicates=replicates),
                "raw_shannon_query": rank_evaluate(aggregated, ["raw_" + s for s in BASE_SIGNALS], replicates=0),
                "raw_shannon_cells": rank_evaluate(local, ["raw_" + s for s in BASE_SIGNALS], cell=True, replicates=0),
                "graph_disagreement": rank_evaluate(aggregated, ["structural_disagreement", "raw_structural_disagreement"], replicates=replicates),
                "finalization_metrics": {name: mean(values) if values else None for name, values in (
                    (name, [r[name] for r in selected if r[name] is not None]) for name in (
                        "raw_row_f1", "raw_cell_f1", "normalized_row_f1", "normalized_cell_f1", "semantic_row_f1", "semantic_cell_f1"))}}
    return output


def same_semantic_value(first, second):
    # A shared multiset class does not establish equivalence of individual duplicate-row cells.
    return (isinstance(first, list) and bool(first) and first[0] in {"SEMANTIC_CLASS", "SEMANTIC_ENTITY"}
            and first == second)


def row_transitions(old, new):
    ambiguous = {edge["gold_row_index"] for resolved in (old, new) for group in resolved["groups"]
                 if group["ambiguous"] for edge in group["edges"]}
    a, b = set(old["unmatched"]["gold_witness"]), set(new["unmatched"]["gold_witness"])
    return {"rows_recovered": sorted((a - b) - ambiguous), "rows_removed": sorted((b - a) - ambiguous),
            "omitted_rows": sorted(b - ambiguous), "unresolved_alignment_rows": sorted(ambiguous)}


def intervention_audit(entries, evaluations, cell_rows, paths):
    """Posthoc credit transitions; inference never receives these reference alignments."""
    from .aoe_semantic_posthoc.protocol import anchored, scored_cells
    baselines = {s["record"]["record_id"]: (s, table) for s, table, *_ in entries if s["arm"] == "DR-UQ"}
    local = {(c["final_answer_reference"], c["predicted_row"], c["column"]): c for c in cell_rows}
    output = {}
    for slot, table, *_ in entries:
        if slot["arm"] == "DR-UQ":
            continue
        initial, before = baselines[slot["record"]["record_id"]]
        old, new = evaluations[initial["slot"]], evaluations[slot["slot"]]
        if old["status"] != "scored" or new["status"] != "scored":
            output[slot["slot"]] = {"status": "pending_semantic", "extraction_status": slot["status"]}
            continue
        a, b = anchored(old), anchored(new)
        credits_a = {(c["gold_row_index"], c["column"]): c["units"]["fixed"] / 100 for c in scored_cells(old)}
        credits_b = {(c["gold_row_index"], c["column"]): c["units"]["fixed"] / 100 for c in scored_cells(new)}
        outcome = load(Path(paths[slot["slot"]]))
        changes, unchanged = [], []
        for g in sorted(a.keys() & b.keys()):
            for col in table.targets:
                first = before.pred[a[g]].get(col)
                second = table.pred[b[g]].get(col)
                x = local.get((initial["slot"], a[g], col), {})
                y = local.get((slot["slot"], b[g], col), {})
                annotation = {"gold_row": g, "column": col, "before_row": a[g], "after_row": b[g],
                    "before": first, "after": second, "before_credit": credits_a.get((g, col)), "after_credit": credits_b.get((g, col)),
                    "scores": x.get("scores"), "row_uncertainty": x.get("row_uncertainty"),
                    "evidence_citations": [c for c in outcome.get("citations", []) if c["row"] == b[g] and c["column"] in (None, col)]}
                if canonical(first) == canonical(second):
                    unchanged.append(annotation)
                    continue
                same_class = same_semantic_value(x.get("semantic_class"), y.get("semantic_class"))
                annotation["equivalent_in_frozen_semantic_map"] = True if same_class else None
                ca, cb = annotation["before_credit"], annotation["after_credit"]
                annotation["credit_change"] = cb - ca if ca is not None and cb is not None else None
                annotation["intervention"] = ("unresolved" if ca is None or cb is None else
                    "corrected" if cb > ca else "new_error" if cb < ca else "equal_credit")
                changes.append(annotation)
        output[slot["slot"]] = {"status": "scored", "arm": slot["arm"], "instance": slot["record"]["record_id"],
            "cell_changes": changes, "unchanged_cells": unchanged,
            "corrections": sum(c["intervention"] == "corrected" for c in changes),
            "new_errors": sum(c["intervention"] == "new_error" for c in changes),
            "change_accuracy": mean(c["credit_change"] > 0 for c in changes if c["credit_change"] is not None)
                if any(c["credit_change"] is not None for c in changes) else None,
            **row_transitions(old, new), "duplicate_predictions": new["unmatched"]["duplicate_predictions"],
            "evidence_support": "Citations are validated identifiers, not independently judged entailment.",
            "latency_seconds": sum(c.get("latency_seconds") or 0 for c in outcome.get("calls", []))}
    return output


def historical(workspace, *, replicates=1000):
    source = OUTPUT / "expanded-refinement-live-v1"
    judged_root = OUTPUT / "expanded-refinement-semantic-audit-v2" / "overlay-review"
    if not (judged_root / "report.json").exists():
        judged_root = OUTPUT / "expanded-refinement-semantic-v1"
    old = load(judged_root / "report.json")
    slots, inputs, config = expanded_inputs(source)
    entries = list(tables(slots, config))
    by_slot = {e[0]["slot"]: e for e in entries}
    grouped = defaultdict(list)
    for entry in entries:
        grouped[entry[0]["record"]["record_id"]].append(entry)
    query_rows, cell_rows, robustness, robustness_cells = [], [], [], []
    for case, values in grouped.items():
        groups = {m: [[] for _ in range(5)] for m in ("raw", "normalized")}
        nested = sorted([e for e in values if e[0]["arm"] == "nested"], key=lambda e: (e[0]["trajectory"], e[0]["generation"]))
        for slot, *_ in nested:
            if slot["prediction"] is not None:
                for mode in groups:
                    groups[mode][slot["trajectory"] - 1].append(table_to_graph(slot["prediction"], slot["record"]["task"],
                        [c["name"] for c in slot["record"]["table_schema"]["columns"]], representation=mode, query=slot["record"]["query"]))
        estimates = estimate(groups)
        originals = [e for e in values if e[0]["arm"] == "DR-UQ"]
        target = originals[0]
        if target[0]["prediction"] is None:
            target = next((e for e in nested if e[0]["prediction"] is not None), target)
        final_entries = [(target, "DR-UQ")] + [(e, e[0]["arm"]) for e in values if e[0]["arm"] in {"DR-REFINE-BLIND", "DR-REFINE-DECOMP"}]
        for entry, arm in final_entries:
            slot, table, normalized, det_groups, det_cells = entry
            meta = old["tables"][slot["slot"]]
            resolved = load(judged_root / meta["semantic_table"])
            selected = {**slot, "arm": arm}
            q, cells = final_record(selected, table, normalized, det_groups, det_cells, resolved, groups, estimates)
            q["original_selected_reference"] = originals[0][0]["slot"]
            q["fallback_used"] = arm == "DR-UQ" and slot["slot"] != originals[0][0]["slot"]
            if arm == "DR-UQ":
                original_meta = old["tables"][originals[0][0]["slot"]]
                q["original_selected_prediction"] = originals[0][0]["prediction"]
                q["original_selected_metrics"] = {"normalized": originals[0][2], "semantic": original_meta["semantic_cell"]}
            query_rows.append(q)
            cell_rows.extend(cells)
            if arm == "DR-UQ" and slot["prediction"] is not None:
                for mode in ("leave-one-generation-out", "leave-one-trajectory-out"):
                    held = {m: [[] for _ in range(5)] for m in groups}
                    for sample, *_ in nested:
                        if sample["prediction"] is None or sample["trajectory"] == slot["trajectory"] and (
                                mode == "leave-one-trajectory-out" or sample["generation"] == slot["generation"]):
                            continue
                        for representation in held:
                            held[representation][sample["trajectory"] - 1].append(table_to_graph(sample["prediction"], sample["record"]["task"],
                                [c["name"] for c in sample["record"]["table_schema"]["columns"]], representation=representation,
                                query=sample["record"]["query"]))
                    qs, cs = target_scores(slot["record"], slot["prediction"], held, estimate(held))
                    robustness.append({**q, "mode": mode, "scores": qs})
                    for cell in cells:
                        target = cs.get((cell["predicted_row"], cell["column"]))
                        robustness_cells.append({**cell, "mode": mode, "scores": target["scores"] if target else {}})
    report = {"protocol": VERSION, "query_error_threshold": .5, "sensitivity_thresholds": [.25, .75, 1.0],
              "query_loss": "1 - semantic fixed-slot Cell F1 lower bound", "cell_error": "semantic credit < 1",
              "cohort_note": "18 comparison instances were previously examined and are not an independent test set",
              "sources": {str(source): inputs, "semantic_report_sha256": digest_bytes((judged_root / "report.json").read_bytes())},
              "queries": query_rows, "cells": cell_rows, "robustness": robustness, "robustness_cells": robustness_cells,
              "summary": summary(query_rows, cell_rows, replicates=replicates),
              "historical_loto": old["loto_error_detection"], "api_calls": 0,
              "caveat": "Historical final labels include compatible previously judged nested slots only when selected by the deterministic fallback. No new nested judging."}
    report["paired_final_quality"] = {cohort: paired_final_quality(
        [r for r in query_rows if cohort == "all" or r["cohort"] == cohort], replicates=replicates)
        for cohort in ("development", "new", "all")}
    report["target_exclusion_metrics"] = {mode: {"query": rank_evaluate(
        [r for r in robustness if r["mode"] == mode], list(BASE_SIGNALS), replicates=replicates),
        "cells": rank_evaluate([r for r in robustness_cells if r["mode"] == mode and r["evaluation_role"] == "target_cell"],
                               list(BASE_SIGNALS), cell=True, replicates=replicates)}
        for mode in ("leave-one-generation-out", "leave-one-trajectory-out")}
    save(workspace / "report.json", report)
    render(workspace, report)
    return report


def render(workspace, report):
    lines = ["# Final-answer-only uncertainty evaluation", "", "Report generation is offline. Live costs, where applicable, remain in their phase ledgers.", "",
             "Primary query loss is 1 minus semantic Cell F1. The error threshold is frozen at 0.5. "
             "Refinement replicas are averaged within queries. Missing judge verdicts are excluded with explicit coverage.", "",
             "| Cohort | Arm | Queries | Signal | Errors / support | Query AUROC | Query AUPRC | Query AURC | Spearman | Cell AUROC |",
             "|---|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    def number(x):
        return "undefined" if x is None else f"{x:.4f}"
    for cohort, arms in report["summary"].items():
        if cohort == "all":
            continue
        for arm, values in arms.items():
            for signal, metrics in values["query"]["common"]["0.5"].items():
                cell = values["cells"]["common"]["1.0"][signal]
                lines.append(f"| {cohort} | {arm} | {values['evaluated_queries']}/{values['planned_queries']} | {signal} | "
                    f"{metrics.get('errors', 0)}/{metrics['support']} | {number(metrics['auroc'])} | {number(metrics['auprc'])} | {number(metrics['aurc'])} | "
                    f"{number(metrics['spearman'])} | {number(cell['auroc'])} |")
    lines += ["", "## Final-answer performance on available judged slots", "",
              "| Cohort | Arm | Normalized Row F1 | Normalized Cell F1 | Semantic Row F1 | Semantic Cell F1 |",
              "|---|---|---:|---:|---:|---:|"]
    for cohort, arms in report["summary"].items():
        if cohort == "all":
            continue
        for arm, info in arms.items():
            m = info["finalization_metrics"]
            lines.append(f"| {cohort} | {arm} | {number(m['normalized_row_f1'])} | {number(m['normalized_cell_f1'])} | "
                         f"{number(m['semantic_row_f1'])} | {number(m['semantic_cell_f1'])} |")
    lines += ["", "## Paired refinement differences", "",
              "| Cohort | First minus second | Endpoint | Queries | Difference | 95% interval |", "|---|---|---|---:|---:|---|"]
    for cohort, rows in report.get("paired_final_quality", {}).items():
        if cohort == "all":
            continue
        for row in rows:
            if row["metric"] in {"normalized_cell_f1", "semantic_cell_f1"}:
                lines.append(f"| {cohort} | {row['first']} - {row['second']} | {row['metric']} | {row['queries']} | "
                    f"{number(row['point'])} | [{number(row.get('p025'))}, {number(row.get('p975'))}] |")
    lines += ["", "The JSON retains full and common supports, query-clustered intervals, raw Shannon, "
              "partial-credit sensitivity, original historical LOTO and target-exclusion diagnostics. "
              "Query and historical nested-cell AUROCs have different statistical units and support.", ""]
    atomic(workspace / "report.md", "\n".join(lines).encode())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("offline",))
    p.add_argument("--workspace", type=Path, default=OUTPUT / "final-answer-offline-v1")
    p.add_argument("--bootstrap", type=int, default=1000)
    args = p.parse_args()
    report = historical(args.workspace, replicates=args.bootstrap)
    print({"report": str(args.workspace / "report.md"), "final_answers": len(report["queries"]), "api_calls": 0})


if __name__ == "__main__":
    main()
