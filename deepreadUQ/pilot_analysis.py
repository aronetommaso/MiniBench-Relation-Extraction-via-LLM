"""Offline evaluation and statistical diagnostics for archived AOE sample grids."""

from collections import Counter, defaultdict
from functools import lru_cache
from math import log2
from random import Random
import re
from statistics import mean

from benchmark import DATA, prepare_input
from evaluation.alignment import key_value
from evaluation.aoe import DETERMINISTIC
from evaluation.common import canonical
from experiments.persistence import atomic, save
from methods.deepread_adapter import build_index

from .artifacts import load
from .assessment import evaluate_prediction
from .sampling import build_sample_graphs
from .table_graph import normalize_prediction, project_cell
from .uncertainty import analyze, shannon

ENTROPIES = ("u_tot", "u_gen", "u_exploration", "beta")
PMD = "academic_PMD_1_en"


def graph_saturation(grid, stats):
    sizes = [len(samples) for samples in grid if samples]
    if not sizes:
        return {"valid_trajectory_sizes": [], "singleton_count": 0, "singleton_fraction": None, "limits_bits": {}}
    within = mean(map(log2, sizes))
    between = log2(len(sizes))
    bounds = {"u_tot": within + between, "u_gen": within, "u_exploration": between}
    return {"valid_trajectory_sizes": sizes, "singleton_count": stats["singleton_classes"],
            "singleton_fraction": stats["singleton_classes"] / sum(sizes), "limits_bits": bounds,
            "fraction_of_limit": {key: stats[key] / bound if bound else None for key, bound in bounds.items()}}


def resampling(grid, replicates, seed):
    """Reuse the existing estimators on common hierarchical and shuffled draws."""
    grid = [group for group in grid if group]
    if len(grid) < 2 or not replicates:
        return {"valid_trajectories": len(grid), "status": "insufficient_support" if len(grid) < 2 else "disabled"}
    rng = Random(seed)
    sizes = [len(group) for group in grid]
    population = [(i, j) for i, size in enumerate(sizes) for j in range(size)]
    bootstrap, shuffled = [], []
    for _ in range(replicates):
        chosen = rng.choices(range(len(grid)), k=len(grid))
        bootstrap.append([[(i, j) for j in rng.choices(range(sizes[i]), k=sizes[i])] for i in chosen])
        permutation = iter(rng.sample(population, len(population)))
        shuffled.append([[next(permutation) for _ in range(size)] for size in sizes])

    @lru_cache(maxsize=16384)
    def estimate(groups):
        return {key: value for key, value in shannon(groups).items() if key in ENTROPIES}

    def intervals(metrics):
        series = defaultdict(list)
        for metric in metrics:
            for field, value in metric.items():
                if value is not None:
                    series[field].append(value)
        output = {}
        for field in ENTROPIES:
            values = sorted(series[field])
            output[field] = {"defined": len(values), "mean": mean(values), "p025": values[int(.025 * (len(values)-1))],
                             "p975": values[int(.975 * (len(values)-1))]} if values else {"defined": 0}
        return output

    def summarize(project):
        classes = {}
        codes = {}
        for i, j in population:
            key = canonical(project(grid[i][j]))
            codes[i, j] = classes.setdefault(key, len(classes))
        if len(classes) == 1:
            same = estimate(tuple(tuple(0 for _ in range(n)) for n in sizes))
            return {"hierarchical_bootstrap": intervals([same] * replicates), "shuffled_trajectory_labels": intervals([same] * replicates)}

        def score(draw):
            return estimate(tuple(tuple(sorted(codes[coordinate] for coordinate in group)) for group in draw))

        return {"hierarchical_bootstrap": intervals(map(score, bootstrap)), "shuffled_trajectory_labels": intervals(map(score, shuffled))}

    graphs = [graph for group in grid for graph in group]
    keys = sorted({key for graph in graphs for key in graph["records"]})
    edges = sorted({key for graph in graphs for key in graph["edges"]})
    return {"status": "diagnostic", "replicates": replicates, "seed": seed, "valid_trajectories": len(grid),
            "graph": summarize(lambda graph: graph["signature"]),
            "rows": {key: summarize(lambda graph: (graph["records"].get(key) or {}).get("rows", ["ROW_ABSENT"]))
                     for key in keys},
            "edges": {key: summarize(lambda graph: key in graph["edges"]) for key in edges},
            "cells": [{"record_id": key, "column": col, **summarize(lambda graph: project_cell(graph["records"].get(key), col))}
                      for key in keys for col in graphs[0]["columns"]]}


def scientific_diagnostics(source, output, record, grids, replicates, seed):
    diagnostics = {}
    for i, (t, n) in enumerate(grids):
        groups, _, selected = build_sample_graphs(source, record, t, n)
        scoped = {}
        for mode, grid in groups.items():
            analysis = analyze(grid, selected[mode])
            scoped[mode] = {"graph": analysis["graph"], "graph_saturation": graph_saturation(grid, analysis["graph"]),
                            "priority_projections": {kind: analysis[kind] for kind in ("cells", "rows", "edges")}}
            if i == 0:
                scoped[mode]["resampling"] = resampling(grid, replicates, seed)
        diagnostics[f"{t}x{n}"] = scoped
    save(output / "scientific_diagnostics.json", diagnostics)


def score_fields(evaluation):
    metrics = evaluation["metrics"]
    cell = metrics["fixed_slot_cells"]["lower"]
    return {"row_f1": metrics["rows"]["f1"], "cell_f1": cell["f1"] if cell else None,
            "format_valid": evaluation["format_valid"]}


def lookup_evidence(record):
    """Build posthoc source-coordinate references with the same DeepRead parser."""
    task, documents = prepare_input("aoe", record, DATA / "table_extraction")
    index, names = build_index(task, documents)
    blocks = {}
    for doc, nodes in index.nodes_by_doc.items():
        for node, section in nodes.items():
            for i, paragraph in enumerate(section.get("paragraphs", [])):
                if isinstance(paragraph, dict):
                    paragraph = paragraph.get("content")
                if isinstance(paragraph, str):
                    blocks[doc, node, i] = paragraph
    return names, blocks


def received_text(state):
    received = {}
    for step in (state or {}).get("steps", []):
        result = step["result"]
        ref = result.get("ref", {})
        for item in result.get("paragraphs", []):
            received[ref["doc_id"], ref["node_id"], item["paragraph_index"]] = item.get("text", "")
        for hit in result.get("results", []):
            ref = hit["ref"]
            if len(ref["paragraph_indexes"]) == 1:
                received[ref["doc_id"], ref["node_id"], ref["paragraph_indexes"][0]] = hit.get("text", "")
            for neighbor in hit.get("neighbors", []):
                received[ref["doc_id"], ref["node_id"], neighbor["paragraph_index"]] = neighbor.get("text", "")
    return received


def row_evidence(record, names, blocks):
    """Conservative literal evidence hints for reviewers, evaluated after inference."""
    keys = record["key_columns"]
    supported = {}
    for i, row in enumerate(record["answers"]):
        literals = [str(row[name]).strip() for name in keys if name not in {"paper_name", "source_doc"} and row.get(name)]
        values = [str(value).strip() for name, value in row.items() if name not in keys and value is not None
                  and (len(str(value).strip()) >= 8 or re.fullmatch(r"\d+\.\d+", str(value).strip()))]
        source_name = row.get("source_doc") or row.get("paper_name")
        matching_docs = {doc for doc, name in names.items()
                         if source_name and key_value(name.removesuffix(".md"), "paper_name", {}) ==
                         key_value(str(source_name).removesuffix(".md"), "paper_name", {})}
        if (not literals and not matching_docs) or not values:
            continue
        decimals = {str(value).rstrip("0").rstrip(".") for value in values if re.fullmatch(r"\d+\.\d+", value)}
        text_values = [value for value in values if not re.fullmatch(r"\d+\.\d+", value)]

        def matches(text, literals=literals, text_values=text_values, decimals=decimals):
            return (all(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.I) for term in literals)
                    and (any(re.search(rf"(?<![\w.]){re.escape(value)}(?![\w.])", text, re.I) for value in text_values)
                         or any(match.rstrip("0").rstrip(".") in decimals for match in re.findall(r"(?<![\w.])\d+\.\d+(?![\w.])", text))))
        refs = {ref for ref, text in blocks.items() if (not matching_docs or ref[0] in matching_docs)
                and any(matches(line) for line in text.splitlines())}
        if refs:
            supported[i] = refs, matches
    return supported


def alias_candidates(record, prediction, evaluation, source_blocks):
    """Propose review pairs with an unambiguous exact match on the remaining keys."""
    keys = record["key_columns"]
    gaps = [group for group in evaluation["alignment"] if group["status"] == "missing_row"]
    extras = [group for group in evaluation["alignment"] if group["status"] == "extra_row"]
    candidates = []

    def comparable(value, key):
        if key == "paper_name" and isinstance(value, str):
            value = value.removesuffix(".md")
        return key_value(value, key, {})

    for missing in gaps:
        g = missing["gold"][0]
        for extra in extras:
            p = extra["predicted"][0]
            left, right = record["answers"][g], prediction["rows"][p]
            different = [key for key in keys if comparable(left[key], key) != comparable(right[key], key)]
            if len(different) != 1 or len(keys) < 2:
                continue
            column = different[0]
            a, b = str(left[column]), str(right[column])
            if not a.strip() or not b.strip():
                continue
            # Explicit source aliases only. Prefix/fuzzy similarity may suggest a review pair, never change the score.
            pattern = rf"(?<!\w)(?:{re.escape(a)}\s*\(\s*{re.escape(b)}|{re.escape(b)}\s*\(\s*{re.escape(a)})\s*\)"
            short, long = sorted((a, b), key=len)
            if re.fullmatch(rf"{re.escape(short)}\s*\([^()]+\)", long, re.I):
                # The published label can already contain both the short name and its expansion.
                pattern = rf"{pattern}|(?<!\w){re.escape(long)}"
            refs = [list(ref) for ref, text in source_blocks.items() if re.search(pattern, text, re.I)]
            candidates.append({"gold_index": g, "prediction_index": p, "column": column, "gold_key": a,
                               "predicted_key": b, "explicit_alias_references": refs,
                               "review": "source_alias_candidate" if refs else "unresolved"})
    return candidates


def all_sample_evaluations(source, output, record, cfg, t, n, instance):
    names, blocks = lookup_evidence(record)
    support = row_evidence(record, names, blocks)
    all_rows = []
    omission_events = []
    for i in range(1, t + 1):
        location = source / "trajectories" / str(i)
        state_file = location / "terminal_state.json"
        state = load(state_file) if state_file.exists() else None
        if state is None and (location / "sample-1.json").exists():
            trace = load(location / "sample-1.json").get("trace", {}).get("events", [])
            if trace:
                state = {"steps": [event for event in trace if event["event"] == "tool_result" and event.get("result")]}
        received = received_text(state)
        for j in range(1, n + 1):
            path = location / f"sample-{j}.json"
            sample = load(path) if path.exists() else {"status": "unavailable", "prediction": None}
            raw = sample["prediction"]
            for mode in ("raw", "normalized"):
                prediction = raw
                if raw is not None and mode == "normalized":
                    prediction = normalize_prediction(raw, record["task"], query=record["query"])
                key = f"{record['record_id']}/{i}/{j}/{mode}"
                score = evaluate_prediction(record, prediction, instance[mode]["analysis"], key, cfg, representation=mode)
                all_rows.append({"instance_id": record["record_id"], "trajectory_id": i, "generation_id": j,
                                 "selected": (i, j) == (1, 1), "representation": mode, "status": sample["status"],
                                 "protocol": DETERMINISTIC, **score_fields(score), "evaluation": score})
                if prediction is None:
                    continue
                aliases = alias_candidates(record, prediction, score, blocks)
                by_gold = defaultdict(list)
                for alias in aliases:
                    if alias["explicit_alias_references"]:
                        by_gold[alias["gold_index"]].append(alias)
                counts = Counter(alias["prediction_index"] for aliases in by_gold.values() for alias in aliases)
                for group in score["alignment"]:
                    if group["status"] != "missing_row":
                        continue
                    g = group["gold"][0]
                    refs, matches = support.get(g, (set(), lambda _: False))
                    observed = [list(ref) for ref, text in sorted(received.items()) if any(matches(line) for line in text.splitlines())]
                    candidates = [alias for alias in aliases if alias["gold_index"] == g]
                    accepted = len(by_gold[g]) == 1 and counts[by_gold[g][0]["prediction_index"]] == 1
                    if accepted:
                        stage = "alignment_error"
                    elif candidates:
                        stage = "indeterminate"
                    elif observed:
                        stage = "evidence_utilization_failure"
                    elif refs and state is not None:
                        stage = "exploration_failure"
                    else:
                        stage = "indeterminate"
                    omission_events.append({"trajectory_id": i, "generation_id": j, "representation": mode, "gold_index": g,
                                            "stage": stage, "source_references": [list(ref) for ref in sorted(refs)],
                                            "observed_references": observed, "alignment_candidates": candidates})
    atomic(output / "sample_evaluations.jsonl", b"".join(canonical(row) + b"\n" for row in all_rows))
    systematic = {}
    for mode in ("raw", "normalized"):
        usable = sum(row["format_valid"] for row in all_rows if row["representation"] == mode)
        omitted = Counter(row["gold_index"] for row in omission_events if row["representation"] == mode)
        systematic[mode] = {"valid_samples": usable,
                            "unmatched_in_every_valid_sample": [g for g, count in sorted(omitted.items()) if count == usable],
                            "omitted_in_every_valid_sample": [g for g, count in sorted(omitted.items()) if count == usable and
                                all(item["stage"] not in {"alignment_error", "indeterminate"} for item in omission_events
                                    if item["representation"] == mode and item["gold_index"] == g)]}
    save(output / "failure_audit.json", {"posthoc_only": True, "evidence_rule": "literal within one line and observed text only",
                                        "stage_counts": {mode: dict(Counter(item["stage"] for item in omission_events
                                             if item["representation"] == mode)) for mode in ("raw", "normalized")},
                                        "systematic": systematic, "omissions": omission_events})
    return [{key: value for key, value in row.items() if key != "evaluation"} for row in all_rows]


def summarize_samples(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["representation"], row["instance_id"]].append(row)

    def summaries(values):
        return {field: mean(row[field] for row in values if row[field] is not None)
                if any(row[field] is not None for row in values) else None for field in ("row_f1", "cell_f1", "format_valid")}

    result = {}
    for (mode, case), values in sorted(grouped.items()):
        valid = [row for row in values if row["format_valid"]]
        result.setdefault(mode, {"instances": {}})["instances"][case] = {
            "requested": len(values), "valid": len(valid), "status_counts": dict(Counter(row["status"] for row in values)),
            "all_attempts": summaries(values), "conditional_on_valid": summaries(valid),
            "selected": summaries([row for row in values if row["selected"]])}
    for mode in result:
        for scope in ("all_attempts", "conditional_on_valid", "selected"):
            result[mode][scope] = summaries([item[scope] for item in result[mode]["instances"].values()])
    return result


def paired_metrics(baseline, trial, baseline_analysis, trial_analysis):
    summary = []
    for run, analysis in ((baseline, baseline_analysis), (trial, trial_analysis)):
        if load(analysis / "manifest.json")["experiment_id"] != run.name:
            raise ValueError(f"analysis does not belong to {run.name}")
        summary.append(load(analysis / "all_samples_summary.json"))
    comparisons = {}
    for mode in ("raw", "normalized"):
        left, right = (item[mode]["instances"] for item in summary)
        if left.keys() != right.keys():
            raise ValueError("all-sample reports must cover identical instances")
        deltas = {}
        for case in sorted(left):
            deltas[case] = {scope: {metric: None if left[case][scope][metric] is None or right[case][scope][metric] is None
                                    else right[case][scope][metric] - left[case][scope][metric] for metric in ("row_f1", "cell_f1")}
                            for scope in ("selected", "all_attempts", "conditional_on_valid")}
        def macro(exclude_pmd):
            return {scope: {metric: mean(values) if (values := [
                by_scope[scope][metric] for case, by_scope in deltas.items()
                if (not exclude_pmd or case != PMD) and by_scope[scope][metric] is not None]) else None
                for metric in ("row_f1", "cell_f1")} for scope in ("selected", "all_attempts", "conditional_on_valid")}
        comparisons[mode] = {"by_instance_delta": deltas, "macro_delta": macro(False), "non_pmd_macro_delta": macro(True)}
    return comparisons
