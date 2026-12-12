"""Hard SeSE uses the original Shannon estimator on a frozen semantic quotient."""

from collections import Counter, defaultdict
from math import isclose, log2
from random import Random
from statistics import mean
from evaluation.common import canonical
from .semantic_alignment import build_alignment, semantic_graph
from .table_graph import project_cell, ROW_ABSENT
from .uncertainty import analyze, shannon, entropy, variance


COMPONENTS = ("u_tot", "u_gen", "u_exploration")


def structural_candidate(graph, originals, column=None):
    if column is not None and len(originals) == 1:
        return project_cell(graph["records"].get(next(iter(originals))), column)
    present = [[k, graph["records"][k]["rows"] if column is None else project_cell(graph["records"][k], column)]
               for k in sorted(originals) if k in graph["records"]]
    return present or ROW_ABSENT


def distribution(groups):
    result = shannon(groups)
    result["conditional_distributions"] = [
        {"trajectory": i + 1, "samples": len(g), "frequencies": shannon([g])["frequencies"]}
        for i, g in enumerate(groups) if g]
    return result


def presence_decomposition(stats):
    absent = sum(f["probability"] for f in stats["frequencies"] if f["value"] == ROW_ABSENT)
    present = 1 - absent if stats["samples"] else None
    conditional = [{**f, "probability": f["probability"] / present} for f in stats["frequencies"]
                   if f["value"] != ROW_ABSENT] if present else []
    h_presence = entropy([absent, present]) if present is not None else None
    h_value = entropy(f["probability"] for f in conditional) if present else None
    reconstructed = h_presence + present * h_value if present else h_presence
    if stats["u_tot"] is not None and not isclose(reconstructed, stats["u_tot"], abs_tol=1e-10):
        raise ArithmeticError("presence/value entropy chain rule failed")
    return {"record_presence_probability": present, "record_absence_probability": absent if present is not None else None,
            "presence_entropy": h_presence, "value_entropy_given_record_presence": h_value,
            "value_distribution_given_record_presence": conditional, "chain_rule_total": reconstructed}


def rarity(stats, target):
    if not stats["samples"] or target is None:
        return None
    return 1 - sum(f["probability"] for f in stats["frequencies"] if canonical(f["value"]) == canonical(target))


def check_coarsening(original, semantic):
    for name in COMPONENTS:
        if original[name] is not None and semantic[name] > original[name] + 1e-10:
            raise ArithmeticError(f"deterministic quotient increased {name}")


def calculate(groups, query, schema, *, config=None, decisions=None, alignment=None):
    alignment = alignment or build_alignment(groups, query, schema, config=config, decisions=decisions)
    semantic = [[semantic_graph(g, alignment) for g in group] for group in groups]
    structural = analyze(groups)
    result = analyze(semantic)
    structural["graph"] = {**structural["graph"], **distribution([[g["signature"] for g in row] for row in groups])}
    result["graph"] = {**result["graph"], **distribution([[g["signature"] for g in row] for row in semantic])}
    check_coarsening(structural["graph"], result["graph"])
    correspondence = defaultdict(set)
    for row in semantic:
        for graph in row:
            for association in graph["associations"]:
                correspondence[association["semantic_record"]].add(association["original_record"])
    frame = {}
    columns = next((g["columns"] for row in groups for g in row), [])
    for key, originals in sorted(correspondence.items()):
        def original_row(g):
            return structural_candidate(g, originals)
        def original_cell(g, col):
            return structural_candidate(g, originals, col)
        original_rows = distribution([[original_row(g) for g in row] for row in groups])
        semantic_rows = distribution([[g["records"][key]["rows"] if key in g["records"] else ROW_ABSENT for g in row] for row in semantic])
        # A structural key can split into experimental-setting candidates. Its old projection is then a different unit.
        split = any(sum(k in source for source in correspondence.values()) > 1 for k in originals)
        if not split:
            check_coarsening(original_rows, semantic_rows)
        cells = {}
        for col in columns:
            raw_groups = [[original_cell(g, col) for g in row] for row in groups]
            sem_groups = [[project_cell(g["records"].get(key), col) for g in row] for row in semantic]
            raw = {**distribution(raw_groups), **variance(raw_groups, lambda a, b: float(a != b))}
            sem = {**distribution(sem_groups), **variance(sem_groups, lambda a, b: float(a != b))}
            if not split:
                check_coarsening(raw, sem)
            cells[col] = {"structural": raw, "semantic": sem,
                          "presence_value": presence_decomposition(sem), "comparable_projection": not split}
            for existing in result["cells"]:
                if existing["record_id"] == key and existing["column"] == col:
                    existing.update(sem)
                    existing["presence_value"] = cells[col]["presence_value"]
        frame[key] = {"original_record_ids": sorted(originals), "structural": original_rows, "semantic": semantic_rows,
                      "comparable_projection": not split, "presence_value": presence_decomposition(semantic_rows), "cells": cells}
        result["rows"][key].update(semantic_rows)
        result["rows"][key]["presence_value"] = frame[key]["presence_value"]
    # Conditional distributions for graph projections and each existing local projection.
    for kind in ("nodes", "edges", "neighborhoods"):
        for key, stats in result[kind].items():
            def project(g):
                if kind in {"nodes", "edges"}:
                    return key in g[kind]
                return sorted(e for e, triple in g["edges"].items() if key in (triple[0], triple[2]))
            stats.update(distribution([[project(g) for g in row] for row in semantic]))
            if kind in {"nodes", "edges"}:
                stats["presence_probability"] = sum(f["probability"] for f in stats["frequencies"] if f["value"] is True)
    return {"version": "hard-sese-v1", "alignment": alignment, "structural": structural, "semantic": result,
            "semantic_graphs": semantic, "candidate_frame": frame,
            "coverage": {"nominal_trajectories": len(groups), "effective_trajectories": sum(bool(g) for g in groups),
                         "samples": sum(map(len, groups)), "samples_per_trajectory": list(map(len, groups))},
            "interpretation": "conditional on usable graphs; equal trajectory weights; no estimate of alpha or trajectory entropy"}


def associate_final(graph, result, *, decisions=None):
    frozen = semantic_graph(graph, result["alignment"], decisions=decisions, target=True)
    local = {}
    for association in frozen["associations"]:
        original, key = association["original_record"], association["semantic_record"]
        frame = result["candidate_frame"].get(key)
        for col in graph["columns"]:
            projected = project_cell(frozen["records"].get(key), col)
            if frame is None:
                local[original, col] = {"semantic_record": key, "assignment": association["assignment"],
                    "structural": None, "semantic": None, "structural_rarity": None, "semantic_rarity": 1.0,
                    "supported_candidate": False, "row_components": None}
                continue
            data = frame["cells"][col]
            target = project_cell(graph["records"].get(original), col)
            if len(frame["original_record_ids"]) > 1:
                target = [[k, project_cell(v, col)] for k, v in sorted(graph["records"].items())
                          if k in frame["original_record_ids"] or k == original]
            structural_rarity = rarity(data["structural"], target)
            local[original, col] = {"semantic_record": key, "assignment": association["assignment"],
                "structural": data["structural"], "semantic": data["semantic"],
                "structural_rarity": structural_rarity, "semantic_rarity": rarity(data["semantic"], projected),
                "supported_candidate": data["comparable_projection"], "projection": projected,
                "row_components": {kind: {field: frame[kind][field] if frame["comparable_projection"] else None
                    for field in COMPONENTS} for kind in ("structural", "semantic")}}
    return frozen, local


def sampling_sensitivity(groups, result, *, draws=3, seed=42):
    """Paired subsets with a fixed, declared semantic map and candidate frame."""
    rng = Random(seed)
    sem = result["semantic_graphs"]
    projections = []
    for key, candidate in result["candidate_frame"].items():
        if not candidate["comparable_projection"]:
            continue
        for column in candidate["cells"]:
            original = [[structural_candidate(g, candidate["original_record_ids"], column) for g in row] for row in groups]
            semantic = [[project_cell(g["records"].get(key), column) for g in row] for row in sem]
            encoded = []
            for grid in (original, semantic):
                values = sorted({canonical(v) for row in grid for v in row})
                code = {value: i for i, value in enumerate(values)}
                encoded.append([[code[canonical(v)] for v in row] for row in grid])
            projections.append(encoded)
    records = []
    for t in (2, 3, 4, 5):
        for n in (2, 3, 4, 5):
            for draw in range(draws):
                trajectories = sorted(rng.sample(range(len(groups)), min(t, len(groups))))
                indices = [(i, sorted(rng.sample(range(len(groups[i])), min(n, len(groups[i]))))) for i in trajectories]
                a = shannon([[groups[i][j]["signature"] for j in js] for i, js in indices])
                b = shannon([[sem[i][j]["signature"] for j in js] for i, js in indices])
                check_coarsening(a, b)
                local = {kind: {field: [] for field in COMPONENTS} for kind in ("structural", "semantic")}
                for pair in projections:
                    for kind, grid in zip(("structural", "semantic"), pair):
                        stats = shannon([[grid[i][j] for j in js] for i, js in indices])
                        for field in COMPONENTS:
                            if stats[field] is not None:
                                local[kind][field].append(stats[field])
                records.append({"T": t, "N": n, "draw": draw, "indices": indices,
                    "structural_graph": a, "semantic_graph": b,
                    "comparable_cells": len(projections),
                    "mean_cell_components": {kind: {field: mean(values) if values else None
                        for field, values in fields.items()} for kind, fields in local.items()}})
    return {"seed": seed, "draws_per_combination": draws, "fixed_classes_and_candidate_frame": True, "records": records}


def diagnostics(groups, result, *, replicates=100, seed=42):
    from .uncertainty import sampling_diagnostics
    sizes = [len(g) for g in groups if g]
    maxima = {"u_tot": log2(len(sizes)) + mean(log2(n) for n in sizes),
              "u_gen": mean(log2(n) for n in sizes), "u_exploration": log2(len(sizes))} if sizes else {}
    saturation = {}
    for kind in ("structural", "semantic"):
        graph = result[kind]["graph"]
        cells = result[kind]["cells"]
        saturation[kind] = {"graph_ratio_to_sample_ceiling": {
            name: graph[name] / maximum if maximum else None for name, maximum in maxima.items()},
            "graph_sample_ceiling_bits": maxima,
            "cells": len(cells), "constant_cells": sum(c["classes"] == 1 for c in cells),
            "singleton_only_cells": sum(c["classes"] == c["singleton_classes"] for c in cells),
            "mean_cell_components": {name: mean(c[name] for c in cells) if cells else None for name in COMPONENTS}}
    return {"saturation": saturation, "sampling_sensitivity": sampling_sensitivity(groups, result, seed=seed),
        "structural_resampling": sampling_diagnostics(groups, replicates, seed),
        "semantic_resampling": sampling_diagnostics(result["semantic_graphs"], replicates, seed)}
