"""Offline plug-in Shannon, Jaccard and pairwise variance estimators."""

from collections import Counter, defaultdict
from itertools import combinations, product
from math import fsum, isclose, log2
from random import Random
from statistics import mean

from evaluation.common import canonical

from .table_graph import project_cell


def entropy(distribution):
    return -fsum(p * log2(p) for p in distribution if p > 0) or 0.0


def shannon(groups):
    """Use a uniform mixture of successful trajectories and their valid samples."""
    groups = [group for group in groups if group]
    counts = [Counter(map(canonical, group)) for group in groups]
    observed = sum(counts, Counter())
    values = {canonical(value): value for group in groups for value in group}
    if not groups:
        return {"u_tot": None, "u_gen": None, "u_exploration": None, "mean_kl_bits": None, "beta": None,
                "frequencies": [], "trajectories": 0, "samples": 0, "classes": 0, "singleton_classes": 0}
    conditional = [{key: value / len(group) for key, value in count.items()} for count, group in zip(counts, groups)]
    marginal = {key: mean(dist.get(key, 0) for dist in conditional) for key in sorted(observed)}
    total = entropy(marginal.values())
    generation = mean(entropy(dist.values()) for dist in conditional)
    exploration = total - generation
    kl = mean(fsum(p * log2(p / marginal[key]) for key, p in dist.items()) for dist in conditional)
    if exploration < -1e-12 or not isclose(kl, exploration, rel_tol=1e-10, abs_tol=1e-12):
        raise ArithmeticError("Shannon and mean KL disagree")
    exploration = max(0.0, exploration)
    return {"u_tot": total, "u_gen": generation, "u_exploration": exploration, "mean_kl_bits": max(0.0, kl),
            "beta": exploration / total if total else None, "trajectories": len(groups),
            "samples": observed.total(), "classes": len(observed), "singleton_classes": sum(n == 1 for n in observed.values()),
            "frequencies": [{"value": values[key], "probability": p, "count": observed[key]} for key, p in marginal.items()]}


def pairwise(groups, distance):
    within = [mean(distance(a, b) for a, b in combinations(group, 2)) for group in groups if len(group) >= 2]
    between = [mean(distance(a, b) for a, b in product(left, right))
               for left, right in combinations([group for group in groups if group], 2)]
    return within, between


def variance(groups, discrepancy):
    # Use the same set of trajectories for the within and cross terms.
    supports = [group for group in groups if len(group) >= 2]
    within, between = pairwise(supports, discrepancy)
    generation = mean(within) if within else None
    total = mean(between) if between else None
    return {"v_gen": generation, "v_tot": total, "v_exploration": None if total is None else total - generation,
            "variance_trajectories": len(supports)}


def jaccard(left, right):
    union = left | right
    return 1 - len(left & right) / len(union) if union else 0.0


def disagreement(groups):
    intra, inter = pairwise(groups, jaccard)
    samples = [graph for group in groups for graph in group]
    return {"intra": mean(intra) if intra else None, "inter": mean(inter) if inter else None,
            "marginal": mean(jaccard(a, b) for a, b in combinations(samples, 2)) if len(samples) >= 2 else None}


def sampling_diagnostics(groups, replicates, seed):
    """Use common resampled indices for the graph and each cell projection."""
    groups = [group for group in groups if group]
    if len(groups) < 2 or not replicates:
        return {"status": "insufficient_trajectories", "trajectories": len(groups)}
    rng = Random(seed)
    sizes = [len(group) for group in groups]
    indices = [(i, j) for i, size in enumerate(sizes) for j in range(size)]
    bootstrap, shuffled = [], []
    for _ in range(replicates):
        chosen = rng.choices(range(len(groups)), k=len(groups))
        bootstrap.append([[(i, j) for j in rng.choices(range(sizes[i]), k=sizes[i])] for i in chosen])
        permutation = rng.sample(indices, k=len(indices))
        shuffled.append([permutation[sum(sizes[:k]):sum(sizes[:k + 1])] for k in range(len(sizes))])

    def summarize_projection(get):
        values = {(i, j): get(groups[i][j]) for i, j in indices}

        def summarize_replicates(draws):
            estimates = sorted(shannon([[values[item] for item in row] for row in draw])["u_exploration"] for draw in draws)
            return {"mean_bits": mean(estimates), "p025_bits": estimates[int(.025 * (len(estimates) - 1))],
                    "p975_bits": estimates[int(.975 * (len(estimates) - 1))]}

        return {"hierarchical_bootstrap": summarize_replicates(bootstrap), "shuffled_labels": summarize_replicates(shuffled)}

    candidates = sorted({key for group in groups for graph in group for key in graph["records"]})
    columns = groups[0][0]["columns"]
    return {"status": "diagnostic", "replicates": replicates, "seed": seed,
            "graph": summarize_projection(lambda graph: graph["signature"]),
            "cells": [{"record_id": key, "column": column, **summarize_projection(
                lambda graph: project_cell(graph["records"].get(key), column))} for key in candidates for column in columns]}


def analyze(groups, selected=None, *, include_pairwise=True):
    """Project every candidate over every successful graph, including absences."""
    graphs = [graph for group in groups for graph in group]

    def project(get):
        return [[get(graph) for graph in group] for group in groups]

    graph_projection = project(lambda graph: graph["signature"])
    edge_sets = project(lambda graph: set(graph["edges"]))
    candidates = {key: entry for graph in graphs for key, entry in graph["records"].items()}
    nodes = {key: entry for graph in graphs for key, entry in graph["nodes"].items()}
    edges = {key: entry for graph in graphs for key, entry in graph["edges"].items()}
    neighborhoods = {}
    for graph in graphs:
        incident = defaultdict(list)
        for key, (source, _, target) in sorted(graph["edges"].items()):
            incident[source].append(key)
            if source != target:
                incident[target].append(key)
        neighborhoods[graph["signature"]] = incident
    result = {"conditioning": "conditional-on-success; equal trajectory weight",
              "group_sizes": [len(group) for group in groups], "graph": shannon(graph_projection),
              "rows": {}, "nodes": {}, "edges": {}, "neighborhoods": {}, "cells": []}
    if include_pairwise:
        result["graph"].update(variance(edge_sets, lambda left, right: len(left ^ right) / 2))
        result["graph_disagreement"] = disagreement(edge_sets)
    for key, entry in sorted(nodes.items()):
        node_projection = project(lambda graph: key in graph["nodes"])
        result["nodes"][key] = {"node": entry, **shannon(node_projection)}
        result["neighborhoods"][key] = shannon(project(lambda graph: neighborhoods[graph["signature"]].get(key, [])))
    for key, entry in sorted(edges.items()):
        edge_projection = project(lambda graph: key in graph["edges"])
        result["edges"][key] = {"edge": entry, **shannon(edge_projection)}
        if include_pairwise:
            result["edges"][key].update(variance(edge_projection, lambda left, right: (left != right) / 2))
    for key, entry in sorted(candidates.items()):
        def find(graph):
            return graph["records"].get(key)

        result["rows"][key] = {"key": entry["key"], **shannon(project(
            lambda graph: find(graph)["rows"] if find(graph) is not None else ["ROW_ABSENT"]))}
        ambiguous = any((find(graph) or {}).get("ambiguous_key", False) for graph in graphs)
        for column in graphs[0]["columns"]:
            projection = project(lambda graph: project_cell(find(graph), column))
            stats = shannon(projection)
            probabilities = defaultdict(float)
            present = 0.0
            for item in stats["frequencies"]:
                value = item["value"]
                p = item["probability"]
                if value[0] == "ROW_MULTIPLICITY":
                    counts = value[1]
                    mass = sum(count for _, count in counts)
                    for cell, count in counts:
                        probabilities[cell[0]] += p * count / mass
                else:
                    probabilities[value[0]] += p
                    present += p if value[0] not in {"ROW_ABSENT", "CELL_MISSING", "EXPLICIT_NULL", "INVALID_VALUE"} else 0
            if any(item["value"][0] == "ROW_MULTIPLICITY" for item in stats["frequencies"]):
                present = fsum(p for kind, p in probabilities.items()
                               if kind not in {"ROW_ABSENT", "CELL_MISSING", "EXPLICIT_NULL", "INVALID_VALUE"})
            selected_record = find(selected) if selected is not None else None
            cell = {"record_id": key, "record_key": entry["key"], "column": column,
                    "selected_value": project_cell(selected_record, column) if selected is not None else None,
                    "presence_probability": present, "row_presence_probability": 1 - probabilities["ROW_ABSENT"],
                    "missing_frequency": probabilities["CELL_MISSING"],
                    "category_frequencies": {kind: probabilities[kind] for kind in ("ROW_ABSENT", "CELL_MISSING", "EXPLICIT_NULL", "INVALID_VALUE")},
                    "matching": {"incomplete_key": entry["incomplete_key"], "ambiguous_key": ambiguous}, **stats}
            if include_pairwise:
                cell.update(variance(projection, lambda left, right: float(left != right)))
            result["cells"].append(cell)
    return result
