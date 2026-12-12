"""Cross-fit pilot uncertainty and audit sample-size sensitivity offline."""

import argparse
from collections import defaultdict
from itertools import combinations
from math import ceil
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from evaluation.aoe import DETERMINISTIC, evaluate
from evaluation.common import canonical
from experiments.persistence import save

from .artifacts import load
from .assessment import rank_metrics
from .main_UQ import OUTPUT, data_contract, select
from .pilot_analysis import ENTROPIES, graph_saturation
from .sampling import graph_path
from .table_graph import REPRESENTATIONS, normalize_prediction, project_cell, table_to_graph
from .uncertainty import analyze, disagreement, shannon, variance


SIGNALS = ("u_tot", "u_gen", "u_exploration", "v_tot", "v_gen", "v_exploration", "graph_disagreement", "value_rarity")
METRICS = ("auroc", "auprc", "aurc")
PMD = "academic_PMD_1_en"


def average(values):
    defined = [x for x in values if x is not None]
    return mean(defined) if defined else None


def interval(values):
    defined = [x for x in values if x is not None]
    if not defined:
        return {"support": 0}
    lower, upper = np.quantile(defined, [.025, .975])
    return {"support": len(defined), "mean": mean(defined), "p025": float(lower), "p975": float(upper)}


def cell_keys(record, prediction, mode):
    columns = [c["name"] for c in record["table_schema"]["columns"]]
    return [next(iter(table_to_graph({"rows": [row]}, record["task"], columns, representation=mode,
                                    query=record["query"])["records"])) for row in prediction["rows"]]


def load_case(run, record, manifest, mode):
    """Use evaluator labels only for the target cells and fixed reference universe."""
    folder = run / "instances" / record["record_id"] / "trajectories"
    gold = cell_keys(record, {"rows": record["answers"]}, mode)
    grid, labels = {}, {}
    for i in range(1, 1 + manifest["config"]["trajectories"]):
        for j in range(1, 1 + manifest["config"]["generations"]):
            path = folder / str(i) / f"sample-{j}.json"
            sample = load(path)
            pred = sample["prediction"]
            if pred is None:
                continue
            grid[i, j] = load(graph_path(path, mode))
            if mode == "normalized":
                pred = normalize_prediction(pred, record["task"], query=record["query"])
            _, alignment, cells = evaluate(record, pred, record["record_id"], manifest["evaluation_config"], DETERMINISTIC)
            pred_keys = cell_keys(record, pred, mode)
            ambiguous = {x["group_id"] for x in alignment if x["status"] == "ambiguous"}
            labels[i, j] = []
            for idx, cell in enumerate(cells):
                if cell["group_id"] in ambiguous:
                    continue
                p, g = cell["predicted_row_index"], cell["gold_row_index"]
                key = gold[g] if p is None else pred_keys[p]
                category = "omitted_row" if p is None else "missing_cell" if cell["classification"] == "missing_cell" else "produced_cell"
                labels[i, j].append({"key": key, "column": cell["column"], "error": cell["fixed_units"] != 2,
                                     "category": category, "instance": record["record_id"], "trajectory": i,
                                     "generation": j, "cell": idx})
    return grid, labels, set(gold)


def group_graphs(grid):
    groups = defaultdict(list)
    for (i, _), graph in sorted(grid.items()):
        groups[i].append(graph)
    return list(groups.values())


def project(groups, key, column):
    return [[project_cell(g["records"].get(key), column) for g in group] for group in groups]


def fits(grid, labels, fixed, scheme):
    for (i, j), examples in labels.items():
        training = {idx: g for idx, g in grid.items()
                    if (idx != (i, j) if scheme == "logo" else idx[0] != i)}
        groups = group_graphs(training)
        observed = {key for group in groups for graph in group for key in graph["records"]}
        gd = disagreement([[set(g["edges"]) for g in group] for group in groups])["marginal"]
        cache = {}
        for example in examples:
            key, col = example["key"], example["column"]
            if (key, col) not in cache:
                projected = project(groups, key, col)
                uq = shannon(projected)
                values = {row["value"][0] if len(row["value"]) == 1 else canonical(row["value"]): row["probability"]
                          for row in uq["frequencies"]}
                target = project_cell(grid[i, j]["records"].get(key), col)
                target = target[0] if len(target) == 1 else canonical(target)
                cache[key, col] = {**{f: uq[f] for f in ENTROPIES},
                                   **variance(projected, lambda a, b: float(a != b)),
                                   "graph_disagreement": gd, "value_rarity": 1 - values.get(target, 0) if groups else None}
            scores = {f: cache[key, col][f] for f in SIGNALS}
            yield {**example, "dynamic": key in observed, "fixed": key in fixed,
                   "intersection": key in observed and key in fixed, **scores}


def boot_indices(rows, replicates, seed):
    clustered = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        clustered[row["instance"]][row["trajectory"]][row["generation"]].append(row)
    rng = Random(seed)
    cases = sorted(clustered)
    for _ in range(replicates if cases else 0):
        draw = []
        for name in rng.choices(cases, k=len(cases)):
            trajectories = sorted(clustered[name])
            for i in rng.choices(trajectories, k=len(trajectories)):
                groups = clustered[name][i]
                generations = sorted(groups)
                for j in rng.choices(generations, k=len(generations)):
                    draw.extend(groups[j])
        yield draw


def detection(rows, universe, replicates, seed):
    common = [r for r in rows if r[universe] and all(r[s] is not None for s in SIGNALS)]
    estimates = {s: rank_metrics(common, s) for s in SIGNALS}
    simulated = defaultdict(list)
    paired = defaultdict(list)
    for draw in boot_indices(common, replicates, seed):
        results = {s: rank_metrics(draw, s, include_curve=False) for s in SIGNALS}
        for s in SIGNALS:
            for field in METRICS:
                value, reference = results[s][field], results["u_tot"][field]
                simulated[s, field].append(value)
                paired[s, field].append(value - reference if value is not None and reference is not None else None)
    return {"total": len(rows), "fixed_or_dynamic_eligible": sum(r[universe] for r in rows),
            "common": len(common), "coverage": len(common) / len(rows) if rows else None,
            "instances": len({r["instance"] for r in common}),
            "available_by_signal": {s: sum(r[universe] and r[s] is not None for r in rows) for s in SIGNALS},
            "risk_metrics": estimates,
            "intervals": {s: {k: interval(simulated[s,k]) for k in METRICS} for s in SIGNALS},
            "paired_delta_vs_u_tot": {s: {k: interval(paired[s,k]) for k in METRICS} for s in SIGNALS}}


def ranks(values):
    ordered = sorted(range(len(values)), key=values.__getitem__)
    result = np.empty(len(values))
    index = 0
    while index < len(values):
        end = index + 1
        while end < len(values) and values[ordered[end]] == values[ordered[index]]:
            end += 1
        result[ordered[index:end]] = (index + end - 1) / 2
        index = end
    return result


def compare_ranks(left, right):
    common = sorted(left.keys() & right.keys())
    if not common:
        return {"cells": 0, "spearman": None, "top_jaccard": None}
    a, b = [ranks([values[key] for key in common]) for values in (left, right)]
    threshold = len(common) - ceil(.2 * len(common))
    ap = a >= sorted(a)[threshold]
    bp = b >= sorted(b)[threshold]
    rho = float(np.corrcoef(a, b)[0, 1]) if len(set(a)) > 1 and len(set(b)) > 1 else None
    return {"cells": len(common), "spearman": rho, "top_jaccard": float(sum(ap & bp)/sum(ap | bp))}


def sensitivity(grid, fixed, draws, seed):
    rng = Random(seed)
    result = {}
    for t in (2, 3, 4, 5):
        for n in (2, 3, 4, 5):
            plans = set()
            for _ in range(draws * 8):
                ids = tuple(sorted((i, j) for i in rng.sample(range(1, 6), t) for j in rng.sample(range(1, 6), n)))
                plans.add(ids)
                if len(plans) == draws:
                    break
            fits_by_universe = defaultdict(list)
            reports = []
            for ids in sorted(plans):
                groups = group_graphs({idx: grid[idx] for idx in ids if idx in grid})
                uq = analyze(groups, include_pairwise=False)
                projected = {"graph": [uq["graph"]], "row": uq["rows"].values(), "cell": uq["cells"], "edge": uq["edges"].values()}
                report = {"slots": ids, "support": graph_saturation(groups, uq["graph"]),
                          "entropy": {k: {f: average(row[f] for row in rows) for f in ENTROPIES}
                                      for k, rows in projected.items()}}
                if groups:
                    columns = groups[0][0]["columns"]
                    fits_by_universe["fixed"].append({(key, col): shannon(project(groups, key, col))["u_tot"]
                                                       for key in fixed for col in columns})
                    fits_by_universe["dynamic"].append({(c["record_id"], c["column"]): c["u_tot"] for c in uq["cells"]})
                    report["fixed_mean_cell_entropy"] = average(fits_by_universe["fixed"][-1].values())
                reports.append(report)
            stability = {}
            for universe, tables in fits_by_universe.items():
                pairs = [compare_ranks(a,b) for a,b in combinations(tables,2)]
                stability[universe] = {"pairs": len(pairs), **{metric: interval([p[metric] for p in pairs])
                                      for metric in ("cells", "spearman", "top_jaccard")}}
            result[f"{t}x{n}"] = {"subsets": reports, "stability": stability}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUTPUT)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=12)
    parser.add_argument("--replicates", type=int, default=300)
    args = parser.parse_args()
    output = args.destination.resolve()
    runs = {arm: (args.source / f"aoe-scientific-live-{arm.lower()}").resolve()
            for arm in ("DR-BASE", "DR-REPLAY", "DR-UQ", "DR-STOP")}
    if any(output == p or p in output.parents for p in runs.values()) or args.draws < 2 or args.replicates < 1:
        parser.error("use a separate destination, multiple subsets and positive replicates")
    for arm in ("DR-UQ", "DR-STOP"):
        run = runs[arm]
        manifest = load(run / "manifest.json")
        records = select(manifest["split"], manifest["instances"])
        if manifest["dataset"] != data_contract(manifest["split"], records):
            raise ValueError("AOE snapshot mismatch")
        if (manifest["config"]["trajectories"], manifest["config"]["generations"]) != (5,5):
            raise ValueError("this sensitivity grid requires the archived 5x5 pilot")
        for mode in REPRESENTATIONS:
            by_scheme = defaultdict(list)
            for record in records:
                grid, labels, fixed = load_case(run, record, manifest, mode)
                for scheme in ("logo","loto"):
                    by_scheme[scheme].extend(fits(grid, labels, fixed, scheme))
                save(output / arm / mode / f"{record['record_id']}.sensitivity.json",
                     sensitivity(grid, fixed, args.draws, 42), immutable=True)
            result = {}
            for scheme, rows in by_scheme.items():
                result[scheme] = {scope: {population: {universe: detection(
                    [r for r in rows if (scope == "all" or r["instance"] != PMD) and
                     (population == "pooled" or r["category"] == "produced_cell")],
                    universe, args.replicates if population == "pooled" else 0, 42)
                    for universe in ("fixed","dynamic","intersection")} for population in ("pooled","produced_cell")}
                    for scope in ("all","without_pmd")}
                save(output / arm / mode / f"{scheme}.cell-scores.json", rows, immutable=True)
            save(output / arm / mode / "detection.json", result, immutable=True)
    save(output / "manifest.json", {"draws": args.draws, "replicates": args.replicates, "seed": 42,
                                    "sources": {k: str(v) for k,v in runs.items()}}, immutable=True)


if __name__ == "__main__":
    main()
