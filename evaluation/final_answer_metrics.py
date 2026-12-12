"""Final-answer statistics with query-clustered, paired uncertainty comparisons."""

from collections import defaultdict
from itertools import combinations
from math import sqrt
from random import Random
from statistics import mean
import numpy as np


THRESHOLDS = (0.5, 0.25, 0.75, 1.0)


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for k in order[i:j]:
            out[k] = (i + j - 1) / 2
        i = j
    return out


def correlation(x, y):
    if len(x) < 2 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def kendall(x, y):
    concordance = x_only = y_only = untied = 0
    for i, j in combinations(range(len(x)), 2):
        a = (x[i] > x[j]) - (x[i] < x[j])
        b = (y[i] > y[j]) - (y[i] < y[j])
        if a and b:
            concordance += a * b
            untied += 1
        elif a:
            x_only += 1
        elif b:
            y_only += 1
    denom = sqrt((untied + x_only) * (untied + y_only))
    return concordance / denom if denom else None


def ranking(rows, signal, *, error_threshold=0.5, cell=False, curve=True):
    eligible = [r for r in rows if r.get("loss") is not None and r["scores"].get(signal) is not None]
    n = len(eligible)
    if not n:
        return {"support": 0, "auroc": None, "auprc": None, "aurc": None, "spearman": None, "kendall": None,
                "prevalence": None, "risk_coverage": []}
    scores = [r["scores"][signal] for r in eligible]
    losses = [r["loss"] for r in eligible]
    errors = [int((1 - r["loss"]) < error_threshold) for r in eligible]
    groups = defaultdict(list)
    for s, loss, error in zip(scores, losses, errors):
        groups[s].append((loss, error))
    total_errors = sum(errors)
    total_correct = n - total_errors
    correct_before = roc = 0.0
    for score in sorted(groups):
        positives = sum(e for _, e in groups[score])
        negatives = len(groups[score]) - positives
        roc += positives * (correct_before + .5 * negatives)
        correct_before += negatives
    positives = selected = 0
    ap = 0.0
    for score in sorted(groups, reverse=True):
        block = groups[score]
        positives += sum(e for _, e in block)
        selected += len(block)
        if total_errors:
            ap += sum(e for _, e in block) / total_errors * positives / selected
    selected = 0
    cumulative_loss = area = 0.0
    path = []
    for score in sorted(groups):
        block = groups[score]
        selected += len(block)
        cumulative_loss += sum(error if cell else loss for loss, error in block)
        risk = cumulative_loss / selected
        area += risk * len(block) / n
        if curve:
            path.append({"coverage": selected / n, "risk": risk, "threshold": score})
    return {"support": n, "queries": len({r["instance"] for r in eligible}),
            "auroc": roc / (total_errors * total_correct) if total_errors and total_correct else None,
            "auprc": ap if total_errors and total_correct else None, "aurc": area,
            "spearman": correlation(scores, losses) if not cell else None,
            "kendall": kendall(scores, losses) if not cell else None,
            "errors": total_errors, "prevalence": total_errors / n, "risk_coverage": path}


def aggregate_queries(rows, expected_replicates):
    groups = defaultdict(list)
    for row in rows:
        groups[row["instance"]].append(row)
    output = []
    for case, values in sorted(groups.items()):
        if len(values) != expected_replicates or any(v["loss"] is None for v in values):
            continue
        output.append({**values[0], "loss": mean(v["loss"] for v in values),
                       "replicates": len(values), "replica": None,
                       "replicate_losses": [v["loss"] for v in values],
                       "replicate_scores": [v["scores"] for v in values],
                       "scores": {s: mean(v["scores"][s] for v in values) if all(v["scores"].get(s) is not None for v in values) else None
                                  for s in {s for v in values for s in v["scores"]}},
                       "semantic_cell_f1": mean(v["semantic_cell_f1"] for v in values)})
    return output


def interval(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return {"defined": len(values), "p025": float(np.quantile(values, .025)) if values else None,
            "p975": float(np.quantile(values, .975)) if values else None}


def evaluate(rows, signals, *, cell=False, replicates=1000, seed=42, expected_replicates=1):
    usable = [r for r in rows if r["loss"] is not None]
    common = [r for r in usable if all(r["scores"].get(s) is not None for s in signals)]
    thresholds = (1.0, .5) if cell else THRESHOLDS
    output = {"planned": len(rows), "judged": len(usable), "common_support": len(common),
              "analysis_unit": "produced cell, clustered by query" if cell else "query",
              "common": {str(th): {s: ranking(common, s, error_threshold=th, cell=cell) for s in signals} for th in thresholds},
              "full_support": {str(th): {s: ranking(usable, s, error_threshold=th, cell=cell) for s in signals} for th in thresholds}}
    if cell:
        by_query = defaultdict(list)
        for row in common:
            by_query[row["instance"]].append(row)
        output["macro_query"] = {}
        for signal in signals:
            scores = [ranking(group, signal, error_threshold=1, cell=True, curve=False) for group in by_query.values()]
            output["macro_query"][signal] = {}
            for metric in ("auroc", "auprc", "aurc"):
                values = [s[metric] for s in scores if s[metric] is not None]
                output["macro_query"][signal][metric] = {"mean": mean(values) if values else None,
                                                        "defined_queries": len(values)}
    if not common or not replicates:
        return output
    units = defaultdict(dict)
    for row in common:
        units[row["task"]].setdefault(row["instance"], []).append(row)
    rng = Random(seed)
    draws = defaultdict(list)
    deltas = defaultdict(list)
    primary = 1.0 if cell else .5
    for _ in range(replicates):
        sample = []
        for instances in units.values():
            for case in rng.choices(sorted(instances), k=len(instances)):
                group = instances[case]
                if cell:
                    by_rep = defaultdict(list)
                    for row in group:
                        by_rep[row["replica"]].append(row)
                    for rep in rng.choices(sorted(by_rep), k=len(by_rep)):
                        sample.extend(by_rep[rep])
                else:
                    for row in group:
                        losses = row.get("replicate_losses")
                        if losses:
                            chosen = rng.choices(range(len(losses)), k=len(losses))
                            replica_scores = row["replicate_scores"]
                            sample.append({**row, "loss": mean(losses[i] for i in chosen),
                                "scores": {s: mean(replica_scores[i][s] for i in chosen) for s in signals}})
                        else:
                            sample.append(row)
        scores = {s: ranking(sample, s, error_threshold=primary, cell=cell, curve=False) for s in signals}
        for signal, metrics in scores.items():
            for metric in ("auroc", "auprc", "aurc", "spearman"):
                draws[signal, metric].append(metrics[metric])
        for a, b in combinations(signals, 2):
            for metric in ("auroc", "auprc", "aurc", "spearman"):
                x, y = scores[a][metric], scores[b][metric]
                deltas[a, b, metric].append(x - y if x is not None and y is not None else None)
    output["bootstrap"] = {"replicates": replicates, "seed": seed, "paired_by_query": True,
        "intervals": {s: {m: interval(draws[s, m]) for m in ("auroc", "auprc", "aurc", "spearman")} for s in signals},
        "differences": [{"first": a, "second": b, "metric": m, **interval(v)} for (a, b, m), v in deltas.items()]}
    return output


def paired_final_quality(rows, *, replicates=1000, seed=42):
    arms = sorted({r["arm"] for r in rows if r["arm"] != "DR-UQ"})
    metrics = ("raw_row_f1", "raw_cell_f1", "normalized_row_f1", "normalized_cell_f1", "semantic_row_f1", "semantic_cell_f1")
    data = defaultdict(lambda: defaultdict(list))
    tasks = {}
    for row in rows:
        data[row["instance"]][row["arm"]].append(row)
        tasks[row["instance"]] = row["task"]
    output = []
    pairs = [("DR-REFINE-SHANNON", "DR-REFINE-BLIND"), ("DR-REFINE-SESE", "DR-REFINE-BLIND"),
             ("DR-REFINE-SESE", "DR-REFINE-SHANNON")]
    if not all(a in arms for a in ("DR-REFINE-SHANNON", "DR-REFINE-SESE")):
        pairs = [(b, a) for a, b in combinations(arms, 2)]
    for first, second in pairs:
        for metric in metrics:
            eligible = {case: groups for case, groups in data.items() if all(
                len(groups[arm]) == 3 and all(r[metric] is not None for r in groups[arm]) for arm in (first, second))}
            if not eligible:
                output.append({"first": first, "second": second, "metric": metric, "queries": 0, "point": None})
                continue
            strata = defaultdict(list)
            for case in sorted(eligible):
                strata[tasks[case]].append(case)
            point = mean(mean(r[metric] for r in groups[first]) - mean(r[metric] for r in groups[second]) for groups in eligible.values())
            rng = Random(seed)
            draws = []
            for _ in range(replicates):
                values = []
                for cases in strata.values():
                    for case in rng.choices(cases, k=len(cases)):
                        groups = eligible[case]
                        values.append(mean(r[metric] for r in rng.choices(groups[first], k=3)) -
                                      mean(r[metric] for r in rng.choices(groups[second], k=3)))
                draws.append(mean(values))
            output.append({"first": first, "second": second, "metric": metric, "queries": len(eligible),
                           "point": point, **interval(draws)})
    return output
