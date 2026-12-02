"""Count-based aggregation and reproducible paired cluster bootstraps."""

from collections import defaultdict
from itertools import product
from statistics import mean, median, stdev

import numpy as np

from evaluation.common import fingerprint, metrics

METRICS = {
    "aoe": ("informative_cells_lower", "informative_cells_upper", "fixed_slot_cells_lower",
            "fixed_slot_cells_upper", "rows"),
    "docred": ("relations", "evidence_end_to_end", "evidence_conditional"),
}
PRIMARY = {"aoe": ("informative_cells_lower", "macro"), "docred": ("relations", "micro")}
FILTERS = frozenset({"dataset", "split", "task", "sampling_group", "configuration_id", "provider", "model",
                     "experimental_regime", "length_stratum", "execution_state", "evaluation_status",
                     "repetition", "minimum_length", "maximum_length", "error_category", "protocol"})


def pack(score):
    result = {}
    for key in METRICS[score["dataset"]]:
        if key.endswith(("_lower", "_upper")):
            field, bound = key.rsplit("_", 1)
            part = (score.get(field) or {}).get(bound)
        else:
            part = score.get(key)
        if part is not None:
            result[key] = [part["gold"], part["predicted"], part["credit"]]
    return result


def summarize(counts):
    if not counts:
        return {"macro": None, "micro": metrics(0, 0, 0), "n_counts": 0, "n_scores": 0,
                "median": None, "sd": None, "iqr": None}
    values = [metrics(*row)["f1"] for row in counts if row[0] + row[1]]
    micro = metrics(*(sum(parts) for parts in zip(*counts, strict=True)))
    return {"macro": mean(values) if values else None, "micro": micro, "n_counts": len(counts),
            "n_scores": len(values), "median": median(values) if values else None,
            "sd": stdev(values) if len(values) > 1 else None,
            "iqr": float(np.diff(np.quantile(values, [0.25, 0.75]))[0]) if values else None}


def connected_groups(instances):
    """Build components before filtering, retaining transitive source dependencies."""
    groups = {}
    owners = {}
    parents = {item["key"]: item["key"] for item in instances}

    def leader(node):
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    for item in instances:
        key = item["key"]
        if item["dataset"] != "aoe":
            continue
        identifiers = [("document", document["sha256"]) for document in item["documents"]]
        if item.get("source_group"):
            identifiers.append(("table", item["domain"], item["source_group"]))
        for identifier in identifiers:
            owner = owners.setdefault((item["split"], *identifier), key)
            a, b = sorted((leader(key), leader(owner)))
            parents[b] = a
    for key in sorted(parents):
        groups[key] = leader(key)
    return groups


def matches(row, filters):
    for key, value in filters.items():
        if key == "minimum_length":
            ok = row["estimated_tokens"] is not None and row["estimated_tokens"] >= int(value)
        elif key == "maximum_length":
            ok = row["estimated_tokens"] is not None and row["estimated_tokens"] <= int(value)
        elif key == "error_category":
            ok = value in row.get("error_categories", [])
        else:
            ok = str(row.get(key)) == str(value)
        if not ok:
            return False
    return True


def estimates(groups, mode):
    if mode == "macro":
        amounts = 2 * groups[..., 2]
        return np.divide(amounts, groups[..., 0] + groups[..., 1])
    totals = groups.sum(axis=-2)
    return np.divide(2 * totals[..., 2], totals[..., 0] + totals[..., 1])


def intervals(items, mode, settings, identifier, paired=False):
    """Items are (component, counts [, reference counts]); components receive equal draw probability."""
    grouped = defaultdict(list)
    for group, *counts in items:
        grouped[group].append(counts)
    result = {"groups": len(grouped), "n": len(items), "interval": None, "interval_status": "insufficient_groups"}
    if len(grouped) < settings["minimum_independent_groups"]:
        return result
    keys = sorted(grouped)
    arrays = [np.asarray(grouped[k], dtype=np.float64) for k in keys]
    if mode == "macro":
        # Group sums and observation counts reproduce a macro mean with unequal group sizes.
        arrays = np.array([[estimates(a.swapaxes(0, 1), mode).sum(axis=-1), np.full(a.shape[1], len(a))]
                           for a in arrays]).swapaxes(1, 2)
    else:
        arrays = np.asarray([a.sum(axis=0) for a in arrays])
    seed = int(fingerprint([settings["bootstrap_seed"], identifier])[:16], 16)
    rng = np.random.default_rng(seed)
    selection = rng.integers(len(keys), size=(settings["bootstrap_repetitions"], len(keys)))
    sums = arrays[selection].sum(axis=1)
    values = sums[:, :, 0] / sums[:, :, 1] if mode == "macro" else 2 * sums[:, :, 2] / (sums[:, :, 0] + sums[:, :, 1])
    series = values[:, 0] - values[:, 1] if paired else values[:, 0]
    q = (1 - settings["confidence_level"]) / 2
    low, high = map(float, np.quantile(series, [q, 1 - q]))
    return {**result, "interval": [low, high], "interval_status": "degenerate" if low == high else "available"}


def compute(observations, settings, custom_filters):
    strata = defaultdict(list)
    for row in observations:
        key = tuple(row[k] for k in ("dataset", "split", "provider", "model", "experimental_regime",
                                      "repetition", "protocol"))
        strata[key].append(row)
    results = []
    for stratum, rows in sorted(strata.items()):
        dataset = stratum[0]
        if dataset == "aoe" and stratum[-1] != settings["primary_aoe_protocol"]:
            continue
        metric, mode = PRIMARY[dataset]
        scope_field = "task" if dataset == "aoe" else "sampling_group"
        scopes = [{}] + [{scope_field: value} for value in sorted({r[scope_field] for r in rows if r.get(scope_field)})]
        scopes += custom_filters
        for scope in scopes:
            selected = [r for r in rows if matches(r, scope)]
            methods = defaultdict(dict)
            for row in selected:
                counts = row["metrics"].get(metric)
                if counts and counts[0] + counts[1]:
                    methods[row["configuration_hash"]][row["instance_key"]] = row
            method_ids = sorted(methods)
            common = set.intersection(*(set(m) for m in methods.values())) if methods else set()
            candidates = [(a, None) for a in method_ids] + [(a, b) for a, b in product(method_ids, repeat=2) if a != b]
            for a, b in candidates:
                matched = sorted(common if b is None else methods[a].keys() & methods[b].keys())
                if not matched:
                    continue
                left = [methods[a][i] for i in matched]
                right = [methods[b][i] for i in matched] if b else []
                cohorts = [[r["run_id"] for r in side] for side in (left, right)]
                counts = [[r["metrics"][metric] for r in side] for side in (left, right)]
                totals = [summarize(side) for side in counts]
                point = [t["macro"] if mode == "macro" else t["micro"]["f1"] for t in totals]
                if b:
                    deltas = [metrics(*x)["f1"] - metrics(*y)["f1"] for x, y in zip(*counts, strict=True)]
                    wtl = [sum(d > 1e-12 for d in deltas), sum(abs(d) <= 1e-12 for d in deltas),
                           sum(d < -1e-12 for d in deltas)]
                    sample = list(zip((r["source_component"] for r in left), *counts, strict=True))
                else:
                    wtl = None
                    sample = list(zip((r["source_component"] for r in left), counts[0], strict=True))
                results.append({"stratum": stratum, "scope": scope, "metric": metric, "mode": mode,
                                "condition": a, "reference": b, "cohorts": cohorts, "wins_ties_losses": wtl,
                                "point": point[0] - point[1] if b else point[0],
                                "excluded": [sum(r["configuration_hash"] == method for r in selected) - len(matched)
                                             for method in (a, b) if method],
                                **intervals(sample, mode, settings, cohorts, paired=b is not None)})
    return results
