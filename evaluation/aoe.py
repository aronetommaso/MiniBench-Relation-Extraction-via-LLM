"""AOE row recovery, cell comparison and alignment sensitivity."""

from collections import Counter
from itertools import product
from pathlib import PurePosixPath

from aoe_sampling import OFFICIAL_NUMERIC, OFFICIAL_TARGETS

from .alignment import align_rows, assignment
from .cells import column_policy, compare, compare_official, missing_kind, official_numeric, official_text
from .common import fingerprint, metric_bounds, metrics


DETERMINISTIC = "full-schema-deterministic-v1"
HYBRID = "full-schema-calibrated-v1"
COMPATIBLE = "aoe-compatible-exact-v1"
PROTOCOLS = (DETERMINISTIC, HYBRID, COMPATIBLE)
EXPLANATIONS = {
    "correct_cell": "The values match under the recorded comparison rule.",
    "numeric_equal": "The comparable scalars agree within the configured tolerance.",
    "exact_numeric_literal": "The literal values match without interpreting the non-scalar expression.",
    "wrong_numeric_value": "The comparable scalars differ beyond the configured tolerance.",
    "non_comparable_numeric": "The values could not both be parsed as supported scalars.",
    "incompatible_unit": "The units differ and there is no configured conversion.",
    "correct_missing": "Both values have the same missing-value category.",
    "wrong_missing_kind": "The values have different missing-value categories.",
    "missing_cell": "The predicted value is missing and the gold value is informative.",
    "extra_cell": "The prediction is informative and the gold value has a missing-value category.",
    "missing_row": "The gold row has no admissible prediction.",
    "extra_row": "The predicted row has no admissible gold row.",
    "duplicate_row": "This predicted row repeats an earlier raw row.",
    "semantic_unresolved": "The semantic decision is pending or unavailable.",
}


def official_alignment(gold, pred, columns):
    keys = [[tuple(official_text(row[name]) for name in columns) for row in rows] for rows in (gold, pred)]
    if any(len(side) != len(set(side)) or any(not all(key) for key in side) for side in keys):
        raise ValueError("official exact profile requires complete, unique keys on both sides")
    right = {key: i for i, key in enumerate(keys[1])}
    left = set(keys[0])
    groups = [{"gold": [g], "predicted": [right[key]], "strategy": "official_exact_key", "similarity": 1.0}
              for g, key in enumerate(keys[0]) if key in right]
    return (groups, [i for i, key in enumerate(keys[0]) if key not in right],
            [i for i, key in enumerate(keys[1]) if key not in left], {}, *keys, *keys)


def group_objective(group, edges, metric):
    units = {edge: item[metric] for edge, item in edges.items()}
    if any(value is None for value in units.values()):
        status = "unavailable" if any(item.get("judge_status") == "error" for item in edges.values()) else "pending_semantic"
        return {"status": status, "lower_units": None, "upper_units": None, "lower_edges": None, "upper_edges": None}
    try:
        lower, low_pairs = assignment(len(group["gold"]), len(group["predicted"]), units)
        upper, high_pairs = assignment(len(group["gold"]), len(group["predicted"]), units, maximize=True)
        expected = min(len(group["gold"]), len(group["predicted"]))
        if len(low_pairs) != expected or len(high_pairs) != expected or lower > upper:
            raise ValueError("invalid full-cardinality assignment")
    except (ArithmeticError, ValueError, RuntimeError) as error:
        return {"status": "unavailable", "error": str(error), "lower_units": None, "upper_units": None,
                "lower_edges": None, "upper_edges": None}
    return {"status": "exact", "lower_units": lower, "upper_units": upper,
            "lower_edges": [edges[pair]["edge_id"] for pair in low_pairs],
            "upper_edges": [edges[pair]["edge_id"] for pair in high_pairs]}


def evaluate(record, prediction, scope, config, protocol, judge=None):
    task = record["task"]
    key_columns = record["key_columns"]
    schema = {column["name"]: column for column in record["table_schema"]["columns"]}
    targets = (list(OFFICIAL_TARGETS.get(task, [])) if protocol == COMPATIBLE else [name for name in schema if name not in key_columns])
    gold, pred = record["answers"], prediction["rows"]
    policies = {name: column_policy(config, task, col) for name, col in schema.items()}
    numeric = set(OFFICIAL_NUMERIC.get(task, []))
    if protocol == COMPATIBLE:
        try:
            if not targets or set(targets) - schema.keys():
                raise ValueError("no official targets available for this schema")
            for row in gold + pred:
                for name in targets:
                    (official_numeric if name in numeric else official_text)(row[name])
            matching = official_alignment(gold, pred, key_columns)
        except ValueError as error:
            return {"evaluation_status": "not_applicable", "reason": str(error), "target_columns": targets}, [], []
    else:
        def absent(value, name):
            return missing_kind(value, policies[name][0]) is not None

        filenames = [PurePosixPath(doc["source_path"]).name for doc in record["documents"]]
        matching = align_rows(gold, pred, key_columns, absent, filenames)
    groups, unmatched_g, unmatched_p, duplicates, gold_raw, pred_raw, gold_keys, pred_keys = matching
    alignment, cells, objectives = [], [], []

    def cell_record(g, p, name, group_id, edge_id, result):
        item = {"cell_id": fingerprint([scope, "cell", g, p, name]), "assessment_id": scope, "group_id": group_id,
                "edge_id": edge_id, "gold_row_index": g, "predicted_row_index": p, "column": name,
                "gold_value": None if g is None else gold[g][name], "predicted_value": None if p is None else pred[p][name],
                "gold_present": g is not None, "prediction_present": p is not None, **result}
        item["status"] = ("evaluation_error" if item.get("judge_status") == "error" else
                          "evaluation_pending" if item.get("judge_status") == "pending" else "scored")
        if not item.get("explanation"):
            item["explanation"] = EXPLANATIONS.get(item["classification"], "The values differ under the recorded comparison rule.")
        cells.append(item)
        return item

    for group in groups:
        gs, ps = group["gold"], group["predicted"]
        group_id = fingerprint([scope, "alignment", gs, ps])
        edges = {}
        for gi, pi in product(range(len(gs)), range(len(ps))):
            g, p = gs[gi], ps[pi]
            edge_id = fingerprint([group_id, g, p])
            details = []
            for name in targets:
                if protocol == COMPATIBLE:
                    result = compare_official(gold[g][name], pred[p][name], numeric=name in numeric)
                else:
                    result = compare(gold[g][name], pred[p][name], policies[name], semantic=protocol == HYBRID)
                if result.get("judge_eligible"):
                    context = {"task": task, "query": record["query"], "column": name, "description": schema[name]["about"],
                               "gold": gold[g][name], "prediction": pred[p][name]}
                    decision = judge.compare(context) if judge else {"status": "pending", "judge_id": None}
                    result.update(judge_status=decision["status"], judge_id=decision["judge_id"])
                    if decision["status"] == "completed":
                        response = decision["response"]
                        units = int(2 * response["score"])
                        result.update(method="semantic_judge", classification=response["verdict"], explanation=response["explanation"],
                                      informative_units=units, fixed_units=units)
                    else:
                        result.update(classification="semantic_unresolved", explanation=decision.get("error"))
                details.append(cell_record(g, p, name, group_id, edge_id, result))
            edge = {"edge_id": edge_id, "gold_row_index": g, "predicted_row_index": p,
                    "cell_ids": [item["cell_id"] for item in details]}
            for metric in ("informative_units", "fixed_units"):
                scores = [item[metric] for item in details]
                edge[metric] = None if any(score is None for score in scores) else sum(scores)
            judge_states = {item.get("judge_status") for item in details}
            edge["judge_status"] = "error" if "error" in judge_states else "pending" if "pending" in judge_states else None
            edges[gi, pi] = edge
        bounds = {metric: group_objective(group, edges, metric) for metric in ("informative_units", "fixed_units")
                  if protocol != COMPATIBLE or metric == "fixed_units"}
        objectives.append(bounds)
        alignment.append({**group, "group_id": group_id, "assessment_id": scope, "status": "ambiguous" if len(edges) > 1 else "aligned",
                          "cardinality": min(len(gs), len(ps)), "key_columns": key_columns,
                          "gold_keys_raw": [gold_raw[i] for i in gs], "predicted_keys_raw": [pred_raw[i] for i in ps],
                          "gold_keys_normalized": [gold_keys[i] for i in gs], "predicted_keys_normalized": [pred_keys[i] for i in ps],
                          "edges": list(edges.values()), "objectives": bounds})

    for side, indices, raw_keys, normalized in (("gold", unmatched_g, gold_raw, gold_keys),
                                               ("predicted", [*unmatched_p, *duplicates], pred_raw, pred_keys)):
        for i in indices:
            g, p = (i, None) if side == "gold" else (None, i)
            label = "missing_row" if g is not None else "duplicate_row" if p in duplicates else "extra_row"
            group_id = fingerprint([scope, "alignment", g, p])
            ids = []
            for name in targets:
                result = {"classification": label, "method": "unmatched_row", "informative_units": 0 if protocol != COMPATIBLE else None,
                          "fixed_units": 0, "normalized_gold": None, "normalized_prediction": None}
                for row_index, rows, prefix in ((g, gold, "gold"), (p, pred, "predicted")):
                    result[f"{prefix}_missing_kind"] = None if row_index is None else missing_kind(rows[row_index][name], policies[name][0])
                ids.append(cell_record(g, p, name, group_id, None, result)["cell_id"])
            alignment.append({"group_id": group_id, "assessment_id": scope, "status": label, "cardinality": 0,
                              "gold": [] if g is None else [g], "predicted": [] if p is None else [p],
                              "key_columns": key_columns, "raw_key": raw_keys[i], "normalized_key": normalized[i],
                              "reason": "duplicate_prediction" if p in duplicates else "missing_key" if raw_keys[i] is None else "no_admissible_match",
                              "duplicate_of_predicted_row_index": duplicates.get(p), "cell_ids": ids})

    def total(metric, g, p):
        bounds = [obj[metric] for obj in objectives]
        states = {b["status"] for b in bounds}
        if "unavailable" in states or "pending_semantic" in states:
            status = "unavailable" if "unavailable" in states else "pending_semantic"
            return metric_bounds(g, p, None, None, status)
        return metric_bounds(g, p, sum(b["lower_units"] for b in bounds), sum(b["upper_units"] for b in bounds))

    width = len(targets)
    fixed = total("fixed_units", len(gold) * width, len(pred) * width)
    informative = None
    missing = None
    if protocol != COMPATIBLE:
        missing = [Counter(missing_kind(row[col], policies[col][0]) or "informative" for row in rows for col in targets)
                   for rows in (gold, pred)]
        informative = total("informative_units", missing[0]["informative"], missing[1]["informative"])
    status = {"exact": "scored", "pending_semantic": "evaluation_pending", "unavailable": "evaluation_error"}[fixed["status"]]
    matches = sum(min(len(item["gold"]), len(item["predicted"])) for item in groups)
    return {"evaluation_status": status, "rows": metrics(len(gold), len(pred), matches), "target_columns": targets,
            "informative_cells": informative, "fixed_slot_cells": fixed, "missing_categories": missing,
            "ambiguous_groups": sum(item["status"] == "ambiguous" for item in alignment),
            "duplicate_predictions": len(duplicates)}, alignment, cells
