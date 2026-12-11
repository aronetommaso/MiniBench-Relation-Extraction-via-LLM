"""Versioned AOE study protocols, separate from the archived evaluator."""

from collections import defaultdict
from decimal import Decimal
from itertools import product
from pathlib import PurePosixPath
import re
import unicodedata

from ..alignment import assignment
from ..cells import column_policy, compare, finite_decimal, missing_kind, numerical
from ..common import fingerprint, metrics

BASE = "full-schema-deterministic-v1"
NORMALIZED = "full-schema-normalized-v1"
CELL = "full-schema-cell-judge-v1"
ROW_CELL = "full-schema-row-cell-judge-v1"
PROTOCOLS = (BASE, NORMALIZED, CELL, ROW_CELL)
SCALE = 100
RATE_NAMES = r"accuracy|error rate|f1(?: score)?|precision|recall|auc|iou|exact match"
VALUE = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
RATE = re.compile(rf"(?:(?P<prefix>{RATE_NAMES})\s*[:=]\s*)?(?P<number>{VALUE})\s*(?P<percent>%)?(?:\s+(?P<suffix>{RATE_NAMES}))?", re.I)


def rate(value):
    """Recognize only a complete labeled scalar, never select from free text."""
    if not isinstance(value, str) or not (parsed := RATE.fullmatch(value.strip())):
        return None
    metric = parsed["prefix"] or parsed["suffix"]
    if not metric or (parsed["prefix"] and parsed["suffix"]):
        return None
    try:
        number = finite_decimal(parsed["number"])
    except (ValueError, ArithmeticError):
        return None
    if parsed["percent"]:
        number *= Decimal("0.01")
    elif not 0 <= number <= 1:
        return None
    if not 0 <= number <= 1:
        return None
    return metric.casefold().replace("f1 score", "f1"), str(number)


def normalize_comparison(gold, pred, policy, task, name):
    result = compare(gold, pred, policy, semantic=True)
    label = result["classification"]
    if result["gold_missing_kind"] or result["predicted_missing_kind"]:
        return result
    if task == "academic_1" and name == "result":
        left, right = rate(gold), rate(pred)
        if left and right:
            _, _, equal, _ = numerical(left[1], right[1], policy[1])
            equal = equal and left[0] == right[0]
            return {**result, "classification": "normalized_labeled_rate" if equal else "different_labeled_rate",
                    "method": "labeled_rate", "normalized_gold": left, "normalized_prediction": right,
                    "informative_units": 2 * equal, "fixed_units": 2 * equal}
    if policy[1]["kind"] == "numeric":
        result["judge_eligible"] = label in {"non_comparable_numeric", "incompatible_unit"}
    elif policy[1]["kind"] == "semantic" and isinstance(gold, list) and isinstance(pred, list):
        result["judge_eligible"] = gold != pred and bool(gold) and bool(pred)
    elif policy[1]["kind"] == "semantic" and result["judge_eligible"]:
        # Typography-only normalization on free text. Exact categorical columns keep their policy.
        def typography(text):
            return " ".join(unicodedata.normalize("NFC", text).translate(
                str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "\u00ad": ""})).split())

        a, b = typography(gold), typography(pred)
        if a == b:
            result.update(classification="normalized_typography", method="typography", normalized_gold=a,
                          normalized_prediction=b, informative_units=2, fixed_units=2, judge_eligible=False)
    return result


class Table:
    def __init__(self, record, prediction, groups, config):
        self.record = record
        self.gold, self.pred = record["answers"], prediction["rows"]
        self.keys = record["key_columns"]
        self.schema = {col["name"]: col for col in record["table_schema"]["columns"]}
        self.targets = [name for name in self.schema if name not in self.keys]
        self.policies = {name: column_policy(config, record["task"], col) for name, col in self.schema.items()}
        self.groups = groups
        self.documents = {PurePosixPath(d["source_path"]).name for d in record["documents"]}
        self.context = {"task": record["task"], "query": record["query"]}
        self.analyses = {}

    def pair_keys(self, g, p):
        return [{name: row[name] for name in self.keys} for row in (self.gold[g], self.pred[p])]

    def row_requests(self):
        left = [group for group in self.groups if group["status"] == "missing_row" and group["raw_key"] is not None]
        right = [group for group in self.groups if group["status"] == "extra_row" and group["raw_key"] is not None]
        for a, b in product(left, right):
            g, p = a["gold"][0], b["predicted"][0]
            if any(name == "source_doc" and x != y and x in self.documents and y in self.documents
                   for name, x, y in zip(self.keys, a["raw_key"], b["raw_key"], strict=True)):
                continue
            gold, pred = self.pair_keys(g, p)
            yield (g, p), {"kind": "row", **self.context, "keys": [self.schema[k] for k in self.keys],
                           "gold": gold, "prediction": pred}

    def fixed_graphs(self):
        for group in self.groups:
            if "edges" in group:
                yield group["strategy"], [(e["gold_row_index"], e["predicted_row_index"]) for e in group["edges"]]

    def cell(self, g, p, name):
        key = (g, p, name)
        if key not in self.analyses:
            gold, pred = self.gold[g][name], self.pred[p][name]
            rule = self.policies[name][1]
            result = normalize_comparison(gold, pred, self.policies[name], self.record["task"], name)
            request = None
            if result["judge_eligible"]:
                request = {"kind": "cell", **self.context, "column": self.schema[name],
                           "keys": self.pair_keys(g, p), "gold": gold, "prediction": pred,
                           "numeric_rule": rule if rule["kind"] == "numeric" else None}
            self.analyses[key] = result, request
        return self.analyses[key]

    def cell_requests(self, pairs):
        for g, p in pairs:
            for name in self.targets:
                _, context = self.cell(g, p, name)
                if context:
                    yield context


def components(pairs):
    """Partition a sparse alignment graph without filling absent edges."""
    by_node = defaultdict(list)
    for edge in sorted(pairs):
        g, p = edge
        by_node[(0, g)].append(edge)
        by_node[(1, p)].append(edge)
    seen = set()
    for start in sorted(by_node):
        if start in seen:
            continue
        queue, edges = [start], set()
        seen.add(start)
        for node in queue:
            for g, p in by_node[node]:
                edges.add((g, p))
                other = (1, p) if node[0] == 0 else (0, g)
                if other not in seen:
                    queue.append(other)
                    seen.add(other)
        yield sorted(edges)


def optimum(pairs, weights, maximize=False):
    left = {g: i for i, g in enumerate(sorted({g for g, _ in pairs}))}
    right = {p: i for i, p in enumerate(sorted({p for _, p in pairs}))}
    original = {(left[g], right[p]): (g, p) for g, p in pairs}
    total, selected = assignment(len(left), len(right), {k: weights[v] for k, v in original.items()}, maximize=maximize)
    return total, [original[k] for k in selected]


def evaluate(table, protocol, lookup, scope):
    semantic = protocol in (CELL, ROW_CELL)
    graphs = list(table.fixed_graphs())
    row_decisions, unresolved_graphs = [], []
    if protocol == ROW_CELL:
        graph = {}
        for pair, context in table.row_requests():
            decision = lookup(context)
            verdict = decision.get("verdict") if decision else None
            row_decisions.append({"gold_row_index": pair[0], "predicted_row_index": pair[1],
                                  "request_id": fingerprint(context), "state": verdict or "pending"})
            if verdict != "different":
                graph[pair] = verdict
        for component in components(graph):
            accepted = [pair for pair in component if graph[pair] == "same"]
            if len(accepted) != len(component):
                unresolved_graphs.append(component)
            if accepted:
                graphs.extend(("semantic_key", part) for part in components(accepted))

    result = {"credit_scale": SCALE, "columns": {}, "row_decisions": row_decisions, "groups": [], "cells": [],
              "unresolved_row_components": unresolved_graphs, "unmatched": {}}
    totals = {"informative": [0, 0], "fixed": [0, 0]}
    selected = {metric: [[], []] for metric in totals}
    cardinality = 0
    matched_nodes = [set(), set()]
    pending_cells = set()
    for strategy, pairs in graphs:
        group = {"group_id": fingerprint([scope, strategy, pairs]), "strategy": strategy,
                 "edges": [], "ambiguous": False, "bounds": {}}
        records = {}
        for g, p in pairs:
            for name in table.targets:
                comparison, context = table.cell(g, p, name)
                request_id = fingerprint(context) if semantic and context else None
                decision = lookup(context) if request_id else None
                units = {"informative": (comparison["informative_units"] or 0) * (SCALE // 2),
                         "fixed": (comparison["fixed_units"] or 0) * (SCALE // 2)}
                state = comparison["classification"]
                if request_id:
                    state = decision["verdict"] if decision else "pending"
                    credit = decision["credit"] if decision else None
                    units = dict.fromkeys(units, credit)
                    if credit is None:
                        pending_cells.add(request_id)
                record = {"cell_id": fingerprint([scope, g, p, name]), "gold_row_index": g, "predicted_row_index": p,
                          "column": name, "gold": table.gold[g][name], "prediction": table.pred[p][name],
                          "rule": comparison["method"], "state": state, "units": units, "request_id": request_id,
                          "gold_missing_kind": comparison["gold_missing_kind"],
                          "predicted_missing_kind": comparison["predicted_missing_kind"],
                          "normalized_gold": comparison["normalized_gold"],
                          "normalized_prediction": comparison["normalized_prediction"]}
                records[g, p, name] = record
                result["cells"].append(record)
            group["edges"].append({"gold_row_index": g, "predicted_row_index": p,
                                   "cell_ids": [records[g, p, name]["cell_id"] for name in table.targets]})
        _, witness = optimum(pairs, dict.fromkeys(pairs, 0))
        cardinality += len(witness)
        group["cardinality"] = len(witness)
        group["ambiguous"] = len(pairs) > len(witness)
        for g, p in witness:
            matched_nodes[0].add(g)
            matched_nodes[1].add(p)
        for metric in totals:
            scores = {pair: [records[*pair, name]["units"][metric] for name in table.targets] for pair in pairs}
            if any(None in values for values in scores.values()):
                group["bounds"][metric] = {"status": "pending", "lower": None, "upper": None}
                continue
            weights = {pair: sum(values) for pair, values in scores.items()}
            bounds = group["bounds"][metric] = {"status": "exact"}
            for i, bound in enumerate(("lower", "upper")):
                credit, matched = optimum(pairs, weights, maximize=i == 1)
                totals[metric][i] += credit
                selected[metric][i].extend(records[*pair, name] for pair in matched for name in table.targets)
                bounds[bound] = {"units": credit, "edges": matched}
        result["groups"].append(group)
    result["unmatched"] = {"gold_witness": sorted(set(range(len(table.gold))) - matched_nodes[0]),
                           "prediction_witness": sorted(set(range(len(table.pred))) - matched_nodes[1]),
                           "duplicate_predictions": {str(g["predicted"][0]): g["duplicate_of_predicted_row_index"]
                                                     for g in table.groups if g["status"] == "duplicate_row"}}
    result["rows"] = None if unresolved_graphs else metrics(len(table.gold), len(table.pred), cardinality)
    resolved = not pending_cells and not unresolved_graphs
    result.update(status="scored" if resolved else "pending_semantic", pending_cells=sorted(pending_cells),
                  ambiguous_groups=sum(group["ambiguous"] for group in result["groups"]))
    for name in table.targets:
        markers = table.policies[name][0]
        counts = {"informative": [sum(missing_kind(row[name], markers) is None for row in rows)
                                  for rows in (table.gold, table.pred)],
                  "fixed": [len(table.gold), len(table.pred)]}
        result["columns"][name] = {
            metric: {"gold": g, "predicted": p, **{
                bound: metrics(g, p, sum(item["units"][metric] for item in selected[metric][i]
                                         if item["column"] == name) / SCALE) if resolved else None
                for i, bound in enumerate(("lower", "upper"))}}
            for metric, (g, p) in counts.items()}
    for metric, amounts in totals.items():
        g, p = [sum(column[metric][side] for column in result["columns"].values())
                for side in ("gold", "predicted")]
        values = [metrics(g, p, amount / SCALE) if resolved else None for amount in amounts]
        result[metric] = {"gold": g, "predicted": p, "lower": values[0], "upper": values[1],
                          "alignment_sensitivity": values[1]["f1"] - values[0]["f1"] if resolved and g + p else None,
                          "status": "exact" if resolved else "pending"}
    return result
