"""Apply the existing deterministic AOE protocol and score error-ranking signals."""

from itertools import groupby
from statistics import mean

from evaluation.aoe import DETERMINISTIC, evaluate

from .table_graph import table_to_graph


def evaluate_prediction(record, prediction, analysis, scope, config, *, representation="legacy"):
    metrics, alignment, cells = evaluate(record, prediction or {"rows": []}, scope, config, DETERMINISTIC)
    columns = [column["name"] for column in record["table_schema"]["columns"]]
    annotation = {(cell["record_id"], cell["column"]): cell for cell in analysis["cells"]}
    groups = {group["group_id"]: group for group in alignment}
    examples = []
    for cell in cells:
        predicted_index, gold_index = cell["predicted_row_index"], cell["gold_row_index"]
        if groups[cell["group_id"]]["status"] == "ambiguous":
            continue
        if predicted_index is None:
            row = record["answers"][gold_index]
            category = "omitted_row"
        else:
            row = prediction["rows"][predicted_index]
            category = "missing_cell" if cell["classification"] == "missing_cell" else "produced_cell"
        graph = table_to_graph({"rows": [row]}, record["task"], columns, representation=representation, query=record["query"])
        key = next(iter(graph["records"]))
        UQ = annotation.get((key, cell["column"]))
        examples.append({"category": category, "error": cell["fixed_units"] != 2, "classified_as": cell["classification"],
                         "instance_id": record["record_id"], "column": cell["column"],
                         "u_tot": UQ["u_tot"] if UQ else None, "u_gen": UQ["u_gen"] if UQ else None,
                         "u_exploration": UQ["u_exploration"] if UQ else None})
    return {"protocol": DETERMINISTIC, "format_valid": prediction is not None,
            "metrics": metrics, "alignment": alignment, "cells": cells, "error_examples": examples}


def rank_metrics(examples, score, *, include_curve=True):
    available = [row for row in examples if row[score] is not None]
    positive = sum(row["error"] for row in available)
    negative = len(available) - positive
    tp = fp = 0
    roc = average_precision = 0.0
    for _, tie in groupby(sorted(available, key=lambda row: -row[score]), key=lambda row: row[score]):
        values = list(tie)
        gained = sum(row["error"] for row in values)
        errors_before = tp
        tp += gained
        correct = len(values) - gained
        fp += correct
        roc += correct * (errors_before + gained / 2)
        if positive:
            average_precision += (gained / positive) * tp / (tp + fp)

    errors = size = 0
    risk_curve = []
    area = previous = 0.0
    for _, tie in groupby(sorted(available, key=lambda row: row[score]), key=lambda row: row[score]):
        values = list(tie)
        errors += sum(row["error"] for row in values)
        size += len(values)
        coverage, risk = size / len(available), errors / size
        area += risk * (coverage - previous)
        previous = coverage
        if include_curve:
            risk_curve.append({"coverage": coverage, "risk": risk})
    return {"eligible": len(available), "total": len(examples), "errors": positive, "correct": negative,
            "auroc": roc / (positive * negative) if positive and negative else None,
            "auprc": average_precision if positive and negative else None,
            "aurc": area if available else None, "risk_coverage": risk_curve}


def summarize(evaluations):
    row_f1 = [evaluation["metrics"]["rows"]["f1"] for evaluation in evaluations]
    cell_f1 = [evaluation["metrics"]["fixed_slot_cells"]["lower"]["f1"] for evaluation in evaluations]
    examples = [row for evaluation in evaluations for row in evaluation["error_examples"]]
    categories = ("produced_cell", "missing_cell", "omitted_row")
    return {"macro_row_f1": mean(value for value in row_f1 if value is not None) if any(v is not None for v in row_f1) else None,
            "macro_cell_f1": mean(value for value in cell_f1 if value is not None) if any(v is not None for v in cell_f1) else None,
            "format_valid_rate": mean(evaluation["format_valid"] for evaluation in evaluations),
            "error_detection": {category: {signal: rank_metrics([row for row in examples if row["category"] == category], signal)
                                           for signal in ("u_tot", "u_gen", "u_exploration")}
                                for category in categories}}
