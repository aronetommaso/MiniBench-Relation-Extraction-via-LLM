"""Deterministic AOE table graphs with original values and typed cell categories."""

from collections import Counter, defaultdict
from decimal import Decimal
import re
import unicodedata

from evaluation.common import canonical, digest_bytes


ROW_KEYS = {
    "academic_0": ("Cited paper title", "Referencing paper title"),
    "academic_1": ("paper_name", "method"),
    "medical_0": ("source_doc",),
}
VERSION = "aoe-record-graph-v1"
ROW_ABSENT = ["ROW_ABSENT"]
CELL_MISSING = ["CELL_MISSING"]
EXPLICIT_NULL = ["EXPLICIT_NULL"]
NUMBER = re.compile(r"([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d{1,3})?)\s*(%|ms|s|kg|mg|g)?")


def sort_key(value):
    return canonical(value)


def normal_text(value):
    return " ".join(unicodedata.normalize("NFC", value).split())


def decimal_value(value):
    number = Decimal(str(value))
    sign, digits, exponent = number.as_tuple()
    if not any(digits):
        return "0"
    while digits[-1] == 0:
        digits = digits[:-1]
        exponent += 1
    return ("-" if sign else "") + "".join(map(str, digits)) + f"e{exponent}"


def cell_value(value, *, numeric=False):
    if value is None:
        return EXPLICIT_NULL
    if isinstance(value, str):
        text = normal_text(value)
        if not text:
            return CELL_MISSING
        match = NUMBER.fullmatch(text) if numeric else None
        if match:
            return ["number", decimal_value(match[1]), match[2] or ""]
        return ["text", text]
    if isinstance(value, bool):
        return ["boolean", value]
    if isinstance(value, (int, float)):
        return ["number", decimal_value(value), ""]
    if isinstance(value, list):
        return ["list", [cell_value(item, numeric=numeric) for item in value]]
    return ["INVALID_VALUE", value]


def table_to_graph(prediction, task_name, columns):
    columns = list(columns)
    keys = ROW_KEYS[task_name]
    if not set(keys).issubset(columns):
        raise ValueError(f"missing configured identity columns for {task_name}")
    groups = defaultdict(list)
    rows = []
    for row in prediction["rows"]:
        values = {column: cell_value(row[column], numeric=task_name == "academic_1" and column == "result")
                  if column in row else CELL_MISSING for column in columns}
        key = [[column, values[column]] for column in keys]
        incomplete = any(value[0] in {"CELL_MISSING", "EXPLICIT_NULL", "INVALID_VALUE"} for _, value in key)
        if incomplete:
            key = [["unresolved_row", digest_bytes(canonical(values))]]
        record = digest_bytes(canonical(key))
        normalized = {"record": record, "key": key, "cells": values, "incomplete_key": incomplete}
        groups[record].append(normalized)
        rows.append(row)

    nodes, edges = {}, {}
    records = {}
    for record, variants in sorted(groups.items()):
        distinct = {canonical(item["cells"]) for item in variants}
        records[record] = {"key": variants[0]["key"], "incomplete_key": variants[0]["incomplete_key"],
                           "ambiguous_key": len(distinct) > 1, "rows": sorted((item["cells"] for item in variants), key=sort_key)}
        nodes[record] = {"kind": "record", "key": variants[0]["key"]}
        for cells in records[record]["rows"]:
            source = record
            if len(distinct) > 1:
                source = digest_bytes(canonical([record, cells]))
                nodes[source] = {"kind": "record_variant", "record": record}
                edge = [record, "has_variant", source]
                edges[digest_bytes(canonical(edge))] = edge
            for column, value in cells.items():
                kind = "entity" if column in keys and value[0] == "text" else "value"
                target = digest_bytes(canonical([kind, value]))
                nodes[target] = {"kind": kind, "value": value}
                edge = [source, column, target]
                edges[digest_bytes(canonical(edge))] = edge
    signature = digest_bytes(canonical([VERSION, task_name, sorted(columns), records]))
    return {"version": VERSION, "task": task_name, "columns": columns, "signature": signature,
            "records": records, "nodes": nodes, "edges": edges, "original_rows": rows}


def graph_to_table(graph):
    return {"rows": graph["original_rows"]}


def project_cell(record, column):
    if record is None:
        return ROW_ABSENT
    values = [row[column] for row in record["rows"]]
    if len(values) == 1:
        return values[0]
    counts = Counter(canonical(value) for value in values)
    lookup = {canonical(value): value for value in values}
    return ["ROW_MULTIPLICITY", [[lookup[value], counts[value]] for value in sorted(counts)]]
