"""Deterministic AOE table graphs with original values and typed cell categories."""

from collections import Counter, defaultdict
from decimal import Decimal
import re
import unicodedata

from aoe_sampling import OFFICIAL_NUMERIC
from evaluation.alignment import key_value
from evaluation.common import canonical, digest_bytes


ROW_KEYS = {
    "academic_0": ("Cited paper title", "Referencing paper title"),
    "academic_1": ("paper_name", "method"),
    "medical_0": ("source_doc",),
}
VERSION = "aoe-record-graph-v2"
LEGACY_VERSION = "aoe-record-graph-v1"
REPRESENTATIONS = ("raw", "normalized")
NORMALIZATION_VERSION = "aoe-schema-normalization-v2"
ROW_ABSENT = ["ROW_ABSENT"]
CELL_MISSING = ["CELL_MISSING"]
EXPLICIT_NULL = ["EXPLICIT_NULL"]
NUMBER = re.compile(r"([+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d{1,3})?)\s*(%|ms|s|kg|mg|g)?")
METRIC = re.compile(r"(?<!\w)(?:m?iou|lou|f1(?:[- ]score)?|p@1|accuracy|precision|recall|auc|mae)(?!\w)", re.IGNORECASE)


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


def scalar_value(value, query):
    text = normal_text(value)
    label, separator, scalar = text.partition(":")
    if not separator:
        scalar = text
    else:
        label = label.rstrip(" \u2191\u2193")
        metric = next((match for match in METRIC.finditer(label) if match.end() == len(label)), None)
        query = normal_text(query).casefold()
        qualifier = label[:metric.start()].strip().casefold() if metric else ""
        names = {match[0].casefold().replace("lou", "iou") for match in METRIC.finditer(query)}
        if (metric is None or metric[0].casefold() not in names
                or (qualifier and not re.search(rf"(?<!\w){re.escape(qualifier)}(?!\w)", query))):
            return text
        scalar = scalar.strip()
    match = NUMBER.fullmatch(scalar)
    if match is None:
        return text
    number = Decimal(match[1])
    unit = match[2] or ""
    if number.is_zero():
        return "0" + unit
    if abs(number.adjusted()) >= 50:
        return scalar
    # Keep a canonical decimal string and the exact declared unit.
    digits = format(number, "f")
    if "." in digits:
        digits = digits.rstrip("0").rstrip(".")
    return digits + unit


def normalize_prediction(prediction, task_name, *, query=""):
    keys, numeric_columns = ROW_KEYS[task_name], OFFICIAL_NUMERIC[task_name]
    rows = []
    for row in prediction["rows"]:
        result = dict(row)
        for column, value in row.items():
            if column in keys and isinstance(value, str):
                result[column] = key_value(value, column, {})
            if column in numeric_columns and isinstance(value, (str, int, float)) and not isinstance(value, bool):
                result[column] = scalar_value(str(value), query)
        rows.append(result)
    return {"rows": rows}


def cell_value(value, *, numeric=False, raw=False):
    if value is None:
        return EXPLICIT_NULL
    if isinstance(value, str):
        text = value if raw else normal_text(value)
        if not text:
            return CELL_MISSING
        match = NUMBER.fullmatch(text) if numeric else None
        if match:
            return ["number", decimal_value(match[1]), match[2] or ""]
        return ["text", text]
    if isinstance(value, bool):
        return ["boolean", value]
    if isinstance(value, (int, float)):
        return ["number", str(value) if raw else decimal_value(value), ""]
    if isinstance(value, list):
        return ["list", [cell_value(item, numeric=numeric, raw=raw) for item in value]]
    return ["INVALID_VALUE", value]


def graph_version(representation):
    if representation == "legacy":
        return LEGACY_VERSION
    if representation == "normalized":
        return f"{VERSION}/{representation}/{NORMALIZATION_VERSION}"
    return f"{VERSION}/{representation}"


def table_to_graph(prediction, task_name, columns, *, representation="legacy", query=""):
    columns = list(columns)
    keys = ROW_KEYS[task_name]
    if representation not in (*REPRESENTATIONS, "legacy"):
        raise ValueError(f"unknown graph representation: {representation}")
    raw = representation == "raw"
    if representation == "normalized":
        prediction = normalize_prediction(prediction, task_name, query=query)
    if not set(keys).issubset(columns):
        raise ValueError(f"missing configured identity columns for {task_name}")
    groups = defaultdict(list)
    rows = []
    for row in prediction["rows"]:
        values = {column: cell_value(row[column], numeric=not raw and column in OFFICIAL_NUMERIC[task_name], raw=raw)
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
    version = graph_version(representation)
    signature = digest_bytes(canonical([version, task_name, sorted(columns), records]))
    return {"version": version, "representation": representation, "task": task_name, "columns": columns, "signature": signature,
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
