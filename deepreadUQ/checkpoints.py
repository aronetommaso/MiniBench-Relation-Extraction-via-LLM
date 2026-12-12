"""Evidence-only candidates and conditional uncertainty from finalizations of one state."""

from collections import Counter
from math import log2
import re

from evaluation.common import canonical
from .table_graph import ROW_KEYS, project_cell, table_to_graph
from .uncertainty import entropy


def header(text):
    return " ".join(text.strip().strip("*`").replace("_", " ").casefold().split())


def table_rows(text):
    """Read pipe tables whose separator and rows are completely observed."""
    names, previous = (), ()
    for line in text.splitlines():
        if "|" not in line:
            names, previous = (), ()
            continue
        row = tuple(part.strip().replace(r"\|", "|") for part in re.split(r"(?<!\\)\|", line.strip().strip("|")))
        if row and all(re.fullmatch(r":?-{3,}:?", cell) for cell in row):
            names = tuple(header(cell) for cell in previous) if len(previous) == len(row) else ()
            if len(set(names)) != len(names):
                names = ()
        elif names and len(row) == len(names):
            yield dict(zip(names, row, strict=True))
        else:
            names = ()
        previous = row


def observed_candidates(texts, sources, task_name, columns, query):
    """Use observed table rows and source names, never expected answers or generated facts."""
    identity = ROW_KEYS[task_name]
    result = {}
    for (doc, section, paragraph), text in sorted(texts.items()):
        source = sources.get(doc)
        for row in table_rows(text):
            key = {name: row.get(header(name), "").strip("*`") for name in identity}
            if source and "paper_name" in key and header("paper_name") not in row:
                key["paper_name"] = source.removesuffix(".md")
            if source and "source_doc" in key and header("source_doc") not in row:
                key["source_doc"] = source
            if not all(key.values()) or any(value in {"-", "\u2014", "N/A"} for value in key.values()):
                continue
            graph = table_to_graph({"rows": [key]}, task_name, columns, query=query, representation="normalized")
            record_id, record = next(iter(graph["records"].items()))
            if record["incomplete_key"]:
                continue
            candidate = result.setdefault(record_id, {"record_id": record_id, "record_key": record["key"], "evidence": []})
            ref = [doc, section, paragraph]
            if ref not in candidate["evidence"]:
                candidate["evidence"].append(ref)
    return list(result.values())


def conditional_scores(values):
    counts = Counter(map(canonical, values))
    support = sum(counts.values())
    if support < 2:
        return {"entropy_bits": None, "entropy": None, "rarity": None}
    probabilities = [n / support for n in counts.values()]
    bits = entropy(probabilities)
    return {"entropy_bits": bits, "entropy": bits / log2(support), "rarity": 1 - max(probabilities)}


def candidate_union(observed, samples):
    """Shadow intervention. Track provenance without sending provisional records to policy."""
    result = {c["record_id"]: {**c, "evidence_candidate": True, "provisional_candidate": False} for c in observed}
    for graph in samples:
        for record_id, record in graph["records"].items():
            if record["incomplete_key"]:
                continue
            candidate = result.setdefault(record_id, {"record_id": record_id, "record_key": record["key"],
                                                      "evidence": [], "evidence_candidate": False})
            candidate["provisional_candidate"] = True
    return [result[key] for key in sorted(result)]


def checkpoint_diagnostic(samples, observed, columns, statuses, triggers):
    generated_keys = {key for graph in samples for key in graph["records"]}
    missing = [c["record_id"] for c in observed if c["record_id"] not in generated_keys] if samples else None
    return {"potential_omission": {"evidence_candidates": len(observed), "usable_generations": len(samples),
                                    "absent_from_all_usable": missing, "count": None if missing is None else len(missing)},
            "scope": "conditional_on_current_frozen_state", "triggers": triggers, "status_counts": dict(statuses),
            "valid_samples": len(samples), "observed_candidates": observed, "columns": list(columns),
            "graph": conditional_scores([graph["signature"] for graph in samples]),
            "cells": [{"record_id": candidate["record_id"], "column": col, **conditional_scores([
                project_cell(graph["records"].get(candidate["record_id"]), col) for graph in samples
            ])} for candidate in observed for col in columns]}


def policy_feedback(diagnostic, config):
    def score(value):
        return None if value is None else round(value, 3)

    blind = config["blind_online_uq"]
    signal = "none" if blind else config.get("online_feedback_signal", "entropy")
    observed = [{key: c[key] for key in ("record_id", "record_key", "evidence")}
                for c in diagnostic["observed_candidates"]]
    scores = {} if blind else {(cell["record_id"], cell["column"]): cell[signal] for cell in diagnostic["cells"]}
    return {"signal": signal, "scope": diagnostic["scope"], "observed_candidates": observed,
            "graph_score": None if blind else score(diagnostic["graph"][signal]),
            "cells": [{"record_id": c["record_id"], "column": col, "score": score(scores.get((c["record_id"], col)))}
                      for c in observed for col in diagnostic["columns"]]}
