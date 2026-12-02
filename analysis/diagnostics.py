"""Project evaluator witnesses and produce bounded, source-linked lexical observations."""

from collections import defaultdict
import re

from evaluation.common import fingerprint

MODES = {"informative_lower": ("informative_units", "lower"), "informative_upper": ("informative_units", "upper"),
         "fixed_lower": ("fixed_units", "lower"), "fixed_upper": ("fixed_units", "upper")}


def witnesses(assessment, groups, cells):
    by_id = {c["cell_id"]: c for c in cells}
    output = {}
    for option, (objective, side) in MODES.items():
        field = "informative_cells" if objective == "informative_units" else "fixed_slot_cells"
        bounds = assessment.get(field)
        if bounds is None or bounds.get(side) is None:
            output[option] = {"status": bounds["status"] if bounds else "unavailable", "cells": [], "unmatched": [], "edges": []}
            continue
        view = {"status": bounds["status"], "cells": [], "unmatched": [], "edges": []}
        for group in groups:
            if "edges" not in group:
                view["cells"].extend(group["cell_ids"])
                view["unmatched"].append({"group_id": group["group_id"], "gold": group["gold"],
                                          "predicted": group["predicted"], "status": group["status"], "derived": False})
                continue
            chosen = set(group["objectives"][objective][f"{side}_edges"])
            edges = [e for e in group["edges"] if e["edge_id"] in chosen]
            view["edges"].extend(e["edge_id"] for e in edges)
            view["cells"].extend(cell for e in edges for cell in e["cell_ids"])
            gold = sorted(set(group["gold"]) - {e["gold_row_index"] for e in edges})
            predicted = sorted(set(group["predicted"]) - {e["predicted_row_index"] for e in edges})
            if gold or predicted:
                view["unmatched"].append({"group_id": group["group_id"], "gold": gold, "predicted": predicted,
                                          "status": "witness_unassigned", "derived": True})
        if len(set(view["cells"])) != len(view["cells"]) or any(key not in by_id for key in view["cells"]):
            raise ValueError("invalid witness cell membership")
        output[option] = view
    return output


def issue(assessment, category, unit, reference, **details):
    return {"error_id": fingerprint([assessment["assessment_id"], category, unit, reference]),
            "assessment_id": assessment["assessment_id"], "run_id": assessment["run_id"],
            "attempt_id": assessment["attempt_id"], "category": category, "unit": unit,
            "reference": reference, **details}


def aoe_errors(assessment, groups, cells, views):
    groups_by_id = {g["group_id"]: g for g in groups}
    selected = set(views["informative_lower"]["cells"])
    errors = []
    for row in views["informative_lower"]["unmatched"]:
        for side, default in (("gold", "missing_row"), ("predicted", "extra_row")):
            for index in row[side]:
                category = row["status"] if not row["derived"] else default
                errors.append(issue(assessment, category, "row", [row["group_id"], side, index],
                                    group_id=row["group_id"], derived=row["derived"]))
    for cell in cells:
        if cell["cell_id"] not in selected:
            continue
        status = cell["classification"]
        if status in {"correct_cell", "equivalent", "numeric_equal", "exact_numeric_literal", "correct_missing"}:
            continue
        group = groups_by_id[cell["group_id"]]
        errors.append(issue(assessment, status, "cell", cell["cell_id"], column=cell["column"],
                            group_id=group["group_id"], ambiguous=group["status"] == "ambiguous",
                            nested_in_row=cell["edge_id"] is None))
    return errors


def relation_errors(assessment, relations):
    output = []
    for row in relations:
        category = {"false_negative": "missing_relation", "false_positive": "extra_relation"}.get(row["classification"])
        if category:
            output.append(issue(assessment, category, "relation", row["relation_id"], relation_type=row["triple"][1]))
        for side, other, label in (("gold_evidence", "predicted_evidence", "missing_evidence"),
                                   ("predicted_evidence", "gold_evidence", "extra_evidence")):
            for sentence in sorted(set(row[side]) - set(row[other])):
                output.append(issue(assessment, label, "evidence_sentence", [row["relation_id"], sentence],
                                    relation_id=row["relation_id"], sentence=sentence, nested_in_relation=bool(category)))
    return output


def operational(status):
    name = status or ""
    if name in {"invalid_json", "invalid_schema"}:
        return name
    if "budget" in name:
        return "budget_limit"
    if "timeout" in name:
        return "timeout"
    if "embed" in name and "limit" in name:
        return "embedding_limit"
    if "memory" in name:
        return "memory_limit"
    if "round" in name:
        return "round_limit"
    if "input" in name and ("limit" in name or "large" in name):
        return "input_limit"
    if name in {"interrupted", "delivery_unknown"}:
        return name
    if "sandbox" in name or "repl" in name:
        return "sandbox_failure"
    if "provider" in name:
        return "provider_failure"
    return "other_operational_failure"


def lexical(value, text, *, limit=5):
    """Case-insensitive exact spans with original offsets. Numbers remain ambiguous."""
    if value is None or isinstance(value, (bool, list, dict)):
        return []
    term = str(value).strip()
    if not term or len(term) < 3 and not re.fullmatch(r"[+-]?[0-9.]+", term):
        return []
    pattern = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.IGNORECASE)
    confidence = "ambiguous" if len(term) < 6 or not any(c.isalpha() for c in term) else "lexical only"
    result = []
    for match in pattern.finditer(text):
        start, end = match.span()
        result.append({"start": start, "end": end, "excerpt": text[max(0, start - 75):end + 75],
                       "confidence": confidence})
        if len(result) == limit:
            break
    return result


def candidate_terms(cells, relations):
    output = defaultdict(set)
    for cell in cells:
        value = cell["gold_value"]
        if cell["gold_present"] and not cell.get("gold_missing_kind") and isinstance(value, (str, int, float)):
            output[str(value)].add(cell["cell_id"])
    for row in relations:
        if row["gold_occurrences"]:
            for name in set(row["head_mentions"] + row["tail_mentions"]):
                output[name].add(row["relation_id"])
    return output
