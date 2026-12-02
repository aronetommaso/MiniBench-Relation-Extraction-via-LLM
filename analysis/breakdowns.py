"""Derive column, relation type, and evidence strata from selected evaluator records."""

from collections import defaultdict


def count_value(cell, part):
    other = "prediction" if part == "predicted" else part
    return int(bool(cell[f"{other}_present"]) and not cell.get(f"{part}_missing_kind"))


def column_counts(groups, cells, views):
    witness = views["informative_lower"]
    if witness["status"] != "exact":
        return {}
    group_cells = defaultdict(list)
    columns = defaultdict(lambda: [0, 0, 0.0])
    selected = set(witness["cells"])
    for cell in cells:
        group_cells[cell["group_id"]].append(cell)
        if cell["cell_id"] in selected:
            counts = columns[cell["column"]]
            counts[0] += count_value(cell, "gold")
            counts[1] += count_value(cell, "predicted")
            counts[2] += cell["informative_units"] / 2
    for extra in witness["unmatched"]:
        if not extra["derived"]:
            continue
        matching = group_cells[extra["group_id"]]
        for side, index in (("gold", 0), ("predicted", 1)):
            for row in extra[side]:
                first_by_column = {}
                for cell in matching:
                    if cell[f"{side}_row_index"] == row:
                        first_by_column.setdefault(cell["column"], cell)
                for name, cell in first_by_column.items():
                    columns[name][index] += count_value(cell, side)
    return dict(columns)


def relation_counts(relations):
    types, evidence = (defaultdict(lambda: [0, 0, 0]) for _ in range(2))
    names = {}
    for row in relations:
        kind = row["triple"][1]
        counts = types[kind]
        names[kind] = row["relation_name"]
        counts[0] += row["classification"] != "false_positive"
        counts[1] += row["classification"] != "false_negative"
        counts[2] += row["classification"] == "true_positive"
        field = row["gold_evidence_group"] or "no_gold_relation"
        for index, key in enumerate(("gold", "predicted", "credit")):
            evidence[field][index] += row["evidence"][key]
    return {"relation_types": dict(types), "relation_names": names, "evidence_groups": dict(evidence)}
