"""Versioned rubric and one-to-one semantic alignment for phase II."""

from decimal import Decimal
from itertools import product
import re

from ..aoe import DETERMINISTIC, evaluate as deterministic
from ..aoe_study import judge as phase1
from ..aoe_study.protocols import ROW_CELL, Table, evaluate
from ..common import canonical
from ..cells import numerical, scalar

VERSION = "aoe-phase2-semantic-forced-v1"
ROW = (
    "Judge whether every required primary key identifies the same entities and conditions. "
    "Accept harmless aliases or typography only when identity is supported. Preserve source, direction, "
    "dataset, split, treatment, method variant and setting. If identity is not established, give different "
    "with rule identity_not_established and describe the gap. A concrete conflict uses identity_conflict."
)
CELL = (
    phase1.CELL_RUBRIC.replace("Assign Use","Use").replace("Assign ","")
    .replace(" and score 1","").replace(" and score 0","").replace(
        "Use verdict abstain, rule insufficient_context and score null when a material ambiguity remains. ",
        "Choose a grade for the supported content. Without admissible overlap give unrelated, even if the match is uncertain. ",
    ).replace("Numbers alone are insufficient. If competing measurements remain, abstain.",
              "Numbers alone are insufficient. Do not select among competing measurements without support.")
    + " The host derives score from the verdict and rule; omit score from the JSON."
)
EXPLANATION = (
    "Return a concise explanation and lists of concrete contradictions and missing facts. "
    "Equivalent or same has empty contradictions and missing lists. Partial requires a concrete omission "
    "and no material contradiction. Only identity_conflict or contradictory requires a concrete conflict."
)


def schema(kind):
    props = dict(phase1.schema(kind)["properties"])
    del props["uncertainty"], props["score"]
    props["explanation"] = {"type": "string"}
    for key in ("verdict", "rule"):
        props[key] = {**props[key], "enum": [v for v in props[key]["enum"] if v not in {"abstain", "insufficient_context"}]}
    if kind == "row":
        props["rule"]["enum"].append("identity_not_established")
    return phase1.obj(props)


def request(context, settings):
    kind = context["kind"]
    rubric = ROW if kind == "row" else CELL
    return {"model": settings["model"], "instructions": " ".join((rubric, EXPLANATION, phase1.DATA_RULE)),
            "input": canonical(context).decode("utf-8"), "reasoning": {"effort": settings["reasoning_effort"]},
            "text": {"format": {"type": "json_schema", "name": f"aoe_phase2_{kind}_forced",
                               "schema": schema(kind), "strict": True}},
            "truncation": "disabled", "store": False, "service_tier": "default",
            "max_output_tokens": settings["max_output_tokens"]}


def validate(reply, context):
    kind = context["kind"]
    expected = schema(kind)["properties"]
    if not isinstance(reply, dict) or set(reply) != set(expected):
        raise ValueError("unexpected judge fields")
    verdict, rule = reply["verdict"], reply["rule"]
    if verdict not in expected["verdict"]["enum"] or rule not in expected["rule"]["enum"]:
        raise ValueError("judge must choose an admissible verdict and rule")
    if kind == "row" and rule == "identity_not_established":
        if (verdict != "different" or reply["contradictions"] != [] or not isinstance(reply["missing"], list)
                or not reply["missing"] or not all(isinstance(s, str) and s.strip() for s in reply["missing"])
                or not isinstance(reply["explanation"], str) or not reply["explanation"].strip()):
            raise ValueError("identity not established requires an explicit gap and a negative verdict")
        return {**reply, "score": 0, "credit": 0}
    if kind == "row":
        credit = 100 if verdict=="same" else 0
    elif rule == "list_overlap":
        credit = phase1.list_credit(reply, context, verdict)
    elif rule == "numeric_candidate":
        if not isinstance(reply["numeric"],dict) or set(reply["numeric"])!={"gold","prediction"}:
            raise ValueError("numeric equivalence requires paired literal spans")
        for side in ("gold","prediction"):
            part=reply["numeric"][side]
            phase1.exact_part(context[side],part)
            literal=part["literal"]
            following=re.search(re.escape(literal)+r"\s+(%|mg|kg|g|mcg|mL|L|mm|cm|m|ms|ns|s|min|h|mmHg|km|Hz)(?!\w)",
                                str(context[side]),re.IGNORECASE)
            if following and not scalar(literal)[1]:
                raise ValueError("numeric span omits an adjacent explicit unit")
        _,_,_,classification=numerical(context["gold"],context["prediction"],context["numeric_rule"] or {})
        if classification=="incompatible_unit":
            raise ValueError("judge cannot override incompatible explicit units")
        credit = 100
    elif verdict == "partial":
        credit = phase1.PARTIAL.get(rule, -1)
    else:
        credit = phase1.CELL_GRADES[verdict][1]
    result = phase1.validate({**reply, "score": float(Decimal(credit)/100), "uncertainty": None}, context)
    result.pop("uncertainty")
    return result


class SemanticTable(Table):
    def cell(self, g, p, name):
        comparison, context = super().cell(g,p,name)
        if comparison["classification"]=="incompatible_unit":
            return comparison,None
        return comparison,context


def semantic_table(record, prediction, config, scope):
    metrics, groups, cells = deterministic(record, prediction, scope, config, DETERMINISTIC)
    # Fuzzy title matches are hypotheses for the semantic judge, not preaccepted edges.
    revised = []
    for group in groups:
        if group.get("strategy") != "fuzzy_title":
            revised.append(group)
            continue
        for side, status in (("gold","missing_row"),("predicted","extra_row")):
            index, = group[side]
            revised.append({"status":status, side:[index], "raw_key":group[f"{side}_keys_raw"][0]})
    return SemanticTable(record,prediction,revised,config), metrics, groups, cells


def potential_requests(table):
    for (g,p), context in table.row_requests():
        yield context, "row"
        for cell in table.cell_requests([(g,p)]):
            yield cell, "conditional_cell"
    for _, pairs in table.fixed_graphs():
        for context in table.cell_requests(pairs):
            yield context, "fixed_cell"


def scored_cells(result):
    """Use only identifiable mappings for labels, never an arbitrary ambiguous assignment."""
    ambiguous = {c for group in result["groups"] if group["ambiguous"]
                 for edge in group["edges"] for c in edge["cell_ids"]}
    return [c for c in result["cells"] if c["cell_id"] not in ambiguous and c["units"]["fixed"] is not None]


def anchored(result):
    return {c["gold_row_index"]:c["predicted_row_index"] for c in scored_cells(result)}


def edit_context(before, after, g, p1, p2, column):
    left, right = before.pred[p1][column], after.pred[p2][column]
    if canonical(left)==canonical(right):
        return None
    rule=after.policies[column][1]
    return {"kind":"cell", **after.context, "column":after.schema[column],
            "keys":after.pair_keys(g,p2), "gold":left, "prediction":right,
            "numeric_rule":rule if rule["kind"]=="numeric" else None}


def accepted(table, lookup, scope):
    return evaluate(table,ROW_CELL,lookup,scope)


def potential_edits(before, after):
    choices = []
    for table in (before,after):
        by_gold = {}
        pairs = [pair for _, fixed in table.fixed_graphs() for pair in fixed]
        pairs.extend(pair for pair,_ in table.row_requests())
        for gold,pred in pairs:
            by_gold.setdefault(gold,set()).add(pred)
        choices.append(by_gold)
    for g in sorted(choices[0].keys() & choices[1].keys()):
        for p1,p2 in product(sorted(choices[0][g]),sorted(choices[1][g])):
            for col in after.targets:
                if context := edit_context(before,after,g,p1,p2,col):
                    yield context
