"""Categorical adapters into existing equivalence and fixed-slot AOE evaluation."""

from decimal import Decimal, ROUND_HALF_UP
import re

from evaluation.common import canonical
from evaluation.cells import numerical, scalar
from evaluation.alignment import assignment
from evaluation.aoe_study.judge import exact_part
from .protocol import question, merge_decision, credit_decision

EQUIVALENCE_NS = "sese-equivalence-decisions-v1"
ASSOCIATION_NS = "sese-target-association-decisions-v1"
CORRECTNESS_NS = "aoe-correctness-decisions-v1"


def equivalence(contexts, cache, *, threshold=.95, association=False):
    namespace = ASSOCIATION_NS if association else EQUIVALENCE_NS
    specs = [question(c, c["kind"], namespace=namespace) for c in contexts.values()]
    cache.compare_all(specs)
    return {key: merge_decision(cache.get(spec), threshold) for key, spec in zip(contexts, specs, strict=True)}


def literal_candidates(value, query):
    """Enumerate exact occurrences including adjacent explicit units; never invent spans."""
    if not isinstance(value, str):
        value = str(value)
    pattern = r"(?<![\w.+-])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?:\s*(?:%|mmHg|mcg|mg|kg|mL|cm|mm|ms|ns|km|Hz|g|L|m|s|h))?(?![\w%+-]|\.\d)"
    counts = {}
    for match in re.finditer(pattern, value):
        raw = match.group().strip()
        after = value[match.end():]
        adjacent = re.match(r"\s+([A-Za-z]+)", after)
        parsed = scalar(raw)
        if adjacent and parsed and not parsed[1]:
            if adjacent[1].casefold() not in {"on", "for", "in", "at", "with", "and", "accuracy", "precision", "recall", "dice", "iou", "test", "validation"}:
                continue  # Unrecognized adjacent unit: do not certify a unitless substring.
        counts[raw] = counts.get(raw, 0) + 1
    rates = re.search(r"accuracy|precision|recall|dice|iou|f1|auc|hits@|rate", query, re.I)
    result = {}
    for literal, count in sorted(counts.items()):
        if count != 1 or scalar(literal) is None:
            continue
        for scale in ("scalar", "fraction", "percent"):
            if scale != "scalar" and not rates:
                continue
            part = {"literal": literal, "scale": scale}
            try:
                exact_part(value, part)
            except ValueError:
                continue
            result[f"candidate_{len(result)+1}"] = part
    return result


class Correctness:
    """The evaluator only consumes verdict/credit; no fabricated free-text evidence."""
    def __init__(self, cache):
        self.cache = cache
        self.diagnostics = {}

    def evaluate(self, context, *, dispatch=False):
        if context["kind"] == "row":
            spec = question(context, "row", namespace=CORRECTNESS_NS)
            if dispatch:
                self.cache.compare_all([spec])
            return credit_decision(self.cache.get(spec), row=True)
        if isinstance(context.get("gold"), list) and isinstance(context.get("prediction"), list):
            return self.list_value(context, dispatch)
        if context.get("numeric_rule") is not None:
            return self.numeric(context, dispatch)
        spec = question(context, "text", namespace=CORRECTNESS_NS)
        if dispatch:
            self.cache.compare_all([spec])
        return credit_decision(self.cache.get(spec))

    def numeric(self, context, dispatch):
        candidates, specs = {}, []
        for side in ("gold", "prediction"):
            options = literal_candidates(context[side], context["query"])
            if not options or len(options) >= 255:
                self.diagnostics[canonical(context).decode()] = "numeric_candidates_not_enumerable"
                return None
            candidates[side] = options
            data = {**context, "select_side": side, "literal_candidates": options}
            specs.append(question(data, "numeric", [*options, "not_established"], namespace=CORRECTNESS_NS))
        if dispatch:
            self.cache.compare_all(specs)
        chosen = {}
        for side, spec in zip(("gold", "prediction"), specs, strict=True):
            receipt = self.cache.get(spec)
            if not receipt or receipt.get("status")!="valid" or receipt["selected_class"] == "not_established":
                return None
            chosen[side] = candidates[side][receipt["selected_class"]]
        a, b = [exact_part(context[side], chosen[side]) for side in ("gold", "prediction")]
        if a[1] != b[1]:
            return {"verdict": "contradictory", "rule": "material_conflict", "credit": 0, "numeric": chosen}
        _, _, equal, classification = numerical(a[0], b[0], context["numeric_rule"])
        return {"backend": "decisions", "verdict": "equivalent" if equal else "contradictory",
                "rule": "numeric_candidate" if equal else "material_conflict", "credit": 100 if equal else 0,
                "numeric": chosen, "numeric_validation": classification}

    def list_value(self, context, dispatch):
        a, b = [list({canonical(v): v for v in context[side]}.values()) for side in ("gold", "prediction")]
        fixed, used_a, used_b = [], set(), set()
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                if j not in used_b and canonical(x) == canonical(y):
                    fixed.append((i, j)); used_a.add(i); used_b.add(j)
                    break
        if len(fixed) == len(a) == len(b):
            return {"backend": "deterministic", "verdict": "equivalent", "rule": "list_overlap", "credit": 100,
                    "matches": [{"gold": i, "prediction": j} for i, j in fixed]}
        specs, pairs = [], []
        for i, x in enumerate(a):
            if i in used_a:
                continue
            for j, y in enumerate(b):
                if j in used_b:
                    continue
                data = {**context, "gold_element": x, "prediction_element": y}
                spec = question(data, "list_pair", ("equivalent", "related", "distinct"), namespace=CORRECTNESS_NS)
                specs.append(spec); pairs.append((i, j))
        review = question(context, "list_review", ("no_material_conflict", "material_conflict"), namespace=CORRECTNESS_NS)
        if dispatch:
            self.cache.compare_all([*specs, review])
        overall = self.cache.get(review)
        if not overall or overall.get("status")!="valid":
            return None
        if overall["selected_class"] == "material_conflict":
            return {"backend": "decisions", "verdict": "contradictory", "rule": "material_conflict", "credit": 0}
        edges = {}
        for pair, spec in zip(pairs, specs, strict=True):
            result = self.cache.get(spec)
            if not result or result.get("status")!="valid":
                return None
            if result["selected_class"] == "equivalent":
                edges[pair] = 1
        _, matching = assignment(len(a), len(b), edges, maximize=True)
        matched = fixed + matching
        n = len(matched)
        full = n == len(a) == len(b)
        credit = 100 if full else int((Decimal(80*n)/len(a)).quantize(Decimal(1), rounding=ROUND_HALF_UP)) if a else 0
        return {"backend": "decisions", "verdict": "equivalent" if full else "partial" if n else "unrelated",
                "rule": "list_overlap" if n else "no_overlap", "credit": credit,
                "matches": [{"gold": i, "prediction": j} for i, j in matched]}

    def get(self, context):
        return self.evaluate(context)

    def compare_all(self, contexts, *, batch_size=8):
        # Stage-specific numeric/list questions can depend on validated local candidates.
        # Simple row/text comparisons are grouped by their genuinely shared context.
        simple = [question(c, "row" if c["kind"] == "row" else "text", namespace=CORRECTNESS_NS)
                  for c in contexts if c["kind"] == "row" or (not isinstance(c.get("gold"), list) and c.get("numeric_rule") is None)]
        self.cache.compare_all(simple, batch_size=batch_size)
        for c in contexts:
            if c["kind"] != "row" and (isinstance(c.get("gold"), list) or c.get("numeric_rule") is not None):
                self.evaluate(c, dispatch=True)


def annotation_request(context):
    from .protocol import PROMPTS, EQUIVALENCE
    schema = {"type": "object", "properties": {"label": {"type": "string", "enum": list(EQUIVALENCE)},
              "rationale": {"type": "string", "maxLength": 160}}, "required": ["label", "rationale"], "additionalProperties": False}
    return {"model": "gpt-6.1-terra", "input": canonical(context).decode(),
            "instructions": PROMPTS[context["kind"]] + " Return a compact independent reference proposal, not calibrated truth.",
            "reasoning": {"effort": "low"}, "max_output_tokens": 2048, "store": False,
            "text": {"format": {"type": "json_schema", "name": "independent_equivalence_annotation", "strict": True, "schema": schema}}}


def frozen_assignment_audit(graph, alignment, decisions):
    """Gold-free diagnostics, separate from graph projections and estimator values.

    Preserve cell/entity failure causes even when a missing identity association
    prevents constructing the downstream record or cell scope.
    """
    from evaluation.common import fingerprint
    from deepreadUQ.semantic_alignment import frozen_assignment,entity_scope,record_descriptor,SPECIAL
    from deepreadUQ.table_graph import ROW_KEYS
    query,schema,config=alignment["query"],alignment["schema"],alignment["config"]
    rows=[]
    for original,entry in sorted(graph["records"].items()):
        entities={col:frozen_assignment(value,entity_scope(graph["task"],col),"entity",alignment["entities"],query,schema,config,decisions)
                  for col,value in entry["key"]}
        descriptor=record_descriptor(entry,graph["task"],config)
        descriptor["entity_classes"]={col:value[0] for col,value in entities.items()}
        record,status=frozen_assignment(descriptor,[graph["task"],"record"],"record",alignment["records"],query,schema,config,decisions)
        if record is None:
            dependencies={value[1] for value in entities.values()}
            if "technical_unresolved" in dependencies:status="technical_unresolved"
            elif "provider_refusal" in dependencies:status="provider_refusal"
            elif "insufficient_verification" in dependencies:status="insufficient_verification"
        cells=[]
        for index,row in enumerate(entry["rows"]):
            for col,value in row.items():
                if value[0] in SPECIAL:
                    key,state=None,"deterministic_"+value[0].lower()
                elif col in ROW_KEYS[graph["task"]]:
                    key,state=entities[col]
                elif record is None:
                    key,state=None,"record_dependency_"+status
                else:
                    key,state=frozen_assignment(value,[graph["task"],record,col],"cell",alignment["values"],query,schema,config,decisions)
                cells.append({"row_occurrence":index,"column":col,"value_hash":fingerprint(value),"class":key,"assignment":state})
        rows.append({"original_record":original,"record_class":record,"record_assignment":status,
            "entity_assignments":{col:{"class":value[0],"assignment":value[1]} for col,value in entities.items()},"cells":cells})
    return rows
