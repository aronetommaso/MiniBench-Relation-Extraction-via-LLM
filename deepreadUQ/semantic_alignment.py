"""Gold-free, conservative hard semantic canonicalization of sampled AOE graphs."""

from collections import Counter, defaultdict
from copy import deepcopy
from decimal import Decimal
from itertools import combinations
import re
import unicodedata

from evaluation.common import canonical, fingerprint
from evaluation.cells import scalar
from .table_graph import NORMALIZATION_VERSION, ROW_KEYS
from .table_graph import METRIC
from aoe_sampling import OFFICIAL_NUMERIC


VERSION = "aoe-hard-semantic-alignment-v1"
SPECIAL = {"ROW_ABSENT", "CELL_MISSING", "EXPLICIT_NULL", "INVALID_VALUE"}
DEFAULT = {"version": VERSION, "candidate_mode": "lexical", "lexical_threshold": 0.2,
           "candidate_neighbors": 8, "numeric_conversions": {}, "aliases": {},
           "clustering": "complete-link-canonical-order", "normalization_version": NORMALIZATION_VERSION}


def text(value):
    return " ".join(unicodedata.normalize("NFC", str(value)).split())


def tokens(value):
    return set(re.findall(r"[\w]+", text(value).casefold()))


def guards(left, right):
    """Explicit numerical, directional and negation differences block semantic merges."""
    a, b = text(left).casefold(), text(right).casefold()
    numbers = lambda s: re.findall(r"(?<!\w)[+-]?\d+(?:\.\d+)?%?", s)
    if sorted(numbers(a)) != sorted(numbers(b)):
        return "numeric_or_setting_conflict"
    units = lambda s: sorted(re.findall(r"\d\s*(%|kg|mg|g|ml|mm|cm|ms|hours?|days?|years?)\b", s))
    if units(a) != units(b):
        return "unit_conflict"
    negations = {"not", "no", "without", "negative", "absent", "versus", "vs"}
    if tokens(a) & negations != tokens(b) & negations:
        return "negation_or_direction_conflict"
    settings = {"train", "training", "test", "testing", "validation", "development"}
    if tokens(a) & settings != tokens(b) & settings:
        return "experimental_split_conflict"
    # Preserve model suffixes even if their base names overlap.
    identifiers = lambda s: sorted(re.findall(r"\b[\w]*\d[\w.+-]*", s))
    if identifiers(a) != identifiers(b):
        return "identifier_conflict"
    return None


def deterministic(value, column, config):
    """Operate on typed projections, leaving missing/null/invalid categories distinct."""
    if value[0] in SPECIAL:
        return value
    if value[0] == "ROW_MULTIPLICITY":
        counts = Counter()
        lookup = {}
        for item, n in value[1]:
            mapped = deterministic(item, column, config)
            key = canonical(mapped)
            counts[key] += n
            lookup[key] = mapped
        return ["ROW_MULTIPLICITY", [[lookup[k], counts[k]] for k in sorted(counts)]]
    if value[0] == "number" and config["numeric_conversions"].get(column) == "fraction-percent-rate":
        n, unit = Decimal(value[1]), value[2]
        if unit == "%" and 0 <= n <= 100 or not unit and 0 <= n <= 1:
            return ["semantic_rate", str((n / 100 if unit else n).normalize())]
    conversion = config["numeric_conversions"].get(column)
    if isinstance(conversion, dict) and value[0] in {"number", "text"}:
        parsed = (Decimal(value[1]), value[2]) if value[0] == "number" else scalar(value[1])
        if parsed and parsed[1] in conversion.get("factors", {}):
            n = parsed[0] * Decimal(conversion["factors"][parsed[1]])
            return ["semantic_quantity", str(n.normalize()), conversion["canonical_unit"]]
    if value[0] == "text":
        s = text(value[1])
        aliases = config["aliases"].get(column, {})
        s = aliases.get(s, s)
        conversion = config["numeric_conversions"].get(column)
        number = scalar(s)
        if conversion and number:
            n, unit = number
            if conversion == "fraction-percent-rate" and ((unit == "%" and 0 <= n <= 100) or (not unit and 0 <= n <= 1)):
                return ["semantic_rate", str((n / 100 if unit else n).normalize())]
        return ["text", s]
    return value


def numeric_literal(value, column, config):
    if value[0] == "number":
        return Decimal(value[1]), value[2]
    if value[0] != "text":
        return None
    found = list(re.finditer(r"(?<![\w.+-])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?\s*(?:%|kg|mg|g|ms|s)?(?!\w)", value[1]))
    if len(found) != 1:
        return None
    metrics = {m[0].casefold() for m in METRIC.finditer(value[1])}
    if metrics - {m[0].casefold() for m in METRIC.finditer(config.get("inference_query", ""))}:
        return None
    return scalar(found[0][0].strip())


def record_descriptor(entry, task, config=None):
    keys = {col: deterministic(value, col, config) if config else value for col, value in entry["key"]}
    condition_columns = {c for row in entry["rows"] for c in row
                         if any(word in c.casefold() for word in ("setting", "condition", "split", "dataset", "metric"))}
    conditions = {c: sorted({canonical(row.get(c)).decode() for row in entry["rows"]}) for c in sorted(condition_columns)}
    return {"keys": keys, "conditions": conditions, "incomplete_key": entry["incomplete_key"], "task": task}


def item(kind, value, scope):
    body = {"kind": kind, "scope": scope, "value": value}
    return {"id": fingerprint(body), **body}


def entity_scope(task, column):
    role = "paper_title" if task == "academic_0" and column in ROW_KEYS[task] else column
    return [task, "entity", role]


def candidate_pairs(items, config):
    """Lexical retrieval proposes pairs only. It never grants equivalence."""
    output = set()
    scopes = defaultdict(list)
    for key in sorted(items):
        scopes[canonical(items[key]["scope"])].append(key)
    for left in sorted(items):
        scored = []
        a = tokens(items[left]["value"])
        for right in scopes[canonical(items[left]["scope"])]:
            if right == left or items[right]["scope"] != items[left]["scope"]:
                continue
            b = tokens(items[right]["value"])
            score = len(a & b) / len(a | b) if a | b else 0
            if score >= config["lexical_threshold"]:
                scored.append((-score, right))
        for _, right in sorted(scored)[:config["candidate_neighbors"]]:
            output.add(tuple(sorted((left, right))))
    return sorted(output)


def pair_context(left, right, query, schema):
    return {"kind": left["kind"], "scope": left["scope"], "query": query, "schema": schema,
            "left": left["value"], "right": right["value"]}


def relation(left, right, config):
    if left["scope"] != right["scope"]:
        return "distinct", "different_scope"
    if left["kind"] == "record":
        a, b = left["value"], right["value"]
        if a["incomplete_key"] or b["incomplete_key"]:
            return ("equivalent", "exact_unresolved_identity") if a == b else ("distinct", "unresolved_identity")
        if a == b:
            return "equivalent", "deterministic_identity"
        if a.get("entity_classes") != b.get("entity_classes") or any(v is None for v in a.get("entity_classes", {}).values()):
            return "distinct", "unverified_or_different_primary_entities"
        if a["conditions"] == b["conditions"]:
            return "equivalent", "verified_entities_and_identical_conditions"
        if a["conditions"] != b["conditions"]:
            for col in set(a["conditions"]) | set(b["conditions"]):
                x, y = a["conditions"].get(col), b["conditions"].get(col)
                if x != y and (any(w in col.casefold() for w in ("dataset", "split", "metric")) or guards(x, y)):
                    return "distinct", "different_experimental_conditions"
        for first, second in combinations(sorted(set(a["keys"]) & set(b["keys"])), 2):
            if (a["keys"][first] != a["keys"][second] and a["keys"][first] == b["keys"][second]
                    and a["keys"][second] == b["keys"][first]):
                return "distinct", "reversed_key_roles"
        for column in set(a["keys"]) | set(b["keys"]):
            x, y = a["keys"].get(column), b["keys"].get(column)
            if x != y and guards(x, y):
                return "distinct", "identity_conflict"
        return None, "semantic_identity_needed"
    a, b = left["value"], right["value"]
    col = left["scope"][-1]
    x, y = deterministic(a, col, config), deterministic(b, col, config)
    if x == y:
        return "equivalent", "deterministic_value"
    if a[0] in SPECIAL or b[0] in SPECIAL:
        return "distinct", "different_value_category"
    if col in OFFICIAL_NUMERIC.get(left["scope"][0], ()) and {a[0], b[0]} <= {"number", "text"}:
        na, nb = numeric_literal(a, col, config), numeric_literal(b, col, config)
        if na and nb:
            if na != nb:
                return "distinct", "numeric_or_unit_conflict"
            if guards(a, b) == "negation_or_direction_conflict":
                return "distinct", "negation_or_direction_conflict"
            return None, "matching_numeric_literal_requires_context_verification"
    if a[0] != b[0]:
        return "distinct", "different_value_type"
    if a[0] != "text":
        return "distinct", "incompatible_typed_value"
    conflict = guards(a[1], b[1])
    return ("distinct", conflict) if conflict else (None, "semantic_value_needed")


def cluster(items, query, schema, config, decisions):
    """A merge requires affirmative agreement for every cross-cluster pair."""
    pairs = candidate_pairs(items, config)
    requested, resolved = {}, {}
    for left, right in pairs:
        verdict, basis = relation(items[left], items[right], config)
        context = pair_context(items[left], items[right], query, schema)
        key = fingerprint([VERSION, context])
        if verdict is None:
            requested[key] = context
            decision = decisions.get(key)
            verdict = operational_verdict(decision)
            basis = "semantic_verifier" if decision else "unresolved"
        resolved[left, right] = {"verdict": verdict, "basis": basis, "comparison_id": key,
            **({"model_verdict": decision.get("verdict"), "verification_status": decision.get("verification_status")}
               if basis == "semantic_verifier" and decision and decision.get("backend") == "decisions" else {})}

    def equivalent(a, b):
        direct, basis = relation(items[a], items[b], config)
        if direct is not None:
            if direct == "equivalent":
                context = pair_context(*[items[k] for k in sorted((a, b))], query, schema)
                resolved.setdefault(tuple(sorted((a, b))), {"verdict": direct, "basis": basis,
                    "comparison_id": fingerprint([VERSION, context])})
            return direct == "equivalent"
        return resolved.get(tuple(sorted((a, b))), {}).get("verdict") == "equivalent"

    classes = []
    by_scope = defaultdict(list)
    for key in sorted(items):
        scope = canonical(items[key]["scope"])
        eligible = [c for c in by_scope[scope] if all(equivalent(key, member) for member in c)]
        if eligible:
            eligible[0].append(key)
        else:
            new_class = [key]
            classes.append(new_class)
            by_scope[scope].append(new_class)
    mapping = {}
    result = {}
    for members in classes:
        class_id = fingerprint([VERSION, items[members[0]]["kind"], sorted(members)])
        result[class_id] = {"members": members, "representative": members[0], "scope": items[members[0]]["scope"]}
        mapping.update({key: class_id for key in members})
    split_equivalences = [list(pair) for pair, decision in resolved.items()
                          if decision["verdict"] == "equivalent" and mapping[pair[0]] != mapping[pair[1]]]
    return {"items": items, "classes": result, "mapping": mapping, "requests": requested,
            "decisions": [{"pair": list(pair), **d} for pair, d in sorted(resolved.items())],
            "diagnostics": {"items": len(items), "classes": len(classes), "candidate_pairs": len(pairs),
                            "unresolved_pairs": sum(d["verdict"] is None for d in resolved.values()),
                            "confidence_rejections": sum(d.get("verification_status") == "insufficient_verification" for d in resolved.values()),
                            "technical_unresolved": sum(d.get("verification_status") == "technical_unresolved" for d in resolved.values()),
                            "nontransitive_or_conflicting_equivalences": split_equivalences}}


def build_alignment(groups, query, schema, *, config=None, decisions=None):
    """The function accepts graphs/query/schema only. Correctness data has no input path."""
    config = deepcopy(config or DEFAULT)
    config["inference_query"] = query
    decisions = decisions or {}
    graphs = [g for group in groups for g in group]
    if any(set(g) & {"answers", "gold", "error_labels", "evaluation", "f1"} for g in graphs):
        raise ValueError("semantic alignment accepts generated graphs, not correctness annotations")
    expansions = defaultdict(lambda: defaultdict(set))
    for graph in graphs:
        for entry in graph["records"].values():
            for col, value in entry["key"]:
                if value[0] != "text":
                    continue
                match = re.fullmatch(r"([A-Za-z][A-Za-z -]+)\s+\(([A-Za-z]{2,10})\)", value[1])
                if not match:
                    continue
                long, short = match.groups()
                initials = "".join(w[0].upper() for w in long.split() if w.casefold() not in {"of", "the", "and", "for"})
                if initials.casefold() == short.casefold():
                    expansions[entity_scope(graph["task"], col)[-1]][short].add(text(long))
    for col, abbreviations in expansions.items():
        for short, longs in abbreviations.items():
            if len(longs) == 1:
                long = next(iter(longs))
                config["aliases"].setdefault(col, {}).update({short: long, f"{long} ({short})": long})
                if col == "paper_title":
                    for role in ROW_KEYS["academic_0"]:
                        config["aliases"].setdefault(role, {}).update({short: long, f"{long} ({short})": long})
    records, entities = {}, {}
    record_items = {}
    for graph in graphs:
        for key, entry in graph["records"].items():
            identity_values = list(entry["key"]) + [[col, value] for row in entry["rows"] for col, value in row.items()
                                                    if col in ROW_KEYS[graph["task"]]]
            for col, value in identity_values:
                entity = item("entity", value, entity_scope(graph["task"], col))
                entities[entity["id"]] = entity
    entity_alignment = cluster(entities, query, schema, config, decisions)
    for graph in graphs:
        for key, entry in graph["records"].items():
            descriptor = record_descriptor(entry, graph["task"], config)
            descriptor["entity_classes"] = {col: entity_alignment["mapping"][item("entity", value,
                entity_scope(graph["task"], col))["id"]] for col, value in entry["key"]}
            record_item = item("record", descriptor, [graph["task"], "record"])
            records[record_item["id"]] = record_item
            record_items[fingerprint([graph["signature"], key])] = record_item["id"]
    record_alignment = cluster(records, query, schema, config, decisions)
    values, value_items = {}, {}
    for graph in graphs:
        for key, entry in graph["records"].items():
            record_class = record_alignment["mapping"][record_items[fingerprint([graph["signature"], key])]]
            for row in entry["rows"]:
                for col, value in row.items():
                    if col in ROW_KEYS[graph["task"]]:
                        continue
                    v = item("cell", value, [graph["task"], record_class, col])
                    values[v["id"]] = v
                    value_items[fingerprint([graph["signature"], key, col, value])] = v["id"]
    value_alignment = cluster(values, query, schema, config, decisions)
    return {"version": VERSION, "config": config, "query": query, "schema": schema,
            "source_graphs": sorted({g["signature"] for g in graphs}),
            "record_items": record_items, "value_items": value_items,
            "records": record_alignment, "entities": entity_alignment, "values": value_alignment,
            "requests": {k: v for a in (record_alignment, entity_alignment, value_alignment) for k, v in a["requests"].items()},
            "provenance": "predictions-query-schema-only"}


def frozen_assignment(value, scope, kind, alignment, query, schema, config, decisions, requests=None):
    target = item(kind, value, scope)
    if target["id"] in alignment["mapping"]:
        return alignment["mapping"][target["id"]], "observed"
    matches, unresolved = [], set()
    for key, cls in sorted(alignment["classes"].items()):
        if cls["scope"] != scope:
            continue
        accepted = True
        for member in cls["members"]:
            other = alignment["items"][member]
            verdict, _ = relation(target, other, config)
            if verdict is None:
                left, right = sorted((target, other), key=lambda x: x["id"])
                context = pair_context(left, right, query, schema)
                a, b = tokens(left["value"]), tokens(right["value"])
                candidate = len(a & b) / len(a | b) >= config["lexical_threshold"] if a | b else False
                comparison = fingerprint([VERSION, context])
                if candidate and requests is not None:
                    requests[comparison] = context
                decision = decisions.get(comparison) if candidate else None
                verdict = operational_verdict(decision)
                if candidate and verdict is None:
                    unresolved.add((decision or {}).get("verification_status", "technical_unresolved"))
            if verdict != "equivalent":
                accepted = False
                break
        if accepted:
            matches.append(key)
    if len(matches) == 1:
        return matches[0], "assigned_frozen"
    if matches:
        return None, "ambiguous"
    if unresolved:
        return None, "technical_unresolved" if "technical_unresolved" in unresolved else "provider_refusal" if "provider_refusal" in unresolved else "insufficient_verification"
    return None, "unseen"


def operational_verdict(decision):
    if not decision:
        return None
    verdict = decision.get("verdict")
    if decision.get("backend") == "decisions" and verdict == "equivalent" and not decision.get("merge_authorized"):
        return None  # Confidence rejection is not a semantic distinct verdict.
    return verdict


def semantic_graph(graph, alignment, *, decisions=None, target=False, requests=None):
    """Preserve every row occurrence and the full record/attribute/value association."""
    decisions = decisions or {}
    records, associations = {}, []
    for original, entry in sorted(graph["records"].items()):
        if target:
            descriptor = record_descriptor(entry, graph["task"], alignment["config"])
            descriptor["entity_classes"] = {col: frozen_assignment(value, entity_scope(graph["task"], col), "entity",
                alignment["entities"], alignment["query"], alignment["schema"], alignment["config"], decisions, requests)[0]
                for col, value in entry["key"]}
            key, status = frozen_assignment(descriptor, [graph["task"], "record"],
                "record", alignment["records"], alignment["query"], alignment["schema"], alignment["config"], decisions, requests)
        else:
            key = alignment["records"]["mapping"][alignment["record_items"][fingerprint([graph["signature"], original])]]
            status = "observed"
        semantic_key = key or fingerprint(["UNMAPPED_RECORD", original])
        rows = []
        for row in entry["rows"]:
            mapped = {}
            for col, value in row.items():
                if value[0] in SPECIAL:
                    mapped[col] = value
                    continue
                if col in ROW_KEYS[graph["task"]]:
                    entity = item("entity", value, entity_scope(graph["task"], col))
                    if target:
                        entity_class = frozen_assignment(value, entity["scope"], "entity", alignment["entities"],
                            alignment["query"], alignment["schema"], alignment["config"], decisions, requests)[0]
                    else:
                        entity_class = alignment["entities"]["mapping"][entity["id"]]
                    mapped[col] = ["SEMANTIC_ENTITY", entity_class] if entity_class else ["UNSEEN_ENTITY", value]
                    continue
                scope = [graph["task"], semantic_key, col]
                if target:
                    value_class, _ = frozen_assignment(value, scope, "cell", alignment["values"], alignment["query"],
                        alignment["schema"], alignment["config"], decisions, requests)
                else:
                    value_class = alignment["values"]["mapping"][alignment["value_items"][fingerprint([graph["signature"], original, col, value])]]
                mapped[col] = ["SEMANTIC_CLASS", value_class] if value_class else ["UNSEEN_VALUE", value]
            rows.append(mapped)
        destination = records.setdefault(semantic_key, {"key": [["semantic_record", ["SEMANTIC_CLASS", semantic_key]]],
            "incomplete_key": entry["incomplete_key"], "ambiguous_key": False, "rows": []})
        destination["rows"].extend(rows)
        associations.append({"original_record": original, "semantic_record": semantic_key, "assignment": status})
    nodes, edges = {}, {}
    for key, record in sorted(records.items()):
        record["rows"].sort(key=canonical)
        record["ambiguous_key"] = len({canonical(row) for row in record["rows"]}) > 1
        nodes[key] = {"kind": "record", "key": record["key"]}
        for row in record["rows"]:
            source = fingerprint([key, row])
            nodes[source] = {"kind": "record_variant", "record": key}
            edge = [key, "has_variant", source]
            edges[fingerprint(edge)] = edge
            for col, value in sorted(row.items()):
                is_entity = col in ROW_KEYS[graph["task"]]
                node = fingerprint(["semantic_entity", value] if is_entity else ["semantic_value", col, value])
                nodes[node] = {"kind": "entity" if is_entity else "value", "value": value}
                edge = [source, col, node]
                edges[fingerprint(edge)] = edge
    signature = fingerprint([VERSION, graph["task"], sorted(graph["columns"]), records])
    return {"version": VERSION, "representation": "hard-semantic", "task": graph["task"], "columns": graph["columns"],
            "records": records, "nodes": nodes, "edges": edges, "signature": signature,
            "original_rows": graph["original_rows"], "original_graph": graph["signature"], "associations": associations}
