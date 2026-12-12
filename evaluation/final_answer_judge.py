"""The unchanged AOE correctness rubric applied exclusively to declared final answers."""

from collections import Counter, defaultdict
from pathlib import Path
from decimal import Decimal

from .common import canonical, fingerprint, strict_json
from .aoe_semantic_posthoc import protocol
from .aoe_semantic_posthoc.runner import SETTINGS, tables
from .aoe_study import judge as billing
from .comparison_cache import ComparisonCache
from experiments.persistence import save


def validate(reply, context):
    raw = {k: v for k, v in reply.items() if k not in {"score", "credit"}}
    result = protocol.validate(raw, context)
    if "credit" in reply and reply["credit"] != result["credit"]:
        raise ValueError("cached correctness credit mismatch")
    return result


def make_cache(path, plan, *, transport=None, compact=False):
    namespace = "aoe-correctness-compact-v1" if compact else "aoe-correctness-original-v1"
    prompt = " ".join((protocol.ROW, protocol.CELL, protocol.EXPLANATION, billing.DATA_RULE))
    return ComparisonCache(path, plan, SETTINGS, namespace, prompt,
        lambda context: protocol.schema(context["kind"]), validate, transport)


def entries(slots, config):
    if any(s["arm"] not in {"DR-UQ", "DR-REFINE-BLIND", "DR-REFINE-SHANNON", "DR-REFINE-SESE"} for s in slots):
        raise ValueError("the final-answer judge forbids non-final nested slots")
    return list(tables(slots, config))


def requests_for(entries, cache):
    requested = {}
    for slot, table, *_ in entries:
        def lookup(context):
            requested[cache.key(context)] = context
            return cache.get(context)
        protocol.accepted(table, lookup, slot["slot"])
    return requested


def potential(entries, cache):
    return {cache.key(context): context for _, table, *_ in entries
            for context, _ in protocol.potential_requests(table)}


def import_compatible(cache, contexts, sources):
    """Only exact original request payloads can reuse an original correctness receipt."""
    if cache.namespace != "aoe-correctness-original-v1":
        return 0
    wanted = {fingerprint(protocol.request(c, SETTINGS)): c for c in contexts}
    hits = 0
    for source in sources:
        if not source.is_file():
            continue
        with billing.Ledger(source, read_only=True) as db:
            for row in db.db.execute("SELECT key,stage,request,receipt,decision FROM attempts WHERE state='completed' AND stage IN ('generate','retry')"):
                context = wanted.get(fingerprint(strict_json(row["request"])))
                if context is None or cache.get(context) is not None:
                    continue
                receipt = strict_json(row["receipt"])
                if receipt.get("model") != SETTINGS["model"] or receipt.get("status") != "completed":
                    continue
                try:
                    decision = validate(strict_json(receipt["text"]), context)
                    if decision != strict_json(row["decision"]):
                        continue
                except (ValueError, KeyError, TypeError, ArithmeticError):
                    continue
                cache.import_verdict(context, decision, {"source": str(source), "source_key": row["key"],
                    "stage": row["stage"], "receipt_sha256": fingerprint(receipt)})
                hits += 1
    return hits


def run(entries, cache, *, batch_size=1):
    for _ in range(4):
        requests = requests_for(entries, cache)
        pending = [c for c in requests.values() if cache.get(c) is None]
        if not pending:
            break
        cache.compare_all(pending, batch_size=batch_size)
    return {slot["slot"]: protocol.accepted(table, cache.get, slot["slot"]) for slot, table, *_ in entries}


def audit_ledgers(sources):
    output = {}
    for source in sources:
        if not source.is_file():
            continue
        metadata = {}
        plan_path = source.parent / "plan.json"
        if plan_path.is_file():
            old_plan = strict_json(plan_path.read_bytes())
            metadata = {fingerprint([old_plan["plan_sha256"], key]): value
                        for key, value in old_plan.get("requests", {}).items()}
        groups = defaultdict(lambda: {"attempts": 0, "input_tokens": 0, "output_tokens": 0,
            "reasoning_tokens": 0, "ceiling_accounted_nano": 0, "held_nano": 0, "token_estimated_usd": Decimal(0)})
        with billing.Ledger(source, read_only=True) as db:
            for row in db.db.execute("SELECT * FROM attempts"):
                if row["stage"] == "count":
                    category = "token_count"
                else:
                    payload = strict_json(row["request"])
                    try:
                        context = strict_json(payload["input"])
                    except (ValueError, KeyError, TypeError):
                        context = {}
                    tags = metadata.get(row["key"], {})
                    category = ("audit" if tags.get("replica") else "edit_equivalence" if tags.get("stages") == ["edits"]
                        else "row_matching" if isinstance(context, dict) and context.get("kind") == "row" else "cell_evaluation")
                    if row["stage"] == "retry":
                        category += "_retry"
                group = groups[category]
                group["attempts"] += 1
                group["ceiling_accounted_nano"] += row["spent"]
                group["held_nano"] += row["reserved"]
                receipt = strict_json(row["receipt"]) if row["receipt"] else {}
                usage = receipt.get("usage") or {}
                for name in ("input_tokens", "output_tokens", "reasoning_tokens"):
                    value = usage.get(name)
                    if name == "reasoning_tokens":
                        value = value if value is not None else (usage.get("output_tokens_details") or {}).get("reasoning_tokens")
                    group[name] += value or 0
                group["token_estimated_usd"] += (Decimal(usage.get("input_tokens") or 0) * Decimal(SETTINGS["pricing"]["input_per_million"]) +
                    Decimal(usage.get("output_tokens") or 0) * Decimal(SETTINGS["pricing"]["output_per_million"])) / 1000000
            try:
                hits = db.db.execute("SELECT COUNT(*) FROM hits").fetchone()[0]
            except Exception:
                hits = None
        output[str(source)] = {"by_phase": {k: {**v, "token_estimated_usd": str(v["token_estimated_usd"]),
            "ceiling_accounted_usd": billing.money(v["ceiling_accounted_nano"]),
            "retained_usd": billing.money(v["held_nano"])} for k, v in groups.items()},
            "logged_cache_consumers": hits, "cache_hit_rate": None,
            "note": "Gross token-price estimate excludes cache discounts. Historical hits table counts consumers, not all lookup operations, so a lookup hit rate is not identifiable."}
    return output
