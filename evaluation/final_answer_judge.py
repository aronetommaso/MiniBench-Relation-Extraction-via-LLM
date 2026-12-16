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


class BatchCorrectnessCache(ComparisonCache):
    """The original one-comparison Terra request over the durable Responses Batch queue."""

    def __init__(self, path, plan, batch_root, *, transport=None, maximum=25):
        from experiments.batch_api import BatchQueue
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        original = make_cache(path, plan)
        self.__dict__.update(original.__dict__)
        self.queue = BatchQueue(batch_root, plan, transport=transport)
        self.maximum = maximum

    def close(self):
        self.queue.close()
        super().close()

    def authorize(self, budget):
        self.queue.authorize(budget)

    def get(self, context):
        value = super().get(context)
        if value is None:
            return None
        row = self.ledger.db.execute('SELECT provenance FROM comparisons WHERE key=?', (self.key(context),)).fetchone()
        provenance = strict_json(row['provenance']) if row['provenance'] else {}
        if provenance.get('response_batch_slot'):
            from experiments.batch_api import output_text
            receipt = self.queue.result(provenance['response_batch_slot'])
            if not receipt or receipt.get('model') != SETTINGS['model'] or receipt.get('status') != 'completed':
                raise ValueError('Terra cached verdict has no completed matching Batch receipt')
            if fingerprint(self.payload([context])) != provenance['payload_sha256']:
                raise ValueError('Terra Batch request changed after final evaluation')
            if validate(strict_json(output_text(receipt)), context) != value:
                raise ValueError('Terra cached verdict differs from the original Batch output')
        return value

    def compare_all(self, contexts, *, batch_size=1):
        from experiments.batch_api import output_text
        if batch_size != 1:
            raise ValueError('Terra Batch preserves one original comparison per prompt')
        unique = {self.key(c):c for c in contexts}
        self.queue.collect()
        for attempt in (1,2):
            proposed = []
            for key, context in unique.items():
                if self.get(context) is not None:
                    continue
                row = self.ledger.db.execute('SELECT state FROM comparisons WHERE key=?',(key,)).fetchone()
                if row and row['state'] in {'refused','terminal_failure','historical_unknown'}:
                    continue
                if attempt == 2:
                    first = self.queue.result(fingerprint(['terra-correctness',key,1]))
                    if first is None or first.get('status') not in {'completed','incomplete'}:
                        continue
                proposed.append({'slot':fingerprint(['terra-correctness',key,attempt]),
                                 'body':self.payload([context]),'max_input_tokens':SETTINGS['max_input_tokens']})
            if proposed:
                self.queue.submit(proposed, maximum=self.maximum)
            # Live Batch jobs are collected on subsequent resume, never polled in a tight loop.
            for key, context in unique.items():
                if self.get(context) is not None:
                    continue
                slot=fingerprint(['terra-correctness',key,attempt])
                receipt=self.queue.result(slot)
                if receipt is None:
                    continue
                refused=any(c.get('type')=='refusal' for output in receipt.get('output',[]) for c in output.get('content',[]))
                decision=None; error=None
                try:
                    if refused or receipt.get('status')!='completed':
                        raise ValueError('provider refusal' if refused else 'incomplete or rejected Terra output')
                    decision=validate(strict_json(output_text(receipt)),context)
                except (ValueError,TypeError,KeyError,ArithmeticError) as exc:
                    error=str(exc)
                state='completed' if decision else 'refused' if refused else 'terminal_failure' if attempt==2 or receipt.get('status') not in {'completed','incomplete'} else 'invalid_response'
                provenance={'response_batch_slot':slot,'payload_sha256':fingerprint(self.payload([context])),
                            'validation_error':error,'backend':'responses-batch','rubric_unchanged':True}
                with self.ledger.db:
                    self.ledger.db.execute('''INSERT INTO comparisons VALUES (?,?,?,?,?,?,?)
                        ON CONFLICT(key) DO UPDATE SET state=excluded.state,attempts=excluded.attempts,
                        decision=excluded.decision,provenance=excluded.provenance''',
                        (key,self.namespace,canonical(context),state,attempt,canonical(decision),canonical(provenance)))
        return {key:self.get(context) for key,context in unique.items()}

    def progress(self, contexts):
        states=Counter()
        for context in {self.key(c):c for c in contexts}.values():
            if self.get(context) is not None:
                row=self.ledger.db.execute('SELECT provenance FROM comparisons WHERE key=?',(self.key(context),)).fetchone()
                provenance=strict_json(row['provenance']) if row['provenance'] else {}
                states['new_batch_valid' if provenance.get('response_batch_slot') else 'historical_cache_hit']+=1
                continue
            row=self.ledger.db.execute('SELECT state FROM comparisons WHERE key=?',(self.key(context),)).fetchone()
            states[row['state'] if row else 'not_resolved']+=1
        pending=self.queue.ledger.db.execute('SELECT COUNT(*) FROM attempts WHERE reserved>0 OR state IN (?,?,?)',
            ('dispatch_intent','delivery_unknown','provider_mismatch')).fetchone()[0]
        return {'comparisons':sum(states.values()),'states':dict(states),'pending_or_unknown_billing':pending,
                'semantic_complete':sum(states[k] for k in ('new_batch_valid','historical_cache_hit'))==sum(states.values()),
                'operational_complete':not pending and not any(states[k] for k in ('not_resolved','invalid_response','historical_unknown'))}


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
