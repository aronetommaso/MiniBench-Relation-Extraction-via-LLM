"""Per-question Decisions cache and bounded transport; no implicit network operations."""

from collections import Counter, defaultdict
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from time import perf_counter
from evaluation.common import canonical, fingerprint, strict_json
from evaluation.aoe_study.judge import Ledger, convert_cost, money
from .protocol import VERSION, parse, payload

MODEL = "gpt-6-luna"
PRICES = {"date": "2026-12-13", "source": "https://developers.openai.com/api/docs/guides/decisions",
          "input": "0.10", "read": "0.01", "write": "0.125", "output": "0",
          "long_context_threshold": 272000, "long_input_multiplier": "2", "region_multiplier": "1",
          "billing_input_upper": 1050000}


def input_cost(usage, rates=PRICES):
    n = usage.get("input_tokens")
    details = usage.get("input_tokens_details") or {}
    read, write = details.get("cached_tokens"), details.get("cache_write_tokens")
    if any(type(v) is not int or v < 0 for v in (n, read, write)) or read + write > n:
        raise ValueError("invalid or missing billed cache token subsets")
    multiplier = Decimal(rates["region_multiplier"]) * (Decimal(rates["long_input_multiplier"])
        if n > rates["long_context_threshold"] else 1)
    cost = ((n-read-write)*Decimal(rates["input"]) + read*Decimal(rates["read"]) + write*Decimal(rates["write"]))
    return int((cost * multiplier * 1000).to_integral_value(rounding=ROUND_CEILING))


def reservation(rates=PRICES):
    # No Decisions token-count endpoint is documented. Bound the full model context,
    # rather than treating an offline tokenizer estimate as a provider guarantee.
    return int((rates["billing_input_upper"] * max(Decimal(rates[k]) for k in ("input", "read", "write"))
        * Decimal(rates["long_input_multiplier"]) * Decimal(rates["region_multiplier"]) * 1000).to_integral_value(rounding=ROUND_CEILING))


class OpenAITransport:
    def __init__(self, client):
        self.client = client

    def generate(self, body):
        response = self.client.decisions.with_raw_response.create(**body)
        return {**response.parse().model_dump(mode="json"), "request_id": response.headers.get("x-request-id")}


class FixtureTransport:
    def __init__(self, answers):
        self.answers, self.calls = answers, []

    def generate(self, body):
        self.calls.append(body)
        return {"model": body["model"], "answers": [self.answers[q["name"]] for q in body["questions"]],
                "request_id": "offline-fixture", "simulated": True,
                "usage": {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                          "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 100}}


class DecisionCache:
    def __init__(self, path, plan, *, transport=None, model=MODEL, audit_trial=None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.ledger, self.plan, self.transport = Ledger(path), plan, transport
        self.model, self.audit_trial = model, audit_trial
        self.limit = None
        self.ledger.db.execute("""CREATE TABLE IF NOT EXISTS decision_answers (
            key TEXT PRIMARY KEY, specification BLOB NOT NULL, state TEXT NOT NULL,
            attempts INTEGER NOT NULL, receipt BLOB, batch TEXT)""")
        self.ledger.db.execute("CREATE TABLE IF NOT EXISTS imported_receipts (key TEXT PRIMARY KEY, raw BLOB NOT NULL, source TEXT NOT NULL)")
        self.ledger.db.commit()

    def close(self):
        self.ledger.db.close()

    def authorize(self, budget):
        cap = convert_cost(budget)
        old = self.ledger.db.execute("SELECT budget FROM approvals WHERE plan=?", (self.plan,)).fetchone()
        self.ledger.authorize(self.plan, max(cap, old[0] if old else 0), bool(old))
        self.limit = cap

    def key(self, spec):
        return fingerprint(["decisions", self.model, VERSION, spec, self.audit_trial])

    def get(self, spec):
        row = self.ledger.db.execute("SELECT * FROM decision_answers WHERE key=?", (self.key(spec),)).fetchone()
        if not row or row["state"] not in {"completed","refused"}:
            return None
        if strict_json(row["specification"]) != spec:
            raise ValueError("cached question changed")
        if row["batch"] is None:
            batch = self.ledger.db.execute("SELECT raw FROM imported_receipts WHERE key=?", (self.key(spec),)).fetchone()
            raw = strict_json(batch[0])
        else:
            batch = self.ledger.get(row["batch"], "decisions")
            raw = strict_json(batch["receipt"])
        answers = [a for a in raw["answers"] if isinstance(a,dict) and a.get("name") == spec["question_id"]]
        if len(answers) != 1 or raw["model"] != self.model:
            raise ValueError("cached decision has no unique matching receipt")
        result = parse(answers[0], spec)
        stored = strict_json(row["receipt"])
        if canonical(stored["answer"]) != canonical(result):
            raise ValueError("cached probabilities differ from original receipt")
        return {**result, "receipt": stored}

    def import_from(self, source, namespace):
        """Reuse exact Decisions receipts only, never Terra Responses judgments."""
        source = Path(source)
        if not source.exists():
            return 0
        count = 0
        with Ledger(source, read_only=True) as db:
            if not db.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='decision_answers'").fetchone():
                return 0
            for row in db.db.execute("SELECT * FROM decision_answers WHERE state IN ('completed','refused')"):
                spec = strict_json(row["specification"])
                if spec["namespace"] != namespace or row["key"] != self.key(spec) or self.get(spec) is not None:
                    continue
                if row["batch"] is None:
                    saved = db.db.execute("SELECT raw FROM imported_receipts WHERE key=?", (row["key"],)).fetchone()
                    raw = strict_json(saved[0])
                else:
                    raw = strict_json(db.get(row["batch"], "decisions")["receipt"])
                matches = [a for a in raw["answers"] if isinstance(a,dict) and a.get("name") == spec["question_id"]]
                if raw["model"] != self.model or len(matches) != 1:
                    continue
                checked = parse(matches[0], spec)
                receipt = strict_json(row["receipt"])
                if canonical(checked) != canonical(receipt["answer"]):
                    raise ValueError("source decision cache failed validation")
                with self.ledger.db:
                    self.ledger.db.execute("INSERT OR IGNORE INTO imported_receipts VALUES (?,?,?)", (self.key(spec), canonical(raw), str(source)))
                    self.ledger.db.execute("INSERT OR IGNORE INTO decision_answers VALUES (?,?,?,0,?,NULL)",
                        (self.key(spec), canonical(spec), row["state"], canonical(receipt)))
                count += 1
        return count

    def compare_all(self, specs, *, batch_size=8):
        if not 1 <= batch_size <= 64:
            raise ValueError("configured grouping must be 1..64")
        groups = defaultdict(list)
        for spec in {self.key(s): s for s in specs}.values():
            if self.get(spec) is not None:
                continue
            old = self.ledger.db.execute("SELECT state,attempts FROM decision_answers WHERE key=?", (self.key(spec),)).fetchone()
            if old and (old[0] in {"dispatch_intent", "unknown", "refusal_unmapped"} or old[1] >= 2):
                continue
            shared = {k: spec["context"].get(k) for k in ("query", "schema", "column", "task")}
            groups[fingerprint([spec["namespace"], spec["purpose"], shared])].append(spec)
        if self.transport is not None:
            for group in groups.values():
                batch = []
                for spec in group:
                    candidate = batch + [spec]
                    if batch and (len(candidate) > batch_size or len(canonical(payload(candidate))) > 28000):
                        self.dispatch(batch)
                        batch = []
                    batch.append(spec)
                if batch:
                    self.dispatch(batch)
        return {s["question_id"]: self.get(s) for s in specs}

    def dispatch(self, specs):
        # Explicit caching is useful only for genuinely shared, sufficiently long
        # prefixes. It never caches per-question gold inside verifier namespaces.
        shared = {k: specs[0]["context"][k] for k in ("query", "schema", "column", "task") if k in specs[0]["context"]}
        body = payload(specs, self.model, cache=len(canonical(shared)) >= 4096)
        if len(canonical(body)) > 28000:
            if len(specs) == 1:
                return  # Explicitly unsupported, never silently truncate a context.
            middle = len(specs)//2
            self.dispatch(specs[:middle]); self.dispatch(specs[middle:])
            return
        attempts = [self.ledger.db.execute("SELECT attempts FROM decision_answers WHERE key=?", (self.key(s),)).fetchone() for s in specs]
        request = fingerprint([self.plan, body, [r[0] if r else 0 for r in attempts], self.audit_trial])
        reserve = 0 if isinstance(self.transport, FixtureTransport) else reservation()
        if self.limit is None or sum(self.ledger.totals(self.plan)) + reserve > self.limit:
            raise ValueError("approved cumulative Decisions budget exhausted")
        if not self.ledger.claim(self.plan, request, "decisions", reserve, body):
            return
        with self.ledger.db:
            for spec in specs:
                self.ledger.db.execute("""INSERT INTO decision_answers VALUES (?,?,?,1,NULL,?)
                    ON CONFLICT(key) DO UPDATE SET state='dispatch_intent',attempts=attempts+1,batch=excluded.batch""",
                    (self.key(spec), canonical(spec), "dispatch_intent", request))
        started = perf_counter()
        try:
            raw = self.transport.generate(body)
        except Exception as exc:
            from llm import safe_error
            diagnostic={"error":type(exc).__name__,"status_code":getattr(exc,"status_code",None),
                "request_id":getattr(exc,"request_id",None),"message":safe_error(str(exc),None)}
            self.ledger.finish(request, "decisions", "delivery_unknown", diagnostic, perf_counter()-started)
            with self.ledger.db:
                for spec in specs:
                    self.ledger.db.execute("UPDATE decision_answers SET state='unknown' WHERE key=?", (self.key(spec),))
            return
        try:
            if raw.get("model") != self.model:
                raise ValueError("provider model mismatch")
            spent = 0 if raw.get("simulated") and isinstance(self.transport, FixtureTransport) else input_cost(raw["usage"])
            if spent > reserve:
                raise ValueError("usage exceeded reservation")
        except (ValueError, KeyError, TypeError):
            self.ledger.finish(request, "decisions", "provider_mismatch", raw, perf_counter()-started)
            raise ValueError("Decisions provider identity/usage mismatch; reservations retained")
        returned=raw.get("answers")
        returned=returned if isinstance(returned,list) else []
        named=[a for a in returned if isinstance(a,dict) and isinstance(a.get("name"),str)]
        names = Counter(a["name"] for a in named)
        by_name = {a["name"]: a for a in named}
        foreign=sum(a["name"] not in {s["question_id"] for s in specs} for a in named)+len(returned)-len(named)
        valid = {}
        for spec in specs:
            try:
                if names[spec["question_id"]] != 1:
                    raise ValueError("missing/duplicate answer")
                checked = parse(by_name[spec["question_id"]], spec)
                if checked["status"] in {"valid","refused"}:
                    valid[spec["question_id"]] = checked
            except (ValueError, TypeError, KeyError):
                pass
        refused=sum(r["status"]=="refused" for r in valid.values())
        unmapped_refusal=any(isinstance(a,dict) and a.get("type")=="refusal" and
            (not isinstance(a.get("name"),str) or a["name"] not in {s["question_id"] for s in specs} or names[a["name"]]!=1) for a in returned)
        self.ledger.finish(request, "decisions", ("completed_with_refusals" if refused else "completed") if len(valid) == len(specs) and not foreign else "invalid_response",
                           raw, perf_counter()-started, spent)
        with self.ledger.db:
            for spec in specs:
                answer = valid.get(spec["question_id"])
                receipt = {"comparison_id": spec["comparison_id"], "question_id": spec["question_id"],
                    "question_type": spec["type"], "context_hash": fingerprint(spec["context"]), "backend": "decisions",
                    "model": self.model, "rubric_version": VERSION, "prompt_version": spec["prompt_version"],
                    "available_classes": spec.get("choices"), "answer": answer, "request_id": raw.get("request_id"),
                    "usage": raw["usage"], "elapsed_seconds": perf_counter()-started,
                    "request_cost_usd": money(spent), "cost_scope": "whole aggregated request; do not sum per answer",
                    "ignored_foreign_answers":foreign,
                    "validation_status": answer["status"] if answer else "provider_refusal_unmapped" if unmapped_refusal else "technical_unresolved", "retry_status": "initial" if not attempts[specs.index(spec)] else "retry"}
                self.ledger.db.execute("UPDATE decision_answers SET state=?,receipt=? WHERE key=?",
                    (("refused" if answer["status"]=="refused" else "completed") if answer else "refusal_unmapped" if unmapped_refusal else "invalid_response", canonical(receipt), self.key(spec)))

    def progress(self, specs):
        records={}
        for spec in {self.key(s):s for s in specs}.values():
            result=self.get(spec)
            row=self.ledger.db.execute("SELECT state,attempts FROM decision_answers WHERE key=?",(self.key(spec),)).fetchone()
            state="valid" if result and result["status"]=="valid" else "refused" if result else row["state"] if row else "not_requested"
            attempts=row["attempts"] if row else 0
            records[spec["question_id"]]={"state":state,"attempts":attempts,
                "automatically_retryable":state in {"not_requested","invalid_response"} and attempts<2}
        counts=dict(Counter(r["state"] for r in records.values()))
        return {"planned":len(records),"states":counts,"complete":all(r["state"]=="valid" for r in records.values()),
            "automatically_retryable":sum(r["automatically_retryable"] for r in records.values()),
            "records":records,"refusals_are_terminal":True}
