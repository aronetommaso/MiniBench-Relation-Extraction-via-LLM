"""Durable Responses Batch queue, bounded per request and resumable without re-submission."""

from decimal import Decimal, ROUND_CEILING
from io import BytesIO
from pathlib import Path
from time import perf_counter
import json

from evaluation.common import canonical, fingerprint, strict_json
from evaluation.aoe_study.judge import Ledger, convert_cost
from experiments.persistence import save

PRICING_DATE = "2026-12-13"
RATES = {"gpt-6-luna": {"input": ".05", "read": ".005", "write": ".0625", "output": ".25"},
         "gpt-6.1-terra": {"input": ".50", "read": ".025", "write": ".625", "output": "2.50"}}


def charge(body, usage=None, *, input_bound=None):
    rates = RATES[body["model"]]
    n = usage.get("input_tokens") if usage else input_bound
    if type(n) is not int or n < 0 or n > 1050000:
        raise ValueError("a provider-counted input bound is required")
    long = n > 272000
    if usage is None:
        value = n * max(Decimal(rates[k]) for k in ("input", "read", "write")) * (2 if long else 1)
        value += body["max_output_tokens"] * Decimal(rates["output"]) * (Decimal("1.5") if long else 1)
    else:
        out = usage.get("output_tokens")
        details = usage.get("input_tokens_details") or {}
        read, write = details.get("cached_tokens"), details.get("cache_write_tokens")
        if any(type(x) is not int or x < 0 for x in (out, read, write)) or read+write > n or out > body["max_output_tokens"]:
            raise ValueError("invalid Batch billing usage")
        value = ((n-read-write)*Decimal(rates["input"]) + read*Decimal(rates["read"]) + write*Decimal(rates["write"]))*(2 if long else 1)
        value += out*Decimal(rates["output"])*(Decimal("1.5") if long else 1)
    return int((value*1000).to_integral_value(rounding=ROUND_CEILING))


class SDKTransport:
    def __init__(self, client):
        self.client = client

    def count_input(self, body):
        from evaluation.aoe_study.judge import count_payload
        return self.client.responses.input_tokens.count(**count_payload(body)).input_tokens

    def upload(self, data):
        return self.client.files.create(file=("requests.jsonl", BytesIO(data)), purpose="batch").id

    def create(self, file_id):
        return self.client.batches.create(input_file_id=file_id, endpoint="/v1/responses", completion_window="24h").model_dump(mode="json")

    def retrieve(self, batch_id):
        return self.client.batches.retrieve(batch_id).model_dump(mode="json")

    def content(self, file_id):
        return self.client.files.content(file_id).content


class BatchQueue:
    def __init__(self, root, plan, *, transport=None, simulated=False):
        self.root, self.plan, self.transport, self.simulated = Path(root), plan, transport, simulated
        self.root.mkdir(parents=True, exist_ok=True)
        save(self.root / "binding.json", {"plan": plan, "simulated": simulated, "endpoint": "/v1/responses"}, immutable=True)
        self.ledger = Ledger(self.root / "comparisons.sqlite3")
        self.ledger.db.execute("CREATE TABLE IF NOT EXISTS imported_batch_results (key TEXT PRIMARY KEY, body BLOB NOT NULL, receipt BLOB NOT NULL, source TEXT NOT NULL)")
        self.ledger.db.commit()
        self.limit = None

    def close(self):
        self.ledger.db.close()

    def authorize(self, budget):
        self.limit = convert_cost(budget)
        old = self.ledger.db.execute("SELECT budget FROM approvals WHERE plan=?", (self.plan,)).fetchone()
        self.ledger.authorize(self.plan, max(self.limit, old[0] if old else 0), bool(old))

    def result(self, slot):
        row = self.ledger.get(slot, "response-batch")
        if row and row["state"] in {"completed", "invalid_response", "rejected"}:return strict_json(row["receipt"])
        imported=self.ledger.db.execute("SELECT receipt FROM imported_batch_results WHERE key=?",(slot,)).fetchone()
        return strict_json(imported[0]) if imported else None

    def import_result(self, source, slot, body):
        """Reuse a compatible smoke receipt without duplicating its original charge."""
        source=Path(source)
        if not source.exists() or self.result(slot) is not None:return False
        with Ledger(source,read_only=True) as db:
            row=db.get(slot,"response-batch")
            if not row or row["state"]!="completed" or strict_json(row["request"])!=body:return False
            receipt=strict_json(row["receipt"])
            if receipt.get("status")!="completed" or receipt.get("model")!=body["model"]:return False
            charge(body,receipt["usage"])
        with self.ledger.db:
            self.ledger.db.execute("INSERT INTO imported_batch_results VALUES (?,?,?,?)",(slot,canonical(body),canonical(receipt),str(source)))
        return True

    def submit(self, items, *, maximum=25):
        if self.transport is None:
            raise ValueError("Batch submission requires an explicit transport")
        planned={i["slot"] for path in (self.root/"jobs").glob("*.json")
                 for i in strict_json(path.read_bytes())["items"]}
        for item in items:
            old=self.ledger.db.execute("SELECT body FROM imported_batch_results WHERE key=?",(item["slot"],)).fetchone()
            if old and strict_json(old[0])!=item["body"]:raise ValueError("imported Batch slot body changed")
        pending = [i for i in items if i["slot"] not in planned and self.result(i["slot"]) is None and self.ledger.get(i["slot"], "response-batch") is None]
        while pending:
            selected = []
            funds = self.limit - sum(self.ledger.totals(self.plan)) if self.limit is not None else -1
            for item in pending[:maximum]:
                body = item["body"]
                count_key = fingerprint(["count", body])
                row = self.ledger.get(count_key, "count")
                if row is None:
                    self.ledger.claim(self.plan, count_key, "count", 0, body)
                    try:
                        n = self.transport.count_input(body)
                    except Exception as exc:
                        self.ledger.finish(count_key, "count", "delivery_unknown", {"error": type(exc).__name__}, 0)
                        raise ValueError("input count unresolved; no generation was submitted") from exc
                    self.ledger.finish(count_key, "count", "completed", {"input_tokens": n}, 0, 0)
                    row = self.ledger.get(count_key, "count")
                if row["state"] != "completed":
                    raise ValueError("provider input count remains unresolved")
                n = strict_json(row["receipt"])["input_tokens"]
                if n > item.get("max_input_tokens",120000):
                    self.ledger.claim(self.plan,item["slot"],"response-batch",0,body)
                    self.ledger.finish(item["slot"],"response-batch","rejected",
                        {"status":"input_limit","input_tokens":n,"max_input_tokens":item.get("max_input_tokens",120000)},0,0)
                    continue
                reserve = 0 if self.simulated else charge(body, input_bound=n)
                if reserve > funds:
                    break
                selected.append({**item, "input_bound": n, "reservation": reserve})
                funds -= reserve
            if not selected:
                break
            batch_key = fingerprint([self.plan, selected])
            path = self.root / "jobs" / f"{batch_key}.json"
            job = {"state": "prepared", "items": selected, "file_id": None, "batch_id": None}
            # Persist the complete intent before claiming individual reservations.
            # A crash during claims can then resume this same unsent job safely.
            save(path, job)
            self.dispatch(path)
            pending = [i for i in pending if self.ledger.get(i["slot"],"response-batch") is None]

    def dispatch(self, path):
        job = strict_json(path.read_bytes())
        if path.stem != fingerprint([self.plan,job["items"]]):
            raise ValueError("persisted Batch request inventory changed")
        if job["state"] not in {"prepared", "uploaded"}:
            return  # An unknown submission can already be running remotely.
        for item in job["items"]:
            row = self.ledger.get(item["slot"], "response-batch")
            if row is None:
                if self.limit is None or sum(self.ledger.totals(self.plan)) + item["reservation"] > self.limit:
                    return
                if not self.ledger.claim(self.plan, item["slot"], "response-batch", item["reservation"], item["body"]):
                    return
            elif row["state"] != "dispatch_intent":
                raise ValueError("unsent Batch job contains an already reconciled request")
            elif strict_json(row["request"]) != item["body"] or row["reserved"] != item["reservation"]:
                raise ValueError("persisted Batch request differs from its ledger reservation")
        if not job["file_id"]:
            wire = b"".join(canonical({"custom_id": i["slot"], "method": "POST", "url": "/v1/responses", "body": i["body"]})+b"\n" for i in job["items"])
            job["file_id"] = self.transport.upload(wire)
            job["state"] = "uploaded"
            save(path, job)
        job["state"] = "submission_intended"
        save(path, job)
        try:
            response = self.transport.create(job["file_id"])
        except Exception as exc:
            job.update(state="submission_unknown", error=type(exc).__name__)
            save(path, job)
            return
        job.update(batch_id=response["id"], state=response["status"], provider=response)
        save(path, job)

    def collect(self):
        if self.transport is None:
            return
        for path in sorted((self.root / "jobs").glob("*.json")):
            job = strict_json(path.read_bytes())
            if job["state"] in {"prepared", "uploaded"}:
                self.dispatch(path)
                job = strict_json(path.read_bytes())
            if not job.get("batch_id") or job["state"] == "collected":
                continue
            response = self.transport.retrieve(job["batch_id"])
            job.update(state=response["status"], provider=response)
            if response["status"] not in {"completed", "expired", "cancelled", "failed"}:
                save(path, job)
                continue
            by_slot = {i["slot"]: i for i in job["items"]}
            lines = []
            for key in ("output_file_id", "error_file_id"):
                if response.get(key):
                    raw = self.transport.content(response[key])
                    # Preserve the provider's original result envelope, including
                    # request IDs and errors, before normalizing individual bodies.
                    save_path=self.root/"receipts"/(fingerprint(response[key])+".jsonl")
                    from experiments.persistence import atomic
                    if save_path.exists() and save_path.read_bytes()!=raw:
                        raise ValueError("provider Batch output file changed")
                    atomic(save_path,raw)
                    lines.extend(strict_json(line) for line in raw.splitlines() if line.strip())
            counts = {key: sum(line.get("custom_id") == key for line in lines) for key in by_slot}
            if any(line.get("custom_id") not in by_slot for line in lines) or any(v > 1 for v in counts.values()):
                raise ValueError("duplicate or foreign Batch result identifiers; reservations retained")
            for slot, item in by_slot.items():
                row = self.ledger.get(slot, "response-batch")
                if row["state"] != "dispatch_intent":
                    continue
                line = next((v for v in lines if v.get("custom_id") == slot), None)
                body = ((line or {}).get("response") or {}).get("body")
                if body and body.get("usage"):
                    try:
                        if line["response"].get("status_code")!=200 or body.get("model") != item["body"]["model"] or body["usage"]["input_tokens"] > item["input_bound"]:
                            raise ValueError("provider mismatch")
                        spent = 0 if self.simulated else charge(item["body"], body["usage"])
                        if spent > item["reservation"]:
                            raise ValueError("billing envelope exceeded")
                    except (ValueError, KeyError, TypeError):
                        self.ledger.finish(slot, "response-batch", "provider_mismatch", line, 0)
                        raise ValueError("Batch provider usage mismatch; reservations retained")
                    self.ledger.finish(slot, "response-batch", "completed", {**body,"batch_id":job["batch_id"],
                        "batch_custom_id":slot,"batch_request_id":line["response"].get("request_id")}, 0, spent)
                elif line and (line.get("response") or {}).get("status_code") == 400:
                    self.ledger.finish(slot, "response-batch", "rejected", line, 0, 0)
                else:
                    # Missing outputs may have consumed tokens. Do not silently release them.
                    self.ledger.finish(slot, "response-batch", "delivery_unknown", line or response, 0)
            job["state"] = "collected"
            save(path, job)


class FixtureBatchTransport:
    def __init__(self, output):
        self.output, self.uploads, self.batches = output, {}, {}

    def count_input(self, body):
        return max(1, len(canonical(body))//4)

    def upload(self, wire):
        key = fingerprint(wire.decode()); self.uploads[key] = wire
        return key

    def create(self, file_id):
        key = "fixture-"+file_id
        self.batches[key] = file_id
        return {"id": key, "status": "in_progress"}

    def retrieve(self, batch_id):
        return {"id": batch_id, "status": "completed", "output_file_id": self.batches[batch_id]}

    def content(self, file_id):
        results = []
        for line in self.uploads[file_id].splitlines():
            row = strict_json(line); body = row["body"]
            text = self.output(row["custom_id"], body)
            results.append({"custom_id": row["custom_id"], "response": {"status_code": 200,"request_id":"fixture-request-"+row["custom_id"], "body": {
                "id":"resp-fixture-"+row["custom_id"],"model": body["model"], "status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
                "usage": {"input_tokens": self.count_input(body), "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                          "output_tokens": 30, "output_tokens_details": {"reasoning_tokens": 0}}}}})
        return b"\n".join(canonical(r) for r in results)


def output_text(response):
    return "".join(c.get("text", "") for item in response.get("output", []) if item.get("type") == "message"
                   for c in item.get("content", []) if c.get("type") == "output_text")
