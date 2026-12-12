"""Versioned correction of invalid request formats, with an independent ledger."""

from time import perf_counter

from ..aoe_semantic_posthoc.protocol import request, validate
from ..aoe_semantic_posthoc.runner import SETTINGS
from ..aoe_study import judge as billing
from ..common import canonical, fingerprint, strict_json

VERSION="aoe-semantic-completion-format-v1"
def mapped_payload(context, status):
    """Clarify the existing validator contract without removing any valid grade."""
    payload = request(context, SETTINGS)
    if status != "invalid_response" or context["kind"] != "cell":
        return payload
    guidance = (
        " Follow the frozen rule-to-verdict mapping exactly. "
        "Use list_overlap only when both inputs are actual nonempty JSON arrays. "
        "Prose containing semicolons is text, and can receive the text rubric grades. "
        "For numeric columns, equivalent requires numeric_candidate and two unique literal spans. "
        "Use scale percent only for a literal containing %, fraction only for a unitless literal between 0 and 1, "
        "and scalar for a literal without %. Preserve adjacent explicit units in each literal. "
        "A bare number above 1 cannot use fraction or percent. Do not invent a missing % sign. "
        "Numeric columns do not permit partial or essential_equivalence. "
        "Use matches=[] outside list_overlap and numeric=null outside numeric_candidate. "
        "Choose a supported grade, with the original rubric and experimental context."
    )
    payload["instructions"] += guidance
    return payload


def freeze_candidates(plan,by_key):
    jobs={}
    for key,meta in by_key.items():
        if meta["status"]=="completed":
            continue
        if meta["status"] not in ("invalid_response","never_dispatched"):
            raise ValueError(f"unreconciled comparison cannot be retried: {key}")
        original=plan["requests"][key]
        payload=mapped_payload(original["context"],meta["status"])
        jobs[key]={**meta,"context":original["context"],"replica":original["replica"],"payload":payload}
    return jobs


class OverlayJudge:
    def __init__(self, base, ledger, seal, transport=None):
        self.base,self.ledger,self.seal,self.transport=base,ledger,seal,transport
        self.id=seal["completion_sha256"]

    def compare(self, context, replica=0):
        prior=self.base.compare(context,replica)
        if prior is not None:
            return prior
        key=fingerprint([context,replica])
        if key not in self.seal["jobs"]:
            return None
        job=self.seal["jobs"][key]
        payload=job["payload"]
        old=self.ledger.get(key,"generate")
        if old:
            if old["state"]!="completed":
                return None
            receipt=strict_json(old["receipt"])
            checked=validate(strict_json(receipt["text"]),context)
            if (strict_json(old["request"])!=payload or receipt["model"]!=SETTINGS["model"]
                    or receipt["status"]!="completed" or checked!=strict_json(old["decision"])):
                raise ValueError("completion receipt failed integrity checks")
            return checked
        if self.transport is None:
            return None
        count=self.ledger.get(key,"count")
        exact=billing.count_payload(payload)
        if count is None:
            if not self.ledger.claim(self.id,key,"count",0,exact):
                return None
            started=perf_counter()
            try:
                tokens,receipt=self.transport.count(payload)
                if type(tokens) is not int or tokens<1:
                    raise ValueError("invalid input count")
            except Exception as exc:
                self.ledger.finish(key,"count","delivery_unknown",self.transport.error(exc),perf_counter()-started)
                return None
            self.ledger.finish(key,"count","completed" if tokens<=SETTINGS["max_input_tokens"] else "input_limit",
                               {**receipt,"input_tokens":tokens},perf_counter()-started,0)
            count=self.ledger.get(key,"count")
        if count["state"]!="completed":
            return None
        tokens=strict_json(count["receipt"])["input_tokens"]
        if strict_json(count["request"])!=exact or type(tokens) is not int or not 1<=tokens<=SETTINGS["max_input_tokens"]:
            raise ValueError("completion count receipt mismatch")
        if not self.ledger.claim(self.id,key,"generate",billing.usd_reserve(SETTINGS,tokens),payload):
            return None
        started=perf_counter()
        try:
            receipt=self.transport.generate(payload)
        except Exception as exc:
            self.ledger.finish(key,"generate","delivery_unknown",self.transport.error(exc),perf_counter()-started)
            return None
        usage=receipt.get("usage") or {}
        left,right=usage.get("input_tokens"),usage.get("output_tokens")
        if (receipt.get("model")!=SETTINGS["model"] or type(left) is not int or type(right) is not int
                or not 0<=left<=tokens or not 0<=right<=SETTINGS["max_output_tokens"]):
            self.ledger.finish(key,"generate","provider_mismatch",receipt,perf_counter()-started)
            raise ValueError("completion response outside the approved accounting envelope")
        cost=billing.token_cost(left,SETTINGS["pricing"]["input_ceiling_per_million"])+billing.token_cost(
            right,SETTINGS["pricing"]["output_per_million"])
        try:
            if receipt["status"]!="completed":
                raise ValueError("response incomplete")
            decision=validate(strict_json(receipt["text"]),context)
        except (ValueError,TypeError,KeyError,ArithmeticError) as exc:
            self.ledger.finish(key,"generate","invalid_response",{**receipt,"validation_error":str(exc)},perf_counter()-started,cost)
            return None
        self.ledger.finish(key,"generate","completed",receipt,perf_counter()-started,cost,decision)
        return decision


def residual_cost(jobs):
    ceiling=billing.usd_reserve(SETTINGS,SETTINGS["max_input_tokens"])
    bystage={}
    for name in sorted({v["stage"] for v in jobs.values()}):
        group=[j for j in jobs.values() if j["stage"]==name]
        estimates=[(len(canonical(j["payload"]))+3)//4 for j in group]
        bystage[name]={"generations":len(group),"input_counts":len(group),
                       "estimated_full_output_usd":billing.money(sum(billing.usd_reserve(
                           SETTINGS,min(t,SETTINGS["max_input_tokens"])) for t in estimates)),
                       "max_reservation_total_usd":billing.money(len(group)*ceiling)}
    return bystage
