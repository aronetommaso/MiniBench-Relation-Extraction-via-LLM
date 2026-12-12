"""Read-only input planning and explicitly budgeted dispatch for the forced judge."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

from deepreadUQ.main_UQ import ROOT, data_contract, select
from deepreadUQ.table_graph import normalize_prediction
from experiments.persistence import save
from ..aoe_study import judge as phase1
from ..common import canonical, digest_bytes, fingerprint, strict_json
from .protocol import VERSION, accepted, anchored, edit_context, potential_edits, potential_requests, request, semantic_table, validate

ARMS = ("DR-REFINE-BLIND","DR-REFINE-DECOMP")
SETTINGS = {**strict_json((ROOT/"configs/aoe_study_v1.json").read_bytes())["judge"],"max_input_tokens":8192}
ENDPOINT = {"cohort":"new","unit":"instance","name":"semantic_fixed_slot_cell_f1_lower",
            "contrast":"DR-REFINE-DECOMP minus DR-REFINE-BLIND","error_threshold":1,
            "sensitivity_threshold":0.5,"bootstrap_replicates":1000,"seed":42}


def load(path):
    return strict_json(path.read_bytes())


def contained(workspace, *sources):
    path=workspace.resolve()
    for source in sources:
        source=source.resolve()
        if path==source or path in source.parents or source in path.parents:
            raise ValueError(f"judge workspace must be separate from {source}")
    return path


def expanded_inputs(source):
    """Load complete logical slots from both cohorts, without evaluating scores."""
    source=source.resolve()
    if not (source/"matched-packets.json").is_file():
        raise ValueError("the expanded pilot has not published the common packets; finish nested acquisition and both arms first")
    binding=load(source/"execution.json")
    prepared=Path(binding["prepared"])
    inputs={}
    def read(path):
        data=path.read_bytes()
        inputs[str(path.resolve())]=digest_bytes(data)
        return strict_json(data)
    preparation=read(prepared/"manifest.json")
    if fingerprint(preparation)!=binding["prepared_sha256"] or preparation["arms"]!=list(ARMS):
        raise ValueError("unexpected expanded refinement protocol")
    cohort_specs=(("development","pilot",preparation["development_ids"],Path(preparation["archive"])),
                  ("new","test",preparation["new_ids"],source/"nested-expanded-v1"))
    slots=[]
    packets=read(source/"matched-packets.json")
    for cohort,split,ids,root in cohort_specs:
        records=select(split,ids)
        manifest=read(root/"manifest.json")
        if (not manifest["live"] or manifest["instances"]!=ids or manifest["split"]!=split
                or data_contract(split,records)!=manifest["dataset"]
                or manifest["config"]!=preparation["nested_config"]
                or (manifest["config"]["trajectories"],manifest["config"]["generations"])!=(5,5)
                or manifest["embedding_cache_mode"]!="cold_run_local"
                or manifest["evaluation_config"]!=preparation["evaluator"]):
            raise ValueError(f"incomplete or incompatible nested archive for {cohort}")
        for record in records:
            case=record["record_id"]
            folder=root/"instances"/case
            raw=read(folder/"prediction.json")
            slots.append(make_slot(record,cohort,"DR-UQ",0,0,raw,"archived_selected"))
            for t in range(1,6):
                for n in range(1,6):
                    sample=read(folder/"trajectories"/str(t)/f"sample-{n}.json")
                    slot=make_slot(record,cohort,"nested",t,n,sample["prediction"],sample["status"])
                    if sample["prediction"] is not None:
                        path=folder/"trajectories"/str(t)/f"sample-{n}.normalized.graph.json"
                        slot["graph"]=read(path)
                    slots.append(slot)
            expected=fingerprint(packets[case])
            for arm in ARMS:
                for n in range(1,4):
                    sample=read(source/arm.lower()/"instances"/case/f"sample-{n}.json")
                    if sample["matched_packet"]!=expected:
                        raise ValueError(f"pair does not share the frozen refinement packet: {case}")
                    slots.append(make_slot(record,cohort,arm,0,n,sample["prediction"],sample["status"]))
    for arm in ARMS:
        manifest=read(source/arm.lower()/"manifest.json")
        if (not manifest["live"] or manifest["config"]!={**preparation["refinement_config"],"condition":arm}
                or manifest["replicates"]!=3
                or set(manifest["instances"])!=set(packets) or manifest["packets_sha256"]!=fingerprint(packets)):
            raise ValueError("refinement arm is missing or incompatible")
    return slots, inputs, preparation["evaluator"]


def make_slot(record,cohort,arm,t,g,prediction,status):
    return {"record":record,"cohort":cohort,"arm":arm,"trajectory":t,"generation":g,
            "prediction":prediction,"status":status,
            "slot":f"{record['record_id']}/{arm}/{t}/{g}"}


def tables(slots, config):
    for slot in slots:
        record=slot["record"]
        raw=slot["prediction"] if slot["prediction"] is not None else {"rows":[]}
        prediction=normalize_prediction(raw,record["task"],query=record["query"])
        table, normalized, groups, cells=semantic_table(record,prediction,config,slot["slot"])
        yield slot,table,normalized,groups,cells


def stratum_tables(entries):
    archived={slot["record"]["record_id"]:table for slot,table,*_ in entries if slot["arm"]=="DR-UQ"}
    for slot,table,*_ in entries:
        if slot["arm"] in ARMS and slot["prediction"] is not None:
            yield slot,archived[slot["record"]["record_id"]],table


def audit_fixtures():
    """Controlled known comparisons, separate from actual tables."""
    for task in ("academic_0","academic_1","medical_0"):
        basic={"task":task,"query":"Match explicitly stated records and values."}
        for g,p,want in (("Experiment A","Experiment A",100),("Setting 1","Setting 2",0),
                         ("Record 7","Record 8",0),("Entity A","Entity A",100)):
            yield {"kind":"row",**basic,"keys":[{"name":"record","about":"Experiment or record identifier"}],
                   "gold":{"record":g},"prediction":{"record":p}},want
        for g,p,want in (("No improvement","No improvement",100),("Condition present","Condition absent",0),
                         ("90 seconds","90 kilograms",0),(["x","y"],["x"],40)):
            yield {"kind":"cell",**basic,"column":{"name":"result","about":"Value and unit or status"},
                   "keys":[{"record":"A"},{"record":"A"}],"gold":g,"prediction":p,"numeric_rule":None},want


def plan_requests(entries):
    items={}
    def enqueue(context, group, stage, replica=0, expected=None):
        key=fingerprint([context,replica])
        row=items.setdefault(key,{"context":context,"replica":replica,"groups":[],"stages":[],
                                  "payload_sha256":fingerprint(request(context,SETTINGS))})
        if group not in row["groups"]:
            row["groups"].append(group)
        if stage not in row["stages"]:
            row["stages"].append(stage)
        if expected is not None:
            row["expected_credit"]=expected
    for slot,table,*_ in entries:
        group={"nested":"nested","DR-UQ":"selected"}.get(slot["arm"],"refinement")
        for context,stage in potential_requests(table):
            enqueue(context,group,stage)
    for _,before,after in stratum_tables(entries):
        for context in potential_edits(before,after):
            enqueue(context,"refinement","edits")
    strata=defaultdict(list)
    for key,row in items.items():
        c=row["context"]
        if any(stage in row["stages"] for stage in ("row","fixed_cell")):
            strata[c["task"],c["kind"]].append((key,c))
    for group in strata.values():
        for _,context in sorted(group)[:12]:
            enqueue(context,"audit","repeat",replica=1)
    for context,expected in audit_fixtures():
        enqueue(context,"audit","fixture",replica=2,expected=expected)
    return items


def code_fingerprint():
    files=sorted(Path(__file__).parent.glob("*.py"))
    root=Path(__file__).parents[1]
    files+= [root/"aoe_study"/f for f in ("protocols.py","judge.py")]
    files+= [root/f for f in ("aoe.py","alignment.py","cells.py")]
    files+= [ROOT/"deepreadUQ"/f for f in ("table_graph.py","uncertainty.py","assessment.py","pilot_validation.py")]
    return fingerprint({p.name:digest_bytes(p.read_bytes()) for p in files})


def budget_plan(items):
    partitions=defaultdict(list)
    for row in items.values():
        groups=row["groups"]
        group=groups[0] if len(groups)==1 else "shared:"+"+".join(sorted(groups))
        partitions[group].append(row)
    result={}
    for group,rows in sorted(partitions.items()):
        estimated=[(len(canonical(request(x["context"],SETTINGS)))+3)//4 for x in rows]
        expected=sum(phase1.usd_reserve(SETTINGS,min(t,SETTINGS["max_input_tokens"])) for t in estimated)
        upper=len(rows)*phase1.usd_reserve(SETTINGS,SETTINGS["max_input_tokens"])
        result[group]={"unique_context_replicas_upper":len(rows),
                       "conditional_cell_or_edit_only":sum(set(x["stages"]) <= {"conditional_cell","edits"} for x in rows),
                       "count_requests_upper":len(rows),"generation_requests_with_retry_upper":2*len(rows),
                       "estimated_full_output_first_attempt_usd":phase1.money(expected),
                       "reservation_envelope_including_retry_usd":phase1.money(2*upper),
                       "max_estimated_tokens":max(estimated)}
    return result


def prepare(source, workspace):
    workspace=contained(workspace,source)
    slots,inputs,config=expanded_inputs(source)
    contained(workspace,*(Path(name).parent for name in inputs if Path(name).name=="manifest.json"))
    entries=list(tables(slots,config))
    items=plan_requests(entries)
    plan={"protocol":VERSION,"endpoint":ENDPOINT,"code":code_fingerprint(),"judge":SETTINGS,
          "source":str(source.resolve()),"workspace":str(workspace),"inputs":inputs,"requests":items,
          "slots":dict(Counter(slot["arm"] for slot in slots)),"preflight":budget_plan(items)}
    hash_=fingerprint(plan)
    save(workspace/"plan.json",{**plan,"plan_sha256":hash_},immutable=True)
    save(workspace/"preflight.json",{"plan_sha256":hash_,"slots":plan["slots"],"model":SETTINGS["model"],
                                   "by_namespace":plan["preflight"],"judge_calls_made":0},immutable=True)
    return {"plan_sha256":hash_,"requests_upper":len(items),"preflight":str(workspace/"preflight.json")}


def load_plan(workspace):
    plan=load(workspace/"plan.json")
    check={k:v for k,v in plan.items() if k!="plan_sha256"}
    if (plan["workspace"]!=str(workspace.resolve()) or fingerprint(check)!=plan["plan_sha256"] or plan["code"]!=code_fingerprint()
            or plan["judge"]!=SETTINGS or plan["endpoint"]!=ENDPOINT):
        raise ValueError("judge plan or frozen protocol changed")
    for path,want in plan["inputs"].items():
        if digest_bytes(Path(path).read_bytes())!=want:
            raise ValueError(f"source artifact changed: {path}")
    return plan


class ForcedJudge:
    def __init__(self, ledger, plan, transport=None):
        self.ledger,self.plan,self.transport=ledger,plan,transport
        self.id=plan["plan_sha256"]

    def compare(self, context, replica=0):
        local=fingerprint([context,replica])
        entry=self.plan["requests"].get(local)
        payload=request(context,SETTINGS)
        if entry is None or entry["payload_sha256"]!=fingerprint(payload):
            raise ValueError("unapproved judge request")
        key=fingerprint([self.id,local])
        for stage in ("generate","retry"):
            old=self.ledger.get(key,stage)
            if old and old["state"]=="completed":
                receipt=strict_json(old["receipt"])
                saved=validate(strict_json(receipt["text"]),context)
                if (strict_json(old["request"])!=payload or receipt["model"]!=SETTINGS["model"]
                        or receipt["status"]!="completed" or saved!=strict_json(old["decision"])):
                    raise ValueError("cached judgment failed validation")
                return saved
            if old and old["state"]!="invalid_response":
                return None
            if not old and self.transport is None:
                return None
            if old:
                continue
            count=self.ledger.get(key,"count")
            count_request=phase1.count_payload(payload)
            if not count:
                if not self.ledger.claim(self.id,key,"count",0,count_request):
                    return None
                start=perf_counter()
                try:
                    tokens,receipt=self.transport.count(payload)
                    if type(tokens) is not int or tokens<1:
                        raise ValueError("bad provider token count")
                except Exception as exc:
                    self.ledger.finish(key,"count","delivery_unknown",self.transport.error(exc),perf_counter()-start)
                    return None
                self.ledger.finish(key,"count","completed" if tokens<=SETTINGS["max_input_tokens"] else "input_limit",
                                   {**receipt,"input_tokens":tokens},perf_counter()-start,0)
                count=self.ledger.get(key,"count")
            if count["state"]!="completed":
                return None
            tokens=strict_json(count["receipt"])["input_tokens"]
            if strict_json(count["request"])!=count_request or type(tokens) is not int or not 1<=tokens<=SETTINGS["max_input_tokens"]:
                raise ValueError("token count receipt mismatch")
            if not self.ledger.claim(self.id,key,stage,phase1.usd_reserve(SETTINGS,tokens),payload):
                return None
            start=perf_counter()
            try:
                receipt=self.transport.generate(payload)
            except Exception as exc:
                self.ledger.finish(key,stage,"delivery_unknown",self.transport.error(exc),perf_counter()-start)
                return None
            usage=receipt.get("usage") or {}
            input_,output=usage.get("input_tokens"),usage.get("output_tokens")
            if (receipt.get("model")!=SETTINGS["model"] or type(input_) is not int or type(output) is not int
                    or not 0<=input_<=tokens or not 0<=output<=SETTINGS["max_output_tokens"]):
                self.ledger.finish(key,stage,"provider_mismatch",receipt,perf_counter()-start)
                raise ValueError("judge response outside approved accounting envelope; reservation retained")
            # Deliberately conservative, same as the phase I ceiling-based price reconciliation.
            cost=phase1.token_cost(input_,SETTINGS["pricing"]["input_ceiling_per_million"])+phase1.token_cost(
                output,SETTINGS["pricing"]["output_per_million"])
            try:
                if receipt["status"]!="completed":
                    raise ValueError("response incomplete")
                decision=validate(strict_json(receipt["text"]),context)
            except (ValueError,TypeError,KeyError,ArithmeticError) as exc:
                self.ledger.finish(key,stage,"invalid_response",{**receipt,"validation_error":str(exc)},perf_counter()-start,cost)
                continue
            self.ledger.finish(key,stage,"completed",receipt,perf_counter()-start,cost,decision)
            return decision
        return None


def dispatch(entries, plan, judge):
    for stage in ("row","fixed_cell"):
        for item in plan["requests"].values():
            if stage in item["stages"]:
                judge.compare(item["context"])
    before_results={}
    for slot,table,*_ in entries:
        result=accepted(table,judge.compare,slot["slot"])
        if slot["arm"]=="DR-UQ":
            before_results[slot["record"]["record_id"]]=table,result
        if slot["arm"] in ARMS and slot["prediction"] is not None:
            before,old=before_results[slot["record"]["record_id"]]
            if old["status"]!= "scored" or result["status"]!="scored":
                continue
            left,right=anchored(old),anchored(result)
            for g in sorted(left.keys() & right.keys()):
                for column in table.targets:
                    if context:=edit_context(before,table,g,left[g],right[g],column):
                        judge.compare(context)
    for row in plan["requests"].values():
        if row["replica"]:
            judge.compare(row["context"],row["replica"])
