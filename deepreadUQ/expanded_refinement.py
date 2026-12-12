"""Freeze, run and resume the paired expanded AOE refinement pilot."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import perf_counter

from evaluation.common import canonical, digest_bytes, fingerprint
from experiments.accounting import CampaignStop, Ledger, amount, pricing_table
from experiments.persistence import Journal, save, writer_lock
from llm import live_settings, measure_request

from .artifacts import RunStore, load
from .campaign import campaign_limit, committed
from .main_UQ import OUTPUT, ROOT, configuration, data_contract, freeze_holdout, preflight, select
from .pilot import CONFIG as NESTED_CONFIG
from .refinement import SOURCE, build_bundle, implementation_hashes, messages, parse_refinement, protected_path
from .sampling import get_client

ARMS = ("DR-REFINE-BLIND", "DR-REFINE-DECOMP")
NESTED = "nested-expanded-v1"
DEFAULT = OUTPUT / "expanded-refinement-ready-v1"
REP = 3
OUT_CAP = 8192
SEED = "aoe-expanded-refinement-v1"


def safe_output(path):
    resolved = path.resolve()
    # Existing phase-II runs are read-only for this protocol.
    if resolved == OUTPUT or resolved in OUTPUT.parents:
        raise ValueError("use a dedicated output directory")
    for run in OUTPUT.iterdir():
        if not run.is_dir() or (run.resolve()!=resolved and run.resolve() not in resolved.parents):
            continue
        own = False
        if run.resolve()==resolved:
            marker=run/"manifest.json"
            own = ((marker.is_file() and load(marker).get("schema")=="aoe-expanded-refinement-v1")
                   or (run/"expanded-binding.json").is_file()
                   or all(item.name==".writer.lock" for item in run.iterdir()))
        if not own:
            raise ValueError(f"output overlaps an existing archive: {run}")
    return resolved


def select_cohort(holdout, excluded=()):
    strata = defaultdict(list)
    for record in select("test",holdout["ids"]):
        if record["record_id"] not in excluded:
            strata[record["task"]].append(record["record_id"])
    if any(len(group)<6 for group in strata.values()):
        raise ValueError("too few eligible held-out instances in a task stratum")
    return [case for task in sorted(strata) for case in sorted(strata[task],
            key=lambda key:fingerprint([SEED,key]))[:6]]


def inventory(reference):
    root = OUTPUT
    archives = []
    for path in sorted(root.glob("*/manifest.json")):
        m = load(path)
        cfg = m.get("config",{})
        if not (path.parent/"instances").is_dir():
            continue
        compatible = (m.get("live") is True and cfg == reference and m.get("embedding_cache_mode")=="cold_run_local")
        cases = []
        ids = m.get("instances",[])
        for case in ids if isinstance(ids,list) else []:
            if not isinstance(case,str):
                continue
            folder = path.parent/"instances"/case/"trajectories"
            artifacts = [folder/str(i)/f"sample-{j}.json" for i in range(1,6) for j in range(1,6)]
            complete = all(f.is_file() for f in artifacts)
            usable = sum(load(f)["prediction"] is not None for f in artifacts if f.is_file())
            cases.append({"id":case,"all_25_slots":complete,"usable_predictions":usable,
                          "frozen_states":len(list(folder.glob("*/terminal_state.json"))),
                          "normalized_uq":(folder.parent/"uncertainty.normalized.json").is_file()})
        archives.append({"run":path.parent.name,"live":m.get("live"),"split":m.get("split"),
                        "compatible_config":compatible,"condition":cfg.get("condition"),"cases":cases})
    return archives


def scenario(source, new_count, total_count, cfg, bound, prices):
    historical = defaultdict(list)
    actions = []
    for path in (source/"attempts").glob("*/*/events.jsonl"):
        for event,row in Journal(source,path.parent.parent.name,path.parent.name).read():
            if event["event_type"]=="dispatch_outcome" and row["cost_usd"] is not None:
                historical[event["phase"]].append(amount(row["cost_usd"]))
    for trace in (source/"instances").glob("*/trajectories/*/trace.json"):
        t=load(trace)
        actions.append((t["policy_calls"],sum(e["kind"]=="observation" and e["action"]["action"]=="SEARCH" for e in t["events"])))
    refinements=[]
    for path in (OUTPUT/"scientific-refinement-live").glob("*/attempts/*/*/events.jsonl"):
        for event,row in Journal(path.parents[3],path.parent.parent.name,path.parent.name).read():
            if event["event_type"]=="dispatch_outcome" and row["cost_usd"] is not None:
                refinements.append(amount(row["cost_usd"]))
    def q90(values):
        return sorted(values)[(9*len(values)+9)//10-1]
    t,n=cfg["trajectories"],cfg["generations"]
    output_rate=amount(prices[cfg["provider"],cfg["model"],"generation"]["output_rate"])
    added_output=Decimal(OUT_CAP-cfg["max_output_tokens"])*output_rate/1000000
    embedding_rate=amount(prices["openai",cfg["embedding_model"],"embedding"]["input_rate"])
    stages={}
    for name, calls, typical, cautious in (
        ("policy",new_count*t*cfg["max_policy_calls"],
         Decimal(str(new_count*t*mean(x[0] for x in actions)))*mean(historical["policy"]),
         new_count*t*cfg["max_policy_calls"]*q90(historical["policy"])),
        ("nested_final",new_count*t*n,new_count*t*n*mean(historical["final_generation"]),
         new_count*t*n*q90(historical["final_generation"])),
        ("refinement",total_count*len(ARMS)*REP,total_count*len(ARMS)*REP*mean(refinements),
         total_count*len(ARMS)*REP*(q90(refinements)+added_output))):
        stages[name]={"max_calls":calls,"operational_usd":str(typical),"cautious_usd":str(cautious)}
    document_cost=Decimal(bound["cold_index_tokens"])*embedding_rate/1000000
    embedding_cost=document_cost+Decimal(str(new_count*t*mean(x[1] for x in actions)))*mean(historical["query"])
    stages["embedding"]={"cold_batches":bound["cold_index_batches"],"max_queries":bound["max_embedding_queries"],
                         "operational_usd":str(embedding_cost),"cautious_usd":bound["embedding_projection_upper_usd"]}
    return stages


def prepare(dest):
    dest = safe_output(dest)
    original = load(SOURCE/"manifest.json")
    cfg = configuration(NESTED_CONFIG,"DR-UQ")
    if cfg != original["config"] or cfg["online_uq"] or cfg["max_actions_per_block"]!=1:
        raise ValueError("nested protocol differs from archived scientific DR-UQ")
    holdout = freeze_holdout(cfg,[])
    prices = pricing_table(original["pricing"],live=True)
    eligibility = preflight(cfg,select("test",holdout["ids"]),prices)
    excluded = {item["instance_id"]:item for item in eligibility["cold_index"] if "status" in item}
    ids = select_cohort(holdout,excluded)
    records = select("test",ids)
    development = original["instances"]
    env = preflight(cfg,records,prices)
    if any("status" in row for row in env["cold_index"]):
        raise ValueError("selected cold-index preflight failed")
    refine = {**cfg,"max_final_output_tokens":OUT_CAP}
    client = get_client(refine,None,None,final=True)
    reserve = amount(Ledger({"max_cost_usd":"1000","max_generation_attempts":1},prices).reserve(
        "generation",cfg["provider"],client.text_request([],OUT_CAP))[0])
    archives = inventory(cfg)
    compatible = [r for r in archives if r["compatible_config"]]
    if len(compatible)!=1 or compatible[0]["run"]!=SOURCE.name:
        raise ValueError("compatible archive inventory changed; audit new candidates for reuse")
    assert all(c["all_25_slots"] and c["normalized_uq"] and c["usable_predictions"] for c in compatible[0]["cases"])
    # Fingerprint source bytes used by the shared packet builder, without evaluating gold.
    source_inputs = {}
    def read(path):
        source_inputs[path.relative_to(SOURCE).as_posix()]=digest_bytes(path.read_bytes())
        return load(path)
    read(SOURCE/"manifest.json")
    mock = {}
    for case in development:
        b=packet(SOURCE,case,cfg,read)
        b,_=bounded(b,refine)
        mock[case] = b
        for suffix in ("",".normalized"):
            path=SOURCE/"instances"/case/f"evaluation{suffix}.json"
            source_inputs[path.relative_to(SOURCE).as_posix()]=digest_bytes(path.read_bytes())
    frozen=load(OUTPUT/"scientific-pilot-freeze"/"manifest.json")["original_pilot_files"]
    for name,want in source_inputs.items():
        relative=(SOURCE/name).relative_to(ROOT).as_posix()
        if frozen.get(relative)!=want:
            raise ValueError(f"archived source differs from scientific freeze: {name}")
    all_ids=development+ids
    costs=scenario(SOURCE,len(ids),len(all_ids),cfg,env,prices)
    manifest={"schema":"aoe-expanded-refinement-v1","development_ids":development,"new_ids":ids,
              "archive":str(SOURCE.resolve()),"nested_config":cfg,"refinement_config":refine,
              "nested_freeze":holdout,"new_data":data_contract("test",records),"arms":list(ARMS),
              "refinement_replicates":REP,"price_profile":original["pricing"],"evaluator":original["evaluation_config"],
              "source_inputs":source_inputs,"implementation":implementation_hashes()}
    financial={"stages":costs,"nested_envelope":env,"refinement_per_call_reserved_usd":str(reserve),
               "refinement_per_arm_full_hold_usd":str(reserve*len(all_ids)*REP),
               "operational_total_usd":str(sum(amount(v["operational_usd"]) for v in costs.values())),
               "cautious_total_usd":str(sum(amount(v["cautious_usd"]) for v in costs.values())),
               "all_generation_full_hold_usd":str(amount(env["generation_billing_reservation_upper_usd"])+reserve*len(all_ids)*REP*len(ARMS)),
               "historical_scientific_holds_usd":str(sum(amount(load(p)["totals"]["retained_reservations_usd"])
                                                           for p in OUTPUT.glob("aoe-scientific-live-*/resources.json")))}
    with writer_lock(dest):
        save(dest/"manifest.json",manifest,immutable=True)
        save(dest/"inventory.json",{"eligible_by_holdout":holdout["ids"],"excluded_by_cold_index":excluded,"archives":archives},immutable=True)
        save(dest/"effective-nested.json",cfg,immutable=True)
        save(dest/"effective-refinement.json",refine,immutable=True)
        save(dest/"freeze.json",holdout,immutable=True)
        save(dest/"preflight.json",financial,immutable=True)
        for case,b in mock.items():
            save(dest/"archived-packets"/f"{case}.json",b,immutable=True)
    print(json.dumps({"preparation":str(dest),"cohort":{"development":development,"new":ids},"economics":financial},indent=2))


def packet(source,case,cfg,read=load):
    b=build_bundle(source,case,cfg,read)
    uq=read(source/"instances"/case/"uncertainty.normalized.json")
    # Lossless dictionary encoding avoids repeating long narrative values in every frequency entry.
    columns=[column["name"] for column in b["task"]["columns"]]
    values, value_ids=[], {}
    def intern(value):
        signature=canonical(value)
        if signature not in value_ids:
            value_ids[signature]=len(values)
            values.append(value)
        return value_ids[signature]
    def compact_row(row):
        return [intern(row[col]) for col in columns]
    rows={}
    for candidate in b["common"]["sampled_graph_candidates"]:
        key=candidate["record_id"]
        variants=candidate["row_alternatives"]
        indexes={canonical(row):i for i,row in enumerate(variants)}
        candidate["row_alternatives"]=[compact_row(row) for row in variants]
        rows[key]=[{"variants": None if f["value"]==["ROW_ABSENT"] else [indexes[canonical(r)] for r in f["value"]],
                    "probability":f["probability"],"count":f["count"]} for f in uq["rows"][key]["frequencies"]]
    def cell_category(value):
        if value[0]=="ROW_MULTIPLICITY":
            return {"multiplicity":[[intern(v),n] for v,n in value[1]]}
        return {"value_id":intern(value)}
    b["common"]["value_dictionary"]=values
    b["common"]["row_column_order"]=columns
    b["common"]["empirical_frequencies"]={"rows":rows,"cells":[{"record_id":c["record_id"],"column":c["column"],
        "frequencies":[{**cell_category(f["value"]),"probability":f["probability"],"count":f["count"]}
                       for f in c["frequencies"]]} for c in uq["cells"]]}
    return b



def payload(bundle,arm):
    rendered=messages(bundle,arm)
    rendered[0]["content"]+=(" Avoid duplicate records. If multiple distinct, supported cases share a schema key, "
                             "preserve those cases with distinguishing fields. Treat marginal frequencies as descriptive, not factual support. "
                            "Decode each row alternative using row_column_order and zero-based value_dictionary indexes. "
                            "Row frequency variants index that candidate's alternative rows; null means row absent. Cell "
                            "value_id and multiplicity refer to value_dictionary. Return actual values, never dictionary indexes.")
    return rendered


def bounded(bundle,cfg):
    """Use one shared evidence packet and omit only whole passages if needed."""
    client = get_client(cfg,None,None,final=True)
    body = {**bundle,"common":{**bundle["common"]}}
    evidence=bundle["common"]["evidence"]

    def max_size():
        return max(measure_request(client.text_request(payload(body,arm),client.max_output_tokens))[1] for arm in ARMS)

    if max_size() <= client.max_input_tokens:
        return body, []
    # Prefix of a document-round-robin ordering. Coordinates and original IDs remain stable.
    docs=defaultdict(list)
    for row in evidence:
        docs[row["coordinate"][0]].append(row)
    ordered=[rows[i] for i in range(max(map(len,docs.values()),default=0)) for rows in docs.values() if i<len(rows)]
    body["common"]["evidence"]=[]
    if max_size() > client.max_input_tokens:
        raise ValueError("candidate/frequency payload alone exceeds refine input cap")
    lo,hi=0,len(ordered)
    while lo<hi:
        mid=(lo+hi+1)//2
        body["common"]["evidence"]=ordered[:mid]
        if max_size()<=client.max_input_tokens:
            lo=mid
        else:
            hi=mid-1
    body["common"]["evidence"]=ordered[:lo]
    return body,[e["id"] for e in ordered[lo:]]


def verify_plan(prepared):
    plan=load(prepared/"manifest.json")
    if implementation_hashes()!=plan["implementation"]:
        raise ValueError("program changed after freezing the expanded pilot")
    if load(prepared/"effective-nested.json")!=plan["nested_config"] or load(prepared/"freeze.json")!=plan["nested_freeze"]:
        raise ValueError("frozen nested settings changed")
    if data_contract("test",select("test",plan["new_ids"]))!=plan["new_data"]:
        raise ValueError("frozen held-out data changed")
    for name,want in plan["source_inputs"].items():
        if digest_bytes((Path(plan["archive"])/name).read_bytes())!=want:
            raise ValueError(f"archived source changed: {name}")
    return plan


def make_packets(plan,nested,fixture):
    bundles={}
    for source,ids in ((Path(plan["archive"]),plan["development_ids"]),(nested,plan["new_ids"] if not fixture else [])):
        if not ids:
            continue
        manifest=load(source/"manifest.json")
        if source==nested and (manifest["instances"]!=ids or manifest["config"]!=plan["nested_config"] or not manifest["live"]
                               or manifest["dataset"]!=plan["new_data"] or manifest["split"]!="test"
                               or manifest["holdout_freeze_sha256"]!=fingerprint(plan["nested_freeze"])
                               or manifest["embedding_cache_mode"]!="cold_run_local"):
            raise ValueError("incompatible nested source")
        for case in ids:
            root=source/"instances"/case
            uq=load(root/"uncertainty.normalized.json")
            if not sum(uq["group_sizes"]):
                bundles[case]={"eligible":False,"reason":"no_usable_nested_graph","source":str(source)}
                continue
            b=packet(source,case,manifest["config"])
            if b["common"]["original_table"] is None:
                # The original selected slot failed. Keep the archived baseline and offer no replacement draft.
                b["common"]["original_table"]={"rows":[]}
            try:
                bounded_bundle, dropped=bounded(b,plan["refinement_config"])
            except ValueError:
                bundles[case]={"eligible":False,"reason":"candidate_payload_too_large","source":str(source)}
                continue
            bundles[case]={"eligible":True,"bundle":bounded_bundle,"source":str(source),"excluded_evidence_ids":dropped}
    return bundles


def acquire(prepared,output,plan,budget,path):
    launch=[sys.executable,"-B","-m","deepreadUQ.main_UQ","run","--config",str(prepared/"effective-nested.json"),
            "--condition","DR-UQ","--split","test","--freeze",str(prepared/"freeze.json"),"--output-root",str(output),
            "--experiment-id",NESTED,"--cold-embedding-cache","--live","--max-cost-usd",budget,"--campaign-plan",str(path)]
    for case in plan["new_ids"]:
        launch+=["--instance",case]
    root=output/NESTED
    if not (root/"summary.json").is_file():
        subprocess.run(launch,cwd=ROOT,check=True)
    acquired=load(root/"manifest.json")
    campaign=load(path)
    if acquired.get("campaign")!={"id":campaign["campaign_id"],"sha256":fingerprint(campaign)} or acquired.get("max_cost_usd")!=budget:
        raise ValueError("nested source was not acquired under this campaign allocation")


def refine(plan,output,bundles,live,limit,campaign):
    cfg=plan["refinement_config"]
    price=pricing_table(plan["price_profile"],live=live)
    key=None
    if live:
        _,key=live_settings(ROOT/".env",model_override=cfg["model"],provider=cfg["provider"])
        if not key:
            raise ValueError("generation credentials missing")
    for arm in ARMS:
        arm_id=arm.lower()
        root=output/arm_id
        manifest={"config":{**cfg,"condition":arm},"live":live,"max_cost_usd":limit,"replicates":REP,
                  "instances":list(bundles),"packets_sha256":fingerprint(bundles)}
        if campaign:
            manifest["campaign"]={"id":campaign["campaign_id"],"sha256":fingerprint(campaign)}
        with campaign_limit(output,arm_id,limit,campaign) as ceiling, writer_lock(root):
            limits={"max_generation_attempts":len(bundles)*REP,"instance_timeout_seconds":cfg["instance_timeout_seconds"],
                    "request_timeout_seconds":cfg["request_timeout_seconds"]}
            if live:
                limits["max_cost_usd"]=ceiling
            store=RunStore(root,manifest,Ledger(limits,price,deadline=perf_counter()+cfg["campaign_timeout_seconds"]),(key,))
            for case,entry in bundles.items():
                store.start_instance()
                for j in range(1,REP+1):
                    target=root/"instances"/case/f"sample-{j}.json"
                    if target.is_file():
                        continue
                    op=f"{case}.g{j}"
                    calls, raw, request_hash = [],None,None
                    if not entry["eligible"] or op in store.interrupted:
                        result={"status":entry.get("reason",store.interrupted.get(op)),"prediction":None}
                    else:
                        bundle=entry["bundle"]
                        sent=payload(bundle,arm)
                        request_hash=fingerprint(sent)
                        client=get_client(cfg,key,store.observer(op),final=True)
                        calls=client.calls
                        fixture=None if live else json.dumps(bundle["common"]["original_table"])
                        try:
                            raw=client.generate(sent,max_output_tokens=client.max_output_tokens,
                                                phase="refinement_finalization",simulate=fixture)
                        except CampaignStop as error:
                            result={"status":error.status,"prediction":None,"error":str(error)}
                        else:
                            last=calls[-1]
                            raw=last.get("raw_response",raw)
                            result=parse_refinement(bundle,raw,last)
                            if store.ledger.outcomes.get(last.get("observation_id"),{}).get("disposition")=="delivery_unknown":
                                result["status"]="delivery_unknown"
                    save(target,{**result,"generation":j,"raw_response":raw,"calls":calls,
                                 "matched_packet":fingerprint(entry),"request_sha256":request_hash},immutable=True)
            save(root/"resources.json",store.resources())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("prepare","simulate","live","monitor","evaluate"))
    parser.add_argument("--prepared",type=Path,default=DEFAULT)
    parser.add_argument("--output-root",type=Path)
    parser.add_argument("--approved-budget-usd")
    parser.add_argument("--nested-cap-usd")
    parser.add_argument("--refine-arm-cap-usd")
    args=parser.parse_args()
    args.prepared=args.prepared.resolve()
    if args.command=="prepare":
        prepare(args.prepared)
        return
    if args.output_root is None:
        parser.error("--output-root is required")
    output=protected_path(safe_output(args.output_root),args.prepared,SOURCE)
    plan=verify_plan(args.prepared)
    nested=output/NESTED
    from .expanded_refinement_review import review, monitor
    if args.command=="monitor":
        print(json.dumps(monitor(output,plan),indent=2))
        return
    if args.command=="evaluate":
        print(review(output,plan))
        return
    with writer_lock(output):
        live=args.command=="live"
        save(output/"expanded-binding.json",{"protocol":plan["schema"],"plan_sha256":fingerprint(plan),"live":live},immutable=True)
        campaign,per_arm=None,None
        if live:
            if None in (args.approved_budget_usd,args.nested_cap_usd,args.refine_arm_cap_usd):
                parser.error("live requires explicit total, nested and per-arm refinement caps")
            approved,nested_cap,refine_cap=map(amount,(args.approved_budget_usd,args.nested_cap_usd,args.refine_arm_cap_usd))
            if min(approved,nested_cap,refine_cap)<=0 or nested_cap+len(ARMS)*refine_cap>approved:
                parser.error("caps must be positive and their sum within the explicitly approved total")
            estimates=load(args.prepared/"preflight.json")
            if nested_cap<=amount(estimates["nested_envelope"]["finalization_and_concurrent_policy_headroom_per_instance_usd"]):
                parser.error("nested allocation cannot cover one instance's configured concurrent admission headroom plus embeddings")
            if refine_cap<amount(estimates["refinement_per_call_reserved_usd"]):
                parser.error("each refinement allocation must cover at least one request reservation")
            campaign={"campaign_id":SEED,"max_cost_usd":format(approved.normalize(),"f"),"arms":[NESTED,*[a.lower() for a in ARMS]]}
            per_arm=format(refine_cap.normalize(),"f")
            path=output/"launch-plan.json"
            save(path,campaign,immutable=True)
            save(output/"execution.json",{"prepared":str(args.prepared),"prepared_sha256":fingerprint(plan),
                 "nested_cap_usd":format(nested_cap.normalize(),"f"),"refine_arm_cap_usd":per_arm},immutable=True)
            acquire(args.prepared,output,plan,format(nested_cap.normalize(),"f"),path)
        bundles=make_packets(plan,nested,not live)
        save(output/"matched-packets.json",bundles,immutable=True)
        refine(plan,output,bundles,live,per_arm,campaign)
        print(review(output,plan))


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError,subprocess.CalledProcessError) as error:
        print(error,file=sys.stderr)
        raise SystemExit(1)
