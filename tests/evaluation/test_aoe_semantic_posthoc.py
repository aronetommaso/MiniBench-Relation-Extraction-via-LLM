import json

import pytest

from deepreadUQ.main_UQ import EVALUATION_CONFIG, select
from deepreadUQ.table_graph import table_to_graph
from evaluation.aoe_semantic_posthoc import protocol
from evaluation.aoe_semantic_posthoc.report import build_report, uqdetection
from evaluation.aoe_semantic_posthoc.runner import (
    ForcedJudge, SETTINGS, audit_fixtures, budget_plan, dispatch, make_slot, plan_requests, tables,
)
from evaluation.aoe_study.judge import Ledger, convert_cost
from evaluation.common import fingerprint, strict_json


def reply(verdict, rule, *, kind="cell", missing=(), contradictions=(), matches=(), numeric=None):
    value={"verdict":verdict,"rule":rule,"explanation":"Controlled example.",
           "missing":list(missing),"contradictions":list(contradictions)}
    if kind=="cell":
        value.update(matches=list(matches),numeric=numeric)
    return value


def test_forced_schema_and_partial_credit():
    for kind in ("cell","row"):
        wire=json.dumps(protocol.schema(kind))
        assert not any(token in wire for token in ("abstain","uncertainty","score"))
    ctx={"kind":"row"}
    assert protocol.validate(reply("different","identity_not_established",kind="row",missing=["setting"]),ctx)["credit"]==0
    with pytest.raises(ValueError):
        protocol.validate(reply("abstain","insufficient_context",kind="row"),ctx)
    gold=["x","y","z"]
    context={"kind":"cell","gold":gold,"prediction":["x","else"],"numeric_rule":None}
    assert protocol.validate(reply("partial","list_overlap",missing=["y","z"],matches=[{"gold":0,"prediction":0}]),
                             context)["credit"]==27
    with pytest.raises(ValueError,match="reuses"):
        protocol.validate(reply("partial","list_overlap",missing=["z"],matches=[{"gold":0,"prediction":0},
                                                                               {"gold":1,"prediction":0}]),context)


def test_one_gold_cannot_be_credited_twice():
    record=select("pilot",["academic_PMD_1_en"])[0]
    row=record["answers"][0]
    config=strict_json(EVALUATION_CONFIG.read_bytes())
    table,*_=protocol.semantic_table(record,{"rows":[row,row,{**row,"result":"unrelated"}]},config,"fixture")
    def lookup(ctx):
        return {"verdict":"different","credit":0} if ctx["kind"]=="row" else {"verdict":"unrelated","credit":0}
    result=protocol.accepted(table,lookup,"fixture")
    assert result["rows"]["credit"]==1 and result["rows"]["predicted"]==3
    assert len(result["unmatched"]["duplicate_predictions"])==1
    assert sum(group["cardinality"] for group in result["groups"])==1


class MockTransport:
    def __init__(self, fail=""):
        self.calls=[]
        self.fail=fail
        self.attempts=0

    def count(self,payload):
        self.calls.append(("count",payload))
        return 600,{"synthetic":True}

    def generate(self,payload):
        self.calls.append(("generate",payload))
        self.attempts+=1
        if self.fail=="delivery":
            raise ValueError("fixture interrupted")
        c=strict_json(payload["input"])
        # Audit fixtures deliberately retain known outputs across repetitions.
        expected=dict((fingerprint(x),v) for x,v in audit_fixtures()).get(fingerprint(c))
        if c["kind"]=="row":
            value=reply("same","identity",kind="row") if expected==100 else reply(
                "different","identity_not_established",kind="row",missing=["key identity"])
        elif expected==100:
            value=reply("equivalent","essential_equivalence")
        elif expected==40:
            value=reply("partial","list_overlap",missing=["y"],matches=[{"gold":0,"prediction":0}])
        else:
            value=reply("unrelated","no_overlap")
        return {"model":SETTINGS["model"],"status":"completed","usage":{"input_tokens":600,"output_tokens":30},
                "text":"invalid" if self.fail=="invalid" and self.attempts==1 else json.dumps(value)}

    def error(self,err):
        return {"synthetic":str(err)}


@pytest.mark.parametrize("failure,expected,attempts", [("invalid",0,2),("delivery",None,1)])
def test_retry_validation_and_resume_never_redispatches_unknown(tmp_path,failure,expected,attempts):
    c={"kind":"cell","gold":"gold","prediction":"other","numeric_rule":None}
    payload=protocol.request(c,SETTINGS)
    plan={"plan_sha256":"fixture","requests":{fingerprint([c,0]):{"payload_sha256":fingerprint(payload)}}}
    path=tmp_path/"test.sqlite3"
    transport=MockTransport(failure)
    with Ledger(path) as ledger:
        ledger.authorize("fixture",convert_cost("1"),False)
        judge=ForcedJudge(ledger,plan,transport)
        verdict=judge.compare(c)
        assert (verdict and verdict["credit"])==expected
    with Ledger(path) as ledger:
        ledger.authorize("fixture",convert_cost("1"),True)
        judge=ForcedJudge(ledger,plan,transport)
        assert judge.compare(c)==verdict
        assert transport.attempts==attempts
        assert bool(ledger.totals("fixture")[1])==(failure=="delivery")


def test_offline_end_to_end_and_blinding(tmp_path):
    record=select("pilot",["academic_PMD_1_en"])[0]
    record={**record,"answers":[{**row,"models_and_settings":"Fixed reference settings"} for row in record["answers"]]}
    gold=record["answers"][0]
    raw={"rows":[{**gold,"models_and_settings":"different settings"}]}
    slots=[make_slot(record,"development","DR-UQ",0,0,raw,"valid")]
    for arm in ("DR-REFINE-BLIND","DR-REFINE-DECOMP"):
        for j in range(1,4):
            slots.append(make_slot(record,"development",arm,0,j,raw,"valid"))
    for i in (1,2,3):
        for j in (1,2):
            slot=make_slot(record,"development","nested",i,j,raw,"valid")
            from deepreadUQ.table_graph import normalize_prediction
            slot["graph"]=table_to_graph(normalize_prediction(raw,record["task"],query=record["query"]),record["task"],
                [c["name"] for c in record["table_schema"]["columns"]],query=record["query"],representation="normalized")
            slots.append(slot)
    config=strict_json(EVALUATION_CONFIG.read_bytes())
    entries=list(tables(slots,config))
    requests=plan_requests(entries)
    plan={"plan_sha256":"fixture","requests":requests}
    assert any("shared:" in k for k in budget_plan(requests))
    fixture=MockTransport()
    with Ledger(tmp_path/"ledger.sqlite") as ledger:
        ledger.authorize("fixture",convert_cost("2"),False)
        judge=ForcedJudge(ledger,plan,fixture)
        dispatch(entries,plan,judge)
        for stage,payload in fixture.calls:
            context=strict_json(payload["input"])
            assert not {"arm","method","uncertainty","slot","trajectory","generation"} & context.keys()
        build_report(tmp_path,plan,entries,ForcedJudge(ledger,plan),config)
    report=json.loads((tmp_path/"report.json").read_bytes())
    assert report["semantic_endpoint"]["development"]["eligible_instances"]==1
    assert report["semantic_endpoint"]["development"]["delta"]==0
    assert report["audit"]["controlled"]["paired"]==24
    assert report["audit"]["controlled"]["credit_agreement"]==1
    metrics=report["loto_error_detection"]["by_scope"]["development"]["produced"]["dynamic"]
    assert metrics["support"]["eligible"]>0
    assert metrics["thresholds"]["100"]["semantic"]["u_tot"]["eligible"]==metrics["support"]["eligible"]


def test_loto_excludes_whole_target_trajectory(monkeypatch):
    from evaluation.aoe_semantic_posthoc import report
    original=report.fits
    calls=[]
    def checked(grid,labels,fixed,scheme):
        calls.append(scheme)
        assert scheme=="loto"
        return original(grid,labels,fixed,scheme)
    monkeypatch.setattr(report,"fits",checked)
    record=select("pilot",["academic_PMD_1_en"])[0]
    cfg=strict_json(EVALUATION_CONFIG.read_bytes())
    slots=[]
    for i in (1,2):
        table={"rows":[record["answers"][i-1]]}
        s=make_slot(record,"development","nested",i,1,table,"valid")
        s["graph"]=table_to_graph(table,record["task"],[c["name"] for c in record["table_schema"]["columns"]],
                                  query=record["query"],representation="normalized")
        slots.append(s)
    entries=list(tables(slots,cfg))
    results={s["slot"]:protocol.accepted(t,lambda _:None,s["slot"]) for s,t,*_ in entries}
    summary=uqdetection(entries,results)
    assert calls==["loto"]
    assert summary["initial_coverage"]["usable_nested"]==2
    assert summary["by_scope"]["development"]["produced"]["dynamic"]["support"]["eligible"]==0

def test_numeric_spans_cannot_drop_conflicting_units():
    ctx={"kind":"cell","gold":"duration 5 min","prediction":"duration 5 h",
         "numeric_rule":{"kind":"numeric","absolute_tolerance":"0","relative_tolerance":"0"}}
    value=reply("equivalent","numeric_candidate",numeric={
        "gold":{"literal":"5","scale":"scalar"},"prediction":{"literal":"5","scale":"scalar"}})
    with pytest.raises(ValueError,match="adjacent explicit unit"):
        protocol.validate(value,ctx)


def test_fixture_preflight_ledger_and_report_keep_inputs_sealed(tmp_path):
    from pathlib import Path
    from deepreadUQ.main_UQ import data_contract
    from evaluation.aoe_semantic_posthoc.runner import prepare, expanded_inputs, load_plan, ARMS
    from experiments.persistence import save

    fixture = tmp_path/"extraction"
    development = tmp_path/"development"
    new = fixture/"nested-expanded-v1"
    workspace = tmp_path/"judge"
    prepared = tmp_path/"expanded-prep"
    cfg = {"trajectories":5,"generations":5}
    records = {split:select(split,[case])[0] for split,case in
               (("pilot","academic_PMD_1_en"),("test","academic_SearchQA_1_en"))}
    config=strict_json(EVALUATION_CONFIG.read_bytes())
    selection={"arms":list(ARMS),"development_ids":[records["pilot"]["record_id"]],
               "new_ids":[records["test"]["record_id"]],"archive":str(development),"evaluator":config,
               "nested_config":cfg,"refinement_config":{"max_final_output_tokens":8192}}
    save(prepared/"manifest.json",selection)
    save(fixture/"execution.json",{"prepared":str(prepared),"prepared_sha256":fingerprint(selection)})
    packets={}
    for split,root in (("pilot",development),("test",new)):
        record=records[split]
        case=record["record_id"]
        packets[case]={"eligible":True,"source":str(root)}
        save(root/"manifest.json",{"live":True,"instances":[case],"split":split,"config":cfg,
             "evaluation_config":config,"dataset":data_contract(split,[record]),"embedding_cache_mode":"cold_run_local"})
        save(root/"instances"/case/"prediction.json",{"rows":[]})
        for i in range(1,6):
            for j in range(1,6):
                save(root/"instances"/case/"trajectories"/str(i)/f"sample-{j}.json",
                     {"prediction":None,"status":"fixture_failure"})
    save(fixture/"matched-packets.json",packets)
    for arm in ARMS:
        root=fixture/arm.lower()
        save(root/"manifest.json",{"config":{**selection["refinement_config"],"condition":arm},
             "replicates":3,"instances":list(packets),"live":True,"packets_sha256":fingerprint(packets)})
        for case,packet in packets.items():
            for j in range(1,4):
                save(root/"instances"/case/f"sample-{j}.json",
                     {"matched_packet":fingerprint(packet),"status":"valid_empty","prediction":{"rows":[]}})
    slots,inputs,evaluator=expanded_inputs(fixture)
    shape=prepare(fixture,workspace)
    assert shape["requests_upper"]==24
    plan=load_plan(workspace)
    assert plan["slots"]=={"nested":50,"DR-UQ":2,ARMS[0]:6,ARMS[1]:6}
    entries=list(tables(slots,evaluator))
    with Ledger(workspace/"semantic-judge.sqlite3") as ledger:
        ledger.authorize(plan["plan_sha256"],convert_cost("2"),False)
        dispatch(entries,plan,ForcedJudge(ledger,plan,MockTransport()))
    with Ledger(workspace/"semantic-judge.sqlite3",read_only=True) as ledger:
        build_report(workspace,plan,entries,ForcedJudge(ledger,plan),evaluator)
    assert expanded_inputs(fixture)[1]==inputs
    path=next(iter(inputs))
    input_path=Path(path)
    input_path.write_bytes(input_path.read_bytes()+b" ")
    with pytest.raises(ValueError,match="source artifact changed"):
        load_plan(workspace)
