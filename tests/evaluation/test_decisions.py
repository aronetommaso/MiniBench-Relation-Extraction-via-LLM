import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation.common import canonical
from evaluation.decisions.protocol import question, parse, merge_decision, credit_decision, GRADES
from evaluation.decisions.client import DecisionCache, FixtureTransport, input_cost, reservation
from evaluation.decisions.adapters import Correctness, literal_candidates, annotation_request
from experiments.batch_api import BatchQueue, FixtureBatchTransport, charge


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("live API dispatch forbidden in Decisions tests")
    monkeypatch.setattr("llm.request_payload",blocked)
    monkeypatch.setattr("llm.OpenAI",blocked)
    monkeypatch.setattr("openai.OpenAI",blocked)


def answer(q, selected, p=.99):
    return {"name":q["question_id"],"type":"choice","choice":selected,"confidence":p,
        "probabilities":[{"value":v,"probability":p if v==selected else (1-p)/(len(q["choices"])-1)} for v in q["choices"]]}


def test_threshold_does_not_change_raw_cache_key_or_fabricate_distinct():
    q=question({"kind":"entity","left":"CNN","right":"Convolutional Neural Network"},"entity")
    r=parse(answer(q,"equivalent",.94),q)
    assert not merge_decision(r,.95)["merge_authorized"]
    assert merge_decision(r,.90)["merge_authorized"]
    assert merge_decision(r,.95)["verdict"]=="equivalent"
    assert merge_decision(r,.95)["verification_status"]=="insufficient_verification"
    assert merge_decision(None)["verification_status"]=="technical_unresolved"


@pytest.mark.parametrize("bad", [float("nan"),float("inf"),-.1,1.1,True])
def test_invalid_probabilities(bad):
    q=question({"kind":"entity","left":"A","right":"B"},"entity")
    a=answer(q,"related");a["probabilities"][0]["probability"]=bad
    with pytest.raises(ValueError):parse(a,q)


def test_choice_ids_and_distribution_validation():
    q=question({},"text",namespace="aoe-correctness-decisions-v1")
    for edit in (lambda a:a.update(name="foreign"),lambda a:a.update(choice="unknown"),
        lambda a:a["probabilities"].pop(),lambda a:a["probabilities"].append(a["probabilities"][0])):
        a=answer(q,"minor_omission");edit(a)
        with pytest.raises(ValueError):parse(a,q)
    assert parse({"name":q["question_id"],"type":"refusal"},q)["status"]=="technical_unresolved"


def test_predicate_and_score_are_diagnostic_only():
    p={"question_id":"p","type":"predicate"}
    assert parse({"name":"p","type":"predicate","probability":.2},p)["probability"]==.2
    s={"question_id":"s","type":"score","levels":["low","high"]}
    a={"name":"s","type":"score","score":.75,"confidence":.75,
       "probabilities":[{"value":0,"label":"low","probability":.25},{"value":1,"label":"high","probability":.75}]}
    assert parse(a,s)["score"]==.75


@pytest.mark.parametrize("label,credit",[(k,v[1]) for k,v in GRADES.items()])
def test_credit_is_class_grade_not_probability(label,credit):
    q=question({},"text",namespace="aoe-correctness-decisions-v1")
    assert credit_decision(parse(answer(q,label,.30),q))["credit"]==credit


def test_gold_is_forbidden_in_verifier_namespace():
    with pytest.raises(ValueError,match="forbidden"):
        question({"gold":"secret","left":"A","right":"B"},"entity")
    a=question({"left":"A","right":"B"},"entity")
    b=question({"left":"A","right":"B"},"entity",namespace="sese-target-association-decisions-v1")
    assert a["question_id"]!=b["question_id"]


def test_partial_per_question_retry_and_import(tmp_path):
    qs=[question({"query":"Shared","left":str(i),"right":"B"},"entity") for i in range(4)]
    class Partial(FixtureTransport):
        def generate(self,payload):
            raw=super().generate(payload)
            if len(self.calls)==1:raw["answers"]=raw["answers"][1:]
            return raw
    t=Partial({q["question_id"]:answer(q,"related") for q in qs})
    c=DecisionCache(tmp_path/'a.db','plan',transport=t);c.authorize('1')
    c.compare_all(qs); assert sum(c.get(q)is not None for q in qs)==3
    c.compare_all(qs); assert all(c.get(q) for q in qs)
    assert [len(x["questions"]) for x in t.calls]==[4,1]
    c.close()
    d=DecisionCache(tmp_path/'b.db','plan')
    assert d.import_from(tmp_path/'a.db',"sese-equivalence-decisions-v1")==4
    assert all(d.get(q) for q in qs)
    assert d.import_from(tmp_path/'a.db',"aoe-correctness-decisions-v1")==0
    d.close()


def test_unknown_delivery_is_never_resent(tmp_path):
    q=question({"left":"A","right":"B"},"entity")
    class Unknown(FixtureTransport):
        def generate(self,body):
            self.calls.append(body);raise TimeoutError()
    t=Unknown({});c=DecisionCache(tmp_path/'c.db','plan',transport=t);c.authorize('1')
    c.compare_all([q]);c.compare_all([q]);assert len(t.calls)==1 and c.get(q) is None
    c.close()


def test_decisions_cost_cache_subsets_and_long_band():
    usage={"input_tokens":2400,"input_tokens_details":{"cached_tokens":1600,"cache_write_tokens":400}}
    assert input_cost(usage)==106000
    assert reservation()>input_cost(usage)
    usage["input_tokens_details"]["cached_tokens"]=2400
    with pytest.raises(ValueError):input_cost(usage)


def test_annotation_is_terra_batch_low_and_compact():
    r=annotation_request({"kind":"entity","left":"A","right":"B"})
    assert r['model']=='gpt-6.1-terra' and r['reasoning']=={'effort':'low'}
    assert r['max_output_tokens']==2048
    assert r['text']['format']['schema']['properties']['label']['enum']==['equivalent','related','distinct']


def test_numeric_spans_units_and_authorized_scales():
    assert not literal_candidates('90 years','Age')
    assert not literal_candidates('90 and 90','Accuracy')
    opts=literal_candidates('Accuracy: 92%','Accuracy')
    assert any(v=={'literal':'92%','scale':'percent'} for v in opts.values())
    assert not literal_candidates('0.92','Unspecified measurement').get('fraction')


def test_list_matching_no_reused_items(tmp_path):
    context={'kind':'cell','query':'Treatments','gold':['A','A','B'],'prediction':['A'],
             'column':{'name':'Treatment'},'numeric_rule':None}
    c=DecisionCache(tmp_path/'c.db','plan');c.authorize('1');adapter=Correctness(c)
    requested=[];original=c.compare_all
    c.compare_all=lambda specs,**kwargs:requested.extend(specs)
    adapter.evaluate(context,dispatch=True);c.compare_all=original
    c.transport=FixtureTransport({s['question_id']:answer(s,'no_material_conflict' if s['purpose']=='list_review' else 'distinct') for s in requested})
    result=adapter.evaluate(context,dispatch=True)
    assert result['credit']==40 and result['matches']==[{'gold':0,'prediction':0}]
    c.close()


def test_batch_queue_resume_never_deduplicates_distinct_generation_slots(tmp_path):
    body={'model':'gpt-6-luna','input':'test','max_output_tokens':8192}
    t=FixtureBatchTransport(lambda key,body:'{"rows": []}')
    for _ in range(2):
        q=BatchQueue(tmp_path,'plan',transport=t,simulated=True);q.authorize('1')
        q.collect();q.submit([{'slot':str(i),'body':body} for i in range(3)]);q.collect()
        assert all(q.result(str(i)) for i in range(3));q.close()
    assert len(t.batches)==1
    assert len(t.uploads[next(iter(t.uploads))].splitlines())==3


def test_batch_unknown_submission_retains_holds_and_no_resubmit(tmp_path):
    class Unknown(FixtureBatchTransport):
        def create(self,file):
            self.batches[file]=file;raise TimeoutError()
    t=Unknown(lambda *a:'')
    q=BatchQueue(tmp_path,'plan',transport=t,simulated=False);q.authorize('1')
    q.submit([{'slot':'x','body':{'model':'gpt-6-luna','input':'x','max_output_tokens':8192}}])
    q.collect();q.submit([{'slot':'x','body':{'model':'gpt-6-luna','input':'x','max_output_tokens':8192}}])
    assert len(t.batches)==1 and q.ledger.totals('plan')[1]>0
    q.close()


def test_reliability_bms3_keeps_standard_stop():
    from deepreadUQ.main_UQ import configuration
    from deepreadUQ.exploration import validate_actions
    config=configuration(None,'BMS-3');config['runtime_protocol']='reliability-v1'
    config['adaptive_stop']=False
    assert validate_actions({'actions':[{'action':'STOP','reason':'Done'}]},SimpleNamespace(),config,20,set())==[{'action':'STOP','reason':'Done'}]


def test_unsent_batch_claim_interruption_resumes_one_job(tmp_path,monkeypatch):
    t=FixtureBatchTransport(lambda *args:'{}')
    q=BatchQueue(tmp_path,'plan',transport=t,simulated=True);q.authorize('1')
    original=q.ledger.claim
    def interrupted(plan,key,stage,*args):
        if stage=='response-batch' and key=='1':raise KeyboardInterrupt()
        return original(plan,key,stage,*args)
    monkeypatch.setattr(q.ledger,'claim',interrupted)
    with pytest.raises(KeyboardInterrupt):
        q.submit([{'slot':str(i),'body':{'model':'gpt-6-luna','input':'x','max_output_tokens':8192}} for i in range(3)])
    assert len(list((tmp_path/'jobs').glob('*.json')))==1 and not t.batches
    monkeypatch.setattr(q.ledger,'claim',original)
    q.collect()
    assert all(q.result(str(i)) for i in range(3)) and len(t.batches)==1
    q.close()


def test_prepared_job_already_owns_unclaimed_slots(tmp_path,monkeypatch):
    t=FixtureBatchTransport(lambda *args:'{}')
    q=BatchQueue(tmp_path,'plan',transport=t,simulated=True);q.authorize('1')
    original=q.ledger.claim
    def interrupted(plan,key,stage,*args):
        if stage=='response-batch':raise KeyboardInterrupt()
        return original(plan,key,stage,*args)
    monkeypatch.setattr(q.ledger,'claim',interrupted)
    item={'slot':'x','body':{'model':'gpt-6-luna','input':'x','max_output_tokens':8192}}
    with pytest.raises(KeyboardInterrupt):q.submit([item])
    monkeypatch.setattr(q.ledger,'claim',original)
    # Submit without collect must not create another job for an unclaimed slot.
    q.submit([item]);assert len(list((tmp_path/'jobs').glob('*.json')))==1
    q.collect();assert q.result('x') and len(t.batches)==1
    q.close()


def test_batch_protocol_input_limit_does_not_dispatch(tmp_path):
    t=FixtureBatchTransport(lambda *args:pytest.fail('input-limited request dispatched'))
    q=BatchQueue(tmp_path,'plan',transport=t,simulated=True);q.authorize('1')
    q.submit([{'slot':'x','body':{'model':'gpt-6-luna','input':'too large','max_output_tokens':8192},'max_input_tokens':1}])
    assert q.result('x')['status']=='input_limit' and not t.batches
    q.close()


def test_backend_selection_preserves_original_and_fixture_is_offline(tmp_path):
    from evaluation.decisions.backends import make_backend
    original=make_backend('responses',tmp_path/'responses','plan')
    assert original.correctness.cache.namespace=='aoe-correctness-original-v1'
    original.close()
    with pytest.raises(ValueError):make_backend('offline_fixture',tmp_path/'fixture','plan')
    fixture=make_backend('offline_fixture',tmp_path/'fixture','plan',verifier_transport=FixtureTransport({}),correctness_transport=FixtureTransport({}))
    fixture.authorize('1','1');fixture.close()


def test_global_ledger_counts_other_phase_holds_and_increases_append(tmp_path):
    from deepreadUQ.decisions_pilot import authorize
    from evaluation.aoe_study.judge import Ledger
    phase=tmp_path/'annotations';phase.mkdir()
    with Ledger(phase/'comparisons.sqlite3') as ledger:
        ledger.authorize('plan',1000000000,False)
        ledger.claim('plan','unknown','response-batch',500000000,{'input':'x'})
    args=SimpleNamespace(approve_plan='plan',phase='judge',max_cost_usd='2',campaign_max_cost_usd='1')
    with authorize(tmp_path,{'plan_sha256':'plan'},args) as budget:
        assert budget=='0.5'
    args.campaign_max_cost_usd='2'
    with authorize(tmp_path,{'plan_sha256':'plan'},args) as budget:
        assert budget=='1.5'
    assert len(list((tmp_path/'.campaign/grants').glob('*.json')))==2
    args.campaign_max_cost_usd='.4'
    with pytest.raises(ValueError):
        with authorize(tmp_path,{'plan_sha256':'plan'},args):pass


def test_frozen_association_distinguishes_technical_failure_from_new_value():
    from deepreadUQ.semantic_alignment import item,cluster,frozen_assignment,DEFAULT
    a=item('cell',['text','Neural network'],['academic_0','record','Result'])
    alignment=cluster({a['id']:a},'Query',{},DEFAULT,{})
    requests={}
    value=['text','Neural networks']
    assert frozen_assignment(value,a['scope'],'cell',alignment,'Query',{},DEFAULT,{},requests)[1]=='technical_unresolved'
    rejected={key:{'backend':'decisions','verdict':'equivalent','merge_authorized':False,'verification_status':'insufficient_verification'} for key in requests}
    assert frozen_assignment(value,a['scope'],'cell',alignment,'Query',{},DEFAULT,rejected)[1]=='insufficient_verification'
    different={key:{'backend':'decisions','verdict':'distinct','merge_authorized':False,'verification_status':'verified'} for key in requests}
    assert frozen_assignment(value,a['scope'],'cell',alignment,'Query',{},DEFAULT,different)[1]=='unseen'


def test_frozen_audit_keeps_entity_dependency_failures_separate_from_new_cells():
    from deepreadUQ.table_graph import table_to_graph
    from deepreadUQ.semantic_uncertainty import calculate
    from evaluation.decisions.adapters import frozen_assignment_audit
    from evaluation.common import fingerprint
    columns=['Cited paper title','Referencing paper title','Referenced content','Label']
    def graph(title,value):
        return table_to_graph({'rows':[dict(zip(columns,[title,'Paper B',value,'methodology']))]},'academic_0',columns,representation='normalized')
    result=calculate([[graph('Shared title','Uses network')]],'Extract',{'columns':[{'name':c} for c in columns]})
    before=fingerprint(result)
    audit=frozen_assignment_audit(graph('Shared titles','Uses networks'),result['alignment'],{})
    assert audit[0]['record_assignment']=='technical_unresolved'
    assert any(c['assignment']=='record_dependency_technical_unresolved' for c in audit[0]['cells'])
    observed_record=frozen_assignment_audit(graph('Shared title','Uses networks'),result['alignment'],{})
    assert next(c for c in observed_record[0]['cells'] if c['column']=='Referenced content')['assignment']=='technical_unresolved'
    assert fingerprint(result)==before


def test_simulated_validation_never_passes_and_reviews_are_bound():
    from evaluation.decisions.validation import evaluate_references
    eq={'cases':[]};judge={'cases':[]}
    r=evaluate_references(eq,judge,{},{},{},[],simulated=True)
    assert not r['exploratory_eligible'] and not r['methodology_freeze']
    with pytest.raises(ValueError,match='unknown human'):
        evaluate_references(eq,judge,{},{},{},[{'case_id':'foreign'}])


def test_missing_packing_audit_blocks_definitive_gate(tmp_path,monkeypatch):
    from experiments.persistence import save
    from deepreadUQ.decisions_pilot import validation_report
    prep=tmp_path/'prep';root=tmp_path/'run'
    save(prep/'equivalence-pack.json',{'cases':[]});save(prep/'judge-pack.json',{'cases':[]})
    monkeypatch.setattr('evaluation.decisions.validation.evaluate_references',lambda *args,**kwargs:{
        'preliminary_checks':{'not_simulated':True},'exploratory_eligible':True,
        'definitive_validated':True,'methodology_freeze':True})
    report=validation_report(prep,root,live=True)
    assert not report['exploratory_eligible']
    assert not report['methodology_freeze'] and not report['definitive_validated']
