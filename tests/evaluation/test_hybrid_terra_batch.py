"""Targeted integration regressions; no external API or full-campaign simulation."""
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from evaluation.common import canonical,fingerprint,strict_json
from evaluation.final_answer_judge import BatchCorrectnessCache,import_compatible,validate
from evaluation.aoe_semantic_posthoc.protocol import request
from evaluation.aoe_semantic_posthoc.runner import SETTINGS
from experiments.batch_api import FixtureBatchTransport
from experiments.persistence import save
from deepreadUQ import decisions_pilot as d
from deepreadUQ.hybrid_pilot import exposure,migrate,authorize_exploration


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args,**kwargs):pytest.fail('API calls forbidden in hybrid regression tests')
    monkeypatch.setattr('openai.OpenAI',forbidden)
    monkeypatch.setattr('llm.OpenAI',forbidden)
    monkeypatch.setattr('llm.request_payload',forbidden)


def context(gold='Recovered at one month',prediction='Recovered'):
    return {'kind':'cell','task':'medical_0','query':'Extract outcome','column':{'name':'Outcome','about':'Clinical outcome'},
            'keys':[{'source_doc':'A'},{'source_doc':'A'}],'gold':gold,'prediction':prediction,'numeric_rule':None}


def reply():
    return {'verdict':'partial','rule':'minor_omission','explanation':'Recovery matches; timing missing.',
            'contradictions':[],'missing':['One-month timing'],'numeric':None,'matches':[]}


def test_original_request_identity_batch_resume_and_no_duplicate_charge(tmp_path):
    transport=FixtureBatchTransport(lambda *args:json.dumps(reply()))
    cache=BatchCorrectnessCache(tmp_path/'cache.sqlite3','p',tmp_path/'batch',transport=transport)
    try:
        c=context();assert cache.payload([c])==request(c,SETTINGS)
        assert cache.settings['reasoning_effort']=='none' and cache.settings['max_output_tokens']==512
        cache.authorize('1');cache.compare_all([c,c]);assert cache.get(c) is None
        assert len(transport.batches)==1
        cache.compare_all([c]);assert cache.get(c)['credit']==75
        spent=tuple(cache.queue.ledger.totals('p'));cache.compare_all([c])
        assert tuple(cache.queue.ledger.totals('p'))==spent and len(transport.batches)==1
        assert cache.progress([c])['operational_complete']
        with pytest.raises(ValueError):cache.compare_all([c],batch_size=2)
    finally:cache.close()


def test_refusal_is_terminal_and_invalid_output_has_two_attempts(tmp_path):
    class Refusal(FixtureBatchTransport):
        def content(self,key):
            rows=[strict_json(r) for r in super().content(key).splitlines()]
            for row in rows:row['response']['body']['output']=[{'type':'message','content':[{'type':'refusal','refusal':'refused'}]}]
            return b'\n'.join(canonical(r) for r in rows)
    for name,transport,expected in [('refusal',Refusal(lambda *args:'{}'),1),('invalid',FixtureBatchTransport(lambda *args:'{}'),2)]:
        path=tmp_path/name;c=context();cache=BatchCorrectnessCache(path/'cache.sqlite3','p',path/'batch',transport=transport)
        try:
            cache.authorize('1')
            for _ in range(5):cache.compare_all([c])
            assert cache.get(c) is None and len(transport.batches)==expected
            assert cache.progress([c])['operational_complete']
            assert not cache.progress([c])['semantic_complete']
        finally:cache.close()


def test_historical_list_credit_40_is_preserved_in_batch(tmp_path):
    c=context(['x','y'],['x']);r=reply();r.update(rule='list_overlap',matches=[{'gold':0,'prediction':0}],missing=['y'])
    transport=FixtureBatchTransport(lambda *args:json.dumps(r))
    cache=BatchCorrectnessCache(tmp_path/'cache.sqlite3','p',tmp_path/'batch',transport=transport)
    try:
        cache.authorize('1');cache.compare_all([c]);cache.compare_all([c])
        assert cache.get(c)['credit']==40
    finally:cache.close()


def test_exact_historical_receipt_import_and_parameter_mismatch(tmp_path):
    from evaluation.aoe_study.judge import Ledger
    c=context();body=request(c,SETTINGS);answer=validate(reply(),c)
    path=tmp_path/'historical.sqlite3'
    with Ledger(path) as old:
        old.authorize('old',1000000,False);old.claim('old','k','generate',1000,body)
        old.finish('k','generate','completed',{'model':SETTINGS['model'],'status':'completed','text':json.dumps(reply())},0,500,answer)
    before=path.read_bytes()
    cache=BatchCorrectnessCache(tmp_path/'new.sqlite3','new',tmp_path/'batch')
    try:
        assert import_compatible(cache,[c],[path])==1
        assert cache.get(c)['credit']==75
        assert import_compatible(cache,[c],[path])==0
        assert tuple(cache.queue.ledger.totals('new'))==(0,0)
        changed=context(prediction='Different')
        assert import_compatible(cache,[changed],[path])==0
        assert cache.get(changed) is None
        assert path.read_bytes()==before
    finally:cache.close()


def evidence_fixture(tmp_path):
    from evaluation.common import digest_bytes
    source=tmp_path/'original'
    report={'exploratory_eligible':False,'preliminary_checks':{k:True for k in
        ('annotations_complete','exact_blind_assignment','no_audited_false_merge','no_critical_human_errors','frozen_blind_assignment')},'verifier_coverage':1}
    save(source/'validation-report.json',report)
    save(source/'annotations/labels.json',{'a':{'label':'related'}})
    save(source/'provider-smoke/completion.json',{'complete':True})
    save(source/'validation-packing/results.json',{'eligible':True})
    hashes={str(p.resolve()):digest_bytes(p.read_bytes()) for p in source.rglob('*.json')}
    plan={'plan_sha256':'p','migration_source':str(source.resolve()),'migration_source_plan':'old',
          'carryover':exposure(source),'evidence_sha256':hashes,
          'exploratory_profile':{'limitations':['Limited support']}}
    return source,plan


def test_migration_preserves_failed_validation_and_separates_authorization(tmp_path):
    source,plan=evidence_fixture(tmp_path);root=tmp_path/'new'
    old=(source/'validation-report.json').read_bytes()
    migrate(plan,tmp_path,root)
    assert (root/'validation-report.json').read_bytes()==old and (source/'validation-report.json').read_bytes()==old
    assert migrate(plan,tmp_path,root)['source_plan']=='old'
    with pytest.raises(ValueError,match='authorize-limited'):authorize_exploration(plan,root,False)
    record=authorize_exploration(plan,root,True)
    assert record['explicitly_authorized'] and not record['original_exploratory_eligible'] and not record['methodology_freeze']
    plan['carryover']['reserved_usd']='0.01'
    with pytest.raises(ValueError,match='unresolved'):authorize_exploration(plan,root,True)


def test_campaign_ceiling_includes_previous_spend_and_holds(tmp_path):
    save(tmp_path/'migration.json',{'carryover':{'committed_usd':'19.8'}})
    plan={'plan_sha256':'p','correctness_backend':'terra-responses-batch','campaign_ceiling_usd':'20'}
    args=SimpleNamespace(approve_plan='p',phase='judge',campaign_max_cost_usd='20',max_cost_usd='4')
    with d.authorize(tmp_path,plan,args) as remaining:assert remaining=='0.2'
    args.campaign_max_cost_usd='21'
    with pytest.raises(ValueError,match='20 limit'):
        with d.authorize(tmp_path,plan,args):pass


def test_judge_dispatch_uses_terra_batch_only(monkeypatch,tmp_path):
    from deepreadUQ import hybrid_pilot
    monkeypatch.setattr(hybrid_pilot,'terra_judge',lambda *args:{'backend':'terra-batch'})
    monkeypatch.setattr(d,'decision_cache',lambda *args:pytest.fail('Decisions correctness forbidden in hybrid'))
    assert d.judge({'correctness_backend':'terra-responses-batch'},tmp_path,'1',live=True)['backend']=='terra-batch'
    with pytest.raises(ValueError):d.judge({'correctness_backend':'terra-responses-batch'},tmp_path,None,live=False)


def test_unknown_batch_delivery_never_resubmits_and_budget_is_enforced(tmp_path):
    class Unknown(FixtureBatchTransport):
        attempts=0
        def create(self,key):self.attempts+=1;raise TimeoutError('unknown delivery')
    transport=Unknown(lambda *args:'{}')
    cache=BatchCorrectnessCache(tmp_path/'c.sqlite3','p',tmp_path/'batch',transport=transport)
    try:
        cache.authorize('1');cache.compare_all([context()]);cache.compare_all([context()])
        assert transport.attempts==1 and not cache.progress([context()])['operational_complete']
        assert cache.queue.ledger.totals('p')[1]>0
    finally:cache.close()
    transport=FixtureBatchTransport(lambda *args:json.dumps(reply()))
    cache=BatchCorrectnessCache(tmp_path/'tiny.sqlite3','p',tmp_path/'tiny-batch',transport=transport)
    try:
        cache.authorize('0.000000001');cache.compare_all([context()])
        assert not transport.batches and tuple(cache.queue.ledger.totals('p'))==(0,0)
    finally:cache.close()


def test_numeric_fraction_percent_uses_original_validator(tmp_path):
    c=context('92%','Accuracy: 0.92');c['numeric_rule']={'kind':'numeric','absolute_tolerance':'0.000001','relative_tolerance':'0.000001'}
    c['column']={'name':'result','about':'Accuracy as a fraction or percentage'}
    r=reply();r.update(verdict='equivalent',rule='numeric_candidate',missing=[],numeric={
        'gold':{'literal':'92%','scale':'percent'},'prediction':{'literal':'0.92','scale':'fraction'}})
    transport=FixtureBatchTransport(lambda *args:json.dumps(r))
    cache=BatchCorrectnessCache(tmp_path/'numeric.sqlite3','p',tmp_path/'batch',transport=transport)
    try:
        cache.authorize('1');cache.compare_all([c]);cache.compare_all([c]);assert cache.get(c)['credit']==100
    finally:cache.close()


def test_row_matching_then_cell_batch_dependencies(tmp_path):
    from deepreadUQ.main_UQ import select,EVALUATION_CONFIG
    from evaluation.final_answer_judge import entries,requests_for
    from evaluation.aoe_semantic_posthoc.runner import make_slot
    record=deepcopy(select('pilot',['academic_PMD_1_en'])[0]);record['answers']=record['answers'][:1]
    record['answers'][0]['models_and_settings']='A known experimental setting'
    prediction=deepcopy(record['answers'][0]);prediction['method']='Alias for the model';prediction['models_and_settings']='A paraphrased experimental setting'
    e=entries([make_slot(record,'development','DR-UQ',1,1,{'rows':[prediction]},'valid')],strict_json(EVALUATION_CONFIG.read_bytes()))
    def output(slot,body):
        c=strict_json(body['input'])
        if c['kind']=='row':return json.dumps({'verdict':'same','rule':'identity','explanation':'Fixture identity.', 'contradictions':[],'missing':[]})
        return json.dumps(reply())
    transport=FixtureBatchTransport(output);cache=BatchCorrectnessCache(tmp_path/'cache.sqlite3','p',tmp_path/'batch',transport=transport)
    try:
        cache.authorize('1')
        first=requests_for(e,cache);assert first and all(c['kind']=='row' for c in first.values())
        cache.compare_all(list(first.values()));cache.compare_all(list(first.values()))
        assert all(cache.get(c) is not None for c in first.values()), [dict(r) for r in cache.ledger.db.execute('SELECT state,provenance FROM comparisons')]
        second=requests_for(e,cache);assert any(c['kind']=='cell' for c in second.values())
        cache.compare_all(list(second.values()));cache.compare_all(list(second.values()))
        assert all(cache.get(c) is not None for c in requests_for(e,cache).values())
    finally:cache.close()


def test_resume_preflight_imports_current_batch_receipt_without_dispatch(tmp_path):
    from deepreadUQ.hybrid_pilot import import_current_batch
    c=context();root=tmp_path/'live'
    transport=FixtureBatchTransport(lambda *args:json.dumps(reply()))
    source=BatchCorrectnessCache(root/'judge/comparisons.sqlite3','p',root/'judge/batch',transport=transport)
    try:
        source.authorize('1');source.compare_all([c]);source.compare_all([c]);assert source.get(c)['credit']==75
    finally:source.close()
    target=BatchCorrectnessCache(tmp_path/'scratch.sqlite3','p',tmp_path/'scratch-batch')
    try:
        assert import_current_batch(target,[c],root)==1 and target.get(c)['credit']==75
        assert import_current_batch(target,[c],root)==0
        assert tuple(target.queue.ledger.totals('p'))==(0,0)
    finally:target.close()


def test_excluded_acquisition_and_validation_phases_are_blocked_before_dispatch(monkeypatch,tmp_path):
    forbidden=['annotations','validation-judge','bms1-development','bms3-development','nested-finalization','deepread-benchmark']
    monkeypatch.setattr(d,'verify',lambda *args:{'disabled_phases':forbidden})
    monkeypatch.setattr(d,'sdk_client',lambda *args:pytest.fail('excluded phase reached SDK'))
    for phase in forbidden:
        with pytest.raises(SystemExit):
            d.main(['run','--phase',phase,'--live','--workspace',str(tmp_path/'prep'),'--output-root',str(tmp_path/'out')])
    assert not (tmp_path/'out/mode.json').exists()
