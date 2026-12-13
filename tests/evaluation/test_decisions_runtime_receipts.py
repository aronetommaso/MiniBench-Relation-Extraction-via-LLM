"""Offline regressions against the archived Terra provider envelope and SDK types."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
from evaluation.common import fingerprint
from evaluation.decisions.protocol import question, parse
from evaluation.decisions.client import input_cost
from experiments.batch_api import BatchQueue, SDKTransport, charge
from experiments.persistence import save
from deepreadUQ.decisions_pilot import require_refinement

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'results/phase2_aoe/decisions-bms3-live-v4/provider-smoke/responses'


def archived():
    job = json.loads(next((SOURCE/'jobs').glob('*.json')).read_text(encoding='utf-8'))
    line = json.loads(next((SOURCE/'receipts').glob('*.jsonl')).read_text(encoding='utf-8').splitlines()[0])
    return job, line


def test_real_terra_receipt_and_offline_reconciliation_resume(tmp_path):
    from openai.types.responses import Response
    job, line = archived(); item = job['items'][0]; body = line['response']['body']
    Response.model_validate(body)
    assert item['input_bound'] == 370 and body['usage']['input_tokens'] == 371
    assert charge(item['body'], body['usage']) == 343000
    q = BatchQueue(tmp_path, 'test')
    try:
        q.authorize('1')
        q.ledger.claim('test',item['slot'],'response-batch',item['reservation'],item['body'])
        q.ledger.finish(item['slot'],'response-batch','provider_mismatch',line,0)
        save(tmp_path/'jobs/job.json',job)
        (tmp_path/'receipts').mkdir()
        (tmp_path/'receipts/original.jsonl').write_bytes(json.dumps(line).encode())
        assert len(q.reconcile_saved()) == 1
        assert tuple(q.ledger.totals('test')) == (343000,0)
        assert q.result(item['slot'])['id'] == body['id']
        assert q.reconcile_saved() == []
        assert tuple(q.ledger.totals('test')) == (343000,0)
        q.submit([]) if q.transport else None
    finally:
        q.close()


@pytest.mark.parametrize('kind',['annotation','refinement'])
def test_count_payload_optional_fields(kind):
    job,_ = archived()
    body = job['items'][0]['body'] if kind=='annotation' else {'model':'gpt-6-luna','input':[{'role':'user','content':'hello'}],'max_output_tokens':8192}
    observed=[]
    client=SimpleNamespace(responses=SimpleNamespace(input_tokens=SimpleNamespace(count=lambda **kw: observed.append(kw) or SimpleNamespace(input_tokens=370))))
    assert SDKTransport(client).count_input(body)==370
    assert 'truncation' not in observed[0] and 'max_output_tokens' not in observed[0]
    if kind=='refinement': assert 'instructions' not in observed[0] and 'text' not in observed[0]


@pytest.mark.parametrize('details',[None,{}, {'cached_tokens':None,'cache_write_tokens':None}])
def test_optional_cache_usage_is_conservative(details):
    usage={'input_tokens':100,'input_tokens_details':details,'output_tokens':10}
    assert input_cost(usage)==12500
    assert charge({'model':'gpt-6.1-terra','max_output_tokens':2048},usage)==150000


def test_invalid_usage_and_envelope_remain_blocked(tmp_path):
    with pytest.raises(ValueError): input_cost({'input_tokens':100,'input_tokens_details':{'cached_tokens':101}})
    with pytest.raises(ValueError): input_cost({})
    with pytest.raises(ValueError): require_refinement({'development_ids':['q'],'comparison_ids':[]},tmp_path)


def test_real_sdk_choice_refusal_and_probability_rounding():
    from openai.types.decision import Decision
    q=question({'query':'q','left':'x','right':'y'},'entity')
    a={'type':'choice','name':q['question_id'],'choice':'equivalent','confidence':.7,
       'probabilities':[{'value':k,'probability':p} for k,p in zip(q['choices'],[.95,.025,.025])]}
    raw={'model':'gpt-6-luna','answers':[a],'usage':{'input_tokens':100,'input_tokens_details':{'cached_tokens':0,'cache_write_tokens':0},'output_tokens':0,'output_tokens_details':{'reasoning_tokens':0},'total_tokens':100}}
    Decision.model_validate(raw)
    assert parse(a,q)['selected_class']=='equivalent'
    assert parse({'name':q['question_id'],'type':'refusal'},q)['status']=='refused'
    a['probabilities'].pop()
    with pytest.raises(ValueError): parse(a,q)


def test_final_targets_exclude_controls(monkeypatch):
    from deepreadUQ import decisions_pilot as d
    monkeypatch.setattr(d.core,'final_slots',lambda *args: ([{}]*240,{}))
    assert len(d.final_slots({},Path('.'))[0])==240
    monkeypatch.setattr(d.core,'final_slots',lambda *args: ([{}]*241,{}))
    with pytest.raises(ValueError): d.final_slots({},Path('.'))


def test_historical_inventory_same_support_without_acquisition():
    from deepreadUQ import decisions_pilot as d
    manifest=json.loads((ROOT/'results/phase2_aoe/expanded-refinement-ready-v1/manifest.json').read_text(encoding='utf-8'))
    total=bad=0
    for cohort,ids in [('development',manifest['development_ids']),('comparison',manifest['new_ids'])]:
        source=d.sources(Path('unused'))[cohort]
        for case in ids:
            for t in range(1,6):
                for n in range(1,6):
                    sample=json.loads((source/'instances'/case/'trajectories'/str(t)/f'sample-{n}.json').read_text(encoding='utf-8'))
                    total+=1;bad+=sample['prediction'] is None
    assert (total,bad)==(600,74)


def test_terminal_failed_refinements_are_reconciled_slots(tmp_path):
    from deepreadUQ import decisions_pilot as d
    plan={'development_ids':[f'q{i}' for i in range(6)],'comparison_ids':[f'q{i}' for i in range(6,24)]}
    for arm in d.core.ARMS:
        for case in plan['development_ids']+plan['comparison_ids']:
            for n in (1,2,3):
                save(tmp_path/'refinement'/arm.lower()/'instances'/case/f'sample-{n}.json',{'prediction':None,'status':'invalid_json'})
    assert require_refinement(plan,tmp_path)
    q=BatchQueue(tmp_path/'refinement','p');q.authorize('1')
    q.ledger.claim('p','unknown','response-batch',1,{});q.close()
    with pytest.raises(ValueError,match='pending/unknown'):require_refinement(plan,tmp_path)
