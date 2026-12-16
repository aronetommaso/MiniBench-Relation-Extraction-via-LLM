import json
from decimal import Decimal
from experiments.batch_api import FixtureBatchTransport
from deepreadUQ.hard_v2 import run as v

def test_resume_and_budget(tmp_path,monkeypatch):
    monkeypatch.setattr(v,'out',tmp_path)
    monkeypatch.setattr(v,'cfg',{'carry':'1.190580817'},raising=False)
    monkeypatch.setattr(v,'limit',Decimal('20'),raising=False)
    c=next(x['context'] for x in v.load(v.prep/'audit.json') if x['reason']=='structured list applied to text')
    answer=dict(verdict='partial',rule='minor_omission',missing=['Detail'],contradictions=[],
                explanation='One detail omitted.',matches=[],numeric=None)
    transport=FixtureBatchTransport(lambda *args:json.dumps(answer))
    for i in range(3):
        cache=v.Judge(tmp_path/'comparisons.sqlite3','test',tmp_path/'batch',transport=transport)
        try:
            assert 'prose enumerations' in cache.payload([c])['instructions']
            cache.authorize(v.grant(tmp_path/'batch'))
            cache.compare_all([c,c])
            assert len(transport.batches)==1
            if i:
                assert cache.get(c)['credit']==75
                assert v.accounting()['reserved']=='0'
            assert Decimal(v.grant(tmp_path/'batch'))==Decimal('18.809419183')
            assert Decimal(v.grant(tmp_path/'other'))<Decimal('18.809419183')
        finally:
            cache.close()

def test_gate(monkeypatch):
    data={}
    for case in v.plan['development_ids']:
        for arm in v.arms:
            for n in range(3):
                data[f'{case}/{arm}/0/{n}']=('valid',dict(status='scored',rows={'f1':1},
                    fixed={'lower':{'f1':1}},groups=[],cells=[dict(cell_id='x',gold_row_index=0,column='a',units={'fixed':100})]))
    monkeypatch.setattr(v,'assess',lambda root:data)
    assert v.continuation()['passed']
    data.pop(next(iter(data)))
    assert not v.continuation()['passed']
