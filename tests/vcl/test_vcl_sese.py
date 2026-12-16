"""Offline regressions for the fixed context protocol."""
from decimal import Decimal
import pytest
from methods import vcl_adapter
from deepreadUQ.semantic_alignment import DEFAULT,cluster,item as concept,frozen_assignment
from deepreadUQ.semantic_uncertainty import presence_decomposition
from deepreadUQ.uncertainty import shannon
from deepreadUQ.table_graph import ROW_ABSENT
from evaluation.decisions.protocol import merge_decision
from experiments.batch_api import BatchQueue,FixtureBatchTransport
from vclUQ.config import *
from vclUQ.sampling import capture,item,parse,select,graph
from vclUQ.alignment import estimate,subsets
from vclUQ.refinement import pack,feedback,request
from vclUQ.runtime import Runtime,accounting,grant,active
from vclUQ.run import gate,enrich
from vclUQ.evaluation import evaluate
from vclUQ.reporting import summarize,paired
from vclUQ.pilot import sources
from llm import LLM

@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args,**kwargs):
        pytest.fail('network prohibited')
    monkeypatch.setattr('llm.request_payload',forbidden)
    monkeypatch.setattr('openai.OpenAI',forbidden)

@pytest.fixture(scope='module')
def rec():
    return records('development',load(PARENT)['development_ids'])[0]

@pytest.fixture(scope='module')
def captured(rec):
    return capture(rec)

def row(rec):
    return {col['name']:'test string' for col in rec['table_schema']['columns']}

def test_original_request(captured,rec):
    task,context,b=captured
    from benchmark import prepare_input
    class Original(LLM):
        def _request(self,call,payload):
            self.payload=payload
    llm=Original(model=MODEL,max_output_tokens=OUTPUT,max_input_tokens=LIMIT)
    vcl_adapter.extract(*prepare_input('aoe',rec,DATA),llm)
    assert b==llm.payload

def test_full_docs(rec,captured):
    _,text,b=captured
    assert text in b['input'][1]['content']
    for d in rec['documents']:
        assert (DATA/d['path']).read_bytes().decode() in text

def test_independent(captured):
    specs=[item('x','q','sampling',i,captured[2]) for i in range(10)]
    assert len({s['slot'] for s in specs})==10
    assert len({fingerprint(s['body']) for s in specs})==1

def test_no_gold(rec,captured):
    assert capture(dict(rec,answers=['forbidden secret']))==captured

@pytest.mark.parametrize('bad,expected',[(set(),1),({1,3},2),({1,2,3},None)])
def test_selection(bad,expected):
    assert select({i:dict(prediction=None if i in bad else {'rows':[]}) for i in [3,2,1]})==expected

def test_empty(rec):
    assert graph(rec,{'rows':[]})['records']=={}
    with pytest.raises(ValueError):
        graph(rec,None)

def test_dup(rec):
    assert len(next(iter(graph(rec,{'rows':[row(rec)]*2})['records'].values()))['rows'])==2

@pytest.fixture(scope='module')
def frame(rec):
    g=graph(rec,{'rows':[row(rec)]})
    return estimate(rec,{1:g,2:g,3:graph(rec,{'rows':[]})},DEFAULT,None,True)

def test_entropy(frame):
    h=frame['semantic']['graph']
    assert h['trajectories']==1 and h['u_tot']==pytest.approx(.918295834)
    assert h['u_tot']==h['u_gen'] and h['u_exploration']==0

def test_zero(rec):
    g=graph(rec,{'rows':[row(rec)]})
    assert estimate(rec,{1:g,2:g},DEFAULT,None,True)['semantic']['graph']['u_tot']==0

def test_chain():
    v=shannon([[ROW_ABSENT,['CELL_MISSING'],['text','ok']]])
    p=presence_decomposition(v)
    assert p['chain_rule_total']==pytest.approx(v['u_tot'])
    assert p['value_entropy_given_record_presence']==1

def test_link():
    variants=[concept('cell',['text','large trial '+x],['academic_0','r','example']) for x in ('blue','green','red')]
    data={x['id']:x for x in variants}
    a=cluster(data,'q',{},DEFAULT,{})
    assert len(a['requests'])==3
    d={k:dict(verdict='equivalent') for k in list(a['requests'])[:2]}
    assert len(cluster(data,'q',{},DEFAULT,d)['classes'])==2

def test_guard():
    from deepreadUQ.semantic_alignment import guards
    assert guards('positive effect','no positive effect')
    for p in [.94,.95]:
        v=merge_decision(dict(status='valid',selected_class='equivalent',probabilities={'equivalent':p}))
        assert v['merge_authorized']==(p>=.95)

def test_new_and_ambiguous():
    scope=['academic_0','record','c']
    v=[concept('cell',['text','shared word '+x],scope) for x in ('alpha','beta')]
    a=cluster({x['id']:x for x in v},'q',{},DEFAULT,{})
    requests={}
    def assign(text,d):
        return frozen_assignment(['text',text],scope,'cell',a,'q',{},DEFAULT,d,requests)
    assert assign('unrelated',{})==(None,'technical_unresolved')
    assert assign('unrelated',{k:dict(verdict='distinct') for k in requests})==(None,'unseen')
    requests.clear()
    assign('shared word gamma',{})
    assert assign('shared word gamma',{k:dict(verdict='equivalent') for k in requests})==(None,'ambiguous')

def test_incomplete_and_logo():
    x=subsets({2:'selected',5:'a',6:'b',7:'c'},2)
    assert x['first5']=={2:'selected',5:'a'} and set(x['logo'])=={5,6,7}
    assert len(x['full'])<MINIMUM

def test_pack(rec):
    p={'rows':[row(rec)]*2}
    encoded=pack({2:p,3:p})
    assert len(encoded['rows'])==1 and [encoded['rows'][i] for i in encoded['sample_rows']['2']]==p['rows']

def test_frozen(captured,rec,frame):
    before=fingerprint(frame)
    draft={'rows':[row(rec)]}
    payload=pack({1:draft,2:draft,3:{'rows':[]}})
    enrich(payload,frame,rec)
    body,_=request(*captured[:2],draft,payload,feedback(frame))
    assert captured[1] in body['input'][1]['content'] and fingerprint(frame)==before
    assert 'semantic_entropy_bits' in str(body) and not any(k in str(body) for k in ['u_exploration','u_gen','retrieval','tools','rarity'])
    assert body['max_output_tokens']==8192 and body['truncation']=='disabled'

@pytest.mark.parametrize('status',['input_limit','incomplete','rejected'])
def test_failure(captured,status):
    assert parse(captured[0],dict(status=status))['prediction'] is None

def test_refused(captured):
    receipt={'status':'completed','output':[{'content':[{'type':'refusal'}]}]}
    assert parse(captured[0],receipt)['provider']=='refusal'

def test_final_only():
    with pytest.raises(ValueError):
        evaluate(None,'development',[{'arm':'nested'}])

def test_two_arms():
    p=sources()
    n=sum(map(len,p['groups'].values()))
    assert n*(N+REPS)==312 and n*(1+REPS)==96 and ARMS==('VCL-BASE','VCL-SESE')

def test_query_unit():
    slots=[dict(arm=h,task='medical_0',group='development',status='success',judge='scored',
                normalized_cell={'f1':v}) for h,v in zip([ARMS[0]]+[ARMS[1]]*3,[.25,1,0,.5])]
    row0=summarize(['q'],{'q':slots},{'q':dict(base=1,valid=10)})[0]
    assert row0['sese']==.5 and paired([(row0['base'],row0['sese'])])['n']==1

def test_gate_outcome_independent():
    rows=[dict(status='success',judge='scored',arm=h) for h in [ARMS[0]]*6+[ARMS[1]]*18]
    coverage={i:dict(valid=10) for i in range(6)}
    assert gate(coverage,rows,2,1)['passed']
    coverage[0]['valid']=4
    assert not gate(coverage,rows,2,1)['passed']

def test_resume(tmp_path,captured):
    rt=Runtime(tmp_path,dict(plan_sha256='fixture'),'1',True)
    req={'q':captured}
    first=rt.generate('sampling',req,2)
    state=accounting(tmp_path)
    assert rt.generate('sampling',req,2)==first and accounting(tmp_path)==state

def test_reservations(tmp_path,captured):
    queue=BatchQueue(tmp_path/'batch','p',transport=FixtureBatchTransport(lambda *args:'{}'))
    try:
        queue.authorize('0.000001')
        spec=item('p','q','sampling',1,captured[2])
        queue.submit([spec])
        assert active(tmp_path/'batch')==0
        queue.authorize('1')
        queue.submit([spec])
        assert accounting(tmp_path)['held']>0
        assert Decimal(grant(tmp_path,tmp_path/'other',10**9))<1
        assert Decimal(grant(tmp_path,tmp_path/'batch',10**9))==1
    finally:
        queue.close()

def test_unknown(tmp_path):
    freeze(tmp_path/'jobs/a.json',dict(state='submission_unknown'))
    with pytest.raises(ValueError):
        active(tmp_path)

def test_history(tmp_path):
    path=OLD/'status.json'
    old=sha(path)
    Runtime(tmp_path,dict(plan_sha256='x'),'1',True)
    assert sha(path)==old and not (tmp_path/'judge').exists()
