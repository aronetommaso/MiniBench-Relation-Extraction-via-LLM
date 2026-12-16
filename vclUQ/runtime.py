"""One writer; independent ledgers share the same cumulative ceiling."""
from decimal import Decimal
import sqlite3,time,json
from experiments.batch_api import BatchQueue,FixtureBatchTransport,SDKTransport
from evaluation.decisions.client import DecisionCache,OpenAITransport
from evaluation.decisions.adapters import EQUIVALENCE_NS,ASSOCIATION_NS
from evaluation.aoe_study.judge import convert_cost
from .config import *
from .sampling import item,parse
from .terra import Judge

def accounting(root):
    by={}
    for path in root.rglob('comparisons.sqlite3'):
        db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
        try:
            row=db.execute('SELECT coalesce(sum(spent),0),coalesce(sum(reserved),0),count(*) FROM attempts').fetchone()
            by[str(path.parent.relative_to(root))]=dict(spent=row[0],held=row[1],attempts=row[2])
        finally:
            db.close()
    return dict(ledgers_nanodollars=by,**{k:sum(v[k] for v in by.values()) for k in ['spent','held']})

def grant(root,folder,limit):
    state=accounting(root)
    own=state['ledgers_nanodollars'].get(str(folder.relative_to(root)),{})
    free=limit-state['spent']-state['held']
    require(free>=0,'cumulative budget exhausted')
    return str(Decimal(free+own.get('spent',0)+own.get('held',0))/10**9)

def active(folder):
    states=[load(p)['state'] for p in (folder/'jobs').glob('*.json')]
    require(not set(states)&{'submission_intended','submission_unknown'},'unknown delivery; reconcile manually')
    return sum(s!='collected' for s in states)

def fixture_judge(slot,body):
    c=json.loads(body['input'])
    if c['kind']=='row':
        return json.dumps(dict(verdict='different',rule='identity_not_established',
                explanation='Fixture only',missing=['identity'],contradictions=[]))
    return json.dumps(dict(verdict='unrelated',rule='no_overlap',explanation='Fixture only',
            contradictions=[],missing=[],matches=[],numeric=None))

class Runtime:
    def __init__(self,root,plan,budget,fixture=False):
        self.root,self.plan,self.fixture=root,plan,fixture
        self.key=plan['plan_sha256']
        self.limit=convert_cost(budget)
        require(self.limit>0,'positive budget required')
        freeze(root/'plan.json',dict(plan=plan,fixture=fixture))
        approval=root/'approval.json'
        if approval.exists():
            require(self.limit>=load(approval)['limit'],'cannot reduce approved ledger ceiling')
        save(approval,dict(limit=self.limit))
        self.client=None
        if not fixture:
            from deepreadUQ.decisions_pilot import sdk_client
            self.client=sdk_client(MODEL)

    def status(self,stage,**extra):
        state=accounting(self.root)
        data=dict(stage=stage,spent_usd=state['spent']/1e9,reserved_usd=state['held']/1e9,
                  remaining_usd=(self.limit-state['spent']-state['held'])/1e9,**extra)
        save(self.root/'status.json',data)
        print(json.dumps(data),flush=True)
        return data

    def decisions(self,association=False):
        name='association' if association else 'verification'
        path=self.root/name
        cache=DecisionCache(path/'comparisons.sqlite3',self.key,
                 transport=None if self.fixture else OpenAITransport(self.client))
        cache.authorize(grant(self.root,path,self.limit))
        if not self.fixture:
            for src in [HYBRID/name,OLD/name,HYBRID/'validation-verifier']:
                cache.import_from(src/'comparisons.sqlite3',ASSOCIATION_NS if association else EQUIVALENCE_NS)
        return cache

    def judge(self):
        path=self.root/'judge'
        tr=FixtureBatchTransport(fixture_judge) if self.fixture else SDKTransport(self.client)
        cache=Judge(path/'comparisons.sqlite3',self.key,path/'batch',transport=tr)
        cache.authorize(grant(self.root,path/'batch',self.limit))
        return cache

    def generate(self,stage,requests,count):
        path=self.root/stage
        specs=[]
        lookup={}
        out={q:{} for q in requests}
        for q,(task,context,body) in requests.items():
            freeze(path/q/'request.json',body)
            for i in range(1,count+1):
                spec=item(self.key,q,stage,i,body)
                lookup[spec['slot']]=(q,i)
                specs.append(spec)
        if not specs:
            return out

        def dummy(slot,b):
            q,i=lookup[slot]
            task=requests[q][0]
            return json.dumps({'rows':[{c['name']:'fixture value '+('gamma' if stage=='refinement' else ('alpha' if i%2 else 'beta')) for c in task['columns']}]})

        tr=FixtureBatchTransport(dummy) if self.fixture else SDKTransport(self.client)
        queue=BatchQueue(path,self.key,transport=tr,simulated=self.fixture)
        try:
            queue.authorize(grant(self.root,path,self.limit))
            active(path)
            todo=specs
            while todo:
                queue.collect()
                require(not queue.ledger.db.execute("SELECT 1 FROM attempts WHERE state IN ('delivery_unknown','provider_mismatch')").fetchone(),
                        'unknown delivery; reservations retained')
                queue.submit(todo,maximum=count)
                pending=[]
                for spec in todo:
                    q,i=lookup[spec['slot']]
                    receipt=queue.result(spec['slot'])
                    if receipt is None:
                        pending.append(spec)
                        continue
                    task,context,body=requests[q]
                    entry=parse(task,receipt)
                    row=queue.ledger.get(spec['slot'],'response-batch')
                    entry.update(id=i,slot=spec['slot'],attempt=1,request_hash=fingerprint(body),
                                 context_hash=fingerprint(context),spent_nanodollars=row['spent'])
                    freeze(path/q/f'sample-{i}.json',entry)
                    out[q][i]=entry
                jobs=active(path)
                self.status(stage,collected=len(specs)-len(pending),planned=len(specs),active=jobs)
                if pending:
                    if not jobs and len(pending)<len(todo):
                        todo=pending
                        continue
                    require(jobs,'no progress: check budget or unresolved billing')
                    if not self.fixture:
                        time.sleep(45)
                todo=pending
            return {q:dict(sorted(values.items())) for q,values in out.items()}
        finally:
            queue.close()
