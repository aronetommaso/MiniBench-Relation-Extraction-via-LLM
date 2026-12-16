from math import isclose,log2
from deepreadUQ.semantic_alignment import build_alignment, semantic_graph
from deepreadUQ.semantic_uncertainty import calculate,associate_final
from evaluation.decisions.adapters import equivalence, EQUIVALENCE_NS, ASSOCIATION_NS
from evaluation.decisions.protocol import question
from .config import require

def resolve(build,cache,fixture,association=False):
    """Refresh candidate sets after each upstream semantic mapping changes."""
    decisions={}
    ns=ASSOCIATION_NS if association else EQUIVALENCE_NS
    while True:
        value,contexts=build(decisions)
        pending={k:c for k,c in contexts.items() if k not in decisions}
        if not pending:
            return value,decisions
        kind=next(t for t in ('entity','record','cell') if any(c['kind']==t for c in pending.values()))
        batch={k:c for k,c in pending.items() if c['kind']==kind}
        specs=[question(c,kind,namespace=ns) for c in batch.values()]
        if fixture:
            from deepreadUQ.decisions_pilot import fixtures_for
            fixtures_for(cache,specs)
        for _ in range(2):
            result=equivalence(batch,cache,threshold=.95,association=association)
            state=cache.progress(specs)
            if state['complete'] or not state['automatically_retryable']:
                break
        require(state['complete'],f"Decisions {kind} blocked: {state['states']}")
        decisions.update(result)

def subsets(graphs,base):
    return {'full':graphs,'first5':{k:g for k,g in graphs.items() if k<=5},
            'logo':{k:g for k,g in graphs.items() if k!=base}}

def estimate(record,graphs,config,cache,fixture):
    groups=[list(graphs.values())]
    args=(groups,record['query'],record['table_schema'])
    def build(d):
        a=build_alignment(*args,config=config,decisions=d)
        return a,a['requests']
    alignment,decisions=resolve(build,cache,fixture)
    frame=calculate(*args,alignment=alignment)
    frame['sample_ids']=list(graphs)
    frame['verification']=decisions
    frame['interpretation']='Fixed context. Uexp=0 by design. Conditional on valid samples.'
    for stat in [frame['semantic']['graph']]+[s['semantic'] for c in frame['candidate_frame'].values()
                 for s in [c,*c['cells'].values()]]:
        require(isclose(stat['u_tot'],stat['u_gen'],abs_tol=1e-10) and abs(stat['u_exploration'])<1e-10,
                'fixed-context invariant failed')
    return frame

def summary(frame):
    stats=frame['semantic']['graph']
    n=len(frame['sample_ids'])
    candidates=frame['candidate_frame']
    return dict(n=n,graph_classes=len(stats['frequencies']),graph_bits=stats['u_tot'],
                saturation=stats['u_tot']/log2(n) if n>1 else None,
                singletons=sum(abs(f['probability']*n-1)<1e-8 for f in stats['frequencies']),
                classes={k:len(frame['alignment'][k]['classes']) for k in ('entities','records','values')},
                records=len(candidates),cells=sum(len(c['cells']) for c in candidates.values()))

def associate(g,frame,cache,fixture):
    def build(d):
        requests={}
        mapped=semantic_graph(g,frame['alignment'],target=True,decisions=d,requests=requests)
        return mapped,requests
    _,decisions=resolve(build,cache,fixture,True)
    mapped,local=associate_final(g,frame,decisions=decisions)
    return mapped,local,decisions
