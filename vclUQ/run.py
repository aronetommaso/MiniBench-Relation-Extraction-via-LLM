import argparse,tempfile
from experiments.persistence import writer_lock
from .config import *
from .pilot import prepare,verify
from .runtime import Runtime
from .sampling import capture,select,valid,graph
from .alignment import subsets,estimate,summary
from .refinement import request,feedback,pack
from .evaluation import assignments,evaluate

def cohort(rt,group,inventory):
    root=rt.root
    records_in=records(group,rt.plan['groups'][group])
    inputs={}
    for rec in records_in:
        q=rec['record_id']
        task,context,body=capture(rec)
        require(fingerprint(body)==inventory[q]['body_hash'],'VCL request changed')
        inputs[q]=(task,context,body)
    samples=rt.generate('sampling',inputs,N)
    cache=rt.decisions()
    coverage={}
    try:
        for rec in records_in:
            q=rec['record_id']
            pool=samples[q]
            base=select(pool)
            graphs={i:graph(rec,pool[i]['prediction']) for i in valid(pool)}
            for i,g in graphs.items():
                freeze(root/'graphs'/q/f'{i}.json',g)
            stats=dict(planned=N,valid=len(graphs),failed=sorted(set(pool)-set(graphs)),
                       base=base,fallback=base not in (1,None),estimates={})
            for mode,subset in subsets(graphs,base).items():
                if not subset:
                    continue
                path=root/'uncertainty'/q/(mode+'.json')
                if not path.exists():
                    result=estimate(rec,subset,rt.plan['verifier'],cache,rt.fixture)
                    freeze(root/'alignment'/q/(mode+'.json'),result['alignment'])
                    freeze(path,result)
                frame=load(path)
                require(frame['sample_ids']==list(subset) and frame['alignment']==load(root/'alignment'/q/(mode+'.json')),
                        'frozen sample or alignment mismatch')
                stats['estimates'][mode]=dict(summary(frame),digest=sha(path))
            coverage[q]=stats
            freeze(root/'sampling'/q/'coverage.json',stats)
            rt.status(group+' alignment',query=q,valid=len(graphs))
    finally:
        cache.close()
    slots=[]
    requests={}
    for rec in records_in:
        q=rec['record_id']
        pool=samples[q]
        stats=coverage[q]
        base=stats['base']
        if stats['valid']>=MINIMUM:
            task,context,_=inputs[q]
            frame=load(root/'uncertainty'/q/'full.json')
            payload=pack({i:pool[i]['prediction'] for i in valid(pool)})
            enrich(payload,frame,rec)
            body,counts=request(task,context,pool[base]['prediction'],payload,feedback(frame))
            freeze(root/'refinement'/q/'inputs.json',dict(tokens=counts,frame=fingerprint(frame),
                   hash=fingerprint(body),context=fingerprint(context),draft=base))
            requests[q]=(task,context,body)
    outputs=rt.generate('refinement',requests,REPS)
    for rec in records_in:
        q=rec['record_id']
        base=coverage[q]['base']
        def append(arm,i,x):
            slots.append(dict(record=rec,arm=arm,generation=i,slot=f'{q}/{arm}/{i}',
                              status=x['parsing'] if x['provider']=='completed' else x['provider'],
                              prediction=x['prediction'],cohort=group))
        unavailable=dict(prediction=None,provider='insufficient_support')

        append(ARMS[0],base or 1,samples[q][base or 1])
        refined=outputs.get(q,{})
        for i in range(1,REPS+1):
            append(ARMS[1],i,refined.get(i,unavailable))
    assignments(rt,group,slots)
    result=evaluate(rt,group,slots)
    return coverage,result

def enrich(payload,frame,rec):
    # Keep raw variants and their membership in each sampled graph.
    a=frame['alignment']
    membership={}
    for i,sem in zip(frame['sample_ids'],frame['semantic_graphs'][0]):
        index={m['original_record']:m['semantic_record'] for m in sem['associations']}
        for rid in payload['sample_rows'][str(i)]:
            k=next(iter(graph(rec,{'rows':[payload['rows'][rid]]})['records']))
            membership[rid]=index[k]
    payload['record_variants']={k:[dict(rows=[z for z in sample if membership[z]==k],
             sample=i) for i,sample in payload['sample_rows'].items() if any(membership[z]==k for z in sample)]
             for k in sorted(set(membership.values()))}
    payload['row_record']=[membership[j] for j in range(len(payload['rows']))]
    payload['classes']={kind:[dict(id=k,variants=[section['items'][m]['value'] for m in c['members']],
        scope=c['scope']) for k,c in section['classes'].items()]
        for kind in ['entities','values'] for section in [a[kind]]}
    for key,candidate in frame['candidate_frame'].items():
        payload.setdefault('frequencies',{})[key]={col:[dict(value=f['value'],probability=f['probability'],
            count=round(f['probability']*len(frame['sample_ids']))) for f in val['semantic']['frequencies']]
            for col,val in candidate['cells'].items()}

def gate(coverage,results,remaining,forecast):
    checks=dict(support=all(x['valid']>=MINIMUM for x in coverage.values()),
            valid_pool=sum(x['valid'] for x in coverage.values())>=GATE['valid_pool'],
            refinement=sum(x['arm']==ARMS[1] and x['status']=='success' for x in results)==GATE['valid_refinements'],
            semantic=sum(x['judge']=='scored' for x in results)==GATE['scored'],
            funds=remaining>=forecast)
    return dict(passed=all(checks.values()),checks=checks,remaining=remaining,projected=forecast)

def run(root,plan,info,budget,fixture=False):
    from .reporting import report
    with writer_lock(root):
        rt=Runtime(root,plan,budget,fixture)
        try:
            rt.status('verified')
            for g in ('development','comparison'):
                path=root/'judge'/g/'results.json'
                if path.exists():
                    results=load(path)
                    coverage={q:load(root/'sampling'/q/'coverage.json') for q in plan['groups'][g]}
                else:
                    coverage,results=cohort(rt,g,info['inventory'])
                state=rt.status(g+' evaluated')
                require(state['reserved_usd']==0,'unresolved billing')
                if g=='development':
                    dest=root/'gate.json'
                    if not dest.exists() or not load(dest)['passed']:
                        check=gate(coverage,results,state['remaining_usd'],info['estimates']['comparison']['central']['total_usd'])
                        save(dest,check)
                        require(check['passed'],str(check))
            report(rt)
            rt.status('operationally complete')
        except BaseException as e:
            rt.status('stopped',reason=str(e)[:500])
            raise
        finally:
            if rt.client:
                rt.client.close()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','live','simulate','status'])
    parser.add_argument('--max-cost-usd')
    args=parser.parse_args()
    if args.action=='prepare':
        return prepare()
    if args.action=='status':
        return print(load(LIVE/'status.json'))
    plan,info=verify()
    if args.action=='live':
        require(args.max_cost_usd and not info['technical_limits'],'budget or context blocker')
        proof=load(PREP/'simulation.json')
        require(proof['plan']==plan['plan_sha256'] and proof['resume_unchanged'] and proof['gate']['passed'],
                'missing matching offline simulation')
        run(LIVE,plan,info,args.max_cost_usd)
    else:
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            run(Path(tmp),plan,info,'1000',True)
            folder=Path(tmp)
            gate_result=load(folder/'gate.json')
            before=load(folder/'report/costs.json')
            counts={stage:len(list((folder/stage).glob('*/sample-*.json'))) for stage in ['sampling','refinement']}
            counts['targets']=sum(len(load(folder/'judge'/g/'results.json')) for g in plan['groups'])
            require(counts==dict(sampling=240,refinement=72,targets=96),'fixture counts')
            require(all(before['phases'][s]['calls'] for s in ('sampling','verification','association','refinement','judge')),
                    'fixture did not exercise all transports')
            run(folder,plan,info,'1000',True)
            require(before==load(folder/'report/costs.json'),'resume duplicated an operation')
            save(PREP/'simulation.json',dict(plan=plan['plan_sha256'],fixture=True,counts=counts,
                gate=gate_result,resume_unchanged=True,provider_calls=0,
                fixture_attempts={k:v['calls'] for k,v in before['phases'].items()},
                reports=sorted(p.name for p in (folder/'report').iterdir())))
            print(load(PREP/'simulation.json'))

if __name__=='__main__':
    main()
