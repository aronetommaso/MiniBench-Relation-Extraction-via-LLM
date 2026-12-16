"""Single writer, sequential budget grants across persistent Batch and Decisions queues."""
from .pilot import *
from deepreadUQ.hybrid_pilot import exposure, historical_sources
from evaluation.decisions.adapters import equivalence
from evaluation.decisions.protocol import question
from experiments.persistence import atomic

def accounting():
    x=exposure(out)
    spent=Decimal(cfg['carry'])+Decimal(x['spent_usd'])
    held=Decimal(x['reserved_usd'])
    return dict(spent=str(spent),reserved=str(held),remaining=str(limit-spent-held),ledgers=x['ledgers'])

def grant(folder):
    state=accounting()
    path=str((folder/'comparisons.sqlite3').resolve())
    own=sum(v['spent_nanodollars']+v['reserved_nanodollars'] for v in state['ledgers'] if v['path']==path)
    remaining=Decimal(state['remaining'])
    if remaining<0:
        raise ValueError('Budget deficit USD '+str(-remaining))
    return str(remaining+Decimal(own)/10**9)

def monitor(stage,**info):
    money=accounting()
    jobs=Counter(load(p)['state'] for p in out.glob('**/jobs/*.json'))
    states=Counter()
    for db in money.pop('ledgers'):
        for row in db['states']:
            states[row['state']]+=row['n']
    if stage!='verified' and (jobs['prepared'] or jobs['uploaded']):
        raise ValueError('Unsubmitted job remains. Resume to reconcile reservations.')
    state=dict(stage=stage,jobs=dict(jobs),ledger_states=dict(states),**money,**info)
    save(out/'status.json',state)
    print(json.dumps(state),flush=True)
    if any(jobs[k] for k in ('submission_unknown','submission_intended')) or any(states[k] for k in ('provider_mismatch','delivery_unknown')):
        raise ValueError('Unresolved delivery. Preserve reservations.')
    return sum(v for k,v in jobs.items() if k!='collected')

def init_cache(cache):
    for row in rows(old/'judge/comparisons.sqlite3',"select * from comparisons where state='completed'"):
        c=strict_json(row['context'])
        if cache.key(c)!=row['key']:
            raise ValueError('historical key mismatch')
        cache.import_verdict(c,strict_json(row['decision']),dict(source_key=row['key'],source='v1'))
    for item in load(prep/'audit.json'):
        if item['repaired']:
            cache.import_verdict(item['context'],item['repaired'],dict(recovery=item['key']))

def judge(root,targets=None):
    folder=out/'terra'
    client=d.sdk_client(j.SETTINGS['model'])
    cache=Judge(folder/'comparisons.sqlite3',cfg['hash'],folder/'batch',transport=SDKTransport(client))
    try:
        init_cache(cache)
        cache.authorize(grant(folder/'batch'))
        if targets is None:
            slots,paths=core.final_slots(plan,root)
            entries=j.entries(slots,plan['evaluation_config'])
            j.import_compatible(cache,list(j.potential(entries,cache).values()),historical_sources(plan))
        while True:
            wanted=targets if targets is not None else list(j.requests_for(entries,cache).values())
            pending=[c for c in wanted if cache.get(c) is None]
            if pending:
                cache.compare_all(pending)
            progress=cache.progress(wanted)
            save(root/'judge/progress.json',progress)
            active=monitor(root.name+' judge',**progress)
            if active:
                time.sleep(delay)
                continue
            if not progress['operational_complete']:
                raise ValueError('Terra stalled. Check remaining funds and delivery ledger.')
            if targets is None and set(j.requests_for(entries,cache))!={cache.key(c) for c in wanted}:
                continue
            break
        if targets is not None:
            return
        tables={s['slot']:j.protocol.accepted(t,cache.get,s['slot']) for s,t,*_ in entries}
        completed=Counter(k.split('/')[0] for k,t in tables.items() if t['status']=='scored')
        monitor(root.name+' evaluated',complete_queries=sum(n==10 for n in completed.values()),
                scored=sum(completed.values()),declared=len(tables))
        save(root/'judge/final-evaluations.json',dict(tables=tables,source_predictions={
            p:digest_bytes(Path(p).read_bytes()) for p in paths.values()}))
    finally:
        cache.close()
        client.close()

def generate(root,cases):
    packets=load(old/'refinement-packets.json')['packets']
    refs={}
    specs=[]
    for case in cases:
        for arm,body in load(prep/root.name/(case+'.json')).items():
            for n in range(1,4):
                target=root/'refinement'/arm.lower()/'instances'/case/f'sample-{n}.json'
                slot=fingerprint([cfg['hash'],root.name,case,arm,n,body])
                if target.exists():
                    if load(target)['v2_slot']!=slot:
                        raise ValueError('slot mismatch')
                    continue
                refs[slot]=(target,packets[case]['bundle'],n)
                specs.append(dict(slot=slot,body=body,max_input_tokens=500000))
    if root.name=='recovery':
        from experiments.batch_api import BatchQueue
        queue=BatchQueue(root/'refinement',cfg['hash'])
        try:
            wanted={fingerprint(['count',x['body']]):x['body'] for x in specs}
            for row in rows(old/'refinement/comparisons.sqlite3',"select * from attempts where stage='count' and state='completed'"):
                if row['key'] in wanted and strict_json(row['request'])==wanted[row['key']]:
                    with queue.ledger.db:
                        queue.ledger.db.execute("insert or ignore into attempts(key,plan,stage,state,reserved,spent,request,receipt) values(?,?,'count','completed',0,0,?,?)",
                            (row['key'],cfg['hash'],row['request'],row['receipt']))
        finally:
            queue.close()
    def parse(key,receipt):
        return parse_refinement(refs[key][1],output_text(receipt),receipt)
    while specs:
        result=d.batch_run(dict(plan_sha256=cfg['hash']),root,'refinement',specs,grant(root/'refinement'),
                           True,None,lambda k,r:parse(k,r)['prediction'] is not None)
        for key,receipt in result.items():
            if receipt:
                path,b,n=refs[key]
                save(path,dict(**parse(key,receipt),generation=n,generation_id=n,batch_receipt=receipt,
                               v2_slot=key,calls=[]),immutable=True)
        specs=[v for v in specs if not result[v['slot']]]
        counts=Counter(load(p)['status'] for p in root.glob('refinement/*/instances/*/sample-*.json'))
        active=monitor(root.name+' generations',remaining_slots=len(specs),generations=dict(counts))
        if specs and not active:
            body=specs[0]['body']
            counts=rows(root/'refinement/comparisons.sqlite3',"select key,receipt from attempts where stage='count' and state='completed'")
            n=next((strict_json(x['receipt'])['input_tokens'] for x in counts if x['key']==fingerprint(['count',body])),None)
            if n:
                reserve=Decimal(charge(body,input_bound=n+max(32,(n+99)//100)))/10**9
                raise ValueError(f'Next generation reserve USD {reserve}, missing USD {max(0,reserve-Decimal(accounting()["remaining"]))}')
            raise ValueError('Generation stopped before submission. Inspect budget and count receipts.')
        if specs:
            time.sleep(delay)

def associate(root):
    binding=core.active_alignment(plan,root)
    slots,_=core.final_slots(plan,root)
    folder=out/'association'
    path=folder/'decisions.json'
    values=load(path if path.exists() else old/'association/decisions.json')
    cache,client=d.decision_cache(dict(plan_sha256=cfg['hash'],migration_source=str(old)),out,'association',grant(folder),True)
    try:
        while True:
            start=fingerprint(values)
            for purpose in ('entity','record','cell'):
                requested,_=core.association_requests(binding,slots,values)
                contexts={k:c for k,c in requested.items() if c['kind']==purpose}
                for _ in range(2):
                    values.update(equivalence(contexts,cache,association=True))
                save(path,values)
            requested,_=core.association_requests(binding,slots,values)
            progress=cache.progress([question(c,c['kind'],namespace='sese-target-association-decisions-v1') for c in requested.values()])
            save(root/'association/progress.json',progress)
            monitor(root.name+' association',states=progress['states'])
            if progress['complete']:
                break
            if fingerprint(values)==start:
                raise ValueError('Association unresolved')
        save(root/'association/decisions.json',values)
        save(root/'association/binding.json',dict(alignment_sha256=fingerprint(binding),classes_modified=False,complete=True))
    finally:
        cache.close()
        client.close()

def assess(root):
    slots,_=core.final_slots(plan,root)
    verdicts=load(root/'judge/final-evaluations.json')['tables']
    return {s['slot']:(s['status'],verdicts[s['slot']]) for s in slots}

def continuation():
    oldv,newv=[assess(out/name) for name in ('recovery','optimized')]
    valid=sum(s=='valid' for k,(s,v) in newv.items() if k.split('/')[0] in plan['development_ids'] and k.split('/')[1] in arms)
    deltas={}
    retention=[]
    for case in plan['development_ids']:
        keys=[k for k in newv if k.split('/')[0]==case and k.split('/')[1] in arms]
        if len(keys)!=9 or any(x[k][1]['status']!='scored' for x in (oldv,newv) for k in keys):
            continue
        def score(x,k,row):
            t=x[k][1]
            return (t['rows'] if row else t['fixed']['lower'])['f1']
        deltas[case]=[mean(score(newv,k,row)-score(oldv,k,row) for k in keys) for row in (False,True)]
        for key in keys:
            def correct(t):
                return {(c['gold_row_index'],c['column']) for c in j.protocol.scored_cells(t) if c['units']['fixed']==100}
            before=correct(oldv[key][1])
            if before:
                retention.append(len(before & correct(newv[key][1]))/len(before))
    ok=(valid==gate['valid_required'] and len(deltas)>=gate['complete_queries_min']
        and mean(v[0] for v in deltas.values())>=-gate['max_mean_loss']
        and mean(v[1] for v in deltas.values())>=-gate['max_row_loss']
        and sum(v[0]<-.1 for v in deltas.values())<=gate['max_queries_losing_over_010']
        and bool(retention) and mean(retention)>=gate['retention_min'])
    return dict(passed=ok,valid=valid,cell_row_deltas=deltas,criteria=gate,
                mean_correct_cell_retention=mean(retention) if retention else None)

def finish(root):
    core.report(plan,root)
    path=root/'report/report.json'
    data=load(path)
    data.update(accounting=accounting(),version=root.name,overlay_plan=cfg['hash'],
                semantic_coverage=sum(q['judge_coverage'] for q in data['queries']))
    save(path,data)
    from .summary import compare
    compare(out,old)

def run():
    for key,h in cfg['inputs'].items():
        if digest_bytes(Path(key).read_bytes())!=h:
            raise ValueError('Frozen input differs '+key)
    if cfg['code']!=d.implementation() or cfg['gate']!=gate:
        raise ValueError('Code or gate changed')
    save(out/'binding.json',cfg,immutable=True)
    monitor('verified')
    if (out/'gate.json').exists() and not load(out/'gate.json')['passed']:
        monitor('development gate stopped',**load(out/'gate.json'))
        return
    if not (out/'initial.done').exists():
        judge(out/'initial',[x['context'] for x in load(prep/'audit.json') if not x['repaired']])
        save(out/'initial.done',True)
    for name,phase,cases in [('recovery','recovery',cfg['failed']),('optimized','development',plan['development_ids']),
                             ('optimized','comparison',plan['comparison_ids'])]:
        root=out/name
        done=out/(phase+'.done')
        if done.exists():
            continue
        for f in ('active-alignment.json','deterministic-alignment.json'):
            save(root/f,load(old/f),immutable=True)
        if name=='recovery':
            for p in old.glob('refinement/*/instances/*/sample-*.json'):
                if p.parent.name not in cases:
                    atomic(root/p.relative_to(old),p.read_bytes(),immutable=True)
        generate(root,cases)
        associate(root)
        judge(root)
        if phase=='development':
            result=continuation()
            save(out/'gate.json',result,immutable=True)
            if not result['passed']:
                atomic(out/'gate.md',('# Development stopped\n\nRequired 54 valid generations, at least five complete paired queries, mean semantic cell loss at most 0.03, mean row loss at most 0.05 and at most one query losing over 0.10. Observed V2 minus recovery by query, cell then row.\n\n'+json.dumps(result,indent=2)).encode())
                monitor('development gate stopped',**result)
                return
        else:
            finish(root)
        save(done,True)
    monitor('operationally complete')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('approval')
    parser.add_argument('maximum',type=Decimal)
    parser.add_argument('poll',type=int)
    args=parser.parse_args()
    cfg=load(prep/'plan.json')
    limit,delay=args.maximum,args.poll
    if not Decimal(0)<limit<=20 or delay<10 or args.approval!=cfg['hash'] or fingerprint({k:v for k,v in cfg.items() if k!='hash'})!=cfg['hash']:
        raise ValueError('Invalid plan, budget or polling interval')
    with writer_lock(out):
        try:
            run()
        except Exception as exc:
            save(out/'stop.json',dict(error=type(exc).__name__,reason=str(exc)[:700],accounting=accounting()))
            raise
