"""Build the offline inventory and bind generated packets to their sources."""
from .pilot import *
from deepreadUQ.hybrid_pilot import exposure
from experiments.batch_api import RATES

def freeze():
    audit_rows=load(prep/'audit.json')
    for item in audit_rows:
        item['repaired']=repair(item['attempts'][-1]['reply'],item['context'])
        if item['repaired']:
            item['reason']='equal unmarked scalar spans'
    save(prep/'audit.json',audit_rows)
    pending=sum(not x['repaired'] for x in audit_rows)
    assert len(audit_rows)==53 and pending==51
    assert len({k for x in audit_rows for k in x['affected']})==72
    report=load(old/'report/report.json')
    led=exposure(old)
    cost=Decimal(led['spent_usd'])+Decimal(plan['carryover']['spent_usd'])
    assert cost==Decimal(report['resources']['total_committed_usd']) and not Decimal(led['reserved_usd'])
    inv=load(prep/'inventory.json')
    data=load(old/'refinement-packets.json')['packets']
    for case in inv:
        original,_=bodies(data[case]['bundle'],False,False)
        save(prep/'recovery'/(case+'.json'),original)
        for arm,body in original.items():
            inv[case]['arms'][arm]['recovery_bytes']=len(canonical(body))
    save(prep/'inventory.json',inv)
    support=load(base/'effective-support.json')
    inputs=files()
    examples={}
    for s in support:
        folder=core.archive_sources(plan,old)[s['cohort']]/'instances'/s['instance']/'trajectories'
        for miss in s['unusable']:
            item=load(folder/str(miss['trajectory'])/('sample-%s.json'%miss['generation']))
            miss.update(status=item['status'],error=item.get('error'))
        for p in folder.glob('*/sample-?.json'):
            inputs[str(p)]=digest_bytes(p.read_bytes())
        if not examples:
            for label,f in [('policy','trace'),('nested','sample-1')]:
                examples[label]=load(folder/'1'/(f+'.json'))['calls'][0]['request']
    save(prep/'support.json',support)
    assert sum(sum(x['effective_N_by_trajectory']) for x in support)==526
    for phase in ['verification','association']:
        examples[phase]=strict_json(rows(old/phase/'comparisons.sqlite3','select request from attempts limit 1')[0][0])
    for row in rows(old/'judge/batch/comparisons.sqlite3',"select request from attempts where stage='response-batch'"):
        body=strict_json(row[0])
        ctx=json.loads(body['input'])
        examples.setdefault('terra_'+ctx['kind'],body)
    for x in audit_rows:
        examples.setdefault(x['reason'],x['request'])
    for arm in arms:
        sample=next(p for p in (old/'refinement'/arm.lower()).glob('instances/*/sample-1.json') if load(p)['prediction'])
        key=load(sample)['batch_receipt']['batch_custom_id']
        examples[arm]=strict_json(next(x['request'] for x in rows(old/'refinement/comparisons.sqlite3','select key,request from attempts') if x['key']==key))
    expanded=old.parent/'expanded-refinement-live-v1'
    examples['expanded']=load(expanded/'dr-refine-blind/instances/academic_18_0_en/sample-1.json')['calls'][0]['request']
    save(prep/'prompts.json',{k:dict(bytes=len(canonical(v)),sha256=fingerprint(v),request=v) for k,v in examples.items()})
    prior=load(old.parent/'expanded-refinement-semantic-audit-v2/overlay-review/report.json')['tables']
    earlier={k:(v['semantic_cell']['lower'] or {}).get('f1') for k,v in prior.items() if v['arm']!='nested'}
    save(prep/'expanded.json',earlier)
    estimates={}
    for phase,cases in [('recovery',inv),('development',plan['development_ids']),('comparison',plan['comparison_ids'])]:
        total=high=0
        for case in cases:
            for body in load(prep/('recovery' if phase=='recovery' else 'optimized')/(case+'.json')).values():
                n=len(canonical(body))
                total+=3*charge(body,input_bound=n//3)
                high+=3*charge(body,input_bound=min(500000,n//2))
        estimates[phase+'_luna']=[total/1e9,high/1e9]
    for phase,n in [('terra_failed',pending),('terra_recovery',45*20),('terra_development',54*20),('terra_comparison',162*20)]:
        estimates[phase]=[n*.240258/379,n*charge({'model':'gpt-6.1-terra','max_output_tokens':512},input_bound=8192)/1e9]
    estimates['association']=[.0921311*261/171,.0921311*3]
    exp=sum(x[0] for x in estimates.values())
    prudent=sum(x[1] for x in estimates.values())
    save(prep/'economics.json',dict(carry=str(cost),offline=0,stages_expected_prudent=estimates,expected=exp,
         cumulative_expected=float(cost)+exp,prudent_with_one_retry=2*prudent,cumulative_prudent=float(cost)+2*prudent,
         serial_headroom=.2625,ceiling=20,notes='Scenario only. Luna bytes/3 vs bytes/2, full output. Terra 20 comparisons per answer before reuse, previous average vs full input and output. Decisions scaled by slots vs 3x old. Retry doubles prudent scenario.'))
    for p in prep.rglob('*'):
        if p.is_file() and p.name!='plan.json':
            inputs[str(p)]=digest_bytes(p.read_bytes())
    for p in Path(__file__).parent.glob('*.py'):
        inputs[str(p.resolve())]=digest_bytes(p.read_bytes())
    cfg=dict(inputs=inputs,code=d.implementation(),carry=str(cost),failed=sorted(inv),gate=gate,parent=plan['plan_sha256'],
             threshold=.95,cap=20,input_limit=500000,output=8192,root=str(out),methodology_freeze=False)
    cfg['hash']=fingerprint(cfg)
    save(prep/'plan.json',cfg)
    print(cfg['hash'],load(prep/'economics.json'))
if __name__=='__main__':
    freeze()
