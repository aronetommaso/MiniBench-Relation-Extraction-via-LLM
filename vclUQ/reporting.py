"""Query is the statistical unit. Produced-cell diagnostics exclude missing labels."""
import csv,io,sqlite3
from collections import Counter,defaultdict
from statistics import mean,median,pstdev
import numpy as np
from experiments.persistence import atomic
from evaluation.final_answer_metrics import evaluate,correlation
from .config import *
from .runtime import accounting

METRICS=('normalized_cell','semantic_cell','normalized_row','semantic_row',
         'normalized_informative','semantic_informative')

def output(path,rows):
    data=io.StringIO()
    w=csv.DictWriter(data,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    atomic(path,data.getvalue().encode('utf-8-sig'))

def paired(values):
    if not values:
        return dict(n=0)
    a=np.asarray(values,float)
    diff=a[:,1]-a[:,0]
    draws=np.random.default_rng(42).choice(diff,size=(10000,len(a))).mean(axis=1)
    return dict(n=len(a),base=mean(a[:,0]),sese=mean(a[:,1]),delta=mean(diff),median=median(diff),
                ci=np.quantile(draws,[.025,.975]).tolist(),wins=int(sum(diff>1e-10)),
                losses=int(sum(diff< -1e-10)),ties=int(sum(abs(diff)<=1e-10)))

def summarize(group,by,coverage):
    result=[]
    for q in group:
        slots=by[q]
        require([s['arm'] for s in slots]==[ARMS[0]]+[ARMS[1]]*REPS,'replica inventory')
        for metric in METRICS:
            vals=[s.get(metric,{}).get('f1') for s in slots]
            available=all(v is not None for v in vals)
            valid=all(s['status']=='success' for s in slots)
            refined=mean(vals[1:]) if available else None
            result.append(dict(query=q,task=slots[0]['task'],group=slots[0]['group'],metric=metric,
                baseline_id=coverage[q]['base'],valid_samples=coverage[q]['valid'],
                base=vals[0],sese=refined,sd=pstdev(vals[1:]) if available else None,
                delta=refined-vals[0] if available else None,complete=valid and available,
                status='|'.join(s['status'] for s in slots),judge='|'.join(s['judge'] for s in slots)))
    return result

def quality(rows,by):
    result={}
    for mode in ('operational','complete','sample1_only'):
        result[mode]={}
        for m in METRICS:
            data=[x for x in rows if x['metric']==m and x['delta'] is not None and
                  (mode=='operational' or (mode=='complete' and x['complete']) or
                   (mode=='sample1_only' and x['baseline_id']==1))]
            summary=paired([(x['base'],x['sese']) for x in data])
            for i,h in enumerate(ARMS):
                values=[[s[m] for s in by[x['query']] if s['arm']==h] for x in data]
                def total(k):
                    return sum(mean(v[k] for v in a) for a in values)
                denominator=total('gold')+total('predicted')
                summary['micro_'+h]=2*total('credit')/denominator if denominator else None
            result[mode][m]=summary
    return result

def uncertainty(by,qs,arm,mode,level):
    rows=[]
    for q in qs:
        slots=[x for x in by[q] if x['arm']==arm]
        if level=='graph' and any(x['judge']!='scored' or mode not in x['uq'] or x['status']!='success' for x in slots):
            continue
        def add(value,loss,rep):
            rows.append(dict(instance=q,task=slots[0]['task'],replica=rep,scores={'entropy':value},loss=loss))
        if level=='graph':
            add(slots[0]['uq'][mode]['graph'],1-mean(s['semantic_cell']['f1'] for s in slots),1)
        else:
            for s in slots:
                for c in s['uq'].get(mode,{}).get('cells',[]):
                    add(c['score'],c['loss'],s['generation'])
    out=evaluate(rows,['entropy'],cell=level=='cell',replicates=1000)
    if level=='cell':
        ok=[r for r in rows if r['loss'] is not None and r['scores']['entropy'] is not None]
        out['credit_loss_spearman']=correlation([r['scores']['entropy'] for r in ok],[r['loss'] for r in ok])
    return out

def costs(root,coverage):
    acc=accounting(root)
    base=sum(load(root/'sampling'/q/f"sample-{x['base'] or 1}.json")['spent_nanodollars'] for q,x in coverage.items())
    phases={}
    for path,entry in acc['ledgers_nanodollars'].items():
        db=sqlite3.connect((root/path/'comparisons.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)
        try:
            phase=Path(path).parts[0]
            bucket=phases.setdefault(phase,Counter())
            bucket['usd']+=entry['spent']/1e9
            for stage,receipt in db.execute("select stage,receipt from attempts where stage!='count'"):
                bucket['calls']+=1
                obj=strict_json(receipt) if receipt else {}
                usage=obj.get('usage') or (obj.get('raw') or {}).get('usage') or {}
                for k in ('input_tokens','output_tokens'):
                    bucket[k]+=usage.get(k,0)
        finally:
            db.close()
    ref=phases.get('refinement',{}).get('usd',0)
    pool=phases['sampling']['usd']
    verification=phases['verification']['usd']
    return dict(**acc,phases=phases,baseline_marginal=base/1e9,pool=pool,
            mean_single_refinement=ref/REPS,three_replicas=ref,
            system_one_replica=pool+verification+ref/REPS,evaluation=phases['judge']['usd']+phases['association']['usd'],
            shared_total=acc['spent']/1e9,deepread_v2_cumulative=load(OLD/'status.json')['spent'])

def report(rt):
    root=rt.root
    dest=root/'report'
    groups=rt.plan['groups']
    by=defaultdict(list)
    for g in groups:
        for x in load(root/'judge'/g/'results.json'):
            by[x['query']].append(x)
    coverage={q:load(root/'sampling'/q/'coverage.json') for q in by}
    for q,slots in by.items():
        coverage[q]['final_status']=[x['status'] for x in slots]
        coverage[q]['judge']=[x['judge'] for x in slots]
        coverage[q]['associations']={mode:Counter(c['state'] for s in slots for c in
            s['uq'].get(mode,{}).get('cells',[])) for mode in ['full','logo']}
    for q,s in coverage.items():
        s['semantic_estimation']='conditional on successful samples'
        s['refinement_eligible']=s['valid']>=MINIMUM
        s['generation_status']=[load(root/'sampling'/q/f'sample-{i}.json')['parsing'] for i in range(1,N+1)]
        if s['refinement_eligible']:
            s['refinement_tokens']=load(root/'refinement'/q/'inputs.json')['tokens']
    rows=summarize(by,by,coverage)
    output(dest/'per-query.csv',rows)
    save(dest/'coverage.json',coverage)
    money=costs(root,coverage)
    save(dest/'costs.json',money)
    qual,uq,flat={},{},[]
    md=['# VCL FullDocument · AOE','Fixture only' if rt.fixture else 'Exploratory cohort, previously observed.',
        'Primary normalized fixed Cell F1. Complementary Terra semantic fixed Cell F1. Operational failures score empty tables; missing judgments are excluded. Complete cases require four valid outputs. Sample-1 sensitivity excludes fallback queries.',
        'One draft and three equally weighted revisions per query. Percentile paired query bootstrap, 10000 draws, seed 42. The joint intervention includes sampling, alternatives, alignment, entropy and revision. It cannot identify the effect of entropy alone. Decisions did not pass definitive validation.',
        '## Quality','|Group|Case|Metric|n|BASE|SESE|Delta|95% CI|W/L/T|','|---|---|---|---|---|---|---|---|---|']
    cohorts={**groups,'all':list(by)}
    for g,qs in {**cohorts,**{t:[q for q in by if by[q][0]['task']==t] for t in sorted({x['task'] for x in rows})}}.items():
        qual[g]=quality([x for x in rows if x['query'] in qs],by)
        for mode,results in qual[g].items():
            for m,s in results.items():
                if s['n']:
                    md.append(f"|{g}|{mode}|{m}|{s['n']}|{s['base']:.4f}|{s['sese']:.4f}|{s['delta']:+.4f}|{s['ci'][0]:.4f}, {s['ci'][1]:.4f}|{s['wins']}/{s['losses']}/{s['ties']}|")
    for g,qs in cohorts.items():
        for arm,mode in [(ARMS[0],'full'),(ARMS[0],'logo'),(ARMS[1],'full')]:
            for level in ('graph','cell'):
                result=uncertainty(by,qs,arm,mode,level)
                uq['/'.join([g,arm,mode,level])]=result
                for threshold,s in result['common'].items():
                    r=s['entropy']
                    flat.append(dict(group=g,arm=arm,mode=mode,level=level,threshold=threshold,
                        available=result['planned'],judged=result['judged'],support=r['support'],
                        prevalence=r.get('prevalence'),auroc=r['auroc'],auprc=r['auprc'],aurc=r['aurc'],
                        spearman=result.get('credit_loss_spearman',r['spearman'])))
    output(dest/'uq-metrics.csv',flat)
    md+=['','## Hard SeSE','One fixed context. Total equals generation entropy, exploration is zero by design. Presence and conditional content are separate. Entropy is conditional on valid generations. Graph loss is one minus mean semantic Cell F1. Primary errors use F1 < .5 and produced-cell credit < 1. No inference about universally omitted records. N=5 uses only the first five slots, with separate clustering. See report.json for cluster bootstrap intervals and curves.',
         '|Group|Arm|Mode|Level|Support|AUROC|AUPRC|AURC|Spearman|','|---|---|---|---|---|---|---|---|---|']
    for x in flat:
        if float(x['threshold'])==(.5 if x['level']=='graph' else 1):
            md.append('|'+'|'.join(str(x[k]) for k in ['group','arm','mode','level','support','auroc','auprc','aurc','spearman'])+'|')
    md+=['','## Coverage and sensitivity','|Query|Valid|BASE id|N5 valid|H5|H full|Saturation|Graph classes|Final status|','|---|---|---|---|---|---|---|---|---|']
    for q,x in coverage.items():
        v=x['estimates'].get('full',{})
        u=x['estimates'].get('first5',{})
        md.append(f"|{q}|{x['valid']}|{x['base']}|{u.get('n',0)}|{u.get('graph_bits')}|{v.get('graph_bits')}|{v.get('saturation')}|{v.get('graph_classes')}|{x['final_status']}|")
    md+=['','## Full vs first five planned slots']
    for g,qs in cohorts.items():
        eligible=[coverage[q]['estimates'] for q in qs if all(k in coverage[q]['estimates'] for k in ('full','first5'))]
        if eligible:
            md.append(f"{g}, n={len(eligible)}. Mean full minus first-five graph entropy: {mean(z['full']['graph_bits']-z['first5']['graph_bits'] for z in eligible):.4f} bits. The maximum grows with log2(valid count).")
    choices=sorted([x for x in rows if x['metric']=='normalized_cell' and x['complete']],key=lambda x:x['delta'])
    md+=['','## Observed changes']+[f"{x['query']} {x['base']:.4f} to {x['sese']:.4f}" for x in choices[:2]+choices[-2:] if x['delta']]
    md+=['## Accounting',json_text(money['phases']),f"Shared USD {money['shared_total']}. See costs.json for marginal costs and coverage.json for failures, classes and assignments."]
    save(dest/'report.json',dict(fixture=rt.fixture,quality=qual,uq=uq,costs=money,coverage=coverage))
    atomic(dest/'report.md','\n'.join(md).encode())
    cross(dest,cohorts,rows,money,rt.fixture)

def json_text(x):
    return canonical(x).decode()

def cross(dest,groups,rows,money,fixture):
    old=load(OLD/'optimized/report/report.json')['queries']
    lines=['# Cross-architecture comparison','Fixture only; no scientific inference.' if fixture else 'Exploratory only.',
      'Historical DeepRead uses 526 usable graphs across 24 nested 5x5 grids and retrieved evidence. Prospective VCL uses up to 10 direct samples and complete documents. Costs, tokens and sample counts differ. Entropies saturate at different supports; absolute values are not compared.',
      f"DeepRead cumulative USD {money['deepread_v2_cumulative']}, excluding original acquisition. VCL campaign USD {money['shared_total']}.",
      '|Cohort|Metric|Common queries|Arm|Macro F1|','|---|---|---|---|---|']
    for g,qs in groups.items():
        for m in METRICS[:4]:
            arms=defaultdict(dict)
            for x in rows:
                if x['query'] in qs and x['metric']==m and x['complete']:
                    for h,k in zip(ARMS,['base','sese']):
                        arms[h][x['query']]=x[k]
            for h in sorted({x['arm'] for x in old}):
                for q in qs:
                    vals=[x[m+'_f1'] for x in old if x['instance']==q and x['arm']==h and x['extraction_status'] in ('valid','partial') and x[m+'_f1']!=None]
                    if len(vals)==(1 if h=='DR-UQ' else 3):
                        arms[h][q]=mean(vals)
            common=sorted(set(qs).intersection(*(set(arms[h]) for h in [*ARMS,*sorted({x['arm'] for x in old})])))
            for h,scores in arms.items():
                lines.append(f"|{g}|{m}|{len(common)}/{len(qs)}|{h}|{mean(scores[q] for q in common) if common else 'NA'}|")
    atomic(dest/'cross-architecture.md','\n'.join(lines).encode())
