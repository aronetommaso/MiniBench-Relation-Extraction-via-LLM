"""Descriptive coverage and paired version contrasts supplementary to frozen metrics."""
from .pilot import *
from random import Random
from experiments.persistence import atomic

def contrast(a,b):
    ids=sorted(set(a)&set(b))
    if not ids:
        return dict(queries=[])
    rng=Random(42)
    def draw():
        return mean(mean(rng.choices(a[i],k=len(a[i])))-mean(rng.choices(b[i],k=len(b[i])))
                    for i in rng.choices(ids,k=len(ids)))
    boot=sorted(draw() for _ in range(1000))
    return dict(queries=ids,delta=mean(mean(a[i])-mean(b[i]) for i in ids),interval=[boot[25],boot[974]])

def edits(report,root):
    tables=load(root/'judge/final-evaluations.json')['tables']
    orig={k.split('/')[0]:v for k,v in tables.items() if '/DR-UQ/' in k}
    results={}
    for key,v in report['interventions'].items():
        if v['status']!='scored':
            continue
        a,b=orig[v['instance']],tables[key]
        def cells(t):
            return {(c['gold_row_index'],c['column']):c for c in j.protocol.scored_cells(t)}
        left,right=cells(a),cells(b)
        counts=Counter()
        for cell in left.keys() & right.keys():
            x,y=left[cell],right[cell]
            before,after=x['units']['fixed'],y['units']['fixed']
            counts['preserved']+=before==after==100
            counts['damaged']+=before==100 and after<100
            counts['corrected']+=before<100 and after==100
            counts['new_contradiction']+=y['state']=='contradictory' and x['state']!='contradictory'
            counts['attribute_recovered']+=bool(x['predicted_missing_kind'] and not y['predicted_missing_kind'])
            counts['new_attribute_omission']+=bool(y['predicted_missing_kind'] and not x['predicted_missing_kind'])
        results[key]=dict(counts=counts,rows_retained=len(set(j.protocol.anchored(a))&set(j.protocol.anchored(b))),
            recovered=v['rows_recovered'],removed=v['rows_removed'],unmatched_predictions=b['unmatched']['prediction_witness'],
            duplicate=b['unmatched']['duplicate_predictions'],unsupported_additions='not independently adjudicated',
            equal_credit_changes=sum(c['intervention']=='equal_credit' for c in v['cell_changes']))
    return results

def compare(folder,source):
    versions={'original':source}
    for name in ('recovery','optimized'):
        if (folder/name/'report/report.json').exists():
            versions[name]=folder/name
    stats={}
    earlier=load(prep/'expanded.json')
    lines=['# Hard SeSE version comparison','','Exploratory. Comparison queries were previously observed. The original gate failed. Missing verdicts are excluded. Generation failures retain empty-table scoring. See each report.json for common supports, risk curves, error prevalence, uncertainty decompositions and exclusion analyses. Single minority observations cannot establish perfect discrimination.','',
           '| Cohort | Version | Arm | Complete queries | Semantic Cell F1 |','|---|---|---|---:|---:|']
    for cohort in ('development','new'):
        frames={}
        for name,root in versions.items():
            report=load(root/'report/report.json')
            if cohort=='development':
                save(folder/(name+'-transitions.json'),edits(report,root))
            for arm in ['DR-UQ',*arms]:
                subset=[q for q in report['queries'] if q['cohort']==cohort and q['arm']==arm]
                size=1 if arm=='DR-UQ' else 3
                for metric in ('normalized_row_f1','normalized_cell_f1','semantic_row_f1','semantic_cell_f1'):
                    for mode in ('available','valid','complete','valid_complete'):
                        f=defaultdict(list)
                        for q in subset:
                            if mode.startswith('valid') and q['extraction_status'] not in ('valid','partial'):
                                continue
                            if q[metric] is not None:
                                f[q['instance']].append(q[metric])
                        if mode.endswith('complete'):
                            f={k:v for k,v in f.items() if len(v)==size}
                        frames[name,arm,metric,mode]=dict(f)
                        if mode=='complete' and metric=='semantic_cell_f1':
                            lines.append('| %s | %s | %s | %d | %s |'%(cohort,name,arm,len(f),round(mean(map(mean,f.values())),5) if f else 'NA'))
        for arm in ('DR-REFINE-BLIND','DR-REFINE-DECOMP','DR-UQ'):
            f=defaultdict(list)
            for key,score in earlier.items():
                case,method,*_=key.split('/')
                if method==arm and score is not None and case in plan['development_ids' if cohort=='development' else 'comparison_ids']:
                    f[case].append(score)
            frames['expanded',arm,'semantic_cell_f1','complete']={k:v for k,v in f.items() if len(v)==(1 if arm=='DR-UQ' else 3)}
        paired={}
        for (name,arm,m,mode),f in frames.items():
            if mode not in ('complete','valid_complete'):
                continue
            for other,control in [('original',arm),('recovery',arm),(name,'DR-UQ'),(name,arms[0]),('expanded',arm)]:
                key=(other,control,m,mode)
                if key in frames and key!=(name,arm,m,mode):
                    paired['/'.join([name,arm,other,control,m,mode])]=contrast(f,frames[key])
        stats[cohort]=dict(frames={'/'.join(k):v for k,v in frames.items()},paired=paired)
    save(folder/'comparison.json',stats)
    atomic(folder/'comparison.md',('\n'.join(lines)+'\n').encode())
