"""Blind, final-only scoring, with frozen semantic target associations."""
from collections import Counter
import sqlite3,time
from evaluation import final_answer_judge as j
from evaluation.aoe_semantic_posthoc.report import label_cells
from evaluation.aoe_semantic_posthoc.runner import tables
from deepreadUQ.semantic_alignment import frozen_assignment
from .config import *
from .runtime import active
from .sampling import graph
from .alignment import associate

def import_exact(cache,contexts):
    # Only independently verifiable V2 Batch payloads with the same contract.
    db=sqlite3.connect((OLD/'terra/comparisons.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)
    try:
        for c in contexts:
            key=cache.key(c)
            if cache.get(c) is not None:
                continue
            row=db.execute("select decision,provenance,context from comparisons where key=? and state='completed'",(key,)).fetchone()
            if row:
                prov=strict_json(row[1])
                if prov.get('payload_sha256')==fingerprint(cache.payload([c])) and strict_json(row[2])==c:
                    cache.import_verdict(c,strict_json(row[0]),dict(source='V2',key=key,contract=prov['payload_sha256']))
    finally:
        db.close()

def assignments(rt,group,slots):
    cache=rt.decisions(True)
    try:
        for s in slots:
            if s['prediction'] is None:
                continue
            rec=s['record']
            q=rec['record_id']
            pred=s['prediction']
            g=graph(rec,pred)
            for mode in (['full','logo'] if s['arm']==ARMS[0] else ['full']):
                path=rt.root/'association'/group/s['slot']/(mode+'.json')
                source=rt.root/'uncertainty'/q/(mode+'.json')
                if path.exists() or not source.exists():
                    continue
                frame=load(source)
                mapped,local,decisions=associate(g,frame,cache,rt.fixture)
                cells=[]
                for i,row in enumerate(pred['rows']):
                    key=next(iter(graph(rec,{'rows':[row]})['records']))
                    for col in g['columns']:
                        v=local[key,col]
                        score=(v['semantic'] or {}).get('u_tot')
                        projection=v.get('projection')
                        state=v['assignment']
                        if not v['semantic']:
                            state='unassociated_record:'+state
                        elif 'UNSEEN_' in str(projection):
                            alignment=frame['alignment']
                            labels=[]
                            for variant in g['records'][key]['rows']:
                                _,st=frozen_assignment(variant[col],[g['task'],v['semantic_record'],col],
                                    'cell',alignment['values'],alignment['query'],alignment['schema'],
                                    alignment['config'],decisions)
                                labels.append(st)
                            state='new_value:'+','.join(sorted(set(labels)))
                        cells.append(dict(row=i,column=col,state=state,projection=projection,score=score))
                freeze(path,dict(cells=cells,records=mapped['associations'],decisions=decisions,
                                 frame_hash=sha(source),score=frame['semantic']['graph']['u_tot']))
    finally:
        cache.close()

def evaluate(rt,group,slots):
    require(all(s['arm'] in ARMS for s in slots),'non-final target')
    dest=rt.root/'judge'/group
    entries=list(tables(slots,rt.plan['evaluation']))
    cache=rt.judge()
    try:
        while True:
            requested=j.requests_for(entries,cache)
            if not rt.fixture:
                import_exact(cache,requested.values())
            pending=[c for c in requested.values() if cache.get(c) is None]
            active(rt.root/'judge/batch')
            if pending:
                cache.compare_all(pending)
            progress=cache.progress(requested.values())
            require(not cache.queue.ledger.db.execute("SELECT 1 FROM attempts WHERE state IN ('delivery_unknown','provider_mismatch')").fetchone(),
                    'unknown judge delivery; no retry')
            save(dest/'progress.json',progress)
            jobs=active(rt.root/'judge/batch')
            rt.status(group+' judge',active=jobs,**progress)
            if jobs:
                if not rt.fixture:
                    time.sleep(45)
                continue
            if set(j.requests_for(entries,cache))!=set(requested):
                continue
            if progress['operational_complete']:
                break
            if progress['states'].get('invalid_response') and not progress['states'].get('not_resolved'):
                # Retry only if the second attempt was not already blocked.
                if cache.queue.limit>sum(cache.queue.ledger.totals(rt.key)):
                    before=cache.queue.ledger.db.total_changes
                    cache.compare_all(pending)
                    if cache.queue.ledger.db.total_changes>before and active(rt.root/'judge/batch'):
                        continue
            raise ValueError('Terra unresolved; inspect ledger and reservations')
        result=[]
        for s,t,n,*_ in entries:
            k=s['slot']
            table=j.protocol.accepted(t,cache.get,k)
            freeze(dest/(k+'.json'),table)
            labels=label_cells(t,table) if table['status']=='scored' else {}
            uq={}
            for mode in ['full','logo']:
                file=rt.root/'association'/group/k/(mode+'.json')
                if not file.exists():
                    continue
                match=load(file)
                data=[]
                for c in match['cells']:
                    if c['column'] in t.targets:
                        label=labels.get(('prediction',c['row'],c['column']))
                        data.append(dict(**c,loss=1-label['credit']/100 if label else None))
                uq[mode]=dict(graph=match['score'],cells=data)
            row={f: s[f] for f in ['slot','arm','generation','status']}
            row.update(query=s['record']['record_id'],task=s['record']['task'],group=group,uq=uq,
                judge=table['status'],normalized_row=n['rows'],normalized_cell=n['fixed_slot_cells']['lower'],
                normalized_informative=n['informative_cells']['lower'])
            if table['status']=='scored':
                row.update(semantic_row=table['rows'],semantic_cell=table['fixed']['lower'],
                           semantic_informative=table['informative']['lower'])
            result.append(row)
        freeze(dest/'results.json',result)
        return result
    finally:
        cache.close()
