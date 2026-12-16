"""Targeted offline regression against actual V1 receipts and the frozen templates."""
from .run import *
from .summary import compare
from tempfile import TemporaryDirectory
from deepreadUQ.hybrid_pilot import exposure

def check():
    audit=load(prep/'audit.json')
    verdicts=load(old/'judge/final-evaluations.json')['tables']
    for item in audit:
        c=item['context']
        assert set(item['affected'])=={k for k,t in verdicts.items() if fingerprint(c) in t['pending_cells']}
        for a in item['attempts']:
            assert strict_json(output_text(a['receipt']))==a['reply']
            try:
                j.validate(a['reply'],c)
            except ValueError as exc:
                assert a['error']==str(exc)
            else:
                raise AssertionError('failed receipt accepted')
        assert repair(item['attempts'][-1]['reply'],c)==item['repaired']
    with TemporaryDirectory() as temp:
        path=Path(temp)
        for _ in range(2):
            cache=Judge(path/'comparisons.sqlite3','offline',path/'batch')
            init_cache(cache)
            assert cache.ledger.db.execute('select count(*) from comparisons').fetchone()[0]==751
            cache.close()
        assert Decimal(exposure(path)['committed_usd'])==0
        with writer_lock(path):
            try:
                with writer_lock(path):
                    raise AssertionError('concurrent writer')
            except (OSError,ValueError,RuntimeError):
                pass
    slots,_=core.final_slots(plan,old)
    cache=Judge(prep/'offline/comparisons.sqlite3','offline',prep/'offline/batch')
    try:
        init_cache(cache)
        pending={k for k,v in verdicts.items() if v['status']!='scored'}
        selected=[s for s in slots if s['slot'] in pending]
        entries=j.entries(selected,plan['evaluation_config'])
        recovered={s['slot']:j.protocol.accepted(t,cache.get,s['slot']) for s,t,*_ in entries}
        assert sum(t['status']=='scored' for t in recovered.values())==6
        assert sum(cache.get(c) is None for c in j.requests_for(entries,cache).values())==51
        save(prep/'offline/recovered.json',recovered)
    finally:
        cache.close()
    compare(prep/'offline',old)
    print('106 invalid receipts reproduced, 751 cached decisions after reopen, 6 tables recovered, 51 pending')
if __name__=='__main__':
    check()
