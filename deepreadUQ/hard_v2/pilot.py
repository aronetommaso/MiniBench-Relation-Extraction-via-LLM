"""Versioned overlay on the archived hybrid campaign. No acquisition entry points."""
import argparse, json, re, sqlite3, time
from collections import Counter, defaultdict
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from statistics import mean

from deepreadUQ import decisions_pilot as d
from deepreadUQ.refinement import parse_refinement
from evaluation import final_answer_judge as j
from evaluation.common import canonical, fingerprint, digest_bytes, strict_json
from experiments.batch_api import SDKTransport, output_text, charge
from experiments.persistence import writer_lock, save

load, core = d.load, d.core
old = d.OUTPUT/'decisions-hybrid-live-v4'
base = d.OUTPUT/'decisions-hybrid-preparation-v4'
prep = d.OUTPUT/'hard-sese-v2-preparation-v1'
out = d.OUTPUT/'hard-sese-v2-live-v1'
plan = load(base/'plan.json')
arms = core.ARMS
gate = dict(valid_required=54, complete_queries_min=5, max_mean_loss=.03, retention_min=.85,
            max_queries_losing_over_010=1, max_row_loss=.05)
review = """Review conservatively in one pass. Read the query and column definitions first.
Start from original_table. Preserve supported wording verbatim unless a specific correction is necessary.
Check each primary key and experimental setting before editing attributes. Keep metrics, units,
numbers, negation, patient and dataset boundaries. For a citation report how it is used, never a
general summary of the cited work. Compare alternatives against passages. Distinguish direct
support from identity-only, indirect, insufficient or contradictory evidence. Cite the passage
supporting each changed attribute, not merely the row identity. Avoid speculative changes.
Check sampled keys absent from the original and presence counts for directly supported missing rows.
Check missing attributes, duplicate keys and contradictions. Return the complete table in the
original output format, with no reasoning. An unchanged table is acceptable.
Where provided, total entropy measures overall disagreement. High generation entropy suggests
checking competing interpretations within the same trajectory. High exploration entropy suggests
comparing passages across trajectories for missing or divergent evidence. Structural scores distinguish
forms. Hard semantic scores group equivalent meanings, not merely related values. Rarity means
one minus observed weighted frequency. Use these as review priorities only. Neither frequency nor
uncertainty proves correctness, error or cause. Decide using documentary evidence."""
contract = """ Format constraints: preserve the historical grades and identity/contradiction rules.
Use material_conflict for contradictory and no_overlap for unrelated. Never infer a scale from
the metric name. Copy unique exact spans including adjacent units and percent signs. Percent
requires literal %, fraction requires a unitless rate in [0,1], scalar permits non-percent quantities.
Use compatible scales on both sides. For multiple values or intervals never cherry-pick a matching
endpoint. Check the requested split, metric and condition. Do not invent a match."""
def hint(c):
    if c['kind']=='row':
        return ''
    if c.get('numeric_rule'):
        return contract+' Numeric: equivalent requires numeric_candidate and paired spans. No text partial or list grades.'
    if all(isinstance(c[k],list) and c[k] for k in ('gold','prediction')):
        return contract+' Structured arrays: equivalent/partial require list_overlap with unique zero-based pairs.'
    return contract+' Text including prose enumerations: no list_overlap or numeric_candidate. Use essential_equivalence or partial minor_omission/substantial_overlap/limited_overlap. Return numeric null and matches [].'

class Judge(j.BatchCorrectnessCache):
    def payload(self, contexts):
        body=super().payload(contexts)
        c=contexts[0]
        body['instructions']+=hint(c)
        if c['kind']=='cell':
            props=body['text']['format']['schema']['properties']
            if c.get('numeric_rule'):
                allowed={'numeric_candidate','material_conflict','no_overlap'}
                props['verdict']['enum']=[v for v in props['verdict']['enum'] if v!='partial']
            elif all(isinstance(c[k],list) and c[k] for k in ('gold','prediction')):
                allowed={'list_overlap','material_conflict','no_overlap'}
            else:
                allowed=set(props['rule']['enum'])-{'list_overlap','numeric_candidate'}
            props['rule']['enum']=[r for r in props['rule']['enum'] if r in allowed]
        return body

def rows(path,sql):
    conn=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    conn.row_factory=sqlite3.Row
    try:
        return list(conn.execute(sql))
    finally:
        conn.close()

def repair(reply,c):
    if reply.get('rule')!='numeric_candidate' or not c.get('numeric_rule'):
        return None
    fixed=deepcopy(reply)
    for k in ('gold','prediction'):
        part=fixed['numeric'][k]
        lit=part['literal']
        if not re.fullmatch(r'[+-]?\d+(?:\.\d+)?',lit) or str(c[k]).count(lit)!=1:
            return None
        if re.search(re.escape(lit)+r'\s*%',str(c[k])):
            return None
        part['scale']='scalar'
    try:
        return j.validate(fixed,c)
    except ValueError:
        return None

def audit():
    receipts={x['key']:strict_json(x['receipt']) for x in rows(old/'judge/batch/comparisons.sqlite3',
              "select key,receipt from attempts where stage='response-batch'")}
    deps=defaultdict(list)
    slots,_=core.final_slots(plan,old)
    for s,t,*_ in j.entries(slots,plan['evaluation_config']):
        for c,_ in j.protocol.potential_requests(t):
            deps[fingerprint(c)].append(s['slot'])
    tables=load(old/'judge/final-evaluations.json')['tables']
    result=[]
    for row in rows(old/'judge/comparisons.sqlite3',"select * from comparisons where state='terminal_failure'"):
        c=strict_json(row['context'])
        attempts=[]
        for n in (1,2):
            raw=receipts[fingerprint(['terra-correctness',row['key'],n])]
            reply=strict_json(output_text(raw))
            try:
                j.validate(reply,c)
            except ValueError as exc:
                error=str(exc)
            else:
                raise ValueError('unexpected valid receipt')
            attempts.append(dict(receipt=raw,reply=reply,error=error))
        affected=[k for k in deps[fingerprint(c)] if tables[k]['status']!='scored']
        fix=repair(reply,c)
        reason=('equal unmarked scalar spans' if fix else 'structured list applied to text' if 'list rule' in error
                else 'numeric rule used on text' if not c.get('numeric_rule') else
                'incompatible partial grade' if reply['verdict']=='partial' else 'scale or unit requires review')
        result.append(dict(key=row['key'],context=c,attempts=attempts,request=j.protocol.request(c,j.SETTINGS),
                           affected=affected,repaired=fix,reason=reason,instructions=hint(c)))
    return result

def compact(bundle):
    # Rename only opaque graph identifiers. All equality relations survive the bijection.
    names={}
    def transform(v,reverse=False):
        if isinstance(v,dict):
            return {transform(k,reverse):transform(x,reverse) for k,x in v.items()}
        if isinstance(v,list):
            return [transform(x,reverse) for x in v]
        if isinstance(v,str):
            if reverse:
                return inverse.get(v,v)
            if re.fullmatch(r'[0-9a-f]{64}',v):
                return names.setdefault(v,'@'+str(len(names)))
            if re.fullmatch(r'@\d+',v):
                raise ValueError('ID collision')
        return v
    original=[bundle['common'],bundle['annotations']]
    common,ann=transform(original)
    inverse={s:k for k,s in names.items()}
    if transform([common,ann],True)!=original:
        raise ValueError('packet loss')
    return {**bundle,'common':common,'annotations':ann},inverse

def bodies(bundle,v2,pack):
    b,ids=compact(bundle) if pack else (bundle,{})
    client=d.get_client(plan['config'],None,None,final=True)
    result={}
    for arm in arms:
        msg=core.refinement_messages(b,arm)
        if v2:
            msg[0]['content']+='\n'+review
        packet=json.loads(msg[1]['content'].split('\nArchived inputs\n')[-1])
        kind='semantic' if arm.endswith('SESE') else 'structural'
        assert core.expand_context(packet)==b['common']
        assert core.expand_context(packet,'local_uncertainty')==(None if arm.endswith('BLIND') else b['annotations'][kind])
        result[arm]=client.text_request(msg,8192)
    return result,ids

def files():
    paths=[base/'plan.json',base/'effective-support.json',old/'report/report.json',old/'refinement-packets.json',
           old/'exploratory-authorization.json',old/'judge/final-evaluations.json',old/'association/decisions.json',
           old/'active-alignment.json',old/'deterministic-alignment.json',Path(__file__)]
    paths+=list(old.rglob('comparisons.sqlite3'))
    paths+=list(map(Path,load(old/'judge/final-evaluations.json')['source_predictions']))
    for k in ['active-alignment','deterministic-alignment']:
        paths.append(Path(load(old/(k+'.json'))['path'])/'manifest.json')
    return {str(p.resolve()):digest_bytes(p.read_bytes()) for p in paths}

def prepare():
    report=load(old/'report/report.json')
    assert report['campaign_complete'] and report['plan_sha256']==plan['plan_sha256']
    assert load(old/'exploratory-authorization.json')['explicitly_authorized']
    core.active_alignment(plan,old)
    cases=audit()
    print(len(cases),Counter(x['reason'] for x in cases),len(set(k for x in cases for k in x['affected'])),flush=True)
    save(prep/'audit.json',cases)
    packets=load(old/'refinement-packets.json')['packets']
    failed=sorted({q['instance'] for q in report['queries'] if 'input_limit' in q['extraction_status']})
    counts={fingerprint(strict_json(x['request'])):strict_json(x['receipt'])['input_tokens']
            for x in rows(old/'refinement/comparisons.sqlite3',"select request,receipt from attempts where stage='count'")}
    inventory={}
    for case,p in packets.items():
        b=p['bundle']
        new,ids=bodies(b,True,True)
        save(prep/'optimized'/f'{case}.json',new)
        save(prep/'ids'/f'{case}.json',ids)
        if case in failed:
            orig,_=bodies(b,False,False)
            recovered,_=bodies(b,False,True)
            save(prep/'recovery'/f'{case}.json',recovered)
            inventory[case]={'bytes_before_dictionary':{k:len(canonical(v)) for k,v in {**b['common'],'schema':b['schema'],'scores':b['annotations']}.items()},
                'arms':{a:dict(original_bytes=len(canonical(orig[a])),tokens=counts.get(fingerprint(orig[a])),
                    compact_bytes=len(canonical(recovered[a])),status='input_limit' if p['eligible'] else 'common_packet_input_limit') for a in arms}}
            print(case,inventory[case]['arms'],flush=True)
    save(prep/'inventory.json',inventory)
