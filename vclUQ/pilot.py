"""Offline manifest. Prices and context policy come from the frozen local campaign."""
from decimal import Decimal
from collections import Counter
import math
from experiments.batch_api import RATES, PRICING_DATE, charge
from evaluation.decisions.client import PRICES, reservation
from evaluation.final_answer_judge import SETTINGS
from methods.vcl_adapter import VCL_REVISION, VCL_PROMPT_VERSION, VCL_ROOT, TOOLS
from .config import *
from .sampling import capture
from .refinement import REVIEW, request

def sources():
    base=load(PARENT)
    binding=load(OLD/'binding.json')
    require(binding['parent']==base['plan_sha256'] and base['threshold']==.95,'parent mismatch')
    require(base['config']['model']==MODEL and SETTINGS['model']=='gpt-6.1-terra','model mismatch')
    require(binding['input_limit']==LIMIT and binding['output']==OUTPUT,'limits changed')
    status=load(OLD/'status.json')
    require(status['stage']=='operationally complete' and Decimal(status['reserved'])==0,'old ledger open')
    require(load(OLD/'optimized/judge/progress.json')['semantic_complete'],'judge incomplete')
    require((OLD/'comparison.done').exists(),'unfinished comparison')
    files=[PARENT, OLD/'binding.json', OLD/'status.json',OLD/'optimized/report/report.json',
           ROOT/'run-vcl-sese.ps1', ROOT/'methods/vcl_adapter.py',ROOT/'tokenization.py',
           VCL_ROOT/'utils/file_manager.py',VCL_ROOT/TOOLS/'estrai_semantico.py',VCL_ROOT/TOOLS/'converters.py']
    files+=list((ROOT/'vclUQ').glob('*.py'))+[ROOT/f for f in binding['code']]
    files+=list((ROOT/'deepreadUQ/hard_v2').glob('*.py'))
    contract=(ROOT/'deepreadUQ/hard_v2/pilot.py').read_text(encoding='utf8')
    pinned=(ROOT/'vclUQ/terra.py').read_text(encoding='utf8')
    require(contract[contract.index('contract ='):contract.index('def rows(')].strip()==
            pinned[pinned.index('contract ='):].strip(),'Terra payload drift')
    job=load(next((OLD/'optimized/refinement/jobs').glob('*.json')))
    body=job['items'][0]['body']
    require({k:v for k,v in body.items() if k!='input'}==
        dict(model=MODEL,max_output_tokens=OUTPUT,truncation='disabled',store=False),'generation settings drift')
    require(base['operational_question_batch']==8,'changed verifier packing')
    groups={g:base[g+'_ids'] for g in ('development','comparison')}
    require([len(v) for v in groups.values()]==[6,18] and len(set(sum(groups.values(),[])))==24,'cohort')
    for g,ids in groups.items():
        src=base['dataset'][g]
        require(sha(DATA/('pilot.jsonl' if g=='development' else 'test.jsonl'))==src['split_sha256'],'split drift')
        for record in records(g,ids):
            for d in record['documents']:
                require(sha(DATA/d['path'])==src['documents'][d['path']],'document changed')
    from openai.resources.batches import Batches
    from openai.resources.responses.input_tokens import InputTokens
    from openai.resources.decisions import Decisions
    require(all(callable(method) for method in (Batches.create,Batches.retrieve,InputTokens.count,Decisions.create)), 'installed SDK missing endpoint')
    require(len(load(OLD/'optimized/report/report.json')['queries'])==240,'historical slot count')
    return dict(campaign='vcl-sese-v1',parent=base['plan_sha256'],groups=groups,
                model=MODEL,output=OUTPUT,local_input=LIMIT,arms=list(ARMS),samples=N,replicas=REPS,
                endpoints=dict(primary='normalized fixed Cell F1',secondary='semantic fixed Cell F1',
                               query_error_below=.5,cell_error_below=1,seed=42,paired=10000,uq=1000),
                minimum=MINIMUM,gate=GATE,revision=VCL_REVISION,prompt=VCL_PROMPT_VERSION,
                verifier=base['alignment_config'],threshold=.95,exploratory=True,judge=SETTINGS,
                evaluation=base['evaluation_config'],review=REVIEW,prices=RATES,decisions=PRICES,
                pricing_date=PRICING_DATE,code_and_sources={str(p.relative_to(ROOT)):sha(p) for p in files})

def economics(entries):
    # Scenarios, not upper bounds. Independent of answer content and evaluation labels.
    costs={}
    for scenario,mult,out,extra in [('central',1,2200,14000),('prudent',2,OUTPUT,50000)]:
        row={}
        for phase,n,added in [('sampling',N,0),('refinement',REPS,extra)]:
            counts=[math.ceil((v['input']+added)*(1 if mult==1 else 1.15)) for v in entries]
            reserves=[charge(dict(model=MODEL,max_output_tokens=OUTPUT),input_bound=min(1050000,c+max(32,math.ceil(c/100))))/1e9 for c in counts]
            rate=RATES[MODEL]
            nominal=sum((c*float(rate['input'])*(2 if c>272000 else 1)+out*float(rate['output'])*(1.5 if c>272000 else 1))/1e6 for c in counts)
            row[phase]=dict(requests=n*len(entries),input_tokens=sum(counts)*n,output_tokens=out*n*len(entries),
                usd=n*(nominal if mult==1 else sum(reserves)),estimated_reservation=sum(reserves)*n)
        # Proxy from the preceding local ledgers, deliberately without cache discounts.
        for phase,per_query,unit in [('verification',50,392476300/1178/1e9),
                                     ('association',20,153376900/488/1e9),
                                     ('terra',60,412193100/587/1e9)]:
            count=len(entries)*per_query*mult
            row[phase]=dict(requests=count,usd=count*unit*mult,
                 input_token_proxy=count*(1000 if phase=='terra' else 3200)*mult,
                 output_token_proxy=count*(80 if phase=='terra' else 0),
                 estimated_reservation_each=reservation()/1e9 if phase!='terra' else charge(
                    dict(model=SETTINGS['model'],max_output_tokens=512),input_bound=4000)/1e9)
        row['technical_retry_usd']=(row['terra']['usd']+row['association']['usd']+row['verification']['usd'])*(.05 if mult==1 else .2)
        row['total_usd']=sum(x['usd'] for x in row.values() if isinstance(x,dict))+row['technical_retry_usd']
        row['base_one_each_usd']=row['sampling']['usd']/N
        row['system_one_refinement_usd']=row['sampling']['usd']+row['verification']['usd']+row['refinement']['usd']/REPS
        costs[scenario]=row
    return costs

def prepare():
    plan=sources()
    inventory={}
    for group,ids in plan['groups'].items():
        for rec in records(group,ids):
            q=rec['record_id']
            task,context,body=capture(rec)
            empty,counts=request(task,context,{'rows':[]},{},{})
            path=PREP/'prompts'/q
            freeze(path/'sampling.json',body)
            freeze(path/'refinement-template.json',empty)
            inventory[q]=dict(group=group,context_hash=fingerprint(context),body_hash=fingerprint(body),
                template_hash=fingerprint(empty),input=tokens(body),document=tokens(context),prompt=tokens(body['input'][0]['content']+
                body['input'][1]['content'].replace(context,'')),empty_refinement=counts['total'])
    costs={g:economics([x for x in inventory.values() if g=='all' or x['group']==g])
           for g in ['all',*plan['groups']]}
    forecast=dict(scenarios=dict(central=dict(extra_refinement=14000,output=2200,verification=50,
                  association=20,terra=60,retry_fraction=.05),prudent=dict(extra_refinement=50000,
                  output=OUTPUT,input_multiplier=1.15,comparison_volume_factor=2,unit_cost_factor=2,retry_fraction=.2)),
                  local_contract='Hard V2 500000 local input policy; live provider count required, no truncation',
                  reserved_per_decisions_request=reservation()/1e9,
                  estimates=costs,inventory=inventory,tokenizer='cl100k_base proxy; provider count authoritative',
        recommended_usd=math.ceil(costs['all']['prudent']['total_usd']+reservation()/1e9),
        technical_limits=[q for q,x in inventory.items() if max(x['input'],x['empty_refinement'])>LIMIT],
        uncertain_delivery='retain original reservation, no automatic retry',approved=False)
    plan['preflight']=fingerprint(forecast)
    plan['plan_sha256']=fingerprint(plan)
    freeze(PREP/'plan.json',plan)
    freeze(PREP/'preflight.json',forecast)
    print(plan['plan_sha256'],forecast['technical_limits'],forecast['recommended_usd'],costs['all'])

def verify():
    plan=load(PREP/'plan.json')
    info=load(PREP/'preflight.json')
    require(fingerprint(dict(sources(),preflight=fingerprint(info)))==plan['plan_sha256']==fingerprint(
        {k:v for k,v in plan.items() if k!='plan_sha256'}),'frozen code, cohort or manifest changed')
    for q,x in info['inventory'].items():
        require(fingerprint(load(PREP/'prompts'/q/'sampling.json'))==x['body_hash'],'request drift')
        require(fingerprint(load(PREP/'prompts'/q/'refinement-template.json'))==x['template_hash'],'template drift')
    return plan,info
