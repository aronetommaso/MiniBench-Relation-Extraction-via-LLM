"""Versioned carryover and Terra Batch final evaluation for the existing Decisions pilot."""
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil

from evaluation.common import canonical, digest_bytes, fingerprint
from experiments.persistence import save, atomic, writer_lock
from .artifacts import load
from .main_UQ import ROOT, OUTPUT

DEFAULT = OUTPUT/'decisions-hybrid-preparation-v4'
LIVE = OUTPUT/'decisions-hybrid-live-v4'
ACTIVE = ('verification','refinement','association','judge')
HISTORICAL_TERRA = (OUTPUT/'expanded-refinement-semantic-v1/semantic-judge.sqlite3',
                    OUTPUT/'expanded-refinement-semantic-audit-v2/completion.sqlite3')


def exposure(source):
    """Every actual source ledger exactly once, including nested packing trials."""
    from evaluation.aoe_study.judge import Ledger
    rows=[]
    for path in sorted(source.rglob('comparisons.sqlite3')):
        with Ledger(path,read_only=True) as db:
            spent,held=db.db.execute('SELECT COALESCE(SUM(spent),0),COALESCE(SUM(reserved),0) FROM attempts').fetchone()
            states=[dict(r) for r in db.db.execute('SELECT stage,state,COUNT(*) AS n FROM attempts GROUP BY stage,state')]
        rows.append({'path':str(path.resolve()),'sha256':digest_bytes(path.read_bytes()),
                     'spent_nanodollars':spent,'reserved_nanodollars':held,'states':states})
    return {'ledgers':rows,'spent_usd':str(Decimal(sum(r['spent_nanodollars'] for r in rows))/10**9),
            'reserved_usd':str(Decimal(sum(r['reserved_nanodollars'] for r in rows))/10**9),
            'committed_usd':str(Decimal(sum(r['spent_nanodollars']+r['reserved_nanodollars'] for r in rows))/10**9)}


def evidence(source):
    paths=[source/'validation-report.json',source/'annotations/labels.json',source/'human-reviews.json',
           source/'provider-smoke/completion.json',*[source/p/'results.json' for p in
            ('validation-verifier','validation-judge','validation-packing','validation-tables')],
           OUTPUT/'decisions-gate-diagnosis-v1/analysis.json',OUTPUT/'decisions-adjudication-v1/freeze.json',
           OUTPUT/'decisions-adjudication-v1/comparison.json']
    return {str(p.resolve()):digest_bytes(p.read_bytes()) for p in paths}


def prepare(workspace, source_workspace, source):
    from . import decisions_pilot as d
    from evaluation.aoe_semantic_posthoc.runner import SETTINGS
    source=source.resolve();source_workspace=source_workspace.resolve();workspace=workspace.resolve()
    if source==workspace or source in workspace.parents or workspace in source.parents:
        raise ValueError('hybrid preparation must be separate from historical campaign')
    old=load(source_workspace/'plan.json')
    if fingerprint({k:v for k,v in old.items() if k!='plan_sha256'})!=old['plan_sha256']:
        raise ValueError('historical plan checksum differs')
    binding=load(source_workspace/'preparation-binding.json')
    if binding['plan_sha256']!=old['plan_sha256'] or any(digest_bytes((source_workspace/name).read_bytes())!=sha for name,sha in binding['artifacts'].items()):
        raise ValueError('historical preparation artifacts differ')
    if load(source/'mode.json')['plan_sha256']!=old['plan_sha256']:
        raise ValueError('source execution and source preparation refer to different plans')
    original=load(source/'validation-report.json')
    if original['exploratory_eligible'] is not False or len(load(source/'annotations/labels.json'))!=270:
        raise ValueError('this migration requires the preserved failed validation and 270 annotations')
    inventory=Path(load(source_workspace/'economic-preflight/alignment-preflight.json')['artifact'])/'manifest.json'
    if not inventory.is_absolute():inventory=ROOT/inventory
    plan={**old,'workspace':str(workspace),'code':d.implementation(),
        'correctness_backend':'terra-responses-batch','correctness_settings':SETTINGS,
        'exploratory_profile':{'name':'limited-semantic-evidence','requires_explicit_authorization':True,
            'original_exploratory_eligible':False,'methodology_freeze':False,
            'limitations':['Only two authorized merges have human review','Human verifier Macro F1 0.792 below frozen target',
                'Adjudication is automatic, partly unblinded and selected on disagreements','Partial credits are subjective']},
        'migration_source':str(source),'migration_source_workspace':str(source_workspace),
        'migration_source_plan':old['plan_sha256'],'carryover':exposure(source),'evidence_sha256':evidence(source),
        'disabled_phases':[p for p in d.PHASES if p not in ACTIVE],
        'allowed_phases':list(ACTIVE),'campaign_ceiling_usd':'20',
        'backends':{'verification':'decisions/gpt-6-luna','association':'decisions/gpt-6-luna',
                    'refinement':'responses-batch/gpt-6-luna','judge':'responses-batch/gpt-6.1-terra'},
        'historical_terra_sources':[str(p.resolve()) for p in HISTORICAL_TERRA]}
    plan['verification_inventory_artifact']=str(inventory.resolve())
    plan['verification_inventory_sha256']=digest_bytes(inventory.read_bytes())
    for name in ('deepreadUQ/semantic_alignment.py','deepreadUQ/semantic_uncertainty.py','deepreadUQ/uncertainty.py','deepreadUQ/table_graph.py'):
        if plan['code'][name]!=old['code'][name]:raise ValueError('estimator/alignment changed; historical preflight cannot be reused')
    plan.pop('plan_sha256',None)
    support=[]
    for cohort,ids in (('development',plan['development_ids']),('comparison',plan['comparison_ids'])):
        source_root=d.sources(Path('.'))[cohort]
        for case in ids:
            valid=[];missing=[]
            for t in range(1,6):
                ns=[]
                for n in range(1,6):
                    path=source_root/'instances'/case/'trajectories'/str(t)/f'sample-{n}.json'
                    if path.exists() and load(path)['prediction'] is not None:ns.append(n)
                    else:missing.append({'trajectory':t,'generation':n})
                valid.append(ns)
            support.append({'instance':case,'cohort':cohort,'planned_T':5,'planned_N':5,
                'effective_T':sum(bool(ns) for ns in valid),'effective_N_by_trajectory':[len(ns) for ns in valid],
                'valid_generations_by_trajectory':valid,'unusable':missing,'same_support_for_shannon_and_sese':True})
    if sum(sum(r['effective_N_by_trajectory']) for r in support)!=526:
        raise ValueError('historical valid support differs from frozen 526 samples')
    plan['effective_support_sha256']=fingerprint(support)
    plan['plan_sha256']=fingerprint(plan)
    with writer_lock(workspace):
        for name in binding['artifacts']:
            path=workspace/name
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():shutil.copyfile(source_workspace/name,path)
            if digest_bytes(path.read_bytes())!=binding['artifacts'][name]:raise ValueError('copied artifact differs')
        save(workspace/'plan.json',plan,immutable=True)
        save(workspace/'migration-plan.json',{'source':str(source),'source_plan':old['plan_sha256'],
            'carryover':plan['carryover'],'evidence':plan['evidence_sha256'],'new_plan':plan['plan_sha256']},immutable=True)
        save(workspace/'effective-support.json',support,immutable=True)
        save(workspace/'preparation-binding.json',{'plan_sha256':plan['plan_sha256'],
            'artifacts':{**binding['artifacts'],'effective-support.json':digest_bytes((workspace/'effective-support.json').read_bytes())}},immutable=True)
        write_commands(workspace)
        save(workspace/'preflight.json',preflight(plan,workspace,workspace/'economic-preflight'),immutable=True)
    return plan


def migrate(plan,workspace,root):
    """Copy evidence, refer to paid original receipts, carry all original exposure once."""
    root=root.resolve();source=Path(plan['migration_source'])
    if root==source or source in root.parents or root in source.parents:raise ValueError('use a separate hybrid output')
    if (root/'migration.json').exists():
        current=load(root/'migration.json')
        if current['plan_sha256']!=plan['plan_sha256']:raise ValueError('migration plan differs')
        return current
    check_sources(plan)
    for filename in ('validation-report.json','human-reviews.json','human-reviews-initial.json','human-reviews-additional.json',
                     'human-audit-assignment.json','audit-assignment-binding.json','annotations/labels.json',
                     'provider-smoke/completion.json',*[p+'/results.json' for p in
                     ('validation-verifier','validation-judge','validation-packing','validation-tables')]):
        src=source/filename
        if src.exists():
            dst=root/filename;dst.parent.mkdir(parents=True,exist_ok=True)
            if dst.exists() and dst.read_bytes()!=src.read_bytes():raise ValueError('existing migrated evidence differs')
            if not dst.exists():shutil.copyfile(src,dst)
    reused={}
    if plan.get('correctness_backend')=='terra-responses-batch':
        from evaluation.decisions.client import DecisionCache
        cache=DecisionCache(root/'verification/comparisons.sqlite3',plan['plan_sha256'])
        try:
            reused['decisions_equivalence_receipts']=sum(cache.import_from(p,'sese-equivalence-decisions-v1') for p in
                (source/'validation-verifier/comparisons.sqlite3',source/'provider-smoke/verifier/comparisons.sqlite3'))
        finally:cache.close()
        from evaluation.final_answer_judge import BatchCorrectnessCache,entries,potential,import_compatible
        from . import decisions_pilot as d
        cache=BatchCorrectnessCache(root/'judge/comparisons.sqlite3',plan['plan_sha256'],root/'judge/batch')
        try:
            selected=[s for s in d.final_slots(plan,root)[0] if s['arm']=='DR-UQ']
            contexts=potential(entries(selected,plan['evaluation_config']),cache)
            reused['terra_exact_selected_comparisons']=import_compatible(cache,list(contexts.values()),historical_sources(plan))
        finally:cache.close()
    result={'plan_sha256':plan['plan_sha256'],'source':str(source),'source_plan':plan['migration_source_plan'],
            'carryover':plan['carryover'],'original_validation_unchanged':True,
            'paid_receipts':'Exact compatible receipts imported by original per-comparison key; no second charge',
            'evidence_sha256':plan['evidence_sha256'],'reused_receipts':reused,'provider_calls':0}
    save(root/'migration.json',result,immutable=True)
    return result


def check_sources(plan):
    for path,sha in plan['evidence_sha256'].items():
        if digest_bytes(Path(path).read_bytes())!=sha:raise ValueError('frozen historical evidence changed: '+path)
    for row in plan['carryover']['ledgers']:
        if digest_bytes(Path(row['path']).read_bytes())!=row['sha256']:raise ValueError('source ledger changed; reconcile and prepare a new migration')
    if plan.get('verification_inventory_artifact'):
        path=Path(plan['verification_inventory_artifact'])
        if digest_bytes(path.read_bytes())!=plan['verification_inventory_sha256']:raise ValueError('historical inventory changed')
        binding=load(path)
        refs={r['path']:r['sha256'] for result in binding['results'].values() for r in result['original_graph_references']}
        if any(digest_bytes(Path(path).read_bytes())!=sha for path,sha in refs.items()):raise ValueError('historical graph changed')


def authorize_exploration(plan,root,explicit):
    if not explicit:raise ValueError('limited-evidence pilot requires --authorize-limited-evidence and frozen plan approval')
    if not (root/'migration.json').exists():raise ValueError('run the offline migrate command first')
    if load(root/'migration.json')['plan_sha256']!=plan['plan_sha256']:raise ValueError('migration binding differs')
    check_sources(plan)
    if Decimal(plan['carryover']['reserved_usd'])>0 or any(s['state'] in {'dispatch_intent','delivery_unknown','provider_mismatch'}
            for row in plan['carryover']['ledgers'] for s in row['states']):
        raise ValueError('prior campaign has unresolved deliveries/reservations; preserved, not released')
    source=Path(plan['migration_source']);original=load(source/'validation-report.json')
    technical=('annotations_complete','exact_blind_assignment','no_audited_false_merge','no_critical_human_errors','frozen_blind_assignment')
    if not all(original['preliminary_checks'].get(k,False) for k in technical) or original['verifier_coverage']!=1:
        raise ValueError('historical acquisition or blind assignment is technically incomplete')
    if not load(source/'provider-smoke/completion.json').get('complete') or not load(source/'validation-packing/results.json').get('eligible'):
        raise ValueError('existing provider/packing technical checks are incomplete')
    return {'profile':'limited-semantic-evidence','plan_sha256':plan['plan_sha256'],'explicitly_authorized':True,
            'original_exploratory_eligible':False,'original_validation_sha256':plan['evidence_sha256'][str((source/'validation-report.json').resolve())],
            'definitive_validated':False,'methodology_freeze':False,'limitations':plan['exploratory_profile']['limitations']}


def historical_sources(plan):
    return [Path(p) for p in plan['historical_terra_sources']]


def terra_judge(plan,root,budget):
    from . import decisions_pilot as d
    from evaluation.final_answer_judge import BatchCorrectnessCache, entries, potential, requests_for, import_compatible
    from evaluation.aoe_semantic_posthoc.protocol import accepted
    from experiments.batch_api import SDKTransport
    from evaluation.aoe_semantic_posthoc.runner import SETTINGS
    if SETTINGS!=plan['correctness_settings']:raise ValueError('frozen Terra model/parameters changed')
    d.require_refinement(plan,root)
    slots,paths=d.final_slots(plan,root)
    if len(slots)!=240:raise ValueError('all 240 declared final answers are required')
    evaluated_entries=entries(slots,plan['evaluation_config'])
    folder=root/'judge';client=d.sdk_client(plan['correctness_settings']['model'])
    cache=BatchCorrectnessCache(folder/'comparisons.sqlite3',plan['plan_sha256'],folder/'batch',transport=SDKTransport(client))
    try:
        cache.authorize(budget)
        imported=import_compatible(cache,list(potential(evaluated_entries,cache).values()),historical_sources(plan))
        for _ in range(4):
            wanted=requests_for(evaluated_entries,cache)
            pending=[c for c in wanted.values() if cache.get(c) is None]
            if not pending:break
            cache.compare_all(pending,batch_size=1)
            if cache.progress(pending)['pending_or_unknown_billing']:break
        wanted=requests_for(evaluated_entries,cache)
        scored={slot['slot']:accepted(table,cache.get,slot['slot']) for slot,table,*_ in evaluated_entries}
        progress=cache.progress(list(wanted.values()))
        progress.update(final_targets=240,scored_targets=sum(v['status']=='scored' for v in scored.values()),
                        exact_compatible_imports_this_run=imported,backend='responses-batch',model=cache.settings['model'])
        save(folder/'progress.json',progress)
        save(folder/'final-evaluations.json',{'backend':'terra-responses-batch','model':cache.settings['model'],
            'plan_sha256':plan['plan_sha256'],'tables':scored,
            'source_predictions':{p:digest_bytes(Path(p).read_bytes()) for p in paths.values()}})
        return progress
    finally:cache.close();client.close()


def decision_estimate(specs):
    from evaluation.decisions.protocol import payload
    groups=defaultdict(list)
    for s in {s['question_id']:s for s in specs}.values():
        shared={k:s['context'].get(k) for k in ('query','schema','column','task')}
        groups[fingerprint([s['namespace'],s['purpose'],shared])].append(s)
    blocks=[]
    for group in groups.values():
        block=[]
        for spec in group:
            if block and (len(block)==8 or len(canonical(payload(block+[spec])))>28000):blocks.append(block);block=[]
            block.append(spec)
        if block:blocks.append(block)
    tokens=sum((len(canonical(payload(b)))+3)//4 for b in blocks)
    return {'questions':sum(map(len,blocks)),'requests_estimate':len(blocks),'character_input_tokens_estimate':tokens,
            'uncached_usd':str(Decimal(tokens)*Decimal('.10')/10**6),'cache_write_scenario_usd':str(Decimal(tokens)*Decimal('.125')/10**6)}


def import_current_batch(cache,contexts,root):
    """Read exact completed Terra Batch receipts for a resume preflight, without counting/dispatch."""
    from evaluation.aoe_study.judge import Ledger
    from evaluation.final_answer_judge import validate
    from experiments.batch_api import output_text
    path=root/'judge/comparisons.sqlite3';batch=root/'judge/batch/comparisons.sqlite3'
    if not path.exists() or not batch.exists():return 0
    imported=0
    with Ledger(path,read_only=True) as db, Ledger(batch,read_only=True) as receipts:
        for context in contexts:
            if cache.get(context) is not None:continue
            row=db.db.execute('SELECT * FROM comparisons WHERE key=? AND state=?',(cache.key(context),'completed')).fetchone()
            if row is None:continue
            provenance=load_blob(row['provenance'])
            slot=provenance.get('response_batch_slot')
            if not slot:continue
            raw=receipts.get(slot,'response-batch')
            if raw is None or raw['state']!='completed' or load_blob(raw['request'])!=cache.payload([context]):continue
            receipt=load_blob(raw['receipt'])
            if receipt.get('status')!='completed' or receipt.get('model')!=cache.settings['model']:continue
            try:decision=validate(load_blob(output_text(receipt)),context)
            except (ValueError,TypeError,KeyError,ArithmeticError):continue
            if decision!=load_blob(row['decision']):raise ValueError('existing Terra verdict differs from Batch receipt')
            cache.import_verdict(context,decision,{'source':str(path),'source_key':row['key'],'receipt_sha256':fingerprint(receipt)})
            imported+=1
    return imported


def load_blob(value):
    return json.loads(value)


def preflight(plan,workspace,root):
    from . import decisions_pilot as d
    from evaluation.decisions.client import DecisionCache
    from evaluation.decisions.protocol import question
    from evaluation.final_answer_judge import BatchCorrectnessCache, entries, potential, import_compatible, requests_for
    from evaluation.aoe_semantic_posthoc.protocol import request
    from evaluation.aoe_semantic_posthoc.runner import SETTINGS
    from experiments.batch_api import charge
    if SETTINGS!=plan['correctness_settings']:raise ValueError('frozen Terra model/parameters changed')
    source=Path(plan['migration_source'])
    # Reuse the frozen historical candidate dictionary, not the failed correctness results.
    inventory_path=Path(plan['verification_inventory_artifact'])
    if digest_bytes(inventory_path.read_bytes())!=plan['verification_inventory_sha256']:
        raise ValueError('frozen historical comparison inventory changed')
    binding=load(inventory_path)
    refs={r['path']:r['sha256'] for result in binding['results'].values() for r in result['original_graph_references']}
    if len(refs)!=526 or any(digest_bytes(Path(path).read_bytes())!=sha for path,sha in refs.items()):
        raise ValueError('historical graph support changed')
    specs=[question(c,c['kind']) for c in binding['requests'].values()]
    with TemporaryDirectory() as temporary:
        cache=DecisionCache(Path(temporary)/'verifier.sqlite3',plan['plan_sha256'])
        try:
            for path in (source/'validation-verifier/comparisons.sqlite3',source/'provider-smoke/verifier/comparisons.sqlite3',root/'verification/comparisons.sqlite3'):
                cache.import_from(path,'sese-equivalence-decisions-v1')
            pending=[s for s in specs if cache.get(s) is None]
            verifier={'potential_unique_questions':len(specs),'exact_cache_hits':len(specs)-len(pending),
                'potential_missing_questions':len(pending),'transport':decision_estimate(pending),
                'scope':'Initial historical candidate and LOGO/LOTO dictionary. Conditional record/cell scopes can change after verification.'}
        finally:cache.close()
    slots,_=d.final_slots(plan,root)
    selected=[s for s in slots if s['arm']=='DR-UQ']
    with TemporaryDirectory() as temporary:
        p=Path(temporary)
        cache=BatchCorrectnessCache(p/'verdicts.sqlite3',plan['plan_sha256'],p/'batch')
        try:
            e=entries(selected,plan['evaluation_config']);contexts=potential(e,cache)
            imported=import_compatible(cache,list(contexts.values()),historical_sources(plan))
            pending=[c for c in contexts.values() if cache.get(c) is None]
            eligible=[c for c in pending if max(1,(len(canonical(request(c,cache.settings)))+3)//4)<=cache.settings['max_input_tokens']]
            price=lambda c,out: (Decimal((len(canonical(request(c,cache.settings)))+3)//4)*Decimal('1.25')+Decimal(out)*Decimal('2.5'))/10**6
            selected_full=sum((price(c,512) for c in eligible),Decimal(0))
            all_context_full=sum((price(c,512) for c in contexts.values()),Decimal(0))
            selected_actual=requests_for(e,cache)
            terra={'model':cache.settings['model'],'reasoning_effort':cache.settings['reasoning_effort'],
                'max_output_tokens':cache.settings['max_output_tokens'],'max_input_tokens':cache.settings['max_input_tokens'],
                'selected_targets':24,'selected_potential_unique_comparisons':len(contexts),'selected_exact_cache_hits':imported,
                'selected_new_potential_comparisons':len(pending),'selected_current_conditional_requests':len(selected_actual),
                'selected_current_missing_requests':sum(cache.get(c) is None for c in selected_actual.values()),
                'selected_offline_estimate_input_limit':len(pending)-len(eligible),
                'selected_missing_full_output_write_scenario_usd':str(selected_full),
                'future_refinement_comparison_proxy':9*len(contexts),
                'future_refinement_full_output_write_proxy_usd':str(9*all_context_full),
                'cache_sources':[str(p) for p in historical_sources(plan)],
                'compatibility':'Exact original single-comparison request, model, parameters, schema, context and validated receipt; no Decisions substitution',
                'limitation':'Future 216 tables do not exist; proxy scales selected potential comparisons by nine, before cross-arm deduplication. Character estimates are not provider counts. Larger/different tables can exceed the proxy.'}
            if len(slots)==240:
                realized=potential(entries(slots,plan['evaluation_config']),cache)
                import_compatible(cache,list(realized.values()),historical_sources(plan))
                import_current_batch(cache,list(realized.values()),root)
                unresolved=[c for c in realized.values() if cache.get(c) is None]
                admitted=[c for c in unresolved if (len(canonical(request(c,cache.settings)))+3)//4<=cache.settings['max_input_tokens']]
                terra['realized_final_targets']=240
                terra['realized_unique_comparisons']=len(realized)
                terra['realized_exact_cache_hits']=len(realized)-len(unresolved)
                terra['realized_new_potential_comparisons']=len(unresolved)
                terra['realized_input_limit_character_estimates']=len(unresolved)-len(admitted)
                terra['realized_missing_full_output_write_scenario_usd']=str(sum((price(c,512) for c in admitted),Decimal(0)))
                terra['limitation']='Realized conditional candidate inventory, cache-aware. Provider token counts and subsequent row matching determine admitted requests.'
        finally:cache.close()
    verification_cost=Decimal(verifier['transport']['cache_write_scenario_usd'])
    association_cost=verification_cost
    if (root/'verification/progress.json').exists() and load(root/'verification/progress.json')['complete']:verification_cost=Decimal(0)
    association_inventory=None
    if len(slots)==240 and (root/'active-alignment.json').exists():
        from . import sese_pilot as core
        binding=core.active_alignment(plan,root)
        decisions=load(root/'association/decisions.json') if (root/'association/decisions.json').exists() else {}
        requested,_=core.association_requests(binding,slots,decisions)
        specs=[question(c,c['kind'],namespace='sese-target-association-decisions-v1') for c in requested.values()]
        with TemporaryDirectory() as temporary:
            cache=DecisionCache(Path(temporary)/'association.sqlite3',plan['plan_sha256'])
            try:
                cache.import_from(root/'association/comparisons.sqlite3','sese-target-association-decisions-v1')
                pending=[s for s in specs if cache.get(s) is None]
                association_inventory={'potential_questions':len(specs),'exact_cache_hits':len(specs)-len(pending),'transport':decision_estimate(pending)}
                association_cost=Decimal(association_inventory['transport']['cache_write_scenario_usd'])
            finally:cache.close()
    refine_oper=Decimal('1.252368');refine_full=Decimal('2.062368')
    remaining=max(0,216-len(list((root/'refinement').glob('*/instances/*/sample-[1-3].json'))))
    refine_oper*=Decimal(remaining)/216;refine_full*=Decimal(remaining)/216
    terra_full=selected_full+9*all_context_full
    if 'realized_missing_full_output_write_scenario_usd' in terra:terra_full=Decimal(terra['realized_missing_full_output_write_scenario_usd'])
    residual=verification_cost+association_cost+refine_oper+terra_full
    prudent=2*(verification_cost+association_cost+refine_full+terra_full)
    current=d.status(root)
    carry=Decimal(plan['carryover']['committed_usd'])+sum((d.phase_cost(root,phase) for phase in ACTIVE),Decimal(0))
    terra_hold=25*Decimal(charge({'model':SETTINGS['model'],'max_output_tokens':SETTINGS['max_output_tokens']},
        input_bound=SETTINGS['max_input_tokens']+max(32,(SETTINGS['max_input_tokens']+99)//100)))/10**9
    headroom=max(Decimal('.2625'),terra_hold)
    result={'profile':'limited-semantic-evidence','plan_sha256':plan['plan_sha256'],'carryover':plan['carryover'],
        'original_validation':{'exploratory_eligible':False,'unchanged':True,'definitive_validated':False},
        'disabled_costs_usd':'0','new_annotations':0,'new_policy_calls':0,'new_nested_generations':0,
        'historical_nested_slots':600,'usable_samples':526,'unusable_samples':74,'refinement_slots':216,'final_targets':240,
        'verification':{**verifier,'reuse':'Source Decisions receipts imported by exact per-question key before dispatch; upper inventory shown before additional cache savings'},
        'association':{'conditional_proxy_full_write_usd':str(association_cost),'realized_inventory':association_inventory,'status':'exact inventory after refinement'},
        'refinement':{'logical_generations':216,'attempts_upper':432,'batch_input_60000_full_output_usd':str(refine_oper),
                      'batch_input_120000_full_output_usd':str(refine_full),'remaining_logical_slots':remaining},
        'terra_batch':terra,'global':{'spent_carryover_usd':plan['carryover']['spent_usd'],
            'retained_carryover_usd':plan['carryover']['reserved_usd'],'residual_operational_proxy_usd':str(residual),
            'current_committed_including_carryover_usd':str(carry),
            'pending_estimate_note':'Between completed stages this is a residual forecast. During a pending Batch, remaining-slot forecasts may overlap retained reservations; ceilings always use the ledger, not this forecast.',
            'residual_prudent_proxy_usd':str(prudent),'cumulative_operational_proxy_usd':str(carry+residual),
            'cumulative_prudent_proxy_usd':str(carry+prudent),'serial_admission_headroom_usd':str(headroom),
            'terra_batch_25_admission_headroom_usd':str(terra_hold),
            'prudent_plus_headroom_usd':str(carry+prudent+headroom),'campaign_ceiling_usd':'20',
            'guaranteed_under_ceiling':False,'provider_balance_checked':False},
        'live_contract':'Terra annotation Batch is proven in source campaign. Historical correctness prompt through Batch has only offline regression coverage, not live proof. No synchronous fallback.',
        'optional_live_check':'First new missing original Terra comparison may be submitted alone with Batch maximum=1 in a separately frozen configuration; do not generate a synthetic new benchmark. No live check has been executed.'}
    save(root/'preflight.json',result)
    return result


def write_commands(workspace):
    script=r'''param(
 [Parameter(Mandatory=$true)][ValidateSet('verification','refinement','association','judge')][string]$Phase,
 [Parameter(Mandatory=$true)][string]$Ceiling,
 [string]$Campaign='20', [switch]$Resume
)
$py='.\.venv\Scripts\python.exe'
$prep='results/phase2_aoe/decisions-hybrid-preparation-v4'
$out='results/phase2_aoe/decisions-hybrid-live-v4'
$hash=(Get-Content "$prep/plan.json" -Raw|ConvertFrom-Json).plan_sha256
$verb=if($Resume){'resume'}else{'run'}
& $py -B -m deepreadUQ.main_UQ decisions $verb --phase $Phase --live `
 --workspace $prep --output-root $out --approve-plan $hash `
 --authorize-limited-evidence --max-cost-usd $Ceiling --campaign-max-cost-usd $Campaign
if($LASTEXITCODE -ne 0){throw "Phase $Phase stopped; preserve artifacts and inspect the diagnostic."}
'''
    atomic(workspace/'launch-phase.ps1',script.replace('results/phase2_aoe/decisions-hybrid-preparation-v4',workspace.as_posix()).encode('utf-8-sig'))
