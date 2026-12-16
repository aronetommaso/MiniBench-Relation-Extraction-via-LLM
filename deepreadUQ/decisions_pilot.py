"""Offline preparation and explicitly authorized Decisions/BMS-3 campaign stages."""

import argparse
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
import json

from evaluation.common import canonical, fingerprint, digest_bytes, strict_json
from experiments.persistence import save, atomic, writer_lock
from experiments.accounting import amount, CampaignStop, pricing_table
from . import sese_pilot as core
from .artifacts import load
from .main_UQ import ROOT, OUTPUT, configuration, select, data_contract, freeze_holdout
from .campaign import committed
from .sampling import graph_path, save_sample, synthetic_table, get_client, response_status
from .reliability import selection

VERSION = "aoe-decisions-bms3-v2"
DEFAULT = OUTPUT / "decisions-bms3-preparation-v8"
LIVE = OUTPUT / "decisions-bms3-live-v5"
PHASES = ("provider-smoke", "annotations", "validation-verifier", "validation-judge", "validation-packing", "validation-tables",
          "bms1-development", "bms3-development", "bms3-comparison", "development-comparison", "nested-finalization", "verification",
          "association", "refinement", "judge", "deepread-benchmark")
REALTIME = {"bms1-development": ("DR-UQ", "pilot", "development_ids"),
            "bms3-development": ("BMS-3", "pilot", "development_ids"),
            "bms3-comparison": ("BMS-3", "test", "comparison_ids")}


def implementation():
    paths = [*sorted((ROOT / "deepreadUQ").glob("*.py")), *sorted((ROOT / "evaluation").rglob("*.py")),
             *sorted((ROOT / "experiments").glob("*.py")), ROOT / "llm.py", ROOT / "prompts.py",
             ROOT / "benchmark.py", ROOT / "methods/deepread_adapter.py", ROOT / "embeddings.py", ROOT/"aoe_sampling.py"]
    return {p.relative_to(ROOT).as_posix(): digest_bytes(p.read_bytes()) for p in paths}


def prepare(workspace):
    from evaluation.decisions.protocol import PROMPTS
    from evaluation.decisions.client import PRICES
    from evaluation.decisions.validation import build_equivalence_pack, historical_judge_pack, audit_template, PRELIMINARY, DEFINITIVE
    previous = load(OUTPUT / "expanded-refinement-ready-v1/manifest.json")
    config = {**configuration(None, "DR-UQ"), **previous["nested_config"], "condition": "BMS-3", "runtime_protocol": "reliability-v1",
              "max_actions_per_block": 3, "concurrency": 5, "adaptive_stop": False,
              "max_policy_output_tokens": 4096, "max_final_output_tokens": 8192,
              "pricing": "configs/pricing_openai_decisions_20261213.json"}
    plan = {"version": VERSION, "config": config, "alignment_config": core.ALIGNMENT_CONFIG,
        "development_ids": previous["development_ids"], "comparison_ids": previous["new_ids"],
        "evaluation_config": previous["evaluator"], "pricing": load(ROOT / config["pricing"]), "code": implementation(),
        "workspace": str(workspace.resolve()), "backend": "decisions", "responses_backend_available": True,
        "historical_nested_reuse": True,
        "historical_archive_inventory": load(OUTPUT/'hard-sese-preparation-v5/preflight.json')['nested'],
        "disabled_phases": ["bms1-development", "bms3-development", "bms3-comparison", "development-comparison", "nested-finalization", "deepread-benchmark"],
        "cohort_note": "18 comparison instances were previously inspected; not a new held-out test set",
        "threshold": .95, "bootstrap_replicates": 1000, "seed": 42, "refinement_replicates": 3,
        "preliminary": PRELIMINARY, "definitive": DEFINITIVE, "decisions_pricing": PRICES,
        "generative_batch_pricing_date": "2026-12-13", "operational_question_batch": 8, "generative_batch_requests": 25,
        "consumption_target_usd": "20", "budget_authorized": False,
        "validation_revision":{"blind_assignment":"48 fixed cases, seed42, before any Luna outputs including smoke",
            "packing":"argmax and merge agreement >=.99; zero available-reference false merges; threshold .95",
            "tables":"separate row and cell gates at the previously agreed thresholds",
            "critical_human_errors":0,"definitive_interval":"Wilson diagnostic plus query-cluster bootstrap",
            "smoke":"one existing Terra annotation and two existing Decisions questions outside the blind assignment; separate authorization"},
        "control_reuse": {"path": None, "reason": "Available BMS-1 development archive is legacy/4096, not reliability-v1/8192."},
        "deepread": {"condition": "DR-BASE", "retriever": "vector", "retrieval_top_k": 2, "max_policy_calls": 10,
            "max_input_tokens": 120000, "max_policy_input_tokens": 250000, "max_output_tokens": 16384,
            "max_embedding_tokens": 150000, "max_embedding_attempts": 64, "base_match_action_budget": False},
        "counts": {"historical_nested_slots": 600, "historical_unusable_samples": 74, "refinement_slots": 216,
                   "main_final_targets": 240, "control_final_targets": 0, "nested_gold_judgments": 0},
        "dataset": {cohort: data_contract(split, select(split, ids)) for cohort, split, ids in
            (("development", "pilot", previous["development_ids"]), ("comparison", "test", previous["new_ids"]))}}
    plan["plan_sha256"] = fingerprint(plan)
    with writer_lock(workspace):
        save(workspace / "plan.json", plan, immutable=True)
        save(workspace / "bms3.json", config, immutable=True)
        one = {**config, "condition": "DR-UQ", "max_actions_per_block": 1}
        save(workspace / "bms1.json", one, immutable=True)
        native = {**config, **plan["deepread"], "runtime_protocol": "legacy", "trajectories": 1, "generations": 1,
                  "concurrency": 1, "max_policy_output_tokens": 16384, "max_final_output_tokens": 16384}
        native.pop("max_policy_output_tokens")
        native.pop("max_final_output_tokens")
        save(workspace / "deepread.json", native, immutable=True)
        save(workspace / "freeze.json", freeze_holdout(config, plan["development_ids"]), immutable=True)
        save(workspace / "deepread-freeze.json", freeze_holdout(configuration(workspace / "deepread.json", "DR-BASE"), plan["development_ids"]), immutable=True)
        save(workspace / "prompts.json", PROMPTS, immutable=True)
        # Calibration uses sampled predictions only, never correctness labels.
        cache_root = workspace / "development-alignment"
        binding = core.align(plan, cache_root, historical=True, development_only=True)
        records = select("pilot", plan["development_ids"])
        pack = build_equivalence_pack(plan, binding, records)
        judge = historical_judge_pack(OUTPUT, records)
        save(workspace / "equivalence-pack.json", pack, immutable=True)
        save(workspace / "judge-pack.json", judge, immutable=True)
        save(workspace / "human-audit-template.json", audit_template(pack, judge), immutable=True)
        excluded={r["case_id"] for r in audit_template(pack,judge)}
        candidate=min((c for c in pack["cases"] if c["case_id"] not in excluded and c["partition"]=="calibration" and c["kind"]=="entity"),key=lambda c:c["case_id"])
        example=min((c for c in judge["cases"] if c["case_id"] not in excluded and c["path"]=="text"),key=lambda c:c["case_id"])
        save(workspace/"smoke.json",{"annotation_case":candidate["case_id"],"verifier_case":candidate["case_id"],"judge_case":example["case_id"],
            "outside_blind_assignment":True,"annotation_logical_requests":1,"decisions_questions":2,"maximum_known_response_attempts":2},immutable=True)
        save(workspace / "extended-human-audit-template.json", audit_template(pack, judge, full=True), immutable=True)
        save(workspace / "instances.json", [{"instance": r["record_id"], "cohort": cohort, "task": r["task"]}
            for cohort, split, ids in (("development", "pilot", plan["development_ids"]), ("comparison", "test", plan["comparison_ids"]))
            for r in select(split, ids)], immutable=True)
        write_docs(workspace, plan)
        save(workspace/"preparation-binding.json",{"plan_sha256":plan["plan_sha256"],"artifacts":{
            name:digest_bytes((workspace/name).read_bytes()) for name in ("bms1.json","bms3.json","deepread.json","freeze.json",
                "deepread-freeze.json","prompts.json","equivalence-pack.json","judge-pack.json","human-audit-template.json","extended-human-audit-template.json","instances.json","smoke.json")}},immutable=True)
        economics=preflight(plan,workspace,workspace/"economic-preflight")
        save(workspace/"preflight.json",economics,immutable=True)
        md=(workspace/"report.md").read_text(encoding="utf-8")
        md+="\n## Frozen offline cost scenarios\n\n"
        md+=f"Operational scenario: USD {Decimal(economics['global']['operational_scenario_usd']):.2f}; cautious scenario: USD {Decimal(economics['global']['cautious_scenario_usd']):.2f}. Neither is a maximum or an approved ceiling.\n\n"
        md+="The cautious scenario can exceed the 20 USD consumption goal. Recompute artifact-dependent inventories and approve each stage explicitly; do not reduce T, N or the 24 queries silently.\n\n"
        md+=f"Reference packs: 270 equivalence cases ({dict(Counter(c['provenance'] for c in pack['cases']))}); {len(judge['cases'])} correctness cases ({dict(Counter(c['path'] for c in judge['cases']))}). Controlled comparisons are explicitly synthetic. Initial human audit: 48 cases.\n"
        atomic(workspace/"report.md",md.encode())
    return plan


def verify(workspace):
    p = load(workspace / "plan.json")
    if fingerprint({k: v for k, v in p.items() if k != "plan_sha256"}) != p["plan_sha256"] or p["code"] != implementation():
        raise ValueError("frozen Decisions implementation or plan changed; prepare a new workspace")
    if p["workspace"] != str(workspace.resolve()):
        raise ValueError("workspace binding differs")
    binding=load(workspace/"preparation-binding.json")
    if binding["plan_sha256"]!=p["plan_sha256"] or any(digest_bytes((workspace/name).read_bytes())!=digest for name,digest in binding["artifacts"].items()):
        raise ValueError("frozen preparation artifact changed")
    if load(ROOT/p["config"]["pricing"])!=p["pricing"]:
        raise ValueError("frozen provider pricing changed")
    for cohort, split, key in (("development", "pilot", "development_ids"), ("comparison", "test", "comparison_ids")):
        if data_contract(split, select(split, p[key])) != p["dataset"][cohort]:
            raise ValueError("frozen dataset changed")
    return p


def phase_cost(root, phase):
    direct = core.sql_commitment(root / phase / "comparisons.sqlite3")
    extra = sum((core.sql_commitment(p) for p in (root / phase).glob("*/comparisons.sqlite3")), Decimal(0))
    realtime = committed(root / phase) if phase in REALTIME or phase == "deepread-benchmark" else Decimal(0)
    if phase == "deepread-benchmark":
        realtime = sum((committed(root / phase / c) for c in ("development", "comparison")), Decimal(0))
    return direct + extra + realtime


def status(root):
    costs = {phase: str(phase_cost(root, phase)) for phase in PHASES}
    migration=load(root/'migration.json') if (root/'migration.json').exists() else None
    if migration:
        costs['previous_campaign_carryover']=migration['carryover']['committed_usd']
    from evaluation.aoe_study.judge import Ledger as JudgeLedger
    attempts={}
    for phase in PHASES:
        rows=[]
        for path in [root/phase/"comparisons.sqlite3",*sorted((root/phase).glob("*/comparisons.sqlite3"))]:
            if not path.exists():continue
            with JudgeLedger(path,read_only=True) as db:
                rows.extend(dict(r) for r in db.db.execute("SELECT stage,state,COUNT(*) AS count,SUM(spent) AS spent,SUM(reserved) AS reserved FROM attempts GROUP BY stage,state"))
        if rows:attempts[phase]=rows
    return {"commitments_usd": costs, "total_committed_usd": str(sum(map(Decimal, costs.values()))),
        "semantic_phase_status":{phase:({k:v for k,v in load(root/phase/"progress.json").items() if k in {"complete","states","planned","automatically_retryable"}}
            if (root/phase/"progress.json").exists() else {"complete":False,"status":"not_started"}) for phase in ("verification","association")},
        "attempts_nanodollars":attempts,
        "batch_jobs":{phase:dict(Counter(load(p)["state"] for p in (root/phase/"jobs").glob("*.json"))) for phase in ("annotations","nested-finalization","refinement")},
        "terra_judge_batch_jobs":dict(Counter(load(p)['state'] for p in (root/'judge/batch/jobs').glob('*.json'))),
        "terra_judge_progress":load(root/'judge/progress.json') if (root/'judge/progress.json').exists() else None,
        "unknown_reservations_preserved": True,
        "exploration_traces": len(list(root.glob("bms*/instances/*/trajectories/*/trace.json"))),
        "nested_samples": len([p for p in root.glob("bms*/instances/*/trajectories/*/sample-*.json") if ".graph." not in p.name]),
        "refinement_samples": len(list((root / "refinement").glob("*/instances/*/sample-*.json"))),
        "validation": load(root / "validation-report.json") if (root / "validation-report.json").exists() else None,
        "migration":migration,
        "exploratory_authorization":load(root/'exploratory-authorization.json') if (root/'exploratory-authorization.json').exists() else None}


@contextmanager
def authorize(root, plan, args):
    if args.approve_plan != plan["plan_sha256"]:
        raise ValueError("live phase requires explicit frozen plan approval")
    total, scope = amount(args.campaign_max_cost_usd or "0"), amount(args.max_cost_usd or "0")
    if plan.get('correctness_backend')=='terra-responses-batch' and total>Decimal(plan['campaign_ceiling_usd']):
        raise ValueError('hybrid cumulative campaign ceiling cannot exceed the frozen USD 20 limit')
    if not total or not scope:
        raise ValueError("positive phase and campaign cumulative ceilings are mandatory")
    with writer_lock(root / ".campaign"):
        save(root / ".campaign/binding.json", {"plan": plan["plan_sha256"], "version": VERSION}, immutable=True)
        grants = sorted((root / ".campaign/grants").glob("*.json"))
        previous = None
        for path in grants:
            grant = load(path)
            if grant["previous"] != previous or fingerprint({k:v for k,v in grant.items() if k != "sha256"}) != grant["sha256"]:
                raise ValueError("campaign grant history changed")
            if total < Decimal(grant["campaign"]) or grant["phase"] == args.phase and scope < Decimal(grant["ceiling"]):
                raise ValueError("cumulative authorizations cannot decrease")
            previous = grant["sha256"]
        carryover=Decimal(load(root/'migration.json')['carryover']['committed_usd']) if (root/'migration.json').exists() else Decimal(0)
        other = carryover + sum((phase_cost(root, phase) for phase in PHASES if phase != args.phase), Decimal(0))
        if other + phase_cost(root, args.phase) > total or phase_cost(root, args.phase) > scope:
            raise ValueError("ceiling below spent and retained reservations")
        grant = {"plan": plan["plan_sha256"], "previous": previous, "phase": args.phase,
                 "ceiling": str(scope), "campaign": str(total)}
        grant["sha256"] = fingerprint(grant)
        save(root / ".campaign/grants" / f"{len(grants)+1:04d}.json", grant, immutable=True)
        yield str(min(scope, total-other))


def sdk_client(model):
    from openai import OpenAI
    from llm import live_settings, API_URLS
    _, key = live_settings(ROOT / ".env", model_override=model, provider="openai")
    if not key:
        raise ValueError("credentials missing")
    return OpenAI(api_key=key, base_url=API_URLS["openai"], max_retries=0, timeout=120)


def freeze_blind_assignment(plan,workspace,root):
    expected=load(workspace/"human-audit-template.json")
    if len(expected)!=48 or len({r["case_id"] for r in expected})!=48:
        raise ValueError("invalid frozen blind assignment")
    binding=root/"audit-assignment-binding.json"
    if not binding.exists():
        from evaluation.aoe_study.judge import Ledger as JudgeLedger
        for path in [*root.glob("*/comparisons.sqlite3"),*root.glob("*/*/comparisons.sqlite3")]:
            with JudgeLedger(path,read_only=True) as db:
                if db.db.execute("SELECT 1 FROM attempts WHERE stage='decisions' LIMIT 1").fetchone():
                    raise ValueError("cannot freeze the blind audit retroactively after Luna dispatch")
                if db.db.execute("SELECT 1 FROM sqlite_master WHERE name='decision_answers'").fetchone() and db.db.execute("SELECT 1 FROM decision_answers LIMIT 1").fetchone():
                    raise ValueError("cannot freeze the blind audit after importing Luna outputs")
    save(root/"human-audit-assignment.json",expected,immutable=True)
    save(binding,{"plan_sha256":plan["plan_sha256"],"assignment_sha256":fingerprint(expected),"luna_dispatches_at_freeze":0,
        "selection":"fixed at preparation, before any Luna outputs including provider smoke"},immutable=True)
    return expected


def require_smoke(plan,root):
    path=root/"provider-smoke/completion.json"
    if not path.exists():raise ValueError("complete the separately authorized provider-smoke before the 270 annotations")
    result=load(path)
    if not result.get("complete") or not result.get("live") or result.get("plan_sha256")!=plan["plan_sha256"]:
        raise ValueError("provider smoke is not a completed live contract check for this plan")


def provider_smoke(plan,workspace,root,budget,*,live):
    """One existing Terra Batch annotation and two existing Decisions questions."""
    from evaluation.decisions.adapters import annotation_request
    from evaluation.decisions.protocol import question
    from evaluation.decisions.client import DecisionCache,OpenAITransport
    from experiments.batch_api import output_text
    assignment=freeze_blind_assignment(plan,workspace,root)
    spec=load(workspace/"smoke.json")
    if {spec[k] for k in ("annotation_case","verifier_case","judge_case")} & {r["case_id"] for r in assignment}:
        raise ValueError("provider smoke must not expose a blind human audit case")
    eq={c["case_id"]:c for c in load(workspace/"equivalence-pack.json")["cases"]}
    jp={c["case_id"]:c for c in load(workspace/"judge-pack.json")["cases"]}
    item={"slot":spec["annotation_case"],"body":annotation_request(eq[spec["annotation_case"]]["context"])}
    def valid(key,receipt):
        try:
            value=strict_json(output_text(receipt))
            return (receipt.get("status")=="completed" and set(value)=={"label","rationale"} and value["label"] in {"equivalent","related","distinct"}
                and isinstance(value["rationale"],str) and len(value["rationale"])<=160)
        except (ValueError,TypeError):return False
    def remaining(current):
        if not live:return None
        other=sum((core.sql_commitment(root/"provider-smoke"/name/"comparisons.sqlite3")
            for name in ("responses","verifier","judge") if name!=current),Decimal(0))
        return str(Decimal(budget)-other)
    result=batch_run(plan,root,"provider-smoke/responses",[item],remaining("responses"),live,
        lambda key,body:json.dumps({"label":"related","rationale":"Offline contract fixture."}),valid)
    receipt=result[item["slot"]]
    checks={"responses_batch":bool(receipt and valid(item["slot"],receipt) and receipt.get("id") and receipt.get("batch_request_id")
        and list((root/"provider-smoke/responses/receipts").glob("*.jsonl"))),"verifier_decisions":False,"judge_decisions":False}
    observed={}
    def usage_fields(name,usage):
        from experiments.batch_api import cache_subsets
        detail=usage.get("input_tokens_details") or {}
        fields={"input_tokens":usage.get("input_tokens"),"output_tokens":usage.get("output_tokens"),
            "cached_tokens":detail.get("cached_tokens"),"cache_write_tokens":detail.get("cache_write_tokens")}
        observed[name]=fields
        try:
            cache_subsets(usage)
            return True
        except ValueError:
            return False
    checks["responses_batch"]=checks["responses_batch"] and usage_fields("responses_batch",(receipt or {}).get("usage",{}))
    if checks["responses_batch"]:
        for role,context,purpose,namespace in (
            ("verifier",eq[spec["verifier_case"]]["context"],eq[spec["verifier_case"]]["kind"],"sese-equivalence-decisions-v1"),
            ("judge",jp[spec["judge_case"]]["context"],"text","aoe-correctness-decisions-v1")):
            cache,client=decision_cache(plan,root,"provider-smoke/"+role,remaining(role),live)
            try:
                q=question(context,purpose,namespace=namespace)
                if not live:fixtures_for(cache,[q])
                cache.compare_all([q])
                answer=cache.get(q)
                checks[role+"_decisions"]=bool(answer and answer.get("status")=="valid" and answer["receipt"].get("request_id")
                    and usage_fields(role,answer["receipt"]["usage"]))
                save(root/"provider-smoke"/role/"progress.json",cache.progress([q]))
            finally:
                cache.close()
                if client:client.close()
            if not checks[role+"_decisions"]:break
    exposure=phase_cost(root,"provider-smoke")
    result={"plan_sha256":plan["plan_sha256"],"live":live,"complete":all(checks.values()),"checks":checks,
        "observed_usage_fields":observed,
        "committed_usd":str(exposure),"annotation_case":spec["annotation_case"],"verifier_case":spec["verifier_case"],"judge_case":spec["judge_case"],
        "assignment_sha256":fingerprint(assignment),"blind_audit_cases_exposed":0,
        "cache_contract":"Input/cache subset types and model identity must reconcile under the frozen pricing; zero hits are allowed, missing fields fail closed.",
        "receipt_reuse":"Compatible Batch outputs and per-question Decisions receipts are imported by subsequent stages without a new charge."}
    save(root/"provider-smoke/progress.json",result)
    if result["complete"]:save(root/"provider-smoke/completion.json",result,immutable=True)
    return result


def explore(plan, workspace, root, phase, budget, *, live):
    from .main_UQ import run
    condition, split, key = REALTIME[phase]
    destination = root / phase
    if (destination / "exploration-summary.json").exists():
        return
    result = run(SimpleNamespace(command="run", condition=condition,
        config=workspace / ("bms1.json" if phase == "bms1-development" else "bms3.json"),
        split=split, instance=plan[key], live=live, max_cost_usd=budget, effective_cost_usd=budget,
        campaign_plan=None, freeze=workspace / "freeze.json" if split == "test" else None,
        output_root=root, experiment_id=phase, cold_embedding_cache=True,
        defer_finalization=True, resume=(destination / "manifest.json").exists()))
    return result


def sources(root):
    return {"development": OUTPUT / "aoe-scientific-live-dr-uq",
            "comparison": OUTPUT / "expanded-refinement-live-v1/nested-expanded-v1"}


def recover_smoke(plan, workspace, root, source):
    """Copy and reconcile existing smoke receipts; preserve the original campaign."""
    import shutil
    from experiments.batch_api import BatchQueue
    from evaluation.aoe_study.judge import Ledger
    source = source.resolve()
    if root == source or root in source.parents or source in root.parents:
        raise ValueError('recovery requires a separate campaign directory')
    report_path = root/'recovered-smoke.json'
    if report_path.exists():
        return load(report_path)
    # No Decisions dispatch may have occurred: do not migrate blind audit exposures.
    for path in source.glob('provider-smoke/*/comparisons.sqlite3'):
        with Ledger(path, read_only=True) as db:
            if db.db.execute("SELECT 1 FROM attempts WHERE stage='decisions'").fetchone():
                raise ValueError('source has Decisions exposures; explicit audit migration needed')
    src = source/'provider-smoke/responses'
    dst = root/'provider-smoke/responses'
    if dst.exists():
        raise ValueError('destination smoke exists; inspect before recovery')
    expected = load(workspace/'human-audit-template.json')
    if canonical(load(source/'human-audit-assignment.json')) != canonical(expected):
        raise ValueError('frozen blind audit assignment differs')
    freeze_blind_assignment(plan,workspace,root)
    dst.mkdir(parents=True)
    for name in ('jobs','receipts'):
        shutil.copytree(src/name,dst/name)
    with Ledger(src/'comparisons.sqlite3',read_only=True) as original:
        import sqlite3
        target = sqlite3.connect(dst/'comparisons.sqlite3')
        original.db.backup(target); target.close()
    # Validate that the imported paid request is exactly the planned smoke case.
    from evaluation.decisions.adapters import annotation_request
    spec=load(workspace/'smoke.json')
    case=next(c for c in load(workspace/'equivalence-pack.json')['cases'] if c['case_id']==spec['annotation_case'])
    expected_body=annotation_request(case['context'])
    queue=BatchQueue(dst,plan['plan_sha256'])
    try:
        rows=list(queue.ledger.db.execute("SELECT * FROM attempts WHERE stage='response-batch'"))
        if len(rows)!=1 or strict_json(rows[0]['request'])!=expected_body or rows[0]['key']!=fingerprint([spec['annotation_case'],1]):
            raise ValueError('source Terra request does not match planned annotation')
        original_plans=[r[0] for r in queue.ledger.db.execute('SELECT DISTINCT plan FROM attempts')]
        with queue.ledger.db:
            queue.ledger.db.execute('UPDATE attempts SET plan=?',(plan['plan_sha256'],))
        recovered=queue.reconcile_saved()
        totals=tuple(queue.ledger.totals(plan['plan_sha256']))
    finally:
        queue.close()
    report={'source':str(source),'original_plans':original_plans,'plan_sha256':plan['plan_sha256'],
            'recovered':recovered,'spent_nanodollars':totals[0],'retained_nanodollars':totals[1],
            'original_ledger_sha256':digest_bytes((src/'comparisons.sqlite3').read_bytes()),
            'provider_calls':0,'accounting':'cost carried once in copied campaign ledger; source is read-only historical exposure'}
    save(report_path,report,immutable=True)
    return report


def batch_run(plan, root, phase, items, budget, live, fixture, validator=None, imports=None):
    from experiments.batch_api import BatchQueue, SDKTransport, FixtureBatchTransport
    path = root / phase
    queue = BatchQueue(path, plan["plan_sha256"], simulated=not live)
    client = sdk_client(items[0]["body"]["model"]) if live and items else None
    try:
        attempted = {fingerprint([i["slot"],attempt]):i["slot"] for i in items for attempt in (1,2)}
        queue.transport = SDKTransport(client) if client else FixtureBatchTransport(lambda key,body:fixture(attempted[key],body))
        queue.authorize(budget or "1000000")
        for item in items:
            for source in imports or []:
                for attempt in (1,2):queue.import_result(source,fingerprint([item["slot"],attempt]),item["body"])
        queue.collect()
        results = {}
        for attempt in (1,2):
            proposed = []
            for item in items:
                logical = item["slot"]
                if logical in results:
                    continue
                if attempt == 2:
                    previous = queue.result(fingerprint([logical,1]))
                    if previous is None or previous.get("status") not in {"completed","incomplete"}:
                        continue
                    if any(c.get('type')=='refusal' for output in previous.get('output',[]) for c in output.get('content',[])):
                        continue
                proposed.append({**item,"slot":fingerprint([logical,attempt])})
            queue.submit(proposed, maximum=25)
            if not live:
                queue.collect()
            for item in items:
                if item["slot"] in results:
                    continue
                raw = queue.result(fingerprint([item["slot"],attempt]))
                if raw is None:
                    continue
                valid = validator(item["slot"],raw) if validator else raw.get("status")=="completed"
                refused = any(c.get('type')=='refusal' for output in raw.get('output',[]) for c in output.get('content',[]))
                if valid or refused or attempt==2 or raw.get("status") not in {"completed","incomplete"}:
                    results[item["slot"]] = {**raw,"batch_attempts":attempt}
        return {i["slot"]:results.get(i["slot"]) for i in items}
    finally:
        queue.close()
        if client:
            client.close()


def annotations(plan, workspace, root, budget, *, live):
    from evaluation.decisions.adapters import annotation_request
    pack = load(workspace / "equivalence-pack.json")
    cases = {c["case_id"]: c for c in pack["cases"]}
    items = [{"slot": key, "body": annotation_request(c["context"])} for key, c in cases.items()]
    # Fixtures are explicitly synthetic and are never accepted as live validation.
    def fixture(key, body):
        c = cases[key]["context"]
        label = "equivalent" if c["left"] == c["right"] else "related"
        return json.dumps({"label": label, "rationale": "Offline fixture; not reference truth."})
    from experiments.batch_api import output_text
    def valid(key,receipt):
        try:
            v = strict_json(output_text(receipt))
            return (receipt.get("status")=="completed" and set(v)=={"label","rationale"}
                and v["label"] in {"equivalent","related","distinct"} and isinstance(v["rationale"],str) and len(v["rationale"])<=160)
        except (ValueError,TypeError):
            return False
    freeze_blind_assignment(plan,workspace,root)
    if live:require_smoke(plan,root)
    results = batch_run(plan, root, "annotations", items, budget, live, fixture, valid,
        imports=[root/"provider-smoke/responses/comparisons.sqlite3"])
    output = {}
    for key, receipt in results.items():
        if not receipt or receipt.get("status") != "completed":
            continue
        try:
            value = strict_json(output_text(receipt))
            if set(value) != {"label", "rationale"} or value["label"] not in {"equivalent", "related", "distinct"} or not isinstance(value["rationale"], str) or len(value["rationale"]) > 160:
                raise ValueError("invalid reference annotation")
            output[key] = {**value, "reference_type": "synthetic_provisional", "annotator": "gpt-6.1-terra", "human_reviewed": False}
        except (ValueError, KeyError, TypeError):
            continue
    save(root / "annotations/labels.json", output)
    return {"completed": len(output), "planned": 270, "reference_type": "synthetic_provisional"}


def finalize_nested(plan, root, budget, *, live):
    from .exploration import final_messages
    from experiments.batch_api import output_text
    specs, locations = [], {}
    for phase in REALTIME:
        source = root / phase
        if not (source / "exploration-summary.json").exists():
            continue
        manifest = load(source / "manifest.json")
        client = get_client(plan["config"], None, None, final=True)
        for case in manifest["instances"]:
            record = select(manifest["split"], [case])[0]
            for t in range(1, 6):
                folder = source / "instances" / case / "trajectories" / str(t)
                trace = load(folder / "trace.json")
                for n in range(1, 6):
                    path = folder / f"sample-{n}.json"
                    if path.exists():
                        continue
                    slot = fingerprint([phase, case, t, n])
                    locations[slot] = (path, record, t, n, trace)
                    if not trace["frozen"]:
                        save_sample(path, {"status": trace["termination"], "prediction": None, "calls": [],
                            "trajectory_id": t, "generation_id": n, "exploration_termination": trace["termination"], "final_validity": "not_attempted"},
                            record["task"], [c["name"] for c in record["table_schema"]["columns"]], record["query"])
                        continue
                    body = client.text_request(final_messages((folder / "terminal_state.json").read_bytes()), 8192)
                    specs.append({"slot": slot, "body": body})
    def fixture(key, body):
        _, r, t, n, _ = locations[key]
        return synthetic_table([c["name"] for c in r["table_schema"]["columns"]], r["task"], t, n)
    def valid(slot,receipt):
        _,r,_,_,trace = locations[slot]
        task = {"dataset":"aoe","query":r["query"],"columns":r["table_schema"]["columns"]}
        return response_status(task,output_text(receipt),receipt,partial=trace.get("partial",False))[1] is not None
    receipts = batch_run(plan, root, "nested-finalization", specs, budget, live, fixture, valid)
    for slot, receipt in receipts.items():
        if not receipt:
            continue
        path, r, t, n, trace = locations[slot]
        task = {"dataset": "aoe", "query": r["query"], "columns": r["table_schema"]["columns"]}
        raw = output_text(receipt)
        state, pred, error = response_status(task, raw, receipt, partial=trace.get("partial", False))
        save_sample(path, {"status": state, "prediction": pred, "error": error, "raw_response": raw, "calls": [],
            "batch_receipt": receipt, "trajectory_id": t, "generation_id": n,
            "exploration_termination": trace["termination"], "final_validity": "valid" if pred else "failed"},
            r["task"], [c["name"] for c in r["table_schema"]["columns"]], r["query"])
    publish_nested(plan, root, live)


def publish_nested(plan, root, live):
    from .main_UQ import instance_results, publish_instance
    ready = True
    for phase in REALTIME:
        source = root / phase
        if not (source / "manifest.json").exists():
            ready = False
            continue
        m = load(source / "manifest.json")
        for r in select(m["split"], m["instances"]):
            folder = source / "instances" / r["record_id"]
            if any(not (folder / "trajectories" / str(t) / f"sample-{n}.json").exists() for t in range(1, 6) for n in range(1, 6)):
                ready = False
                continue
            sampling, results = instance_results(folder, r, plan["evaluation_config"], 5, 5, with_fallback=True)
            publish_instance(folder, results)
        save(source / "resources.json", load(source / "resources.json"))
    if ready:
        save(root / "nested/archive.json", {"version": VERSION, "plan_sha256": plan["plan_sha256"], "config": plan["config"],
            "live": live, "cohorts": {c: str(p.resolve()) for c, p in sources(root).items()}}, immutable=True)


def decision_cache(plan, root, phase, budget, live):
    from evaluation.decisions.client import DecisionCache, OpenAITransport
    path = root / phase
    path.mkdir(parents=True, exist_ok=True)
    cache = DecisionCache(path / "comparisons.sqlite3", plan["plan_sha256"])
    client = sdk_client("gpt-6-luna") if live else None
    cache.transport = OpenAITransport(client) if client else None
    cache.authorize(budget or "1000000")
    role="verifier" if phase in {"validation-verifier","verification"} else "judge" if phase in {"validation-judge","validation-tables","development-comparison","judge"} else None
    if role:
        cache.import_from(root/"provider-smoke"/role/"comparisons.sqlite3",
            "sese-equivalence-decisions-v1" if role=="verifier" else "aoe-correctness-decisions-v1")
    if phase=="verification":
        # A compatible validation receipt, including a refusal, is not a new
        # operational inference. Never re-ask a refused question in another scope.
        cache.import_from(root/"validation-verifier/comparisons.sqlite3","sese-equivalence-decisions-v1")
    if plan.get('migration_source'):
        source=Path(plan['migration_source'])
        namespaces=['sese-equivalence-decisions-v1'] if phase=='verification' else ['sese-target-association-decisions-v1'] if phase=='association' else []
        for namespace in namespaces:
            for path in (source/phase/'comparisons.sqlite3',source/'validation-verifier/comparisons.sqlite3',source/'provider-smoke/verifier/comparisons.sqlite3'):
                cache.import_from(path,namespace)
    return cache, client


def fixtures_for(cache, specs, labels=None):
    from evaluation.decisions.client import FixtureTransport
    answers = {}
    for spec in specs:
        choices = spec["choices"]
        chosen = (labels or {}).get(spec["question_id"], choices[-1])
        answers[spec["question_id"]] = {"type": "choice", "name": spec["question_id"], "choice": chosen, "confidence": .99,
            "probabilities": [{"value": v, "probability": .99 if v == chosen else .01/(len(choices)-1)} for v in choices]}
    cache.transport = FixtureTransport(answers)


def verifier(plan, root, budget, *, live):
    from evaluation.decisions.adapters import equivalence
    from evaluation.decisions.protocol import question
    cache, client = decision_cache(plan, root, "verification", budget, live)
    decisions = {}
    try:
        for purpose in ("entity", "record", "cell"):
            binding = core.align(plan, root, decisions=decisions, publish=False)
            contexts = {k:c for k,c in binding["requests"].items() if c["kind"] == purpose}
            if not live:
                from evaluation.decisions.protocol import question
                fixtures_for(cache, [question(c, c["kind"]) for c in contexts.values()])
            for _ in range(2):
                decisions.update(equivalence(contexts, cache, threshold=.95))
        save(root / "verification/decisions.json", decisions)
        binding = core.align(plan, root, decisions=decisions,publish=False)
        progress=cache.progress([question(c,c["kind"]) for c in binding["requests"].values()])
        save(root/"verification/progress.json",progress)
        if progress["complete"]:
            binding=core.align(plan,root,decisions=decisions)
            save(root / "verification/completion.json", {"alignment_sha256": fingerprint(binding), "backend": "decisions", "threshold": .95,"complete":True},immutable=True)
        return {"verification":progress["states"],"complete":progress["complete"],"automatically_retryable":progress["automatically_retryable"]}
    finally:
        cache.close()
        if client:
            client.close()


def refinement(plan, root, budget, *, live):
    from .refinement import parse_refinement
    from experiments.batch_api import output_text
    if (not (root/"verification/completion.json").exists() or not load(root/"verification/completion.json").get("complete")
        or not (root/"verification/progress.json").exists() or not load(root/"verification/progress.json").get("complete")):
        raise ValueError("semantic alignment is incomplete; recover or resolve its pending comparisons before refinement")
    if load(root/"verification/completion.json")["alignment_sha256"]!=fingerprint(core.active_alignment(plan,root)):
        raise ValueError("semantic completion marker refers to a different alignment")
    packets = load(root / "refinement-packets.json") if (root / "refinement-packets.json").exists() else core.prepare_packets(plan, root)
    if packets["alignment_sha256"] != fingerprint(core.active_alignment(plan, root)):
        raise ValueError("frozen refinement classes changed")
    specs, refs = [], {}
    client = get_client(plan["config"], None, None, final=True)
    for arm in core.ARMS:
        path = root / "refinement" / arm.lower()
        save(path / "manifest.json", {"plan_sha256": plan["plan_sha256"], "live": live, "arm": arm, "replicates": 3}, immutable=True)
        for case, packet in packets["packets"].items():
            for n in range(1, 4):
                target = path / "instances" / case / f"sample-{n}.json"
                if target.exists():
                    continue
                if not packet["eligible"]:
                    save(target, {"status": "common_packet_input_limit", "prediction": None, "calls": [], "generation": n}, immutable=True)
                    continue
                slot = fingerprint([arm, case, n])
                refs[slot] = (target, packet, n)
                specs.append({"slot": slot, "body": client.text_request(core.refinement_messages(packet["bundle"], arm), 8192)})
    def fixture(slot, body):
        return json.dumps(refs[slot][1]["bundle"]["common"]["original_table"] or {"rows": []})
    results = batch_run(plan, root, "refinement", specs, budget, live, fixture,
        lambda slot,receipt:parse_refinement(refs[slot][1]["bundle"],output_text(receipt),receipt)["prediction"] is not None)
    for slot, receipt in results.items():
        if receipt:
            target, packet, n = refs[slot]
            result = parse_refinement(packet["bundle"], output_text(receipt), receipt)
            save(target, {**result, "generation": n, "generation_id": n, "calls": [], "batch_receipt": receipt,
                "common_sha256": packet["common_sha256"]}, immutable=True)


def native_benchmark(plan, workspace, root, budget, *, live):
    from .main_UQ import run
    for cohort, split, key in (("development", "pilot", "development_ids"), ("comparison", "test", "comparison_ids")):
        path = root / "deepread-benchmark" / cohort
        if (path / "summary.json").exists():
            continue
        other = "comparison" if cohort == "development" else "development"
        available = str(Decimal(budget)-committed(root / "deepread-benchmark" / other)) if live else None
        run(SimpleNamespace(command="run", condition="DR-BASE", config=workspace / "deepread.json", split=split,
            instance=plan[key], live=live, max_cost_usd=available, effective_cost_usd=available, campaign_plan=None,
            freeze=workspace / "deepread-freeze.json" if split == "test" else None, output_root=root / "deepread-benchmark",
            experiment_id=cohort, cold_embedding_cache=True, resume=(path / "manifest.json").exists(), cumulative_resume=True))


def require_refinement(plan, root):
    expected = [root/'refinement'/arm.lower()/'instances'/case/f'sample-{n}.json'
                for arm in core.ARMS for case in plan['development_ids']+plan['comparison_ids'] for n in (1,2,3)]
    if any(not p.exists() for p in expected):
        raise ValueError(f'reconcile all 216 refinement slots before association/judge; present {sum(p.exists() for p in expected)}')
    from evaluation.aoe_study.judge import Ledger
    path = root/'refinement/comparisons.sqlite3'
    if path.exists():
        with Ledger(path, read_only=True) as db:
            if db.db.execute("SELECT 1 FROM attempts WHERE reserved>0 OR state IN ('dispatch_intent','delivery_unknown','provider_mismatch')").fetchone():
                raise ValueError('refinement still has pending/unknown billing; reconcile before association/judge')
    return True


def final_slots(plan, root):
    from evaluation.aoe_semantic_posthoc.runner import make_slot
    slots, locations = core.final_slots(plan, root)
    if len(slots) > 240:
        raise ValueError("only declared final targets may be judged")
    return slots, locations


def judge(plan, root, budget, *, live):
    if plan.get('correctness_backend')=='terra-responses-batch':
        if not live:raise ValueError('hybrid judge is live-only; offline checks use targeted regression tests')
        from .hybrid_pilot import terra_judge
        return terra_judge(plan,root,budget)
    require_refinement(plan, root)
    from evaluation.aoe_semantic_posthoc.runner import tables
    from evaluation.aoe_semantic_posthoc.protocol import accepted
    from evaluation.decisions.adapters import Correctness
    cache, client = decision_cache(plan, root, "judge", budget, live)
    slots, paths = final_slots(plan, root)
    entries = list(tables(slots, plan["evaluation_config"]))
    adapter = Correctness(cache)
    try:
        for phase in ("validation-judge", "validation-tables", "development-comparison"):
            cache.import_from(root / phase / "comparisons.sqlite3", "aoe-correctness-decisions-v1")
        for _ in range(4):
            wanted = {}
            for slot, table, *_ in entries:
                def lookup(c):
                    wanted[fingerprint(c)] = c
                    return adapter.get(c)
                accepted(table, lookup, slot["slot"])
            if not live:
                from evaluation.decisions.protocol import question
                # First pass prepares fixtures for all question types through a collecting cache.
                specs = []
                original = cache.compare_all
                cache.compare_all = lambda values, **kwargs: specs.extend(values)
                adapter.compare_all(list(wanted.values()))
                cache.compare_all = original
                fixtures_for(cache, specs)
            adapter.compare_all(list(wanted.values()))
        evaluated = {s["slot"]: accepted(t, adapter.get, s["slot"]) for s,t,*_ in entries}
        save(root / "judge/final-evaluations.json", {"backend": "decisions", "plan_sha256": plan["plan_sha256"], "tables": evaluated,
            "source_predictions": {p: digest_bytes(Path(p).read_bytes()) for p in paths.values()}})
        return {"final_targets": len(slots), "nested_targets": 0, "complete": sum(v["status"]=="scored" for v in evaluated.values())}
    finally:
        cache.close()
        if client:
            client.close()


def development_comparison(plan, root, budget, *, live):
    from evaluation.aoe_semantic_posthoc.runner import make_slot,tables
    from evaluation.aoe_semantic_posthoc.protocol import accepted
    from evaluation.decisions.adapters import Correctness
    from random import Random
    from statistics import mean
    slots=[]
    for r in select("pilot",plan["development_ids"]):
        for phase,arm in (("bms1-development","BMS-1"),("bms3-development","BMS-3")):
            folder=root/phase/"instances"/r["record_id"]
            if any(not (folder/"trajectories"/str(t)/f"sample-{n}.json").exists() for t in range(1,6) for n in range(1,6)):
                raise ValueError("complete both six-query development grids before their paired comparison")
            picked=selection(folder,5,5)["fallback"]
            t,n=(picked["trajectory"],picked["generation"]) if picked else (1,1)
            sample=load(folder/"trajectories"/str(t)/f"sample-{n}.json")
            slots.append(make_slot(r,"development",arm,t,n,sample["prediction"],sample["status"]))
    entries=list(tables(slots,plan["evaluation_config"]))
    cache,client=decision_cache(plan,root,"development-comparison",budget,live)
    adapter=Correctness(cache)
    try:
        for p in ("validation-judge","validation-tables"):
            cache.import_from(root/p/"comparisons.sqlite3","aoe-correctness-decisions-v1")
        for _ in range(4):
            wanted={}
            for s,t,*_ in entries:
                def lookup(c):
                    wanted[fingerprint(c)]=c
                    return adapter.get(c)
                accepted(t,lookup,s["slot"])
            if not live:collect_question_fixtures(adapter,list(wanted.values()))
            adapter.compare_all(list(wanted.values()))
        results={s["slot"]:accepted(t,adapter.get,s["slot"]) for s,t,*_ in entries}
        paired={}
        for s,_,metrics,*_ in entries:
            value=results[s["slot"]]
            paired.setdefault(s["record"]["record_id"],{})[s["arm"]]={
                "normalized_row_f1":metrics["rows"]["f1"],"normalized_cell_f1":metrics["fixed_slot_cells"]["lower"]["f1"],
                "semantic_cell_f1":value["fixed"]["lower"]["f1"] if value["status"]=="scored" else None,
                "task":s["record"]["task"],"status":s["status"]}
        deltas={}
        for metric in ("normalized_row_f1","normalized_cell_f1","semantic_cell_f1"):
            groups={}
            for case,arms in paired.items():
                a,b=arms["BMS-1"][metric],arms["BMS-3"][metric]
                if a is not None and b is not None:groups.setdefault(arms["BMS-1"]["task"],[]).append(b-a)
            values=[v for g in groups.values() for v in g]
            if values:
                rng=Random(42);draws=sorted(mean(v for g in groups.values() for v in rng.choices(g,k=len(g))) for _ in range(1000))
                deltas[metric]={"queries":len(values),"bms3_minus_bms1":mean(values),"p025":draws[24],"p975":draws[974]}
        result={"paired_by_query":paired,"deltas":deltas,"tables":results,
            "resources":{phase:load(root/phase/"resources.json") for phase in ("bms1-development","bms3-development")},
            "main_acquisition_reused":True,"adaptive_stop":False,"standard_stop":True,
            "interpretation":"Six development queries; diagnostic comparison, no posthoc policy tuning or independent-trajectory inference."}
        save(root/"development-comparison/report.json",result)
        if len(results)==12 and all(v["status"]=="scored" for v in results.values()):
            save(root/"development-comparison/completion.json",{"plan_sha256":plan["plan_sha256"],"queries":6,"final_targets":12},immutable=True)
        return {"queries":len(paired),"deltas":deltas}
    finally:
        cache.close()
        if client:client.close()


def association(plan, root, budget, *, live):
    require_refinement(plan, root)
    from evaluation.decisions.adapters import equivalence,frozen_assignment_audit
    from evaluation.decisions.protocol import question
    from .table_graph import table_to_graph
    binding = core.active_alignment(plan, root)
    slots, _ = core.final_slots(plan, root)
    cache, client = decision_cache(plan, root, "association", budget, live)
    decisions = load(root / "association/decisions.json") if (root / "association/decisions.json").exists() else {}
    try:
        for purpose in ("entity", "record", "cell"):
            requested, _ = core.association_requests(binding, slots, decisions)
            contexts = {k:c for k,c in requested.items() if c["kind"] == purpose}
            if not live:
                fixtures_for(cache, [question(c,c["kind"],namespace="sese-target-association-decisions-v1") for c in contexts.values()])
            for _ in range(2):
                decisions.update(equivalence(contexts, cache, association=True))
            save(root / "association/decisions.json", decisions)
        requested,_=core.association_requests(binding,slots,decisions)
        progress=cache.progress([question(c,c["kind"],namespace="sese-target-association-decisions-v1") for c in requested.values()])
        save(root/"association/progress.json",progress)
        save(root / "association/binding.json", {"alignment_sha256": fingerprint(binding), "classes_modified": False,"complete":progress["complete"]})
        if progress["complete"]:
            save(root/"association/completion.json",{"alignment_sha256":fingerprint(binding),"complete":True},immutable=True)
        audit={}
        for slot in slots:
            if slot["prediction"] is None:continue
            r=slot["record"]
            graph=table_to_graph(slot["prediction"],r["task"],[c["name"] for c in r["table_schema"]["columns"]],representation="normalized",query=r["query"])
            frames={"full":binding["results"][r["record_id"]]}
            if slot["arm"]=="DR-UQ":frames.update(binding["robustness"].get(r["record_id"],{}))
            audit[slot["slot"]]={name:frozen_assignment_audit(graph,frame["alignment"],decisions) for name,frame in frames.items()}
        save(root/"association/frozen-assignment-audit.json",{"frames":audit,"classes_modified":False,"estimator_modified":False,
            "note":"Unseen/new, technical failure, confidence rejection and unresolved identity dependencies are separate diagnostics; no probabilities or frequencies are imputed."})
    finally:
        cache.close()
        if client:
            client.close()


def collect_question_fixtures(adapter, contexts):
    cache = adapter.cache
    specs = []
    original = cache.compare_all
    try:
        cache.compare_all = lambda values, **kwargs: specs.extend(values)
        adapter.compare_all(contexts)
    finally:
        cache.compare_all = original
    labels = {}
    for spec in specs:
        if spec["purpose"] == "list_review":
            labels[spec["question_id"]] = "no_material_conflict"
        elif spec["purpose"] == "list_pair":
            labels[spec["question_id"]] = "distinct"
    fixtures_for(cache, specs, labels)


def validate_stage(plan, workspace, root, phase, budget, *, live, reviews=None):
    from evaluation.decisions.protocol import question
    from evaluation.decisions.adapters import Correctness
    from evaluation.decisions.validation import evaluate_references
    if phase == "annotations":
        return annotations(plan, workspace, root, budget, live=live)
    freeze_blind_assignment(plan,workspace,root)
    if live:require_smoke(plan,root)
    if live and (not (root / "annotations/labels.json").exists() or len(load(root / "annotations/labels.json"))!=270):
        raise ValueError("complete all 270 independent synthetic annotations before verifier/judge validation")
    eq = load(workspace / "equivalence-pack.json")
    jp = load(workspace / "judge-pack.json")
    cache, client = decision_cache(plan, root, phase, budget, live)
    try:
        if phase == "validation-verifier":
            specs = [question(c["context"], c["kind"]) for c in eq["cases"]]
            if not live:
                labels = load(root / "annotations/labels.json") if (root / "annotations/labels.json").exists() else {}
                fixtures_for(cache, specs, {spec["question_id"]: labels.get(c["case_id"], {}).get("label", "related")
                    for c,spec in zip(eq["cases"],specs,strict=True)})
            for _ in range(2):
                cache.compare_all(specs)
            results = {c["case_id"]: cache.get(s) for c,s in zip(eq["cases"],specs,strict=True)}
        elif phase == "validation-judge":
            adapter = Correctness(cache)
            contexts = [c["context"] for c in jp["cases"]]
            if not live:
                collect_question_fixtures(adapter, contexts)
            for _ in range(2):
                adapter.compare_all(contexts)
            results = {c["case_id"]: adapter.get(c["context"]) for c in jp["cases"]}
        elif phase == "validation-tables":
            results = validation_tables(plan, workspace, root, cache, live)
        else:
            results = packing_audit(plan, workspace, root, budget, live)
        save(root / phase / "results.json", results)
    finally:
        cache.close()
        if client:
            client.close()
    return validation_report(workspace,root,reviews=reviews,live=live)


def validation_report(workspace,root,*,reviews=None,live=False):
    from evaluation.decisions.validation import evaluate_references
    eq=load(workspace / "equivalence-pack.json");jp=load(workspace / "judge-pack.json")
    annotations_data = load(root / "annotations/labels.json") if (root / "annotations/labels.json").exists() else {}
    if reviews:
        reviewed=load(reviews)
    else:
        reviewed=load(root / "human-reviews.json") if (root / "human-reviews.json").exists() else []
    def completed(p):
        f = root / p / "results.json"
        return load(f) if f.exists() else {}
    expected=load(workspace/"human-audit-template.json") if (workspace/"human-audit-template.json").exists() else None
    assignment_valid=bool(expected and (root/"human-audit-assignment.json").exists() and load(root/"human-audit-assignment.json")==expected
        and (root/"audit-assignment-binding.json").exists() and load(root/"audit-assignment-binding.json")["assignment_sha256"]==fingerprint(expected)
        and load(root/"audit-assignment-binding.json").get("luna_dispatches_at_freeze")==0
        and (workspace/"plan.json").exists() and load(root/"audit-assignment-binding.json")["plan_sha256"]==load(workspace/"plan.json")["plan_sha256"])
    report = evaluate_references(eq, jp, annotations_data, completed("validation-verifier"), completed("validation-judge"),
        reviewed, simulated=not live, table_diagnostics=completed("validation-tables"),assignment=expected)
    report["preliminary_checks"]["frozen_blind_assignment"]=assignment_valid
    if reviews:
        save(root / "audit" / (fingerprint(reviewed)+".json"),reviewed,immutable=True)
        save(root / "human-reviews.json",reviewed)
        assigned={r["case_id"] for r in expected or []}
        save(root/"human-reviews-initial.json",[r for r in reviewed if r["case_id"] in assigned])
        save(root/"human-reviews-additional.json",[r for r in reviewed if r["case_id"] not in assigned])
    packing = completed("validation-packing")
    # Human labels may arrive after paid packing trials. Re-score their frozen
    # answers offline so later adverse reviews cannot be hidden by stale metrics.
    reference_path=root/"validation-packing/size-1-order-0/answers.json"
    if packing.get("records") and reference_path.exists():
        from evaluation.decisions.protocol import question
        from evaluation.decisions.validation import packing_comparison,packing_eligible
        reference=load(reference_path)
        labels={question(c["context"],c["kind"])["question_id"]:annotations_data[c["case_id"]]["label"] for c in eq["cases"] if c["case_id"] in annotations_data}
        humans={r["case_id"]:r["human_label"] for r in reviewed if r.get("suite")=="equivalence" and r.get("review_status")=="verified"}
        human_labels={question(c["context"],c["kind"])["question_id"]:humans[c["case_id"]] for c in eq["cases"] if c["case_id"] in humans}
        for row in packing["records"]:
            path=root/"validation-packing"/f"size-{row['requested_size']}-order-{row['order']}"/"answers.json"
            row.update(packing_comparison(reference,load(path),labels,human_labels))
        packing["eligible"]=packing_eligible(packing["records"],len(reference)) and not packing["simulated"]
        save(root/"validation-packing/results.json",packing)
    report["preliminary_checks"]["packing_audited"] = bool(packing.get("eligible"))
    report["exploratory_eligible"] = all(report["preliminary_checks"].values())
    report["definitive_validated"] = report["definitive_validated"] and report["exploratory_eligible"]
    report["methodology_freeze"] = report["definitive_validated"]
    save(root / "validation-report.json", report)
    return report


def validation_tables(plan, workspace, root, cache, live):
    from evaluation.aoe_semantic_posthoc.runner import expanded_inputs, tables
    from evaluation.aoe_semantic_posthoc.protocol import accepted
    from evaluation.decisions.adapters import Correctness
    cache.import_from(root / "validation-judge/comparisons.sqlite3", "aoe-correctness-decisions-v1")
    slots, _, cfg = expanded_inputs(OUTPUT / "expanded-refinement-live-v1")
    selected = [s for s in slots if s["record"]["record_id"] in plan["development_ids"] and
        (s["arm"] == "DR-UQ" or s["arm"] == "DR-REFINE-BLIND" and s["generation"] == 1)]
    entries = list(tables(selected, cfg))
    adapter = Correctness(cache)
    for _ in range(4):
        wanted = {}
        for s,t,*_ in entries:
            def lookup(c):
                wanted[fingerprint(c)] = c
                return adapter.get(c)
            accepted(t,lookup,s["slot"])
        if not live:
            collect_question_fixtures(adapter, list(wanted.values()))
        adapter.compare_all(list(wanted.values()))
    historical = load(OUTPUT / "expanded-refinement-semantic-audit-v2/overlay-review/report.json")
    outcomes={}
    for slot,table,*_ in entries:
        value = accepted(table,adapter.get,slot["slot"])
        outcomes[slot["slot"]] = value
    save(root / "validation-tables/tables.json", outcomes)
    from evaluation.decisions.validation import table_comparison
    return {**table_comparison(entries,outcomes,historical),"simulated":not live}


def packing_audit(plan, workspace, root, budget, live):
    from evaluation.decisions.client import DecisionCache, OpenAITransport
    from evaluation.decisions.protocol import question
    from evaluation.decisions.validation import packing_comparison,packing_eligible
    pack = load(workspace / "equivalence-pack.json")
    groups = {}
    for case in pack["cases"]:
        key = fingerprint([case["context"]["query"], case["kind"]])
        groups.setdefault(key, []).append(question(case["context"], case["kind"]))
    chosen = max(groups.values(), key=len)[:64]
    annotations_data=load(root/"annotations/labels.json") if (root/"annotations/labels.json").exists() else {}
    labels={question(c["context"],c["kind"])["question_id"]:annotations_data[c["case_id"]]["label"]
        for c in pack["cases"] if c["case_id"] in annotations_data}
    reviews=load(root/"human-reviews.json") if (root/"human-reviews.json").exists() else []
    reviewed={r["case_id"]:r["human_label"] for r in reviews if r.get("suite")=="equivalence" and r.get("review_status")=="verified" and r.get("reviewer")}
    human_labels={question(c["context"],c["kind"])["question_id"]:reviewed[c["case_id"]] for c in pack["cases"] if c["case_id"] in reviewed}
    client = sdk_client("gpt-6-luna") if live else None
    rows, reference = [], None
    try:
        for size in (1,4,8,16,32,64):
            for order in range(3):
                from random import Random
                specs = list(chosen); Random(42+order).shuffle(specs)
                path = root / "validation-packing" / f"size-{size}-order-{order}"
                used = sum((core.sql_commitment(p) for p in (root / "validation-packing").glob("*/comparisons.sqlite3")
                            if p.parent != path), Decimal(0))
                c = DecisionCache(path / "comparisons.sqlite3", plan["plan_sha256"], audit_trial=f"{size}/{order}")
                c.authorize(str(Decimal(budget or "1000000")-used))
                try:
                    if live:
                        c.transport = OpenAITransport(client)
                    else:
                        fixtures_for(c,specs)
                    c.compare_all(specs,batch_size=size)
                    result = {s["question_id"]: c.get(s) for s in specs}
                    if reference is None:
                        reference = result
                    comparison=packing_comparison(reference,result,labels,human_labels)
                    common=comparison["support"]
                    usages=[strict_json(r[0]) for r in c.ledger.db.execute("SELECT receipt FROM attempts WHERE stage='decisions' AND receipt IS NOT NULL")]
                    tokens=sum(r.get("usage",{}).get("input_tokens",0) for r in usages)
                    latency=sum(r[0] for r in c.ledger.db.execute("SELECT elapsed FROM attempts WHERE stage='decisions'"))
                    rows.append({"requested_size":size,"order":order,"questions":len(specs),**comparison,
                        "requests":len(usages),"input_tokens":tokens,"tokens_per_decision":tokens/common if common else None,
                        "elapsed_seconds":latency,"committed_usd":str(core.sql_commitment(path/"comparisons.sqlite3")),
                        "achievable_size":min(size,len(specs)),"simulated":not live})
                    save(path/"answers.json",result)
                finally:
                    c.close()
    finally:
        if client:
            client.close()
    eligible = packing_eligible(rows,len(chosen))
    return {"records":rows,"eligible":eligible and live,"simulated":not live,
            "note":"Audit trials bypass operational caches intentionally; sizes above available shared-context support are reported, not padded."}


def preflight(plan, workspace, root):
    if plan.get('correctness_backend')=='terra-responses-batch':
        from .hybrid_pilot import preflight as hybrid_preflight
        return hybrid_preflight(plan,workspace,root)
    from evaluation.decisions.adapters import annotation_request
    from evaluation.decisions.protocol import question, payload
    from experiments.batch_api import charge
    from evaluation.decisions.client import PRICES
    pack = load(workspace / "equivalence-pack.json")
    texts = [annotation_request(c["context"]) for c in pack["cases"]]
    estimates = [max(1,(len(canonical(t))+3)//4) for t in texts]
    annotation_operational = sum(Decimal(n)*Decimal(".625")+512*Decimal("2.5") for n in estimates)/1000000
    annotation_prudent = sum(Decimal(n)*Decimal("1.25")+2048*Decimal("2.5") for n in estimates)/1000000
    eq_specs = [question(c["context"],c["kind"]) for c in pack["cases"]]
    decision_estimate = sum((len(canonical(payload([q])))+3)//4 for q in eq_specs)
    nested = plan["counts"]["historical_nested_slots"]
    # Historical scenario anchors are explicitly not guaranteed future consumption.
    development = load(OUTPUT / "aoe-scientific-live-dr-uq/resources.json")
    reference = {row["phase"]:row for row in development["by_phase"]}
    usage={k:v["known_subtotal"] for k,v in reference["policy"]["usage"].items()}
    expected_policy=(Decimal(usage["input_tokens"])*Decimal(".10")
        -Decimal(usage["cached_tokens"])*Decimal(".09")+Decimal(usage["cache_write_tokens"])*Decimal(".025")
        +Decimal(usage["output_tokens"])*Decimal(".50"))/1000000
    rates = {"annotations":{"logical_requests":270,"first_batch_jobs_upper":11,"input_tokens_estimate":sum(estimates),
                 "operational_usd":str(annotation_operational),"full_output_scenario_usd":str(annotation_prudent),
                 "with_one_retry_usd":str(2*annotation_prudent)},
        "validation":{"equivalence_comparisons":270,"judge_comparisons":len(load(workspace / "judge-pack.json")["cases"]),
                 "human_cases":len(load(workspace / "human-audit-template.json")),"decision_input_tokens_estimate":decision_estimate,
                 "equivalence_uncached_estimate_usd":str(Decimal(decision_estimate)*Decimal(".10")/1000000)},
        "bms":{"trajectories":0,"policy_calls_upper":0,"elementary_actions_upper":0,
               "historical_bms1_development_policy_proxy_usd":"0",
               "bms3_24_policy_proxy_usd":"0","bms1_6_policy_proxy_usd":"0",
               "note":"BMS-1/BMS-3 and all new trajectory acquisition disabled; historical DR-UQ archive reused."},
        "nested_finalization":{"slots":0,"attempts_upper":0,"first_batch_jobs_upper":0,
            "input_30000_output_2048_no_cache_proxy_usd":"0",
            "full_local_cap_scenario_usd":"0"},
        "refinement":{"slots":216,"attempts_upper":432,"first_batch_jobs_upper":9,
            "input_60000_full_output_proxy_usd":str(Decimal(216)*(60000*Decimal(".0625")+8192*Decimal(".25"))/1000000)},
        "decisions":{"pricing":PRICES,"current_development_reference_comparisons":2067,
            "future_comparisons":"Conditional on sampled graphs and final answers; update preflight before each semantic phase.",
            "batch_discount":False,"output_charge":"0"},
        "benchmark":{"instances":0,"generation_calls_upper":0,"native_workflow":False,"output_cap":0,
            "matched_resource_ablation":False,"historical_six_to_24_policy_proxy_usd":"0"},
        "global":{"consumption_target_usd":"20","authorized_budget":False,"committed":status(root)["total_committed_usd"],
            "future_holds":"Admission reservations are separate from expected spend; unknown deliveries retain holds.",
            "counting":"Offline character estimates are not provider token counts. Live Batch input counting is authorized with its phase."}}
    from evaluation.decisions.client import DecisionCache, reservation
    from evaluation.decisions.adapters import Correctness
    from tempfile import TemporaryDirectory
    from collections import defaultdict
    def estimate_decisions(specs):
        unique={s["question_id"]:s for s in specs}
        groups=defaultdict(list)
        for s in unique.values():
            shared={k:s["context"].get(k) for k in ("query","schema","column","task")}
            groups[fingerprint([s["namespace"],s["purpose"],shared])].append(s)
        requests=[]
        for group in groups.values():
            block=[]
            for spec in group:
                candidate=block+[spec]
                if block and (len(candidate)>8 or len(canonical(payload(candidate)))>28000):
                    requests.append(block);block=[]
                block.append(spec)
            if block:requests.append(block)
        tokens=sum((len(canonical(payload(block)))+3)//4 for block in requests)
        return {"unique_questions":len(unique),"requests_estimate":len(requests),"input_tokens_character_estimate":tokens,
            "uncached_usd":str(Decimal(tokens)*Decimal('.10')/1000000),
            "full_write_usd":str(Decimal(tokens)*Decimal('.125')/1000000)}
    judge_specs=[]
    with TemporaryDirectory() as temporary:
        c=DecisionCache(Path(temporary)/"inventory.sqlite3",plan["plan_sha256"])
        try:
            c.compare_all=lambda values,**kwargs:judge_specs.extend(values)
            Correctness(c).compare_all([x["context"] for x in load(workspace/"judge-pack.json")["cases"]])
        finally:c.close()
    rates["validation"]["verifier_transport"]=estimate_decisions(eq_specs)
    rates["validation"]["judge_transport"]=estimate_decisions(judge_specs)
    smoke=load(workspace/"smoke.json")
    eq_case=next(c for c in pack["cases"] if c["case_id"]==smoke["verifier_case"])
    judge_case=next(c for c in load(workspace/"judge-pack.json")["cases"] if c["case_id"]==smoke["judge_case"])
    smoke_questions=[question(eq_case["context"],eq_case["kind"]),question(judge_case["context"],"text",namespace="aoe-correctness-decisions-v1")]
    smoke_body=annotation_request(eq_case["context"])
    smoke_input=(len(canonical(smoke_body))+3)//4
    rates["provider_smoke"]={"logical_annotation_requests":1,"decisions_questions":2,"initial_paid_inferences":3,
        "paid_inferences_with_one_known_invalid_retry_upper":6,"responses_batch_jobs_first_attempt":1,
        "provider_control_calls":"one count, one upload, one Batch create, at least one poll and one output retrieval; more polls are possible",
        "annotation_operational_usd":str((Decimal(smoke_input)*Decimal('.50')+512*Decimal('2.5'))/1000000),
        "annotation_full_output_write_scenario_usd":str((Decimal(smoke_input)*Decimal('.625')+2048*Decimal('2.5'))/1000000),
        "decisions_transport":estimate_decisions(smoke_questions),"admission_per_decisions_request_usd":str(Decimal(reservation())/1000000000),
        "suggested_separate_cumulative_ceiling_usd":"0.60","authorized":False,
        "remaining_annotations_after_compatible_reuse":269,"remaining_validation_verifier_questions":269,
        "remaining_judge_validation_cases":len(load(workspace/"judge-pack.json")["cases"])-1,
        "budget_note":"Separate scope inside the same cumulative campaign ceiling; receipts are subsets of the existing plan, so do not add their charges twice to campaign scenarios.",
        "exposed_blind_assignment_cases":0,"selection":smoke}
    smoke_ids={q["question_id"] for q in smoke_questions}
    bulk_eq=estimate_decisions([q for q in eq_specs if q["question_id"] not in smoke_ids])
    bulk_judge=estimate_decisions([q for q in judge_specs if q["question_id"] not in smoke_ids])
    splitting_delta=Decimal(bulk_eq["uncached_usd"])+Decimal(bulk_judge["uncached_usd"])+Decimal(rates["provider_smoke"]["decisions_transport"]["uncached_usd"])-Decimal(rates["validation"]["verifier_transport"]["uncached_usd"])-Decimal(rates["validation"]["judge_transport"]["uncached_usd"])
    rates["provider_smoke"].update(bulk_validation_verifier=bulk_eq,bulk_validation_judge=bulk_judge,
        incremental_validation_input_splitting_usd=str(splitting_delta),annotation_first_batch_jobs_including_smoke=12)
    # Packing intentionally repeats exact questions under separate trial identities.
    groups=defaultdict(list)
    for spec in eq_specs:groups[fingerprint([spec["context"]["query"],spec["purpose"]])].append(spec)
    chosen=max(groups.values(),key=len)
    packing_tokens=0;packing_requests=0
    for size in (1,4,8,16,32,64):
        chunks=[chosen[i:i+size] for i in range(0,len(chosen),size)]
        packing_tokens+=3*sum((len(canonical(payload(chunk)))+3)//4 for chunk in chunks)
        packing_requests+=3*len(chunks)
    rates["validation"]["packing"]={"questions_per_trial":len(chosen),"trials":18,"requests_upper_before_wire_splitting":packing_requests,
        "input_tokens_estimate":packing_tokens,"uncached_usd":str(Decimal(packing_tokens)*Decimal('.10')/1000000),
        "note":"Sizes above actual shared-query support are labeled unattained. No synthetic padding."}
    old_binding=load(Path(load(workspace/"development-alignment/historical-alignment.json")["path"])/"manifest.json")
    verifier_reference=estimate_decisions([question(c,c["kind"]) for c in old_binding["requests"].values()])
    verification_proxy=4*Decimal(verifier_reference["uncached_usd"])
    judge_proxy=Decimal(2067)*Decimal(1500)*Decimal('.10')/1000000
    association_proxy=verification_proxy
    tables_proxy=Decimal(rates["validation"]["judge_transport"]["uncached_usd"])*2
    validation_proxy=(Decimal(rates["validation"]["verifier_transport"]["uncached_usd"])
        +Decimal(rates["validation"]["judge_transport"]["uncached_usd"])
        +Decimal(rates["validation"]["packing"]["uncached_usd"])+tables_proxy+splitting_delta)
    rates["decisions"].update({"historical_development_verifier":verifier_reference,
        "verification_24_proxy_usd":str(verification_proxy),"association_proxy_usd":str(association_proxy),
        "final_judge_2067_questions_1500_tokens_proxy_usd":str(judge_proxy),
        "comparison_1500_input_512_output_usd":{"decisions":"0.00015","responses_luna":"0.000406",
            "responses_batch_luna":"0.000203","decisions_all_cached":"0.000015"},
        "comparability_note":"Illustrative equal-token accounting, not an assertion of equivalent prompts or quality."})
    baseline_proxy=Decimal(0)
    nested_oper=Decimal(rates["nested_finalization"]["input_30000_output_2048_no_cache_proxy_usd"])
    nested_full=Decimal(rates["nested_finalization"]["full_local_cap_scenario_usd"])
    refine_oper=Decimal(rates["refinement"]["input_60000_full_output_proxy_usd"])
    refine_full=Decimal(216)*(120000*Decimal('.0625')+8192*Decimal('.25'))/1000000
    embedding_proxy=Decimal(0)
    operational=annotation_operational+validation_proxy+refine_oper+verification_proxy+association_proxy+judge_proxy
    cautious=2*annotation_prudent+2*validation_proxy+2*refine_full+2*(verification_proxy+association_proxy+judge_proxy)
    prices=pricing_table(load(ROOT/plan["config"]["pricing"]),live=True)
    from experiments.accounting import Ledger as RuntimeLedger
    ledger=RuntimeLedger({"max_generation_attempts":10000,"max_cost_usd":"1000000"},prices)
    policy_hold=Decimal(ledger.reserve("generation","openai",{"model":"gpt-6-luna","max_output_tokens":4096})[0])
    rates["global"].update({"operational_scenario_usd":str(operational),"cautious_scenario_usd":str(cautious),
        "cautious_plus_max_serial_admission_headroom_usd":str(cautious+Decimal(reservation())/1000000000),
        "guaranteed_under_20":False,"provider_account_balance_verified":False,
        "scenario_limits":["Future graphs, final table sizes, retries and cache hits are unknown.",
            "Cautious scenario is a finite planning scenario, not a contractual maximum.",
            "20 USD remains a goal; explicit cumulative caps govern dispatch and may leave an incomplete campaign."],
        "embedding_operational_proxy_usd":str(embedding_proxy),
        "historical_development_retained_usd":str(sum(Decimal(r['retained_reservations_usd']) for r in development['by_phase'])),
        "historical_exposure_note":"Read-only historical ledger exposure is reported separately, never silently released or reset by this new campaign."})
    historical={}
    for name in ("aoe-scientific-live-dr-uq","expanded-refinement-live-v1/nested-expanded-v1"):
        path=OUTPUT/name/"resources.json"
        if path.exists():
            rows=load(path)["by_phase"]
            historical[name]={"reconciled_estimate_usd":str(sum((Decimal(r["estimated_cost_usd"]) for r in rows),Decimal(0))),
                "retained_usd":str(sum((Decimal(r["retained_reservations_usd"]) for r in rows),Decimal(0)))}
    path=OUTPUT/"expanded-refinement-semantic-v1/semantic-judge.sqlite3"
    if path.exists():
        from evaluation.aoe_study.judge import Ledger as JudgeLedger
        with JudgeLedger(path,read_only=True) as db:
            spent,held=db.db.execute("SELECT COALESCE(SUM(spent),0),COALESCE(SUM(reserved),0) FROM attempts").fetchone()
        historical["expanded-refinement-semantic-v1"]={"reconciled_estimate_usd":str(Decimal(spent)/1000000000),"retained_usd":str(Decimal(held)/1000000000)}
    rates["historical_read_only_exposure"]=historical
    rates["admission"]={"decisions_one_request_usd":str(Decimal(reservation())/1000000000),
        "bms_five_concurrent_policy_requests_usd":"0",
        "batch_25_finalizations_at_120k_input_usd":str(Decimal(25*charge({'model':'gpt-6-luna','max_output_tokens':8192},input_bound=120000))/1000000000),
        "note":"Headroom is not extra consumption. Pending Batch jobs keep their full reservations across phases."}
    native_hold=Decimal(ledger.reserve("generation","openai",{"model":"gpt-6-luna","max_output_tokens":16384})[0])
    rates["contractual_envelopes"]={"policy_3150_dispatches_usd":"0",
        "native_240_dispatches_usd":"0",
        "annotation_540_attempts_local_120k_input_usd":str(Decimal(540*charge({'model':'gpt-6.1-terra','max_output_tokens':2048},input_bound=120000))/1000000000),
        "nested_1500_attempts_local_120k_input_usd":"0",
        "refinement_432_attempts_local_120k_input_usd":str(Decimal(432*charge({'model':'gpt-6-luna','max_output_tokens':8192},input_bound=120000))/1000000000),
        "meaning":"Sum of billing envelopes over every possible dispatch, not a practical budget proposal or expected consumption. Future Decisions inventory is not yet fixed."}
    rates["inference_inventory"]={"bms_policy_upper":0,"native_deepread_generation_upper":0,
        "nested_logical_generations":0,"historical_nested_slots":600,"refinement_logical_generations":216,"annotation_logical_generations":270,
        "batch_count_calls_upper_first_attempt":486,"batch_generation_attempts_upper_with_one_retry":972,
        "decisions_requests":"Artifact-dependent; validation inventory above is available now. Recompute before verification, association and final judging.",
        "bms3_development_reused_in_main":False,"nested_correctness_targets":0}
    # Exact per-comparison cache inventory is available only after the relevant
    # source artifacts exist. No historical Terra receipt is imported here.
    realized={}
    def inventory(phase,specs):
        unique={s["question_id"]:s for s in specs}
        with TemporaryDirectory() as temporary:
            cache=DecisionCache(Path(temporary)/"read-cache.sqlite3",plan["plan_sha256"])
            try:
                path=root/phase/"comparisons.sqlite3"
                if path.exists():
                    for namespace in {s["namespace"] for s in unique.values()}:cache.import_from(path,namespace)
                pending=[s for s in unique.values() if cache.get(s) is None]
                cache_refusals=sum((cache.get(s) or {}).get("status")=="refused" for s in unique.values())
            finally:cache.close()
        return {"complete_cache_hits":len(unique)-len(pending)-cache_refusals,"terminal_refusals":cache_refusals,"potential_missing_questions":len(pending),
            "transport":estimate_decisions(pending) if pending else {"unique_questions":0,"requests_estimate":0,"uncached_usd":"0"},
            "note":"Potential inventory includes conditional row/cell work. Unknown-delivery and exhausted-retry records require review, never automatic resubmission."}
    if plan.get('historical_nested_reuse') or (root/"nested/archive.json").exists():
        d=load(root/"verification/decisions.json") if (root/"verification/decisions.json").exists() else {}
        binding=core.align(plan,root,decisions=d,publish=False)
        realized["verification"]=inventory("verification",[question(c,c["kind"]) for c in binding["requests"].values()])
    if (root/"refinement-packets.json").exists() and len(list((root/"refinement").glob("*/instances/*/sample-*.json")))==216:
        from evaluation.aoe_semantic_posthoc.runner import tables
        from evaluation.aoe_semantic_posthoc.protocol import potential_requests
        slots,_=final_slots(plan,root)
        contexts={fingerprint(c):c for _,table,*_ in tables(slots,plan["evaluation_config"]) for c,_ in potential_requests(table)}
        specs=[]
        with TemporaryDirectory() as temporary:
            cache=DecisionCache(Path(temporary)/"inventory.sqlite3",plan["plan_sha256"])
            try:
                cache.compare_all=lambda values,**kwargs:specs.extend(values)
                Correctness(cache).compare_all(list(contexts.values()))
            finally:cache.close()
        realized["judge"]=inventory("judge",specs)
        decisions=load(root/"association/decisions.json") if (root/"association/decisions.json").exists() else {}
        requested,_=core.association_requests(core.active_alignment(plan,root),core.final_slots(plan,root)[0],decisions)
        realized["association"]=inventory("association",[question(c,c["kind"],namespace="sese-target-association-decisions-v1") for c in requested.values()])
    rates["realized_cache_inventories"]=realized
    save(root / "preflight.json",rates)
    return rates


def report(plan, workspace, root):
    from evaluation.aoe_final_answer import render
    from evaluation.aoe_semantic_posthoc.runner import tables
    from evaluation.aoe import evaluate as deterministic, DETERMINISTIC
    from .main_UQ import EVALUATION_CONFIG
    from statistics import mean
    from random import Random
    from itertools import combinations
    result = core.report(plan,root)
    data = load(root / "report/report.json")
    slots,paths = final_slots(plan,root)
    data["declared_final_targets"] = len(slots)
    verdicts=load(root / "judge/final-evaluations.json")["tables"]
    quality=[]
    for slot,table,normalized,*_ in tables(slots,plan["evaluation_config"]):
        raw=deterministic(slot["record"],slot["prediction"] or {"rows":[]},slot["slot"],load(EVALUATION_CONFIG),DETERMINISTIC)[0]
        sem=verdicts.get(slot["slot"])
        scored=sem and sem["status"]=="scored"
        quality.append({"instance":slot["record"]["record_id"],"task":slot["record"]["task"],"arm":slot["arm"],
            "cohort":slot["cohort"],"slot":slot["slot"],"status":slot["status"],
            "raw_row_f1":raw["rows"]["f1"],"raw_cell_f1":raw["fixed_slot_cells"]["lower"]["f1"],
            "normalized_row_f1":normalized["rows"]["f1"],"normalized_cell_f1":normalized["fixed_slot_cells"]["lower"]["f1"],
            "semantic_row_f1":sem["rows"]["f1"] if scored else None,"semantic_cell_f1":sem["fixed"]["lower"]["f1"] if scored else None})
    metrics=("raw_row_f1","raw_cell_f1","normalized_row_f1","normalized_cell_f1","semantic_row_f1","semantic_cell_f1")
    performance,paired={},{}
    for cohort in ("development","new","all"):
        selected=[r for r in quality if cohort=="all" or r["cohort"]==cohort]
        per_query={}
        for r in selected:per_query.setdefault((r["arm"],r["instance"]),[]).append(r)
        performance[cohort]={}
        for arm in sorted({r["arm"] for r in selected}):
            groups=[g for (a,c),g in per_query.items() if a==arm]
            required=3 if arm in core.ARMS else 1
            performance[cohort][arm]={"queries":len(groups),"slots":sum(map(len,groups)),"metrics":{}}
            for metric in metrics:
                values=[mean(r[metric] for r in g) for g in groups if len(g)==required and all(r[metric] is not None for r in g)]
                performance[cohort][arm]["metrics"][metric]={"support":len(values),"mean":mean(values) if values else None}
        paired[cohort]=[]
        for a,b in combinations(sorted(performance[cohort]),2):
            # BMS-1 has six development cases only; no fabricated comparison support.
            for metric in metrics:
                strata={}
                for case in sorted({r["instance"] for r in selected}):
                    first,second=per_query.get((a,case),[]),per_query.get((b,case),[])
                    if len(first)!=(3 if a in core.ARMS else 1) or len(second)!=(3 if b in core.ARMS else 1):continue
                    if any(r[metric] is None for r in first+second):continue
                    strata.setdefault(first[0]["task"],[]).append((first,second))
                if not strata:continue
                point=mean(mean(r[metric] for r in x)-mean(r[metric] for r in y) for group in strata.values() for x,y in group)
                rng=Random(42);draws=[]
                for _ in range(plan["bootstrap_replicates"]):
                    values=[]
                    for group in strata.values():
                        for x,y in rng.choices(group,k=len(group)):
                            values.append(mean(r[metric] for r in rng.choices(x,k=len(x)))-mean(r[metric] for r in rng.choices(y,k=len(y))))
                    draws.append(mean(values))
                draws.sort()
                paired[cohort].append({"first":a,"second":b,"metric":metric,"queries":sum(map(len,strata.values())),
                    "point":point,"p025":draws[int(.025*len(draws))],"p975":draws[min(len(draws)-1,int(.975*len(draws)))]})
    data["all_final_quality"]=quality
    data["all_condition_performance"]=performance
    data["all_condition_paired_quality"]=paired
    if (root/"association/frozen-assignment-audit.json").exists():
        data["frozen_assignment_diagnostics"]=load(root/"association/frozen-assignment-audit.json")
    data["condition_display_names"] = {a:a for a in ('DR-UQ', *core.ARMS)}
    data["resources"] = status(root)
    data["accounting"] = data["resources"]
    if plan.get('correctness_backend')=='terra-responses-batch':
        data['correctness_backend']='terra-responses-batch'
        data['original_validation_eligible']=False
        data['exploratory_authorization']=data['resources']['exploratory_authorization']
        data['methodology_freeze']=False
    data['semantic_coverage']={'scored':sum(verdicts.get(s['slot'],{}).get('status')=='scored' for s in slots),'targets':len(slots)}
    try:
        require_refinement(plan, root)
        phases_terminal = True
        for phase in ('verification','association'):
            path=root/phase/'progress.json'
            progress=load(path) if path.exists() else {}
            records=list(progress.get('records',{}).values())
            phases_terminal &= bool(progress) and not any(r['state'] in {'not_requested','dispatch_intent','unknown','provider_mismatch'} or r['automatically_retryable'] for r in records)
        unresolved_billing=any(row['reserved'] or row['state'] in {'dispatch_intent','delivery_unknown','provider_mismatch'}
            for rows in data['resources']['attempts_nanodollars'].values() for row in rows)
        terra_complete=(not plan.get('correctness_backend')=='terra-responses-batch' or
            ((root/'judge/progress.json').exists() and load(root/'judge/progress.json')['operational_complete']))
        data['campaign_complete']=bool(len(slots)==240 and (root/'judge/final-evaluations.json').exists() and phases_terminal and not unresolved_billing and terra_complete)
    except ValueError:
        data['campaign_complete']=False
    data["benchmark_warning"] = "Historical DR-UQ only; no BMS or native DeepRead benchmark was acquired."
    data["definitive_validated"] = bool(data["resources"]["validation"] and data["resources"]["validation"]["definitive_validated"])
    save(root / "report/report.json",data)
    render(root / "report",data)
    md=(root/"report/report.md").read_text(encoding="utf-8")
    md="Campaign status: "+("complete" if data["campaign_complete"] else "incomplete; inspect coverage and semantic-phase progress")+".\n\n"+md
    md+="\n## Historical DR-UQ and refinement\n\n"+data["benchmark_warning"]+"\n\n"
    md+="| Cohort | Condition | Queries | Normalized Cell F1 | Semantic Cell F1 | Semantic support |\n|---|---|---:|---:|---:|---:|\n"
    for cohort,arms in performance.items():
        if cohort=="all":continue
        for arm,values in arms.items():
            m=values["metrics"]
            md+=f"| {cohort} | {data['condition_display_names'].get(arm,arm)} | {values['queries']} | {m['normalized_cell_f1']['mean']} | {m['semantic_cell_f1']['mean']} | {m['semantic_cell_f1']['support']} |\n"
    md+="\nNested samples are never correctness targets. Operational completion and semantic coverage are reported separately.\n"
    atomic(root/"report/report.md",md.encode())
    return result


def write_docs(workspace, plan):
    methodology="""# Decisions pilot: frozen methodology and operational boundaries

## Backends and mathematical invariants

The primary semantic backend is Decisions, model gpt-6-luna. The installed OpenAI
SDK stays at 3.59.0 (Decisions resources were introduced in 3.26.0). Provider
documentation: https://developers.openai.com/api/docs/guides/decisions and
https://developers.openai.com/api/reference/python/resources/decisions/methods/create.
The interface in evaluation/decisions/backends.py also exposes responses and
offline_fixture. Responses retains the original generative verifier and forced-choice
judge for separate ablations. Changing the primary backend requires a new plan.

Decisions handles named choice questions; predicate and score parsing are diagnostic.
The documented limit is 400 questions; operational groups use at most eight, with
28 KB wire splitting. Packing audits test requested sizes 1/4/8/16/32/64 and three
orders, reporting the achievable shared-context support. No padding is performed.
Rate limits depend on the account; SDK automatic retries are disabled. Delivery
errors retain reservations and require diagnosis. No Decisions Batch discount applies.
The full input billing bound is 1,050,000 tokens. Above 272,000 input tokens, input
rates double. Output is free. Explicit 30-minute shared-prefix caching is attempted
only for sufficiently long common prefixes; cache hits are never assumed in budgets.

The packing gate requires at least .99 argmax AND merge-authorization agreement,
with zero false merges against available human or provisional synthetic references.
Human-reviewed labels take precedence for the gate; both sources remain separately reported.
Reports preserve threshold crossings, per-class probability deltas and total variation.
The .95 merge threshold is fixed before annotation. Sensitivities .8/.9/.95/.99
are descriptive and never select a favorable threshold after observing comparison
cohort quality. equivalent is the only merge-authorizing class. Model class,
merge authorization, insufficient verification, and technical unresolved remain
separate. Existing deterministic guards and complete-link clustering are retained.
The verifier and frozen-class association never receive gold or correctness labels.
Probabilities do not replace nested empirical frequencies. No estimator is changed.

Correctness is blind to method, arm and UQ. It preserves one-to-one row matching
and fixed-slot F1. Row choices are identity / identity_conflict /
identity_not_established. Six textual grades map to fixed 100/75/50/25/0/0 credits.
The host uses the probability argmax, never .95 thresholding or expected credit
for official F1. Semantic Row F1 and Semantic Cell F1 have separate full-table
validation gates at the same frozen mean/max/rank thresholds. Any audited false
identity, accepted material contradiction or incompatible numeric equivalence blocks
promotion even if mean credit error is small. Expected credit is diagnostic only. Numeric paths select exact
enumerated spans and scales, then validate Decimal arithmetic offline. Unsupported
numeric interpretations remain technically unresolved. Lists use deduplicated
elements and one-to-one matching plus the original partial-credit rule. Receipts
contain raw probabilities, request identifiers, usage and provenance; free-text
explanations, omissions or contradictions are never fabricated. This is a new
versioned backend, not an assertion of identical behavior to the historical judge.

## Reference validity and human audit

270 verifier comparisons use only the six development queries, with query-disjoint
calibration (90) and validation (180). Generated-prediction comparisons and controlled
perturbations have explicit provenance. GPT-6.1 Terra supplies synthetic provisional
proposals via Responses Batch, reasoning low, compact structured output, 2048 cap.
Terra is independent from Luna, but not from the historical Terra correctness judge.
Unreviewed proposals are never called human ground truth. Historical valid residual
numeric cases are sparse, and no real structured-list finals are available; the
extra numeric/list controls are explicitly synthetic and cannot establish real-case
reliability. Luna is both generator and judge: model agreement does not rule out
self-evaluation bias. Cross-generator evidence is currently unavailable.

The initial human assignment contains exactly 36 verifier plus 12 correctness cases,
selected by a fixed seed42 hash at preparation before any Luna output, including
provider smoke. Gate reviews must match those exact case IDs, suites and contexts.
Additional reviews remain separate and cannot replace any missing assigned review.
Reviewers receive context without Luna probabilities or proposed labels. They fill
human_label, human_credit (judge only, 0..100), reviewer and review_status=verified.
The entire extended template is available for a later independent audit. Definite
methodology freeze additionally needs 180 human holdout and 90 human judge cases,
precision confidence bounds, recall, kappa and table-rank targets. Wilson is retained
as an independent-comparison diagnostic; a query-cluster bootstrap is also required
for definitive precision validation. Development has only six queries (three in the
query-disjoint validation partition), so clustered intervals are unstable and may
be degenerate when there are no observed false merges. This additional diagnostic
never blocks the preliminary exploratory gate. Simulation and
model agreement alone can never pass. All thresholds are frozen in plan.json.

## Experimental profile and exclusions

24 queries (6 development, 18 previously inspected comparison), T=N=5, trajectory
concurrency5, Vector2, 20 elementary actions, 21 policy calls. Reliability protections
are enabled for BMS-3. adaptive_stop is false; the standard STOP action is allowed.
Policy output4096; Batch finalization/refinement8192, three replicas per refinement
arm BLIND/SHANNON/SESE. All arms share one nested archive and identical common
payloads, candidates, evidence and frequencies. They differ only in explicit scores.
No online UQ, extra evidence verification, graph consensus, or policy tuning is added.

The six-query BMS-1 control uses the same corrected runtime and caps. The legacy
archive is incompatible, so it may require 150 slots; development BMS-3 is reused
in the main 600-slot acquisition. Development comparison is diagnostic, not a basis
for posthoc policy tuning. DeepRead normal is an independent 24-query native
benchmark: 10 rounds, output16384, per-call input120000/total250000, embeddings
150000/64, Vector2. It is not a resource-matched batching ablation.

Only 264 main final answers plus six BMS-1 control selections are correctness targets.
None of the 750 nested samples is independently sent for gold evaluation. Selection
is first usable in deterministic trajectory/generation order, never best against
gold. The full grid and all original artifacts remain available. Failed predictions
remain explicit; unresolved judge results reduce semantic coverage, never become
extraction error labels. Final-answer uncertainty uses pre-refinement distributions,
with original LOGO/LOTO, common supports and query-clustered bootstrap retained.

## Costs, resume and authorization

All live phases require both a cumulative phase and campaign ceiling and the frozen
plan hash. Before bulk annotation, provider-smoke performs one existing Terra Batch
annotation and two existing Decisions questions outside the frozen blind assignment.
It checks actual request/result envelopes, model identity, input/output/cache usage,
billing reconciliation and durable receipts. It is separately authorized and must
complete live before annotations. A fixture smoke never proves a real provider
contract. No cache-hit rate is guaranteed: zero read/write counts are valid; missing
required fields or unreconciled responses fail closed. Later phases import exact
compatible receipts without copying their charges into a second budget scope. One global writer lock prevents simultaneous phase admission. Append-only
grants allow increases without replacing history. The effective phase ceiling is
the lesser of its grant and campaign funds after every other phase commitment.
Refusals are explicit terminal provider decisions, persisted with their raw answer
and never automatically retried; they do not become semantic distinct/zero-credit
labels. Recoverable invalid responses and unknown deliveries remain separate.
An incomplete verifier cannot publish its completion marker or unlock refinement.
Unknown deliveries and in-flight Batch jobs retain their complete reservations.
Spent and reserved are never reset by resume. Native benchmark cohorts share one
scope; the second cohort subtracts the first cohort's exposure. Original historical
ledgers are read-only and reported separately. An offline preflight cannot verify
the provider account balance or availability of funds.

Batch job intent is persisted before request claims and upload; submission intent
is persisted before the create call. A crash before remote submission resumes the
same job. Unknown submission after dispatch is never automatically resubmitted.
Valid outputs are cached per question or logical generation slot. Known invalid
completed generations permit one bounded retry; unknown delivery never does.
Provider-counted input enforces the 120000 local cap before Batch generation.
Repeated count work is cached for identical payloads. Normal Batch jobs may take
24 hours: run/resume collect completed jobs, then enqueue only missing work.

20 USD is a consumption goal, not an authorization or guarantee. The preflight gives
separate annotation, validation, exploration, nested Batch, refinement Batch,
Decisions association/judge and native benchmark scenarios, plus admission headroom.
Future inventories are conditional on graphs and final tables. Recompute preflight
before each semantic phase and personally approve its ceiling. If a scope exhausts
funds, preserve its artifacts and use resume with an explicit cumulative increase.
"""
    atomic(workspace/"methodology.md",methodology.encode())
    atomic(workspace / "report.md", ("# Decisions/BMS preparation\n\n"
        "No live calls are made by preparation. Frozen plan: `"+plan["plan_sha256"]+"`.\n\n"
        "Terra annotations are synthetic/provisional until independently reviewed. Terra is independent from Luna, not from historical Terra judgments.\n\n"
        "Human initial audit: exactly 36 verifier and 12 judge cases, frozen before all Luna outputs. Additional reviews remain separate. Preliminary pilot eligibility and definitive methodology validation are distinct; simulations cannot pass either live gate.\n\n"
        "Historical DR-UQ nested archives are reused for all 24 instances; new trajectories, BMS controls, DeepRead and nested-finalization are disabled. The 74 unusable historical samples remain explicit and are not recovered or imputed.\n\n"
        "600 historical nested slots, 216 refinement slots and at most 240 final answers are evaluated.\n\n"
        "Input/cache/output rates are frozen in pricing; Decisions never receives the Responses Batch discount. The 20 USD consumption goal is not an approval or guarantee.\n\n"
        "Before bulk annotation, run the separately authorized provider-smoke: one existing Terra Batch annotation and two existing Decisions questions outside the blind audit. Successful receipts are reused, leaving 269 new annotations. The offline fixture cannot establish the real provider contract.\n\nSee smoke.json, prompts.json, equivalence-pack.json, judge-pack.json, human-audit-template.json and commands.ps1. Run preflight after each artifact-dependent stage before choosing a live ceiling.\n").encode())
    commands = r'''# Run from repository root. Preparation/status/report/audit never contact providers.
$py = '.\.venv\Scripts\python.exe'
$prep = 'results/phase2_aoe/decisions-bms3-preparation-v6'
$out = 'results/phase2_aoe/decisions-bms3-live-v3'
& $py -B -m deepreadUQ.main_UQ decisions preflight --workspace $prep --output-root $out
# Full offline simulation uses a separate root and cannot validate the live methodology.
# & $py -B -m deepreadUQ.main_UQ decisions simulate-all --workspace $prep --output-root results/phase2_aoe/decisions-bms3-simulation-v5
# Live phases must be launched individually after inspecting their preflight.
# 0. provider-smoke: launch separately with an explicit phase and campaign ceiling.
#    Resume until its completion.json confirms the real SDK/provider contracts.
#    Its three paid inferences use existing non-audit cases; compatible receipts are reused.
# 1. annotations (Batch): run, then resume until all 270 labels exist (269 new after smoke).
# 2. Copy $out/human-audit-assignment.json to a new human-reviews.json and
#    fill human_label / human_credit (0..100), reviewer, review_status='verified'.
#    The exact 48-case assignment is frozen at preparation, before any Luna outputs.
#    Additional reviews are kept separate and cannot replace a missing assigned review.
# 3. validation-verifier, validation-judge, validation-packing, validation-tables.
# 4. audit --reviews $reviews (offline). Failed gates block the pilot.
# 5. verification (Decisions), refinement (Responses Batch, 216 slots), association (Decisions), judge (Decisions).
# Preflight again before each phase; review artifact-dependent inventories.
# $hash = (Get-Content "$prep/plan.json" -Raw | ConvertFrom-Json).plan_sha256
# $phase = Read-Host 'Phase to execute'
# $campaign = Read-Host 'Explicit cumulative NEW campaign ceiling USD'
# $cap = Read-Host 'Explicit cumulative phase ceiling USD'
# & $py -B -m deepreadUQ.main_UQ decisions run --phase $phase --live --workspace $prep --output-root $out --approve-plan $hash --max-cost-usd $cap --campaign-max-cost-usd $campaign
# & $py -B -m deepreadUQ.main_UQ decisions resume --phase $phase --live --workspace $prep --output-root $out --approve-plan $hash --max-cost-usd $cap --campaign-max-cost-usd $campaign
# $reviews = 'human-reviews.json'
# & $py -B -m deepreadUQ.main_UQ decisions audit --workspace $prep --output-root $out --reviews $reviews
& $py -B -m deepreadUQ.main_UQ decisions status --workspace $prep --output-root $out
# & $py -B -m deepreadUQ.main_UQ decisions report --workspace $prep --output-root $out
'''
    commands=commands.replace('results/phase2_aoe/decisions-bms3-preparation-v6',workspace.resolve().as_posix()).replace('decisions-bms3-live-v3','decisions-bms3-live-v5')
    atomic(workspace / "commands.ps1",commands.encode("utf-8-sig"))


def simulate_all(plan,workspace,root):
    """Exercise the complete 24-query pipeline with all network entry points blocked."""
    from unittest.mock import patch
    def forbidden(*args,**kwargs):
        raise AssertionError("network dispatch forbidden in end-to-end simulation")
    save(root/"mode.json",{"plan_sha256":plan["plan_sha256"],"live":False},immutable=True)
    with patch("openai.OpenAI",forbidden),patch("llm.OpenAI",forbidden),patch("llm.request_payload",forbidden):
        provider_smoke(plan,workspace,root,None,live=False)
        annotations(plan,workspace,root,None,live=False)
        for phase in ("validation-verifier","validation-judge","validation-packing","validation-tables"):
            validate_stage(plan,workspace,root,phase,None,live=False)
        for phase in ("bms1-development","bms3-development"):
            explore(plan,workspace,root,phase,None,live=False)
        finalize_nested(plan,root,None,live=False)
        development_comparison(plan,root,None,live=False)
        explore(plan,workspace,root,"bms3-comparison",None,live=False)
        finalize_nested(plan,root,None,live=False)
        verifier(plan,root,None,live=False)
        refinement(plan,root,None,live=False)
        association(plan,root,None,live=False)
        native_benchmark(plan,workspace,root,None,live=False)
        judged=judge(plan,root,None,live=False)
        reported=report(plan,workspace,root)
        # A second pass must reuse every completed generative slot.
        before={str(p):digest_bytes(p.read_bytes()) for p in root.glob("*/jobs/*.json")}
        annotations(plan,workspace,root,None,live=False)
        finalize_nested(plan,root,None,live=False)
        refinement(plan,root,None,live=False)
        after={str(p):digest_bytes(p.read_bytes()) for p in root.glob("*/jobs/*.json")}
        if before!=after or Decimal(status(root)["total_committed_usd"])!=0:
            raise ValueError("offline resume duplicated a job or recorded live expenditure")
    result={"simulated":True,"provider_calls":0,"judged":judged,**reported,"resume_reused_all_batch_jobs":True,
        "live_validation_eligible":False,"status":status(root)}
    save(root/"simulation.json",result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("prepare","migrate","preflight","recover-smoke","audit","validate","run","resume","status","report","simulate","simulate-all"))
    parser.add_argument('--hybrid',action='store_true')
    parser.add_argument('--source-workspace',type=Path)
    parser.add_argument('--authorize-limited-evidence',action='store_true')
    parser.add_argument('--source-root',type=Path)
    parser.add_argument("--workspace",type=Path,default=DEFAULT)
    parser.add_argument("--output-root",type=Path,default=LIVE)
    parser.add_argument("--phase",choices=PHASES)
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--simulate",action="store_true")
    parser.add_argument("--reviews",type=Path)
    parser.add_argument("--approve-plan")
    parser.add_argument("--max-cost-usd")
    parser.add_argument("--campaign-max-cost-usd")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            if args.hybrid:
                if args.source_root is None or args.source_workspace is None:
                    raise ValueError('hybrid preparation requires --source-root and --source-workspace')
                from .hybrid_pilot import prepare as prepare_hybrid
                value=prepare_hybrid(args.workspace,args.source_workspace,args.source_root)
            else:value = prepare(args.workspace)
            result = {"prepared":str(args.workspace),"plan_sha256":value["plan_sha256"]}
        else:
            plan = verify(args.workspace)
            root = args.output_root.resolve()
            if root == args.workspace.resolve() or args.workspace.resolve() in root.parents or root in args.workspace.resolve().parents:
                raise ValueError("use separate preparation and execution roots")
            if root.exists() and any(p.name in {"manifest.json","campaign.json","historical-alignment.json"} for p in root.iterdir()):
                raise ValueError("historical experiment root cannot be reused")
            if args.command == "status":
                result = status(root)
            elif args.command=='migrate':
                if plan.get('correctness_backend')!='terra-responses-batch':raise ValueError('migrate requires a frozen hybrid plan')
                from .hybrid_pilot import migrate
                result=migrate(plan,args.workspace,root)
            elif args.command == 'recover-smoke':
                if args.source_root is None:
                    raise ValueError('--source-root is required')
                result=recover_smoke(plan,args.workspace,root,args.source_root)
            elif args.command == "preflight":
                result = preflight(plan,args.workspace,root)
            elif args.command == "report":
                result = report(plan,args.workspace,root)
            elif args.command == "simulate-all":
                result=simulate_all(plan,args.workspace,root)
            elif args.command == "audit":
                result=validation_report(args.workspace,root,reviews=args.reviews,
                    live=(root/"mode.json").exists() and load(root/"mode.json")["live"])
            else:
                if args.live == args.simulate or not args.phase:
                    raise ValueError("execution requires a phase and exactly one of --live/--simulate")
                if args.phase in plan.get("disabled_phases", []):
                    raise ValueError(f"phase {args.phase} is disabled in this Hard SeSE-only Decisions campaign; historical DR-UQ archives are reused")
                save(root / "mode.json", {"plan_sha256":plan["plan_sha256"],"live":args.live},immutable=True)
                if args.live and args.phase not in {"provider-smoke","annotations","validation-verifier","validation-judge","validation-packing","validation-tables"}:
                    if plan.get('correctness_backend')=='terra-responses-batch':
                        from .hybrid_pilot import authorize_exploration
                        # The authorization is separate from the immutable failed validation.
                        authorize_exploration(plan,root,args.authorize_limited_evidence)
                    elif not (root / "validation-report.json").exists() or not load(root / "validation-report.json")["exploratory_eligible"]:
                        raise ValueError("preliminary human-audited validation has not authorized the exploratory profile")
                if args.live and args.phase=="bms3-comparison" and not (root/"development-comparison/completion.json").exists():
                    raise ValueError("publish the six-query BMS-1/BMS-3 comparison before extending the main acquisition")
                def execute(budget):
                    if args.phase=="provider-smoke":
                        return provider_smoke(plan,args.workspace,root,budget,live=args.live)
                    if args.phase == "annotations" or args.phase.startswith("validation-"):
                        return validate_stage(plan,args.workspace,root,args.phase,budget,live=args.live,reviews=args.reviews)
                    if args.phase in REALTIME:
                        return explore(plan,args.workspace,root,args.phase,budget,live=args.live)
                    if args.phase == "development-comparison":
                        return development_comparison(plan,root,budget,live=args.live)
                    if args.phase == "nested-finalization":
                        return finalize_nested(plan,root,budget,live=args.live)
                    if args.phase == "verification":
                        return verifier(plan,root,budget,live=args.live)
                    if args.phase == "refinement":
                        return refinement(plan,root,budget,live=args.live)
                    if args.phase == "association":
                        return association(plan,root,budget,live=args.live)
                    if args.phase == "deepread-benchmark":
                        return native_benchmark(plan,args.workspace,root,budget,live=args.live)
                    return judge(plan,root,budget,live=args.live)
                if args.live:
                    with authorize(root,plan,args) as budget:
                        if plan.get('correctness_backend')=='terra-responses-batch':
                            save(root/'exploratory-authorization.json',authorize_exploration(plan,root,args.authorize_limited_evidence),immutable=True)
                        result = execute(budget)
                else:
                    result = execute(None)
                if result is None:
                    result = status(root)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return result
    except (ValueError,OSError) as exc:
        parser.error(str(exc))
    except CampaignStop as exc:
        parser.error(f"{exc.status}: {exc}; preserve artifacts and resume with explicit cumulative ceilings")


if __name__ == "__main__":
    main()
