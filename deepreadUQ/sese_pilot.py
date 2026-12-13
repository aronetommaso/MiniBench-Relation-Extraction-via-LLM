"""Prepare and execute the isolated Hard SeSE and final-answer-only AOE pilot."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

from evaluation.common import canonical, digest_bytes, fingerprint
from experiments.persistence import save, atomic, writer_lock
from experiments.accounting import CampaignStop, Ledger, amount, pricing_table
from .artifacts import RunStore, load
from .campaign import committed
from .main_UQ import ROOT, OUTPUT, configuration, select, data_contract, preflight, freeze_holdout
from .sampling import get_client, graph_path, response_status
from .reliability import recorded_calls, integrity, selection
from .semantic_alignment import DEFAULT as ALIGNMENT_CONFIG, build_alignment, semantic_graph, VERSION as ALIGNMENT_VERSION
from .semantic_uncertainty import calculate


VERSION = "aoe-hard-sese-final-answer-v1"
DEFAULT = OUTPUT / "hard-sese-preparation-v5"
LIVE = OUTPUT / "hard-sese-live-v2"
ARMS = ("DR-REFINE-BLIND", "DR-REFINE-SHANNON", "DR-REFINE-SESE")
PHASES = ("nested", "verification", "refinement", "judge", "association")


def code_hashes():
    paths = [*sorted((ROOT / "deepreadUQ").glob("*.py")), *sorted((ROOT / "evaluation").glob("*.py")),
             *sorted((ROOT / "evaluation/aoe_semantic_posthoc").glob("*.py")),
             *sorted((ROOT / "evaluation/aoe_study").glob("*.py")),
             *sorted((ROOT / "methods").glob("deepread*.py")),
             ROOT / "llm.py", ROOT / "prompts.py", ROOT / "benchmark.py", ROOT / "aoe_sampling.py",
             ROOT / "experiments/accounting.py", ROOT / "experiments/persistence.py"]
    return {str(p.relative_to(ROOT)): digest_bytes(p.read_bytes()) for p in paths}


def source_records(plan):
    return [("development", "pilot", select("pilot", plan["development_ids"])),
            ("comparison", "test", select("test", plan["comparison_ids"]))]


def historical_cost_anchors(cfg, pricing, nested):
    """Operational extrapolations are planning anchors, never spending guarantees."""
    previous = load(OUTPUT / "runtime-reliability-preparation-v2/preflight.json")["micro-pilot"]
    embeddings = sum(amount(v["embedding_projection_upper_usd"]) for v in nested.values())
    refinement = load(OUTPUT / "expanded-refinement-live-v1/dr-refine-blind/resources.json")["generation"]
    price = pricing_table(pricing)[cfg["provider"], cfg["model"], "generation"]
    average_input = Decimal(refinement["usage"]["input_tokens"]["known_subtotal"]) / refinement["logical_calls"]
    refinement_full = 216 * (average_input * amount(price["input_rate"]) + 8192 * amount(price["output_rate"])) / 1000000
    headroom = max(amount(v["finalization_and_concurrent_policy_headroom_per_instance_usd"]) for v in nested.values())
    return {"nested_generation_operational_usd": "0",
        "nested_generation_cautious_usd": "0",
        "historical_nested_generation_reference_usd": str(4 * amount(previous["historical_operational_generation_usd"])),
        "embedding_contractual_upper_usd": str(embeddings),
        "refinement_historical_216_calls_usd": str(3 * amount(refinement["estimated_cost_usd"])),
        "refinement_historical_input_full_8192_output_usd": str(refinement_full),
        "refinement_same_input_full_output_and_one_retry_usd": str(2 * refinement_full),
        "historical_refinement_mean_input_tokens": str(average_input),
        "nested_concurrent_admission_headroom_usd": "0",
        "nested_cautious_consumption_plus_admission_headroom_usd": "0",
        "uncertainties": ["Semantic class payloads may exceed historical refinement input sizes.",
            "Equivalence verification and final judging require conditional cache-aware preflights.",
            "Historical runtime estimates cover six development queries, scaled to 24; task complexity varies.",
            "Contractual reservations are admission headroom, not predicted charges or an approved budget."],
        "authorization": "No budget has been approved for this new campaign; each paid phase is explicitly authorized."}


def prepare(workspace):
    old = load(OUTPUT / "expanded-refinement-ready-v1/manifest.json")
    cfg = configuration(None, "DR-UQ")
    cfg.update(old["nested_config"])
    cfg.update(runtime_protocol="reliability-v1", max_policy_output_tokens=4096, max_final_output_tokens=8192,
               historical_nested_reuse=True, disabled_live_phases=["nested", "development-bms1", "development-bms3", "bms3-comparison", "bms1-vs-bms3"])
    pricing = load(ROOT / cfg["pricing"])
    records = {"development": select("pilot", old["development_ids"]), "comparison": select("test", old["new_ids"])}
    nested = {name: preflight(cfg, rows, pricing_table(pricing, live=True)) for name, rows in records.items()}
    historical_roots = {"development": OUTPUT / "aoe-scientific-live-dr-uq",
                        "comparison": OUTPUT / "expanded-refinement-live-v1/nested-expanded-v1"}
    missing_samples, unusable_samples = [], []
    for cohort, _, rows in (("development", "pilot", records["development"]), ("comparison", "test", records["comparison"])):
        source = historical_roots[cohort]
        for record in rows:
            case = record["record_id"]
            for t in range(1, 6):
                for n in range(1, 6):
                    path = source / "instances" / case / "trajectories" / str(t) / f"sample-{n}.json"
                    if not path.exists():
                        missing_samples.append({"cohort": cohort, "instance": case, "trajectory": t, "generation": n})
                    else:
                        try:
                            sample = load(path)
                            if sample.get("prediction") is None:
                                unusable_samples.append({"cohort": cohort, "instance": case, "trajectory": t, "generation": n,
                                                         "reason": sample.get("status", "null_prediction")})
                        except (OSError, ValueError):
                            unusable_samples.append({"cohort": cohort, "instance": case, "trajectory": t, "generation": n,
                                                     "reason": "unreadable_sample"})
    billing = Ledger({"max_generation_attempts": 100000, "max_cost_usd": "10000000"}, pricing_table(pricing, live=True))
    reserve = amount(billing.reserve("generation", cfg["provider"], {"model": cfg["model"], "max_output_tokens": 8192})[0])
    plan = {"version": VERSION, "config": cfg, "alignment_config": ALIGNMENT_CONFIG,
        "development_ids": old["development_ids"], "comparison_ids": old["new_ids"],
        "cohort_note": "Previously examined comparison cohort; no independent held-out claim",
        "dataset": {name: data_contract("pilot" if name == "development" else "test", rows) for name, rows in records.items()},
        "evaluation_config": old["evaluator"], "pricing": pricing, "code": code_hashes(),
        "workspace": str(workspace.resolve()), "query_error_threshold": .5, "query_sensitivity": [.25, .75, 1.0],
        "cell_error_credit_threshold": 1.0, "cell_sensitivity": .5, "bootstrap_replicates": 1000, "seed": 42,
        "arms": list(ARMS), "refinement_replicates": 3, "final_answers_upper": 240,
        "preflight": {"nested": {"status": "disabled_historical_reuse", "sources": {
                "development": str(OUTPUT / "aoe-scientific-live-dr-uq"),
                "comparison": str(OUTPUT / "expanded-refinement-live-v1/nested-expanded-v1")},
                "missing_samples": missing_samples, "unusable_samples": unusable_samples,
                "new_generation_requests": 0, "new_policy_requests": 0},
            "nested_slots": 600, "nested_generation_requests_upper": 0,
            "nested_policy_requests_upper": 0, "nested_finalization_slots": 600,
            "nested_finalization_attempts_upper": 1200,
            "operational_anchors": historical_cost_anchors(cfg, pricing, nested),
            "refinement": {"logical_slots": 216, "requests_without_retry": 216, "requests_with_one_retry_upper": 432,
                           "reservation_per_call_usd": str(reserve), "contractual_upper_usd": str(432 * reserve)},
            "alignment": {"local_api_cost_usd": "0", "candidate_mode": "lexical", "scope": "predictions-query-schema only"},
            "verification": {"status": "conditional_on_nested_graphs", "batch_size": 4, "attempts_per_comparison": 2},
            "judge": {"logical_final_answers_upper": 240, "nested_targets_forbidden": True, "transport": "original",
                      "status": "conditional_on_final_tables; cache-aware exact preflight after outputs"},
            "audit": {"default_paid_requests": 0, "status": "separately authorized if needed"}},
        "runtime_archive_reuse": "Historical DR-UQ nested archives are the frozen source for this Hard SeSE-only campaign; missing samples remain explicit and are never regenerated.",
        "historical_recovery_overlay": "analysis only; not eligible as homogeneous pilot acquisition"}
    plan["plan_sha256"] = fingerprint(plan)
    with writer_lock(workspace):
        save(workspace / "plan.json", plan, immutable=True)
        save(workspace / "nested.json", cfg, immutable=True)
        save(workspace / "alignment.json", ALIGNMENT_CONFIG, immutable=True)
        save(workspace / "freeze.json", freeze_holdout(cfg, old["development_ids"]), immutable=True)
        save(workspace / "instances.json", [{"instance": r["record_id"], "cohort": name, "task": r["task"]}
            for name, rows in records.items() for r in rows], immutable=True)
        save(workspace / "preflight.json", plan["preflight"], immutable=True)
        write_docs(workspace, plan)
    return plan


def verify(workspace):
    plan = load(workspace / "plan.json")
    if fingerprint({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"] or plan["code"] != code_hashes():
        raise ValueError("frozen pilot plan or implementation changed")
    if plan["workspace"] != str(workspace.resolve()) or load(workspace / "nested.json") != plan["config"]:
        raise ValueError("pilot workspace or effective configuration changed")
    for cohort, split, records in source_records(plan):
        if data_contract(split, records) != plan["dataset"][cohort]:
            raise ValueError("pilot dataset changed")
    return plan


def sql_commitment(path):
    from evaluation.aoe_study.judge import Ledger as JudgeLedger
    if not path.exists():
        return Decimal(0)
    with JudgeLedger(path, read_only=True) as db:
        value = db.db.execute("SELECT COALESCE(SUM(spent+reserved),0) FROM attempts").fetchone()[0]
    return Decimal(value) / 1000000000


def stage_commitment(root, phase):
    if phase == "nested":
        return sum((committed(root / phase / cohort) for cohort in ("development", "comparison")), Decimal(0))
    if phase == "refinement":
        return sum((committed(root / phase / arm.lower()) for arm in ARMS), Decimal(0))
    return sql_commitment(root / phase / "comparisons.sqlite3")


@contextmanager
def spending(root, plan, args):
    """Append explicit monotone authorizations, preserving every prior grant and charge."""
    if args.approve_plan != plan["plan_sha256"]:
        raise ValueError("live phase requires the frozen plan hash")
    total, phase_cap = amount(args.campaign_max_cost_usd or "0"), amount(args.max_cost_usd or "0")
    if total <= 0 or phase_cap <= 0:
        raise ValueError("positive cumulative campaign and phase ceilings are required")
    with writer_lock(root / ".campaign"):
        binding = {"plan_sha256": plan["plan_sha256"], "version": VERSION}
        save(root / ".campaign/binding.json", binding, immutable=True)
        grants = sorted((root / ".campaign/grants").glob("*.json"))
        previous, last = None, None
        for path in grants:
            grant = load(path)
            if grant["previous_sha256"] != previous or fingerprint({k: v for k, v in grant.items() if k != "sha256"}) != grant["sha256"]:
                raise ValueError("campaign authorization chain changed")
            previous, last = grant["sha256"], grant
        if last and total < amount(last["campaign_max_cost_usd"]):
            raise ValueError("cumulative campaign ceiling cannot decrease")
        prior_phase = [load(p) for p in grants if load(p)["phase"] == args.phase]
        if prior_phase and phase_cap < max(amount(g["phase_max_cost_usd"]) for g in prior_phase):
            raise ValueError("cumulative phase ceiling cannot decrease")
        costs = {p: stage_commitment(root, p) for p in PHASES}
        if sum(costs.values()) > total or costs[args.phase] > phase_cap:
            raise ValueError("authorized ceiling is below existing costs and held reservations")
        body = {"plan_sha256": plan["plan_sha256"], "phase": args.phase,
                "campaign_max_cost_usd": str(total), "phase_max_cost_usd": str(phase_cap),
                "previous_sha256": previous, "prior_commitments": {p: str(v) for p, v in costs.items()}}
        grant = {**body, "sha256": fingerprint(body)}
        save(root / ".campaign/grants" / f"{len(grants) + 1:04d}.json", grant, immutable=True)
        remaining = total - sum(v for p, v in costs.items() if p != args.phase)
        yield str(min(remaining, phase_cap))


def acquire(plan, prepared, root, budget, *, live, phase_budget=None):
    from .main_UQ import run
    for cohort, split, records in source_records(plan):
        other = "comparison" if cohort == "development" else "development"
        available = str(amount(budget) - committed(root / "nested" / other)) if live else None
        destination = root / "nested" / cohort
        if (destination / "summary.json").exists():
            manifest = load(destination / "manifest.json")
            if manifest["config"] != plan["config"] or manifest["dataset"] != plan["dataset"][cohort]:
                raise ValueError("completed nested cohort is incompatible")
            continue
        run(SimpleNamespace(command="run", config=prepared / "nested.json", condition="DR-UQ", split=split,
            instance=[r["record_id"] for r in records], live=live, max_cost_usd=phase_budget or available, campaign_plan=None,
            effective_cost_usd=available,
            freeze=prepared / "freeze.json" if split == "test" else None,
            output_root=root / "nested", experiment_id=cohort, cold_embedding_cache=True,
            resume=(destination / "manifest.json").exists()))
    archive = {"version": VERSION, "plan_sha256": plan["plan_sha256"], "config": plan["config"], "live": live,
               "cohorts": {c: str(root / "nested" / c) for c in ("development", "comparison")}}
    save(root / "nested/archive.json", archive, immutable=True)
    return archive


def archive_sources(plan, root, *, historical=False):
    if historical or plan.get("historical_nested_reuse") or plan.get("config", {}).get("historical_nested_reuse"):
        return {"development": OUTPUT / "aoe-scientific-live-dr-uq",
                "comparison": OUTPUT / "expanded-refinement-live-v1/nested-expanded-v1"}
    archive = load(root / "nested/archive.json")
    if archive["config"] != plan["config"] or archive["plan_sha256"] != plan["plan_sha256"]:
        raise ValueError("nested archive is not the frozen homogeneous reliability archive")
    sources = {c: Path(p) for c, p in archive["cohorts"].items()}
    expected_code = None
    for cohort, split, records in source_records(plan):
        manifest = load(sources[cohort] / "manifest.json")
        if manifest["config"] != plan["config"] or manifest["dataset"] != plan["dataset"][cohort] or manifest["split"] != split:
            raise ValueError("incompatible nested cohort")
        if manifest["instances"] != [r["record_id"] for r in records]:
            raise ValueError("incompatible nested query inventory")
        if expected_code is not None and manifest["code"] != expected_code:
            raise ValueError("mixed nested runtime implementations")
        expected_code = manifest["code"]
    return sources


def graph_groups(source, case, *, mode="normalized", omit=None):
    groups = [[] for _ in range(5)]
    refs = []
    for t in range(1, 6):
        for n in range(1, 6):
            if omit and t == omit[0] and (omit[1] is None or n == omit[1]):
                continue
            sample_path = source / "instances" / case / "trajectories" / str(t) / f"sample-{n}.json"
            sample = load(sample_path)
            if sample["prediction"] is None:
                continue
            path = graph_path(sample_path, mode)
            groups[t - 1].append(load(path))
            refs.append({"path": str(path), "sha256": digest_bytes(path.read_bytes()), "trajectory": t, "generation": n})
    return groups, refs


def align(plan, root, *, historical=False, decisions=None, development_only=False, publish=True):
    sources = archive_sources(plan, root, historical=historical)
    outputs, robust = {}, {}
    requests = {}
    for cohort, split, records in source_records(plan):
        if development_only and cohort != "development":
            continue
        for record in records:
            groups, refs = graph_groups(sources[cohort], record["record_id"])
            result = calculate(groups, record["query"], record["table_schema"], config=plan["alignment_config"], decisions=decisions)
            result["original_graph_references"] = refs
            outputs[record["record_id"]] = result
            requests.update(result["alignment"]["requests"])
            picked = selection(sources[cohort] / "instances" / record["record_id"], 5, 5)["fallback"]
            if picked is not None:
                robust[record["record_id"]] = {}
                for mode, omit in (("leave-one-generation-out", (picked["trajectory"], picked["generation"])),
                                   ("leave-one-trajectory-out", (picked["trajectory"], None))):
                    allowed, refs = graph_groups(sources[cohort], record["record_id"], omit=omit)
                    value = calculate(allowed, record["query"], record["table_schema"], config=plan["alignment_config"], decisions=decisions)
                    value["original_graph_references"] = refs
                    robust[record["record_id"]][mode] = value
                    requests.update(value["alignment"]["requests"])
    binding = {"version": VERSION, "plan_sha256": plan["plan_sha256"], "historical": historical,
        "development_only": development_only, "results": outputs, "robustness": robust, "requests": requests}
    signature = fingerprint(binding)
    folder = root / "alignments" / signature
    save(folder / "manifest.json", binding, immutable=True)
    pointer = {"path": str(folder), "sha256": signature}
    if not historical and not decisions and not (root / "deterministic-alignment.json").exists():
        save(root / "deterministic-alignment.json", pointer, immutable=True)
    if publish:
        if not historical and (root / "refinement-packets.json").exists() and load(root / "refinement-packets.json")["alignment_sha256"] != signature:
            raise ValueError("sampled classes are frozen by refinement; use final-target association instead")
        save(root / ("historical-alignment.json" if historical else "active-alignment.json"), pointer)
    from evaluation.aoe_semantic_posthoc.runner import SETTINGS
    estimates = [(len(canonical(c)) + 3) // 4 for c in requests.values()]
    estimated_cost = sum((Decimal(t + 700) * Decimal(SETTINGS["pricing"]["input_ceiling_per_million"]) +
                          512 * Decimal(SETTINGS["pricing"]["output_per_million"])) / 1000000 for t in estimates)
    frames = [*outputs.values(), *(v for values in robust.values() for v in values.values())]
    items = sum(sum(len(r["alignment"][k]["items"]) for k in ("records", "entities", "values")) for r in frames)
    save(root / "alignment-preflight.json", {
        "artifact": str(folder), "queries": len(outputs), "api_calls": 0,
        "deterministic_classes": {case: {k: v["alignment"][k]["diagnostics"] for k in ("records", "entities", "values")}
                                   for case, v in outputs.items()},
        "unique_initial_comparisons": len(requests), "verifier_attempts_upper": 2 * len(requests),
        "initial_batches_without_retry_upper": sum((n + 3) // 4 for n in Counter(c["kind"] for c in requests.values()).values()),
        "initial_token_count_calls_upper": 2 * len(requests),
        "estimated_comparison_input_tokens": sum(t + 700 for t in estimates),
        "maximum_output_tokens_per_comparison": 512,
        "point_transport_full_output_scenario_usd": str(estimated_cost),
        "conditional_comparison_upper_all_frames": plan["alignment_config"]["candidate_neighbors"] * items,
        "unresolved_comparisons": sum(d["verdict"] is None for r in outputs.values() for k in ("records", "entities", "values")
                                      for d in r["alignment"][k]["decisions"]),
        "note": "Cell comparisons are rebuilt after record verification. New conditional scopes are separately recorded in the same bounded phase."})
    if historical and development_only and publish:
        development_audit(plan, root, binding)
    return binding


def development_audit(plan, root, binding):
    """Gold-free calibration and cost proxy on the six development queries only."""
    from llm import measure_request
    client = get_client(plan["config"], None, None, final=True)
    source = archive_sources(plan, root, historical=True)["development"]
    audit = alignment_audit(binding)
    for case, result in binding["results"].items():
        bundle = refinement_packet(source, case, plan["config"], result)
        packet, _ = compact_context(bundle["common"])
        if expand_context(packet) != bundle["common"]:
            raise ValueError("compact feedback lost information")
        audit[case]["payload_parity_sha256"] = parity(bundle)
        audit[case]["input_tokens"] = {arm: measure_request(client.text_request(refinement_messages(bundle, arm), 8192))[1] for arm in ARMS}
        audit[case]["all_arms_fit_input_cap"] = max(audit[case]["input_tokens"].values()) <= plan["config"]["max_input_tokens"]
        audit[case]["review_examples"] = {kind: [
            {"members": [result["alignment"][kind]["items"][m]["value"] for m in cls["members"]], "scope": cls["scope"]}
            for cls in list(result["alignment"][kind]["classes"].values())[:3]] for kind in ("entities", "records", "values")}
    save(root / "development-audit.json", {"queries": audit, "api_calls": 0,
        "false_merges_and_splits": "Controlled fixtures pass; real semantic mistakes require manual class review or separately authorized verification.",
        "comparison_cohort_used_for_calibration": False})
    lines = ["# Development-only semantic alignment audit", "", "No correctness references or API calls were used for alignment.", "",
        "| Query | Structural graph classes | Semantic graph classes | BLIND input | SHANNON input | SeSE input | Fits all arms |",
        "|---|---:|---:|---:|---:|---:|---|"]
    for case, row in audit.items():
        values = row["input_tokens"]
        lines.append(f"| {case} | {row['graph_classes_structural']} | {row['graph_classes_semantic']} | "
            f"{values[ARMS[0]]} | {values[ARMS[1]]} | {values[ARMS[2]]} | {row['all_arms_fit_input_cap']} |")
    pre = load(root / "alignment-preflight.json")
    lines += ["", f"Initial unique comparisons including target-exclusion frames: {pre['unique_initial_comparisons']}.",
        f"At most {pre['initial_batches_without_retry_upper']} initial batches before retries and conditional record/cell comparisons.",
        f"Point-transport input estimate with full output: USD {pre['point_transport_full_output_scenario_usd']} for six historical development cases.",
        "This is a cost proxy, not the realized 24-query verifier preflight. Dictionary compaction is lossless and identical across arms.",
        "Deterministic canonicalization alone leaves these full graph partitions unchanged. No semantic-verifier effectiveness is claimed before its separately authorized execution.", ""]
    atomic(root / "development-audit.md", "\n".join(lines).encode())


def active_alignment(plan, root):
    pointer = load(root / "active-alignment.json")
    binding = load(Path(pointer["path"]) / "manifest.json")
    if fingerprint(binding) != pointer["sha256"] or binding["plan_sha256"] != plan["plan_sha256"]:
        raise ValueError("frozen semantic alignment changed")
    for data in binding["results"].values():
        for ref in data["original_graph_references"]:
            if digest_bytes(Path(ref["path"]).read_bytes()) != ref["sha256"]:
                raise ValueError("alignment source graph changed")
    return binding


def verify_semantics(plan, root, budget, *, historical=False, development_only=False):
    if not historical and (root / "refinement-packets.json").exists():
        raise ValueError("refinement already froze the sampled classes; use the association phase")
    from openai import OpenAI
    from llm import API_URLS, live_settings
    from evaluation.aoe_semantic_posthoc.runner import SETTINGS
    from evaluation.aoe_study.judge import OpenAITransport, convert_cost
    from evaluation.comparison_cache import ComparisonCache, VERIFIER_PROMPT, verifier_schema, validate_equivalence
    folder = root / "verification"
    folder.mkdir(parents=True, exist_ok=True)
    namespace = "aoe-generated-equivalence-v1"
    cache = ComparisonCache(folder / "comparisons.sqlite3", plan["plan_sha256"], SETTINGS,
        namespace, VERIFIER_PROMPT, verifier_schema, validate_equivalence)
    prior = cache.ledger.db.execute("SELECT budget FROM approvals WHERE plan=?", (plan["plan_sha256"],)).fetchone()
    cache.effective_limit = convert_cost(budget)
    cache.ledger.authorize(plan["plan_sha256"], max(cache.effective_limit, prior[0] if prior else 0), bool(prior))
    _, key = live_settings(ROOT / ".env", model_override=SETTINGS["model"], provider="openai")
    if not key:
        cache.close()
        raise ValueError("semantic verifier credentials missing")
    try:
        with OpenAI(api_key=key, base_url=API_URLS["openai"], max_retries=0, timeout=SETTINGS["timeout_seconds"]) as client:
            cache.transport = OpenAITransport(client, key, SETTINGS)
            decisions = {}
            for kind_group in ({"entity"}, {"record"}, {"cell"}):
                binding = align(plan, root, historical=historical, decisions=decisions, development_only=development_only, publish=False)
                contexts = {k: c for k, c in binding["requests"].items() if c["kind"] in kind_group}
                for _ in range(2):
                    cache.compare_all(list(contexts.values()), batch_size=4)
                for k, context in contexts.items():
                    value = cache.get(context)
                    if value is not None:
                        decisions[k] = value
            save(folder / "decisions.json", decisions)
            result = align(plan, root, historical=historical, decisions=decisions, development_only=development_only)
            save(folder / ("historical-completion.json" if historical else "completion.json"), {
                "alignment_sha256": fingerprint(result), "decisions": len(decisions),
                "unresolved": sum(k not in decisions for k in result["requests"]),
                "note": "Unresolved pairs do not merge; known invalid replies have at most two attempts."})
            return result
    finally:
        cache.close()


def refinement_packet(source, case, cfg, result):
    from .refinement import build_bundle
    bundle = build_bundle(source, case, cfg, load)
    picked = selection(source / "instances" / case, 5, 5)
    bundle["common"]["original_table"] = picked["fallback"]["prediction"] if picked["fallback"] else None
    rows, indexes, graphs = [], {}, []
    for t, group in enumerate(result["semantic_graphs"], 1):
        references = [r for r in result["original_graph_references"] if r["trajectory"] == t]
        for graph, reference in zip(group, references, strict=True):
            refs = []
            for row in graph["original_rows"]:
                key = canonical(row)
                if key not in indexes:
                    indexes[key] = len(rows)
                    rows.append(row)
                refs.append(indexes[key])
            graphs.append({"trajectory": t, "generation": reference["generation"],
                           "original_signature": graph["original_graph"], "rows": refs})
    bundle["common"]["sampled_graphs"] = graphs
    bundle["common"]["sampled_row_dictionary"] = rows
    bundle["common"]["semantic_classes"] = {kind: {
        "items": result["alignment"][kind]["items"], "classes": result["alignment"][kind]["classes"]}
        for kind in ("records", "entities", "values")}
    frequencies = {}
    annotations = {"structural": {"rows": {}, "cells": {}}, "semantic": {"rows": {}, "cells": {}}}
    for key, candidate in result["candidate_frame"].items():
        frequencies[key] = {"original_record_ids": candidate["original_record_ids"],
            "comparable_projection": candidate["comparable_projection"],
            "structural_rows": candidate["structural"]["frequencies"], "semantic_rows": candidate["semantic"]["frequencies"],
            "cells": {col: {kind: values[kind]["frequencies"] for kind in ("structural", "semantic")}
                      for col, values in candidate["cells"].items()}}
        for kind in annotations:
            annotations[kind]["rows"][key] = {field: candidate[kind][field] if candidate["comparable_projection"] else None
                                               for field in ("u_tot", "u_gen", "u_exploration")}
            annotations[kind]["cells"][key] = {col: {field: values[kind][field] if values["comparable_projection"] else None
                for field in ("u_tot", "u_gen", "u_exploration")} for col, values in candidate["cells"].items()}
    bundle["common"]["candidate_frequencies"] = frequencies
    bundle["annotations"] = annotations
    bundle["provenance"]["selection"] = picked
    return bundle


def compact_context(common):
    """Lossless, arm-independent dictionaries for repeated text and JSON subtrees."""
    strings = Counter()
    subtrees, subtree_values = Counter(), {}
    def collect(value):
        if isinstance(value, (list, dict)):
            key = canonical(value)
            if len(key) >= 80:
                subtrees[key] += 1
                subtree_values[key] = value
        if isinstance(value, str):
            strings[value] += 1
        elif isinstance(value, list):
            for entry in value:
                collect(entry)
        elif isinstance(value, dict):
            for key, entry in value.items():
                strings[key] += 1
                collect(entry)
    collect(common)
    prefix = "$S:"
    while any(s.startswith(prefix) for s in strings):
        prefix += ":"
    lookup = {value: prefix + str(i) for i, value in enumerate(sorted(
        s for s, n in strings.items() if len(s) >= 24 and n >= 2), 1)}
    object_prefix = "$O:"
    while any(s.startswith(object_prefix) for s in strings):
        object_prefix += ":"
    objects = {key: object_prefix + str(i) for i, key in enumerate(sorted(k for k, n in subtrees.items() if n >= 2), 1)}
    def encode(value, skip_reference=False):
        if isinstance(value, (list, dict)) and not skip_reference:
            key = canonical(value)
            if key in objects:
                return objects[key]
        if isinstance(value, str):
            return lookup.get(value, value)
        if isinstance(value, list):
            return [encode(v) for v in value]
        if isinstance(value, dict):
            return {lookup.get(k, k): encode(v) for k, v in value.items()}
        return value
    return {"encoding": "lossless-json-dictionary-v1", "reference_prefix": prefix, "object_prefix": object_prefix,
            "strings": {ref: value for value, ref in lookup.items()},
            "objects": {ref: encode(subtree_values[key], True) for key, ref in objects.items()}, "data": encode(common)}, encode


def expand_context(packet, field="data"):
    """Round-trip validation for the exact information sent in compact feedback."""
    def decode(value):
        if isinstance(value, str):
            if value in packet["strings"]:
                return packet["strings"][value]
            if value in packet["objects"]:
                return decode(packet["objects"][value])
            return value
        if isinstance(value, list):
            return [decode(v) for v in value]
        if isinstance(value, dict):
            return {packet["strings"].get(k, k): decode(v) for k, v in value.items()}
        return value
    return decode(packet[field])


def refinement_messages(bundle, arm):
    from .refinement import messages
    incoming = {**bundle, "common": {**bundle["common"]}, "annotations": {"rows": {}, "cells": {}}}
    rendered = messages(incoming, "DR-REFINE-BLIND")
    kind = "structural" if arm == "DR-REFINE-SHANNON" else "semantic"
    common, encode = compact_context(bundle["common"])
    common["local_uncertainty"] = None if arm == "DR-REFINE-BLIND" else encode(bundle["annotations"][kind])
    rendered[0]["content"] += (" Archived inputs use a lossless string dictionary. In data and local_uncertainty, "
        "replace string references in both object keys and values with their strings entries. "
        "Object references resolve recursively through objects, preserving all rows, values and counts. "
        "The strings glossary is shared across conditions; it contains no uncertainty scores. "
        "Return ordinary table column names and values, not dictionary references.")
    # Keep one instruction template and one common packet for all three arms.
    marker = "\nArchived inputs\n"
    rendered[1]["content"] = rendered[1]["content"].split(marker)[0] + marker + canonical(common).decode()
    return rendered


def parity(bundle):
    messages = [refinement_messages(bundle, arm) for arm in ARMS]
    packets = []
    for sent in messages:
        payload = __import__("json").loads(sent[1]["content"].split("\nArchived inputs\n")[1])
        payload.pop("local_uncertainty")
        packets.append(payload)
    if len({fingerprint(v) for v in packets}) != 1 or len({m[0]["content"] for m in messages}) != 1:
        raise ValueError("refinement common payloads differ")
    return fingerprint(packets[0])


def prepare_packets(plan, root):
    sources = archive_sources(plan, root)
    alignment = active_alignment(plan, root)
    if alignment["historical"] or len(alignment["results"]) != 24:
        raise ValueError("pilot refinement requires all 24 homogeneous corrected query alignments")
    packets = {}
    client = get_client(plan["config"], None, None, final=True)
    from llm import measure_request
    for cohort, _, records in source_records(plan):
        for record in records:
            case = record["record_id"]
            bundle = refinement_packet(sources[cohort], case, plan["config"], alignment["results"][case])
            common_hash = parity(bundle)
            sizes = {arm: measure_request(client.text_request(refinement_messages(bundle, arm), 8192))[1] for arm in ARMS}
            eligible = max(sizes.values()) <= plan["config"]["max_input_tokens"]
            packets[case] = {"bundle": bundle, "common_sha256": common_hash, "estimated_input_tokens": sizes,
                             "eligible": eligible, "reason": None if eligible else "common_packet_input_limit"}
    body = {"plan_sha256": plan["plan_sha256"], "alignment_sha256": fingerprint(alignment), "packets": packets}
    save(root / "refinement-packets.json", body, immutable=True)
    from experiments.accounting import amount
    price = pricing_table(plan["pricing"])[plan["config"]["provider"], plan["config"]["model"], "generation"]
    operational = sum((Decimal(v["estimated_input_tokens"][arm]) * amount(price["input_rate"]) +
                       8192 * amount(price["output_rate"])) * 3 / 1000000 for v in packets.values() if v["eligible"] for arm in ARMS)
    save(root / "refinement-preflight.json", {"logical_requests": 216, "max_with_retry": 432,
        "input_estimate_and_full_output_usd": str(operational), "parity_verified": True,
        "alignment_sha256": fingerprint(alignment), "ineligible_queries_all_arms": [k for k, v in packets.items() if not v["eligible"]]})
    return body


def refine(plan, root, budget, *, live):
    from llm import live_settings
    from .refinement import parse_refinement
    from .reliability import can_retry
    packets = load(root / "refinement-packets.json") if (root / "refinement-packets.json").exists() else prepare_packets(plan, root)
    if packets["alignment_sha256"] != fingerprint(active_alignment(plan, root)):
        raise ValueError("semantic classes changed after the common payload was frozen")
    if live and (not (root / "verification/completion.json").exists() or
                 load(root / "verification/completion.json")["alignment_sha256"] != packets["alignment_sha256"]):
        raise ValueError("complete the separately authorized equivalence-verification phase before live refinement")
    key = None
    if live:
        _, key = live_settings(ROOT / ".env", model_override=plan["config"]["model"], provider=plan["config"]["provider"])
        if not key:
            raise ValueError("refinement credentials missing")
    cfg = {**plan["config"], "live": live}
    for arm in ARMS:
        path = root / "refinement" / arm.lower()
        others = sum((committed(root / "refinement" / a.lower()) for a in ARMS if a != arm), Decimal(0))
        limits = {"max_generation_attempts": 144, "instance_timeout_seconds": cfg["instance_timeout_seconds"],
                  "request_timeout_seconds": cfg["request_timeout_seconds"]}
        if live:
            limits["max_cost_usd"] = str(amount(budget) - others)
        manifest = {"version": VERSION, "config": {**plan["config"], "condition": arm}, "live": live,
                    "plan_sha256": plan["plan_sha256"], "packets_sha256": fingerprint(packets), "replicates": 3}
        with writer_lock(path):
            store = RunStore(path, manifest, Ledger(limits, pricing_table(plan["pricing"], live=live),
                            deadline=perf_counter() + cfg["campaign_timeout_seconds"]), (key,))
            for case, entry in packets["packets"].items():
                bundle = entry["bundle"]
                store.start_instance()
                sent = refinement_messages(bundle, arm)
                for n in range(1, 4):
                    target = path / "instances" / case / f"sample-{n}.json"
                    if target.exists():
                        continue
                    if not entry["eligible"]:
                        save(target, {"status": entry["reason"], "prediction": None, "calls": [], "raw_response": None,
                                      "generation_id": n, "generation": n, "attempts": 0,
                                      "common_sha256": entry["common_sha256"]}, immutable=True)
                        continue
                    for attempt in (1, 2):
                        op = f"{case}.g{n}.a{attempt}"
                        attempt_path = path / "instances" / case / "attempts" / str(n) / f"attempt-{attempt}.json"
                        if attempt_path.exists():
                            result = load(attempt_path)
                        else:
                            calls = recorded_calls(store, op) if op in store.interrupted else []
                            if calls:
                                call = calls[-1]
                                result = parse_refinement(bundle, call.get("raw_response"), call)
                                result.update(calls=calls, raw_response=call.get("raw_response"))
                            elif op in store.interrupted:
                                result = {"status": store.interrupted[op], "prediction": None, "calls": [], "raw_response": None}
                            else:
                                client = get_client(cfg, key, store.observer(op), final=True)
                                fixture = None if live else canonical(bundle["common"]["original_table"] or {"rows": []}).decode()
                                raw = client.generate(sent, max_output_tokens=8192, phase="refinement_finalization", simulate=fixture)
                                call = client.calls[-1]
                                result = parse_refinement(bundle, call.get("raw_response", raw), call)
                                if store.ledger.outcomes.get(call.get("observation_id"), {}).get("disposition") == "delivery_unknown":
                                    result["status"] = "delivery_unknown"
                                result.update(calls=client.calls, raw_response=call.get("raw_response", raw))
                            save(attempt_path, result, immutable=True)
                        if not can_retry(result, store):
                            break
                    save(target, {**result, "generation_id": n, "generation": n,
                        "common_sha256": entry["common_sha256"], "request_sha256": fingerprint(sent),
                        "attempts": attempt, "pre_refinement_alignment_sha256": packets["alignment_sha256"]}, immutable=True)
            save(path / "resources.json", store.resources())


def final_slots(plan, root):
    from evaluation.aoe_semantic_posthoc.runner import make_slot
    sources = archive_sources(plan, root)
    archive_live = True if (plan.get("historical_nested_reuse") or plan.get("config", {}).get("historical_nested_reuse")) else load(root / "nested/archive.json")["live"]
    for arm in ARMS:
        path = root / "refinement" / arm.lower() / "manifest.json"
        if path.exists():
            manifest = load(path)
            if manifest["plan_sha256"] != plan["plan_sha256"] or manifest["live"] != archive_live:
                raise ValueError("refinement and nested acquisition must share the same frozen plan and live/simulated mode")
    slots, locations = [], {}
    for cohort, _, records in source_records(plan):
        for record in records:
            case = record["record_id"]
            source = sources[cohort] / "instances" / case
            picked = selection(source, 5, 5)["fallback"]
            if picked:
                sample_path = source / "trajectories" / str(picked["trajectory"]) / f"sample-{picked['generation']}.json"
                sample = load(sample_path)
                t, n = picked["trajectory"], picked["generation"]
            else:
                sample_path = source / "trajectories/1/sample-1.json"
                sample = load(sample_path)
                t, n = 1, 1
            slot = make_slot(record, "new" if cohort == "comparison" else cohort, "DR-UQ", t, n, sample["prediction"], sample["status"])
            slots.append(slot)
            locations[slot["slot"]] = str(sample_path)
            for arm in ARMS:
                for j in range(1, 4):
                    path = root / "refinement" / arm.lower() / "instances" / case / f"sample-{j}.json"
                    if not path.exists():
                        continue
                    sample = load(path)
                    slot = make_slot(record, "new" if cohort == "comparison" else cohort, arm, 0, j, sample["prediction"], sample["status"])
                    slots.append(slot)
                    locations[slot["slot"]] = str(path)
    if len(slots) > 240:
        raise ValueError("the correctness evaluator may receive at most 240 planned final answers")
    return slots, locations


def judge_phase(plan, root, budget=None, *, live=False):
    from evaluation.final_answer_judge import entries, make_cache, potential, requests_for, import_compatible, run
    from evaluation.aoe_study.judge import convert_cost, OpenAITransport
    from evaluation.aoe_semantic_posthoc.runner import SETTINGS
    slots, paths = final_slots(plan, root)
    folder = root / "judge"
    folder.mkdir(parents=True, exist_ok=True)
    cache = make_cache(folder / "comparisons.sqlite3", plan["plan_sha256"])
    try:
        targets = entries(slots, plan["evaluation_config"])
        possible = potential(targets, cache)
        sources = [OUTPUT / "expanded-refinement-semantic-v1/semantic-judge.sqlite3",
                   OUTPUT / "expanded-refinement-semantic-audit-v2/completion.sqlite3"]
        imported = import_compatible(cache, list(possible.values()), sources)
        missing = [c for c in possible.values() if cache.get(c) is None]
        from evaluation.aoe_study.judge import usd_reserve, money
        worst = usd_reserve(SETTINGS, SETTINGS["max_input_tokens"])
        pre = {"final_answers": len(slots), "nested_targets": 0, "potential_unique_comparisons": len(possible),
            "imported_cache_hits": imported, "cached_total": len(possible) - len(missing),
            "new_comparisons_upper": len(missing), "max_paid_generation_attempts_upper": 2 * len(missing),
            "contractual_upper_usd": money(2 * len(missing) * worst), "transport": "unchanged-original-single-comparison",
            "source_predictions": {p: digest_bytes(Path(p).read_bytes()) for p in paths.values()}}
        save(root / "judge-preflight.json", pre)
        if live:
            from openai import OpenAI
            from llm import API_URLS, live_settings
            old = cache.ledger.db.execute("SELECT budget FROM approvals WHERE plan=?", (plan["plan_sha256"],)).fetchone()
            cache.effective_limit = convert_cost(budget)
            cache.ledger.authorize(plan["plan_sha256"], max(cache.effective_limit, old[0] if old else 0), bool(old))
            _, key = live_settings(ROOT / ".env", model_override=SETTINGS["model"], provider="openai")
            if not key:
                raise ValueError("final-answer judge credentials missing")
            with OpenAI(api_key=key, base_url=API_URLS["openai"], max_retries=0, timeout=SETTINGS["timeout_seconds"]) as client:
                cache.transport = OpenAITransport(client, key, SETTINGS)
                evaluated = run(targets, cache)
        else:
            from evaluation.aoe_semantic_posthoc.protocol import accepted
            evaluated = {s["slot"]: accepted(t, cache.get, s["slot"]) for s, t, *_ in targets}
        save(folder / "final-evaluations.json", {"plan_sha256": plan["plan_sha256"], "tables": evaluated,
                                               "source_predictions": pre["source_predictions"]})
        return pre
    finally:
        cache.close()


def association_requests(binding, slots, decisions):
    from .table_graph import table_to_graph
    requested = {}
    upper = 0
    for slot in slots:
        if slot["prediction"] is None:
            continue
        record = slot["record"]
        graph = table_to_graph(slot["prediction"], record["task"],
            [c["name"] for c in record["table_schema"]["columns"]], representation="normalized", query=record["query"])
        frames = [binding["results"][record["record_id"]]]
        if slot["arm"] == "DR-UQ":
            frames += list(binding["robustness"].get(record["record_id"], {}).values())
        target_items = sum(1 + len(entry["key"]) + sum(len(row) for row in entry["rows"])
                           for entry in graph["records"].values())
        for frame in frames:
            semantic_graph(graph, frame["alignment"], decisions=decisions, target=True, requests=requested)
            upper += target_items * sum(len(frame["alignment"][kind]["items"]) for kind in ("entities", "records", "values"))
    return requested, upper


def association_preflight(plan, root):
    from evaluation.aoe_semantic_posthoc.runner import SETTINGS
    from evaluation.comparison_cache import ComparisonCache, VERIFIER_PROMPT, verifier_schema, validate_equivalence
    from evaluation.aoe_study.judge import money, usd_reserve
    binding = active_alignment(plan, root)
    slots, _ = final_slots(plan, root)
    path = root / "association"
    path.mkdir(parents=True, exist_ok=True)
    decisions = load(path / "decisions.json") if (path / "decisions.json").exists() else {}
    requested, upper = association_requests(binding, slots, decisions)
    cache = ComparisonCache(path / "comparisons.sqlite3", plan["plan_sha256"], SETTINGS,
        "aoe-generated-equivalence-v1", VERIFIER_PROMPT, verifier_schema, validate_equivalence)
    try:
        missing = [c for c in requested.values() if cache.get(c) is None]
        result = {"current_unique_comparisons": len(requested), "cache_hits": len(requested) - len(missing),
            "current_missing": len(missing), "conditional_comparison_upper": upper,
            "current_point_transport_two_attempt_reserve_usd": money(2 * len(missing) * usd_reserve(SETTINGS, SETTINGS["max_input_tokens"])),
            "batch_size": 4, "classes_modified": False, "api_calls": 0,
            "note": "Additional record/value associations are conditional on preceding entity matches; no sampled frequencies are changed."}
        save(root / "association-preflight.json", result)
        return result
    finally:
        cache.close()


def associate(plan, root, budget):
    from openai import OpenAI
    from llm import API_URLS, live_settings
    from evaluation.aoe_semantic_posthoc.runner import SETTINGS
    from evaluation.aoe_study.judge import OpenAITransport, convert_cost
    from evaluation.comparison_cache import ComparisonCache, VERIFIER_PROMPT, verifier_schema, validate_equivalence
    from .table_graph import table_to_graph
    binding = active_alignment(plan, root)
    slots, _ = final_slots(plan, root)
    path = root / "association"
    path.mkdir(parents=True, exist_ok=True)
    cache = ComparisonCache(path / "comparisons.sqlite3", plan["plan_sha256"], SETTINGS,
        "aoe-generated-equivalence-v1", VERIFIER_PROMPT, verifier_schema, validate_equivalence)
    old = cache.ledger.db.execute("SELECT budget FROM approvals WHERE plan=?", (plan["plan_sha256"],)).fetchone()
    cache.effective_limit = convert_cost(budget)
    cache.ledger.authorize(plan["plan_sha256"], max(cache.effective_limit, old[0] if old else 0), bool(old))
    _, key = live_settings(ROOT / ".env", model_override=SETTINGS["model"], provider="openai")
    if not key:
        cache.close()
        raise ValueError("association verifier credentials missing")
    decisions = load(path / "decisions.json") if (path / "decisions.json").exists() else {}
    try:
        with OpenAI(api_key=key, base_url=API_URLS["openai"], max_retries=0, timeout=SETTINGS["timeout_seconds"]) as client:
            cache.transport = OpenAITransport(client, key, SETTINGS)
            for kind in ("entity", "record", "cell"):
                requested, _ = association_requests(binding, slots, decisions)
                contexts = {k: c for k, c in requested.items() if c["kind"] == kind}
                for _ in range(2):
                    cache.compare_all(list(contexts.values()), batch_size=4)
                for k, context in contexts.items():
                    decision = cache.get(context)
                    if decision is not None:
                        decisions[k] = decision
                save(path / "decisions.json", decisions)
        save(path / "binding.json", {"alignment_sha256": fingerprint(binding), "classes_modified": False})
    finally:
        cache.close()


def report(plan, root):
    from evaluation.aoe_final_answer import final_record, estimate, summary, render, intervention_audit, target_scores
    from evaluation.final_answer_metrics import paired_final_quality, evaluate as rank_evaluate
    from evaluation.final_answer_judge import entries
    from .semantic_uncertainty import associate_final
    from .semantic_uncertainty import diagnostics
    sources = archive_sources(plan, root)
    binding = active_alignment(plan, root)
    slots, paths = final_slots(plan, root)
    evaluated = load(root / "judge/final-evaluations.json")
    for path, digest in evaluated["source_predictions"].items():
        if digest_bytes(Path(path).read_bytes()) != digest:
            raise ValueError("a final answer changed after judging")
    association = load(root / "association/decisions.json") if (root / "association/decisions.json").exists() else {}
    if association and load(root / "association/binding.json")["alignment_sha256"] != fingerprint(binding):
        raise ValueError("final associations refer to different semantic classes")
    by_case = {}
    for cohort, _, records in source_records(plan):
        for record in records:
            by_case[record["record_id"]] = {m: graph_groups(sources[cohort], record["record_id"], mode=m)[0] for m in ("raw", "normalized")}
    estimates = {case: estimate(groups) for case, groups in by_case.items()}
    deterministic = load(Path(load(root / "deterministic-alignment.json")["path"]) / "manifest.json")
    queries, cells, robustness, robustness_cells = [], [], [], []
    final_entries = entries(slots, plan["evaluation_config"])
    for entry in final_entries:
        slot = entry[0]
        case = slot["record"]["record_id"]
        sem = {**binding["results"][case], "association_decisions": association}
        resolved = evaluated["tables"].get(slot["slot"])
        q, local = final_record(*entry, resolved, by_case[case], estimates[case], semantic=sem)
        det_query, det_local = target_scores(slot["record"], slot["prediction"], by_case[case], estimates[case],
                                            semantic=deterministic["results"][case])
        q["scores"].update({"deterministic_" + k: v for k, v in det_query.items() if k.startswith("semantic_")})
        for cell in local:
            scores = det_local[cell["predicted_row"], cell["column"]]["scores"]
            cell["scores"].update({"deterministic_" + k: v for k, v in scores.items() if k.startswith("semantic_")})
        q["prediction_file"] = paths[slot["slot"]]
        q["uncertainty_distribution"] = "pre-refinement shared nested archive"
        queries.append(q)
        cells.extend(local)
        if slot["arm"] == "DR-UQ":
            for mode, frame in binding["robustness"].get(case, {}).items():
                omit = (slot["trajectory"], None if mode == "leave-one-trajectory-out" else slot["generation"])
                source = sources["development" if slot["cohort"] == "development" else "comparison"]
                allowed = {m: graph_groups(source, case, mode=m, omit=omit)[0] for m in ("raw", "normalized")}
                row, cs = final_record(*entry, resolved, allowed, estimate(allowed), semantic={**frame, "association_decisions": association})
                robustness.append({**row, "mode": mode})
                robustness_cells.extend({**cell, "mode": mode} for cell in cs)
    result = {"protocol": VERSION, "plan_sha256": plan["plan_sha256"], "queries": queries, "cells": cells,
        "robustness": robustness, "robustness_cells": robustness_cells,
        "summary": summary(queries, cells, replicates=plan["bootstrap_replicates"]),
        "paired_final_quality": {cohort: paired_final_quality([r for r in queries if cohort == "all" or r["cohort"] == cohort],
            replicates=plan["bootstrap_replicates"]) for cohort in ("development", "new", "all")},
        "query_error_threshold": .5, "cell_credit_error_threshold": 1,
        "accounting": status(root), "semantic_alignment": alignment_audit(binding),
        "interventions": intervention_audit(final_entries, evaluated["tables"], cells, paths),
        "estimator_diagnostics": {case: diagnostics(by_case[case]["normalized"], value)
                                  for case, value in binding["results"].items()},
        "cohort_note": plan["cohort_note"], "pre_refinement_uq": True}
    from evaluation.aoe_final_answer import BASE_SIGNALS, SEMANTIC_SIGNALS
    result["target_exclusion_metrics"] = {mode: {"query": rank_evaluate(
        [r for r in robustness if r["mode"] == mode], [*BASE_SIGNALS, *SEMANTIC_SIGNALS], replicates=plan["bootstrap_replicates"]),
        "cells": rank_evaluate([r for r in robustness_cells if r["mode"] == mode and r["evaluation_role"] == "target_cell"], [*BASE_SIGNALS, *SEMANTIC_SIGNALS],
                              cell=True, replicates=plan["bootstrap_replicates"])}
        for mode in ("leave-one-generation-out", "leave-one-trajectory-out")}
    save(root / "report/report.json", result)
    render(root / "report", result)
    return {"report": str(root / "report/report.md")}


def alignment_audit(binding):
    output = {}
    for case, result in binding["results"].items():
        graph_a, graph_b = result["structural"]["graph"], result["semantic"]["graph"]
        output[case] = {"coverage": result["coverage"],
            "graph_classes_structural": graph_a["classes"], "graph_classes_semantic": graph_b["classes"],
            "graph_singletons_structural": graph_a["singleton_classes"], "graph_singletons_semantic": graph_b["singleton_classes"],
            "graph_components_structural": {k: graph_a[k] for k in ("u_tot", "u_gen", "u_exploration")},
            "graph_components_semantic": {k: graph_b[k] for k in ("u_tot", "u_gen", "u_exploration")},
            "clustering": {k: result["alignment"][k]["diagnostics"] for k in ("records", "entities", "values")},
            "decision_counts": dict(Counter((d["basis"], d["verdict"]) for kind in ("records", "entities", "values")
                                            for d in result["alignment"][kind]["decisions"])),
            "noncomparable_candidate_units": sum(not f["comparable_projection"] for f in result["candidate_frame"].values()),
            "false_merge_audit": "controlled fixtures and manually reviewable classes; not inferred from correctness gold"}
        # JSON object keys cannot be tuples.
        output[case]["decision_counts"] = [{"basis": k[0], "verdict": k[1], "count": v}
                                           for k, v in output[case]["decision_counts"].items()]
    return output


def status(root):
    costs = {phase: str(stage_commitment(root, phase)) for phase in PHASES}
    counts = {}
    for phase in ("nested", "refinement"):
        files = list((root / phase).glob("*/instances/*/trajectories/*/sample-[1-5].json")) if phase == "nested" else list(
            (root / phase).glob("*/instances/*/sample-[1-3].json"))
        counts[phase] = {"records": len(files), "usable": sum(load(p).get("prediction") is not None for p in files),
                         "statuses": dict(Counter(load(p)["status"] for p in files))}
    grants = sorted((root / ".campaign/grants").glob("*.json"))
    return {"commitments_usd": costs, "total_committed_usd": str(sum(map(amount, costs.values()), Decimal(0))),
            "samples": counts, "latest_authorization": load(grants[-1]) if grants else None}


def preflight_report(plan, root):
    result = {"frozen": plan["preflight"], "current": status(root)}
    for name in ("alignment-preflight.json", "refinement-preflight.json", "judge-preflight.json", "association-preflight.json"):
        if (root / name).exists():
            result[name] = load(root / name)
    save(root / "preflight.json", result)
    return result


def safe_output(root):
    allowed = {".campaign", "nested", "verification", "association", "refinement", "judge", "alignments", "report",
        "historical-alignment.json", "active-alignment.json", "deterministic-alignment.json", "alignment-preflight.json", "development-audit.json", "development-audit.md",
        "refinement-packets.json", "refinement-preflight.json", "judge-preflight.json", "association-preflight.json", "preflight.json"}
    if root.exists() and any(p.name not in allowed for p in root.iterdir()):
        raise ValueError("use a separate Hard SeSE output root; existing experiments cannot share this campaign")


def write_docs(workspace, plan):
    atomic(workspace / "methodology.md", METHODOLOGY.encode())
    lines = ["# Hard SeSE-only and final-answer pilot preparation", "", "No live calls are performed by preparation. Historical DR-UQ nested archives are reused; nested acquisition is disabled.", "",
             f"Plan SHA256 `{plan['plan_sha256']}`.", "", "24 AOE queries use the shared historical DR-UQ archive, 600 logical slots; missing samples remain explicit.",
             "Three refinement arms each schedule 72 independent finalizations. At most 240 final answers are correctness targets.",
             "The 18 comparison queries have already been examined and are not an independent test cohort.", "",
             "## Execution", "", "Commands are in commands.ps1. Only verification, refinement, association and judge are enabled; each live phase requires explicit budgets.",
             "Budget increases append a new authorization without replacing prior grants or resetting costs.",
             "Original runtime and semantic-judge artifacts and ledgers remain read-only historical sources.", "",
             "## Costs", "", "New nested generation and policy cost is USD 0. Refinement, verifier and judge counts depend on realized outputs and cache hits.",
             "Prepare alignment and final-answer judge preflights before dispatching those phases. Exact-compatible cached verdicts are reused.",
             "Default equivalence verification batches up to four independent comparisons. Correctness uses the unchanged original single-comparison prompt.",
             "Compact correctness batching is implemented as an opt-in transport for controlled fixtures, and is excluded from this frozen pilot.", "",
             "## Inclusion", "", "Failed extraction slots remain explicit empty predictions for performance. Failed slots are excluded from entropy.",
             "Invalid or pending correctness verdicts reduce judge coverage and never become extraction-error labels.",
             "Unresolved equivalence comparisons do not merge. Structurally noncomparable candidate mappings suppress both arms' local scores.",
             "New final values can be associated with frozen classes using the separate association phase. They never update sampled frequencies.", ""]
    anchors = plan["preflight"]["operational_anchors"]
    lines += ["## Operational planning anchors (USD)", "",
        "Nested generation: disabled (historical archive reuse; USD 0 new generation calls).",
        f"Cold/query embedding upper: {anchors['embedding_contractual_upper_usd']}.",
        f"216 refinement calls: {anchors['refinement_historical_216_calls_usd']} at historical use; "
        f"{anchors['refinement_historical_input_full_8192_output_usd']} with historical input and full output; "
        f"{anchors['refinement_same_input_full_output_and_one_retry_usd']} including one retry.",
        "These are extrapolations. Semantic-class payloads can be larger. A total verifier/judge cost cannot be identified before the candidate and final-table inventories exist.",
        "No live budget is implicitly approved by any estimate. Token counting is also a network call and is only performed inside explicitly authorized live phases.", ""]
    lines += ["Nested admission headroom: not requested because nested acquisition is disabled. Historical archive availability is a prerequisite, not a spending authorization.",
        "Shared evidence and frequency tables use reversible JSON dictionaries; references are expanded in tests without dropping information.",
        "BLIND receives the same frequency and sampling information, so this experiment tests explicit uncertainty feedback, not exclusive access to that information.", ""]
    atomic(workspace / "report.md", "\n".join(lines).encode())
    commands = r'''# Execute from the repository root. No live command below runs without explicit budgets.
$py = '.\.venv\Scripts\python.exe'
$prep = 'results/phase2_aoe/hard-sese-preparation-v5'
$out = 'results/phase2_aoe/hard-sese-live-v2'
# Historical nested archives are already frozen; do not run nested acquisition or new generation.
& $py -B -m deepreadUQ.main_UQ sese alignment --workspace $prep --output-root $out
& $py -B -m deepreadUQ.main_UQ sese preflight --workspace $prep --output-root $out

# Launch ONE enabled phase at a time after reviewing its preflight: verification, refinement, association, judge.
# $hash = (Get-Content "$prep/plan.json" -Raw | ConvertFrom-Json).plan_sha256
# $campaign = Read-Host 'Approved NEW cumulative campaign ceiling USD'
# $phase = Read-Host 'Phase to launch'
# $cap = Read-Host 'Approved cumulative phase ceiling USD'
# & $py -B -m deepreadUQ.main_UQ sese run --phase $phase --live --workspace $prep --output-root $out --approve-plan $hash --max-cost-usd $cap --campaign-max-cost-usd $campaign

# After verification, inspect frozen classes and prepare equal refinement payloads.
# & $py -B -m deepreadUQ.main_UQ sese packets --workspace $prep --output-root $out
# After refinement, prepare the final-answer-only judge and optional frozen-class association.
# & $py -B -m deepreadUQ.main_UQ sese judge-preflight --workspace $prep --output-root $out
# & $py -B -m deepreadUQ.main_UQ sese association-preflight --workspace $prep --output-root $out

# Status and explicit resume preserve costs, cache and unknown reservations.
# & $py -B -m deepreadUQ.main_UQ sese status --workspace $prep --output-root $out
# & $py -B -m deepreadUQ.main_UQ sese resume --phase $phase --live --workspace $prep --output-root $out --approve-plan $hash --max-cost-usd $cap --campaign-max-cost-usd $campaign
# & $py -B -m deepreadUQ.main_UQ sese report --workspace $prep --output-root $out
'''
    commands = commands.replace("results/phase2_aoe/hard-sese-preparation-v4", workspace.resolve().as_posix().replace("'", "''"))
    atomic(workspace / "commands.ps1", commands.encode("utf-8-sig"))


METHODOLOGY = r'''# Hard Semantic Structural Entropy and final-answer evaluation

Let Z be a fixed graph projection of an answer and let tau denote an exploration trajectory. The original decomposition is retained.

U_tot = H(Z | C,q), U_gen = E_tau H(Z | tau,C,q), U_exploration = I(Z;tau | C,q).

Thus U_tot = U_gen + U_exploration. Exploration uncertainty is mutual information with the answer projection.
For discrete trajectories with an absorbing terminal symbol, the chain rule gives H(tau | C,q) = U_policy + U_observation,
where the two terms sum action and observation conditional entropies over histories. The expression
U_tot = U_gen + alpha (U_policy + U_observation) is a theoretical parameterization with
alpha = I(Z;tau | C,q) / H(tau | C,q) when the denominator is positive. None of those trajectory-entropy terms or alpha
is estimated from the nested answer samples in this pilot.

Hard SeSE freezes a deterministic semantic map psi, learned solely from generated predictions, query and schema.
It applies the unchanged Shannon estimator to psi(Z). Usable trajectories receive equal mass, and usable generations
within a trajectory receive equal mass. Empty or failed trajectories contribute no artificial empty graph.

Classes are global within a query. Complete-link clustering uses canonical item order and requires affirmative pairwise
agreement for every cluster merge. Related, distinct, unverified and invalid comparisons never grant equivalence.
Frequency is excluded from equivalence contexts and clustering order. Original rows and their multiplicity are preserved.
Graph entropy uses complete graph signatures and preserves attribute-to-record associations.

For comparable fixed projections and the same samples/weights, deterministic data processing implies that total,
conditional-generation and exploration mutual-information components cannot increase under psi. Graph comparisons
always use this check. Local comparisons use a joint original-key projection when aliases merge. A key split by settings
changes the statistical unit, so local monotonicity is not asserted and those local score comparisons are marked unsupported.
No numerical violations are repaired after estimation.

For each sampled candidate, record absence remains an explicit category. The chain rule H(Z)=H(X)+P(X=1)H(Z|X=1)
is reported from the weighted marginal. Value uncertainty conditions on record presence and preserves missing, null,
invalid and multiplicity categories. An undiscovered candidate has no estimated entropy. Zero empirical frequency
of a new final value yields rarity one, without implying a calibrated error probability.

Existing AOE cell projections describe a candidate-column value or multiset when duplicate-key rows occur. Both
structural and semantic rarity use the corresponding final projection. Individual produced rows retain separate
correctness labels and duplicate penalties. The projection is recorded explicitly to make this distinction auditable.

The primary UQ statistical unit is a query. Its loss is 1 minus lower-bound semantic fixed-slot Cell F1. The primary
binary error threshold is Cell F1 < 0.5, frozen as a majority-credit operational cutoff, not an optimized discrimination
threshold. Sensitivities use 0.25, 0.75 and 1.0. Local primary errors have cell credit < 1 and sensitivity < 0.5.
Query AURC uses continuous loss. Local AURC uses the declared binary cell error. Ties are retained as complete blocks.
Undefined AUROC/AUPRC for a single error class are explicitly null. Every result reports support and prevalence.

Refinement uses three independent draws, averaged within query for primary arm results. Intervals use task-stratified
query bootstrap with conditional resampling of final draws. Produced-cell inference resamples query clusters, never
individual cells. Common-support and native-support results are both retained. All estimators share correctness labels.

Operational DR-UQ includes all usable nested samples. Target-exclusion analyses rebuild candidate frames, classes
and distributions without the selected generation or trajectory. The target can only be associated with frozen classes.
Refinement scores refer to pre-refinement nested uncertainty, not a resampled post-refinement distribution.

Refinement primary performance remains normalized deterministic Cell F1. Semantic Cell F1 is the additional secondary
endpoint. Final-answer correctness judging uses the original forced AOE rubric, deterministic priority, one-to-one
alignment, fixed-slot denominators, partial credit and duplicate penalties. The equivalence verifier and correctness
judge have disjoint namespaces, inputs, prompts, ledgers and authorization scopes.
'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "offline", "alignment", "packets", "preflight", "run", "resume", "status", "judge-preflight", "association-preflight", "report"))
    parser.add_argument("--workspace", type=Path, default=DEFAULT)
    parser.add_argument("--output-root", type=Path, default=LIVE)
    parser.add_argument("--phase", choices=PHASES)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--historical", action="store_true", help="Semantic calibration uses development queries only.")
    parser.add_argument("--approve-plan")
    parser.add_argument("--max-cost-usd")
    parser.add_argument("--campaign-max-cost-usd")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)
    root = args.output_root.resolve()
    try:
        if args.command == "prepare":
            result = prepare(args.workspace)
            result = {"prepared": str(args.workspace), "plan_sha256": result["plan_sha256"], "preflight": result["preflight"]}
        else:
            plan = verify(args.workspace)
            safe_output(root)
            for protected in (args.workspace.resolve(), OUTPUT / "expanded-refinement-live-v1", OUTPUT / "aoe-scientific-live-dr-uq"):
                if root == protected or root in protected.parents or protected in root.parents:
                    raise ValueError("execution must use a separate output directory")
            if args.command == "offline":
                from evaluation.aoe_final_answer import historical
                from evaluation.final_answer_judge import audit_ledgers
                historical(args.workspace / "historical-final-answers", replicates=args.bootstrap)
                result = audit_ledgers([OUTPUT / "expanded-refinement-semantic-v1/semantic-judge.sqlite3",
                    OUTPUT / "expanded-refinement-semantic-audit-v2/completion.sqlite3"])
                save(args.workspace / "historical-judge-ledger-audit.json", result)
            elif args.command == "alignment":
                binding = align(plan, root, historical=args.historical, development_only=args.historical)
                result = {"queries": len(binding["results"]), "candidate_comparisons": len(binding["requests"])}
            elif args.command == "packets":
                result = {"packets": len(prepare_packets(plan, root)["packets"])}
            elif args.command == "preflight":
                result = preflight_report(plan, root)
            elif args.command == "status":
                result = status(root)
            elif args.command == "judge-preflight":
                result = judge_phase(plan, root)
            elif args.command == "association-preflight":
                result = association_preflight(plan, root)
            elif args.command == "report":
                result = report(plan, root)
            else:
                if not args.phase or args.live == args.simulate:
                    raise ValueError("run/resume requires a phase and exactly one of --live or --simulate")
                if args.phase == "nested" and plan.get("config", {}).get("historical_nested_reuse"):
                    raise ValueError("nested acquisition is disabled for this Hard SeSE-only campaign; use the frozen historical DR-UQ archive")
                if args.historical and args.phase != "verification":
                    raise ValueError("historical live/simulated execution is supported only for development equivalence verification")
                if (args.phase != "nested" and not args.historical and
                    not plan.get("config", {}).get("historical_nested_reuse") and
                    load(root / "nested/archive.json")["live"] != args.live):
                    raise ValueError("live and simulated phases cannot share a nested archive or output root")
                if args.live:
                    with spending(root, plan, args) as budget:
                        if args.phase == "nested":
                            acquire(plan, args.workspace, root, budget, live=True, phase_budget=args.max_cost_usd)
                        elif args.phase == "verification":
                            verify_semantics(plan, root, budget, historical=args.historical, development_only=args.historical)
                        elif args.phase == "refinement":
                            refine(plan, root, budget, live=True)
                        elif args.phase == "association":
                            associate(plan, root, budget)
                        else:
                            judge_phase(plan, root, budget, live=True)
                else:
                    if args.phase == "nested":
                        acquire(plan, args.workspace, root, None, live=False)
                    elif args.phase == "verification":
                        align(plan, root, historical=args.historical, development_only=args.historical)
                    elif args.phase == "refinement":
                        refine(plan, root, None, live=False)
                    elif args.phase == "judge":
                        judge_phase(plan, root)
                    else:
                        raise ValueError("association simulation is covered by frozen-assignment unit tests")
                result = status(root)
        import json
        print(json.dumps(result, indent=2))
        return result
    except CampaignStop as exc:
        parser.error(f"{exc.status}: {exc}. Completed artifacts and reservations are preserved for explicit resume.")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
