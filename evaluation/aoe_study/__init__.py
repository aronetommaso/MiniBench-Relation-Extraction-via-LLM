"""Run a versioned post-hoc AOE evaluation study over archived predictions."""

import argparse
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path
import sqlite3
import sys

from analysis.loader import frozen
from analysis.statistics import connected_groups
from analysis.storage import Inputs, check_output, checked, file_hash
from analysis.trajectories import read_trajectory
from experiments.runner import check_prediction
from evaluate import PENDING, load_datasets, publish
from prompts import validate_prediction

from .. import aoe
from .calibration import calibration_report, make_pack
from .judge import (FixtureTransport, Ledger, OpenAITransport, StructuredJudge, convert_cost, money, request,
                        rubric_sha, token_cost, usd_reserve)
from .protocols import BASE, CELL, NORMALIZED, ROW_CELL, Table, evaluate
from ..cells import validate_config
from ..common import canonical, digest_bytes, fingerprint, strict_json

ROOT = Path(__file__).resolve().parents[2]
REGIMES = {"resource_constrained_baseline", "relaxed_resource_limits"}
ARCHIVE_REGIMES = dict(resource_constrained_baseline='native_workflow', relaxed_resource_limits='ablation')
SPLITS = {"pilot", "test"}
PARTITIONS = {"development", "heldout"}
EXPLORATORY = "exploratory"
# These versions differ in orchestration and reporting. Saved calibration can be read after verifying
# its original inputs, exact request plan and completed receipts.
PRE_EXPLORATORY_IMPLEMENTATION = {
    "evaluation/aoe_study/__init__.py": "9949474c0c0ef659813f5adb154ec8a24ebfa6773afcfc629788b54018856abf",
    "evaluation/aoe_study/report.py": "86806d0947f568c02f97561743ec6bf1c9eb11149af0970dd09626e2a958d277",
}
METRIC_FIELDS = {"rows": "rows", "informative": "informative_cells", "fixed": "fixed_slot_cells"}


def read(path):
    return strict_json(path.read_bytes().removeprefix(b"\xef\xbb\xbf"))


def sealed(path, data):
    publish(path.parent, {path.name: canonical(data) + b"\n"})


def signed(body, field):
    return {**body, field: fingerprint(body)}


def verify_signature(data, field):
    if data[field] != fingerprint({k: v for k, v in data.items() if k != field}):
        raise ValueError(f"invalid {field}")


class Study:
    def __init__(self, path):
        self.root = ROOT
        self.config = read(path)
        fields = {"schema", "dataset_root", "evaluation_config", "workspace", "seed", "archives", "judge"}
        if self.config.keys() != fields or self.config["schema"] != "aoe-study-v1" or type(self.config["seed"]) is not int:
            raise ValueError("unsupported study configuration")
        archives = self.config["archives"]
        if (len(archives) != 4 or any(a.keys() != {"regime", "split", "experiment", "evaluation", "report"} for a in archives)
                or {(a["regime"], a["split"]) for a in archives} != {(r, s) for r in REGIMES for s in SPLITS}):
            raise ValueError("configure exactly one archive per regime and split")
        self.judge = self.config["judge"]
        fields = {"model", "reasoning_effort", "max_input_tokens", "max_output_tokens", "timeout_seconds", "pricing"}
        if (self.judge.keys() != fields or not isinstance(self.judge["model"], str) or not self.judge["model"]
                or self.judge["reasoning_effort"] not in {"none", "low"}
                or any(type(self.judge[k]) is not int or self.judge[k] <= 0
                       for k in ("max_input_tokens", "max_output_tokens", "timeout_seconds"))
                or self.judge["max_input_tokens"] > 4096 or not 16 <= self.judge["max_output_tokens"] <= 4096):
            raise ValueError("invalid judge settings")
        pricing = self.judge["pricing"]
        if pricing.keys() != {"source", "verified_on", "input_per_million", "input_ceiling_per_million",
                              "output_per_million", "count_max_usd", "count_terms_source"}:
            raise ValueError("invalid judge pricing settings")
        if not pricing["source"].startswith("https://") or date.fromisoformat(pricing["verified_on"]) > date.today():
            raise ValueError("invalid judge pricing provenance")
        rates = [Decimal(pricing[k]) for k in ("input_per_million", "input_ceiling_per_million", "output_per_million")]
        if any(not rate.is_finite() or rate <= 0 for rate in rates) or rates[1] < rates[0]:
            raise ValueError("invalid judge rates")
        if (pricing["count_max_usd"] is None) != (pricing["count_terms_source"] is None):
            raise ValueError("token-count billing requires a verified ceiling and source")
        if pricing["count_max_usd"] is not None:
            convert_cost(pricing["count_max_usd"])
            if not isinstance(pricing["count_terms_source"], str) or not pricing["count_terms_source"].strip():
                raise ValueError("missing token-count billing provenance")
        self.workspace = (ROOT / self.config["workspace"]).resolve()
        self.dataset = ROOT / self.config["dataset_root"]
        self.evaluation_path = ROOT / self.config["evaluation_config"]
        self.base_config = validate_config(read(self.evaluation_path))
        paths = {f"{i}:{key}": ROOT / a[key] for i, a in enumerate(archives) for key in ("experiment", "evaluation")}
        check_output(self.workspace, {"dataset": self.dataset, "evaluation_config": self.evaluation_path, **paths})
        self.base_sha = file_hash(self.evaluation_path)
        self.cases, self.archives = self.load_archives()
        implementation = {path.relative_to(ROOT).as_posix(): file_hash(path)
                          for path in sorted((ROOT / "evaluation").rglob("*.py"))}
        self.provenance = {"archives": self.archives, "config_sha256": fingerprint(self.config),
                           "evaluation_config_sha256": self.base_sha, "implementation": implementation,
                           "rubric_sha256": rubric_sha()}
        self.study_id = fingerprint(self.provenance)

    def load_archives(self):
        cases, provenance = [], []
        dataset = None
        for archive in self.config["archives"]:
            inputs = Inputs({"experiment": ROOT / archive["experiment"], "evaluation": ROOT / archive["evaluation"]})
            manifest, manifest_sha, _, campaign, runs = frozen(inputs)
            selected = {k: v for k, v in runs.items() if v["dataset"] == "aoe"}
            if (not selected or campaign["mode"] != "live" or manifest["split"] != archive["split"]
                    or any(run["experimental_regime"] != ARCHIVE_REGIMES[archive["regime"]] for run in selected.values())):
                raise ValueError("archive regime, split, or mode differs from the study configuration")
            em, em_sha = inputs.json("evaluation", "evaluation_manifest.json")
            if (em["protocol"] != BASE or em["synthetic"] or em["schema_version"] != "evaluation-artifacts-v1"
                    or em["experiment_manifest_sha256"] != manifest_sha or em["config_sha256"] != self.base_sha):
                raise ValueError("archived deterministic evaluation provenance does not match the experiment")
            snapshot = manifest["dataset_snapshots"]["aoe"]
            if dataset is None:
                dataset = load_datasets(self.dataset, [(None, None, {"dataset": "aoe"}, None)], manifest)
            snapshots, records, annotations, _ = dataset
            if (snapshots["aoe"]["snapshot_sha256"] != snapshot or snapshots["aoe"] != em["datasets"]["aoe"]
                    or snapshots["aoe"]["revision"] != manifest["dataset_source_revisions"]["aoe"]):
                raise ValueError("AOE snapshot differs from the archived evaluation")
            if [(p["path"], p["sha256"]) for p in manifest["predictions"]] != [
                    (p["path"], p["sha256"]) for p in em["prediction_inputs"]]:
                raise ValueError("raw file indexes differ from the original evaluation")
            raw = self.load_raw(inputs, manifest, selected)
            seen = set()
            for _, score in inputs.rows("evaluation", "instance_scores.jsonl", em["derived_artifacts"]["instance_scores.jsonl"]):
                run_id = score["run_id"]
                if score["dataset"] != "aoe":
                    continue
                if run_id not in selected or run_id in seen or score["protocol"] != BASE:
                    raise ValueError("invalid AOE assessment identity")
                seen.add(run_id)
                run = selected[run_id]
                key = ("aoe", archive["split"], run["instance_id"])
                wrapper, raw_ref, journal = raw.get(run_id, (None, None, None))
                record, gold_ref = records[key], annotations[key]
                if (score["raw_reference"] != raw_ref or score["gold_reference"] != gold_ref
                        or score["instance_id"] != run["instance_id"] or score["split"] != run["split"]):
                    raise ValueError("archived score references different inputs")
                pending = score["evaluation_status"] == "evaluation_pending"
                status = (wrapper["execution_state"] if wrapper["execution_state"] in PENDING
                          else wrapper["result"]["status"]) if wrapper else "missing_run"
                if status != score["extraction_status"] or pending != (status in PENDING):
                    raise ValueError("archived prediction status mismatch")
                valid = False
                prediction = {"rows": []}
                if status == "success":
                    prediction = wrapper["result"]["prediction"]
                    try:
                        validate_prediction({"dataset": "aoe", "columns": record["table_schema"]["columns"]}, prediction)
                    except ValueError:
                        prediction = {"rows": []}
                    else:
                        valid = True
                if not pending and score["prediction_valid"] != valid:
                    raise ValueError("archived prediction validity mismatch")
                detail, table = None, None
                if not pending:
                    computed, groups, cells = aoe.evaluate(record, prediction, score["assessment_id"], self.base_config, BASE)
                    if any(score[k] != value for k, value in computed.items()):
                        raise ValueError("deterministic baseline does not replay exactly")
                    detail = {"groups": groups, "cells": cells}
                    table = Table(record, prediction, groups, self.base_config)
                cases.append({"run": run, "base": score, "baseline_detail": detail, "table": table,
                              "gold": record, "prediction": prediction if not pending else None,
                              "source_group": gold_ref["manifest_metadata"].get("source_group") or run["instance_id"],
                              "archive": archive, "journal": journal})
            if seen != selected.keys():
                raise ValueError("archived evaluation is missing AOE runs")
            provenance.append({"regime": archive["regime"], "split": archive["split"], "cases": len(seen),
                               "experiment_sha256": manifest_sha, "evaluation_sha256": em_sha, "dataset_sha256": snapshot})
        matrix = defaultdict(set)
        for case in cases:
            r = case["run"]
            key = (r["split"], r["instance_id"], r["configuration_id"], r["repetition"])
            matrix[key].add(case["archive"]["regime"])
        if any(regimes != REGIMES for regimes in matrix.values()) or len(matrix) * 2 != len(cases):
            raise ValueError("archives do not contain the same comparison matrix")
        pilot = {}
        for case in cases:
            r, gold = case["run"], case["gold"]
            if r["split"] == "pilot":
                pilot[r["instance_id"]] = {"key": r["instance_id"], "dataset": "aoe", "split": "pilot",
                                           "domain": gold["domain"], "source_group": case["source_group"],
                                           "documents": [{"sha256": Path(d["path"]).stem} for d in gold["documents"]]}
        components = connected_groups(list(pilot.values()))
        for case in cases:
            if case["run"]["split"] == "pilot":
                case["source_group"] = components[case["run"]["instance_id"]]
        if len({(c["run"]["provider"], c["run"]["model"]) for c in cases}) != 1:
            raise ValueError("archive matrix mixes extraction backbones")
        if self.judge["model"] in {c["run"]["model"] for c in cases}:
            raise ValueError("judge backbone must differ from the extraction backbone")
        return cases, provenance

    @staticmethod
    def load_raw(inputs, manifest, selected):
        raw = {}
        for item in manifest["predictions"]:
            run_id, _, attempt = Path(item["path"]).stem.rpartition("-")
            if run_id not in selected or attempt != "a0001":
                continue
            rows = list(inputs.rows("experiment", item["path"], item["sha256"]))
            if len(rows) != 1 or run_id in raw:
                raise ValueError("unexpected archive prediction layout")
            line, wrapper = rows[0]
            check_prediction(selected[run_id], {"attempt": 1, "attempt_id": attempt}, "live", wrapper)
            journal = f"attempts/{run_id}/{attempt}/events.jsonl"
            trace = read_trajectory(inputs, run_id, attempt, journal, partial=False)
            if trace["prepared"] != digest_bytes(canonical(wrapper) + b"\n"):
                raise ValueError("AOE prediction seal differs from its journal")
            raw[run_id] = (wrapper, {"file_sha256": item["sha256"], "line": line}, journal)
        return raw

    def requests(self):
        fixed, row, extra = {}, {}, {}
        pilot = []
        for case in self.cases:
            table = case["table"]
            if table is None:
                continue
            fixed_pairs = [pair for _, pairs in table.fixed_graphs() for pair in pairs]
            row_candidates = list(table.row_requests())
            for kind, contexts in ((fixed, table.cell_requests(fixed_pairs)),
                                   (row, (c for _, c in row_candidates)),
                                   (extra, table.cell_requests(pair for pair, _ in row_candidates))):
                for context in contexts:
                    kind[fingerprint(context)] = context
                    if case["run"]["split"] == "pilot" and kind is not extra:
                        pilot.append((case["source_group"], context))
        return fixed, row, extra, pilot

    def pack(self):
        return make_pack(self.requests()[3], self.config["seed"])

    def format_plan(self, phase, partition, freeze, fixture_sha):
        if phase == "calibration":
            if partition not in PARTITIONS or freeze is not None:
                raise ValueError("calibration planning requires a development or heldout partition")
            pack, cases = self.pack()
            items = [{"context": item["context"], "replica": replica, "stage": "calibration"}
                     for item in cases if item["partition"] == partition
                     for replica in range(2 if item["repeated"] else 1)]
            binds = {"pack_sha256": pack["pack_sha256"], "partition": partition}
        elif phase in ("reevaluation", EXPLORATORY):
            if partition is not None or (freeze is None) != (phase == EXPLORATORY):
                raise ValueError("reevaluation requires a freeze and exploratory evaluation uses an explicit exploratory plan")
            fixed, rows, extra, _ = self.requests()
            items = [{"context": c, "replica": 0, "stage": name}
                     for name, entries in (("row", rows), ("fixed_cell", fixed),
                                           ("conditional_cell", {k: c for k, c in extra.items() if k not in fixed}))
                     for _, c in sorted(entries.items())]
            binds = ({"interpretation": "exploratory_no_human_review"} if phase == EXPLORATORY
                     else {"freeze_sha256": freeze["freeze_sha256"]})
        else:
            raise ValueError("unknown AOE judge phase")
        for item in items:
            item["context_id"] = fingerprint(item["context"])
            payload = request(item["context"], self.judge)
            item["prompt_sha256"] = fingerprint(payload)
            item["estimated_input_tokens"] = (len(canonical(payload)) + 3) // 4
        stats = dict(Counter(item["stage"] for item in items))
        pricing = self.judge["pricing"]
        estimate = sum(token_cost(item["estimated_input_tokens"], pricing["input_per_million"])
                       + token_cost(160, pricing["output_per_million"]) for item in items)
        reserve = len(items) * usd_reserve(self.judge, self.judge["max_input_tokens"])
        count_ceiling = pricing["count_max_usd"]
        return signed({"schema": "aoe-judge-plan-v1", "study_id": self.study_id, "phase": phase, **binds,
                       "fixture_sha256": fixture_sha, "judge": self.judge, "counts": stats, "requests": items,
                       "provenance": self.provenance, "estimated_tokens": sum(i["estimated_input_tokens"] for i in items),
                       "estimate_output_tokens_per_request": 160, "generation_estimate_usd": money(estimate),
                       "generation_ceiling_usd": money(reserve),
                       "full_ceiling_usd": money(reserve + len(items) * convert_cost(count_ceiling))
                       if count_ceiling is not None else None}, "plan_sha256")

    def assess(self, lookup):
        decided = []
        for case in self.cases:
            run, score, table = (case[k] for k in ("run", "base", "table"))
            base = {"status": "scored" if table else "evaluation_pending",
                    **{new: score.get(old) for new, old in METRIC_FIELDS.items()}}
            if case["baseline_detail"] is not None:
                base.update(case["baseline_detail"])
                base["ambiguous_groups"] = score["ambiguous_groups"]
            scores = {BASE: base}
            for protocol in (NORMALIZED, CELL, ROW_CELL):
                if table is None:
                    scores[protocol] = {"status": "evaluation_pending", "rows": None, "informative": None, "fixed": None}
                else:
                    scores[protocol] = evaluate(table, protocol, lookup, fingerprint([self.study_id, run["run_id"], protocol]))
                    if protocol == NORMALIZED:
                        for name in METRIC_FIELDS:
                            old = base[name]
                            new = scores[protocol][name]
                            if any(new[k] != old[k] for k in ("gold", "predicted")) or name == "rows" and new != old:
                                raise ValueError("normalization changed row alignment or metric denominators")
            decided.append({"run": run, "task": score["task"], "scores": scores, "archive": case["archive"], "regime": case["archive"]["regime"],
                            "raw_reference": score["raw_reference"], "gold_reference": score["gold_reference"],
                            "extraction_status": score["extraction_status"], "prediction_valid": score["prediction_valid"],
                            "gold": case["gold"], "prediction": case["prediction"], "journal": case["journal"]})
        return decided


def artifact(workspace, folder, identity, name):
    return workspace / folder / checked(identity) / name


def load_bound(path, field, study):
    data = read(path)
    verify_signature(data, field)
    if data["study_id"] != study.study_id:
        raise ValueError("artifact inputs or implementation changed")
    return data


def plan_at(study, identity, *, allow_saved_calibration=False):
    data = read(artifact(study.workspace, "plans", identity, "plan.json"))
    verify_signature(data, "plan_sha256")
    saved_calibration = data["study_id"] != study.study_id
    if saved_calibration:
        previous = {**study.provenance, "implementation": {**study.provenance["implementation"],
                                                           **PRE_EXPLORATORY_IMPLEMENTATION}}
        if (not allow_saved_calibration or data["phase"] != "calibration"
                or data["provenance"] != previous or data["study_id"] != fingerprint(previous)):
            raise ValueError("artifact inputs or implementation changed")
    freeze = frozen_at(study, data["freeze_sha256"]) if data["phase"] == "reevaluation" else None
    rebuilt = study.format_plan(data["phase"], data.get("partition"), freeze, data["fixture_sha256"])
    if saved_calibration:
        body = {k: v for k, v in rebuilt.items() if k != "plan_sha256"}
        rebuilt = signed({**body, "study_id": data["study_id"], "provenance": data["provenance"]}, "plan_sha256")
    if rebuilt != data or data["plan_sha256"] != identity:
        raise ValueError("plan does not match the current study and approved requests")
    if saved_calibration:
        with Ledger(budget_path(study, data["fixture_sha256"]), read_only=True) as ledger:
            judge = StructuredJudge(ledger, study.judge, namespace_for(data))
            if any(judge.observed(item["context"], item["replica"]) is None for item in data["requests"]):
                raise ValueError("saved calibration has incomplete judge observations")
    return data


def report_at(study, identity):
    data = load_bound(artifact(study.workspace, "calibration-results", identity, "report.json"), "review_sha256", study)
    if data["review_sha256"] != identity or not data["gate_passed"] or data["partition"] != "heldout":
        raise ValueError("judge freeze requires explicit approval of a passing held-out report")
    plan = plan_at(study, data["plan_sha256"], allow_saved_calibration=True)
    dev = plan_at(study, data["development_plan_sha256"], allow_saved_calibration=True)
    if (plan["phase"] != "calibration" or plan["partition"] != "heldout" or plan["fixture_sha256"] != data["fixture_sha256"]
            or dev["phase"] != "calibration" or dev["partition"] != "development" or dev["fixture_sha256"] != data["fixture_sha256"]):
        raise ValueError("calibration report does not match its signed plans")
    pack, cases = study.pack()
    require_development(study, plan, data["development_plan_sha256"])
    with Ledger(budget_path(study, plan["fixture_sha256"]), read_only=True) as ledger:
        judge = StructuredJudge(ledger, study.judge, namespace_for(plan))
        rebuilt = calibration_report(pack, cases, *data["annotations"], judge.compare, "heldout")
    if any(data[k] != v for k, v in rebuilt.items()):
        raise ValueError("calibration report differs from persisted judgments or independent annotations")
    return data


def frozen_at(study, identity):
    path = artifact(study.workspace, "freezes", identity, "freeze.json")
    data = load_bound(path, "freeze_sha256", study)
    if data["freeze_sha256"] != identity:
        raise ValueError("freeze path does not match its signature")
    report = report_at(study, data["review_sha256"])
    if report["fixture_sha256"] != data["fixture_sha256"] or data["judge"] != study.judge:
        raise ValueError("freeze does not refer to an approved calibration")
    return data


def evaluate_with_plan(study, path, plan):
    if plan is None:
        return study.assess(lambda _: None), {}, None
    if plan["phase"] not in ("reevaluation", EXPLORATORY):
        raise ValueError("assessment requires a reevaluation or exploratory plan")
    if not path.exists():
        return study.assess(lambda _: None), {}, None
    with Ledger(path, read_only=True) as ledger:
        judge = StructuredJudge(ledger, study.judge, namespace_for(plan))
        snapshot = ledger.snapshot()
        contexts = {entry["context_id"]: entry["context"] for entry in plan["requests"]}
        keys = {judge.key(c): k for k, c in contexts.items()}
        selected = [item for item in snapshot["attempts"] if item["key"] in keys]
        decisions = {}
        for item in selected:
            identifier = keys[item["key"]]
            entry = decisions.setdefault(identifier, {"decision": None})
            entry[item["stage"]] = item
            if item["stage"] == "generate":
                entry["decision"] = judge.observed(contexts[identifier])
        used = {"cache_hits": ledger.db.execute("SELECT COUNT(*) FROM hits WHERE plan=?", (plan["plan_sha256"],)).fetchone()[0],
                "attempts": len(selected), "states": dict(Counter(item["state"] for item in selected)),
                "reconciled_estimate_usd": money(sum(item["spent"] for item in selected)),
                "reserved_usd": money(sum(item["reserved"] for item in selected))}
        cases = study.assess(lambda c: decisions.get(fingerprint(c), {}).get("decision"))
        return cases, decisions, used


def namespace_for(plan):
    if plan["phase"] == "calibration":
        return ["calibration", plan["plan_sha256"]]
    if plan["phase"] == EXPLORATORY:
        return [EXPLORATORY, plan["plan_sha256"]]
    return ["reevaluation", plan["study_id"], plan["freeze_sha256"], plan["fixture_sha256"]]


def budget_path(study, fixture_sha):
    return study.workspace / ("judge-ledger.sqlite3" if fixture_sha is None else f"fixture-{fixture_sha}.sqlite3")


def require_development(study, heldout, identity):
    if not identity:
        raise ValueError("held-out operations require a completed development plan")
    plan = plan_at(study, identity, allow_saved_calibration=True)
    if (plan["phase"] != "calibration" or plan["partition"] != "development"
            or plan["fixture_sha256"] != heldout["fixture_sha256"] or plan["pack_sha256"] != heldout["pack_sha256"]):
        raise ValueError("invalid development plan")
    with Ledger(budget_path(study, plan["fixture_sha256"]), read_only=True) as ledger:
        judge = StructuredJudge(ledger, study.judge, namespace_for(plan))
        if any(judge.compare(i["context"], i["replica"]) is None for i in plan["requests"]):
            raise ValueError("development judge observations are incomplete")


def run_plan(study, args):
    plan = plan_at(study, args.approve_plan)
    fixture_sha = file_hash(args.fixture) if args.fixture else None
    if fixture_sha != plan["fixture_sha256"]:
        raise ValueError("approved plan and selected fixture mode differ")
    if plan["phase"] == "reevaluation" and frozen_at(study, plan["freeze_sha256"])["fixture_sha256"] != fixture_sha:
        raise ValueError("calibration and reevaluation transport modes differ")
    if plan["phase"] == "calibration" and plan["partition"] == "heldout":
        require_development(study, plan, args.development_plan)
    budget = convert_cost(args.max_cost_usd)
    if not args.fixture and budget <= 0:
        raise ValueError("a live plan requires a positive explicit USD budget")
    if not args.fixture and study.judge["pricing"]["count_max_usd"] is None:
        raise ValueError("live dispatch requires independently verified token-count pricing before a plan can be authorized")
    settings = study.judge
    if args.fixture:
        settings = {**study.judge, "pricing": {**study.judge["pricing"], "count_max_usd": "0",
                                               "input_ceiling_per_million": "0", "output_per_million": "0"}}
        transport = FixtureTransport(read(args.fixture), settings["model"])
        return dispatch(study, plan, args, settings, transport, budget)
    path = budget_path(study, fixture_sha)
    if args.resume and not path.is_file():
        raise ValueError("cannot resume before the plan has been authorized")
    from llm import API_URLS, embedding_key
    from openai import OpenAI
    key = embedding_key(ROOT / ".env")
    with OpenAI(api_key=key, base_url=API_URLS["openai"], max_retries=0, timeout=settings["timeout_seconds"]) as client:
        try:
            available = client.models.retrieve(settings["model"])
        except Exception as exc:
            from llm import api_error_details
            raise ValueError(f"judge model availability check failed: {api_error_details(exc, key)}") from None
        if available.id != settings["model"]:
            raise ValueError("account returned unexpected judge model")
        return dispatch(study, plan, args, settings, OpenAITransport(client, key, settings), budget)


def dispatch(study, plan, args, settings, transport, budget):
    path = budget_path(study, plan["fixture_sha256"])
    approved = {(i["context_id"], i["replica"]): i for i in plan["requests"]}
    counts = Counter()
    with Ledger(path) as ledger:
        ledger.authorize(plan["plan_sha256"], budget, args.resume)
        judge = StructuredJudge(ledger, settings, namespace_for(plan), plan=plan["plan_sha256"], transport=transport)

        def ask(context, replica=0, consumer=None):
            index = fingerprint(context), replica
            if (index not in approved or approved[index]["prompt_sha256"] != fingerprint(request(context, settings))):
                raise ValueError("judge request is outside the approved plan")
            decision = judge.compare(context, replica, consumer)
            counts["resolved" if decision else "unresolved"] += 1
            return decision

        if plan["phase"] == "calibration":
            for item in plan["requests"]:
                ask(item["context"], item["replica"], item["context_id"])
        else:
            for stage in ("row", "fixed_cell"):
                for item in plan["requests"]:
                    if item["stage"] == stage:
                        ask(item["context"], consumer=stage)
            for case in study.cases:
                if case["table"] is not None:
                    evaluate(case["table"], ROW_CELL,
                             lambda c: judge.observed(c) if c["kind"] == "row"
                             else ask(c, consumer=case["run"]["run_id"]), case["run"]["run_id"])
    print(f"Judge dispatch complete | {dict(counts)} | ledger {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/aoe_study_v1.json")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "calibration-export"):
        commands.add_parser(name)
    for name in ("evaluate-offline", "report", "status"):
        commands.add_parser(name).add_argument("--plan")
    plans = commands.add_parser("plan")
    plans.add_argument("--phase", choices=("calibration", "reevaluation", EXPLORATORY), required=True)
    plans.add_argument("--partition", choices=sorted(PARTITIONS))
    plans.add_argument("--freeze")
    plans.add_argument("--fixture", type=Path)
    live = commands.add_parser("run")
    live.add_argument("--approve-plan", required=True)
    live.add_argument("--max-cost-usd", required=True)
    live.add_argument("--resume", action="store_true")
    live.add_argument("--development-plan")
    live.add_argument("--fixture", type=Path)
    calibration = commands.add_parser("calibration-report")
    calibration.add_argument("--plan", required=True)
    calibration.add_argument("--development-plan")
    for option in ("review-a", "review-b", "adjudication"):
        calibration.add_argument(f"--{option}", type=Path, required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--approve-review", required=True)
    args = parser.parse_args(argv)
    try:
        study = Study(args.config)
        execute(study, args)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, sqlite3.Error) as exc:
        print(f"aoe-study: {exc}", file=sys.stderr)
        return 2
    return 0


def execute(study, args):
    if args.command == "calibration-export":
        pack, cases = study.pack()
        path = artifact(study.workspace, "calibration", pack["pack_sha256"], "review-pack.json")
        publish(path.parent, {path.name: canonical(pack) + b"\n", "partition-index.json": canonical(cases) + b"\n"})
        print(path)
    elif args.command == "plan":
        frozen_config = frozen_at(study, args.freeze) if args.freeze else None
        fixture = file_hash(args.fixture) if args.fixture else None
        if frozen_config is not None and frozen_config["fixture_sha256"] != fixture:
            raise ValueError("fixture mode differs from the approved freeze")
        plan = study.format_plan(args.phase, args.partition, frozen_config, fixture)
        path = artifact(study.workspace, "plans", plan["plan_sha256"], "plan.json")
        sealed(path, plan)
        print(f'{args.phase} | {plan["plan_sha256"]} | {plan["counts"]} | estimated generation USD '
              f'{plan["generation_estimate_usd"]} | {path}')
    elif args.command == "run":
        run_plan(study, args)
    elif args.command == "calibration-report":
        plan = plan_at(study, args.plan, allow_saved_calibration=True)
        if plan["phase"] != "calibration":
            raise ValueError("calibration report requires a calibration plan")
        partition = plan["partition"]
        if partition == "heldout":
            require_development(study, plan, args.development_plan)
        pack, cases = study.pack()
        annotations = [read(p) for p in (args.review_a, args.review_b, args.adjudication)]
        with Ledger(budget_path(study, plan["fixture_sha256"]), read_only=True) as ledger:
            judge = StructuredJudge(ledger, study.judge, namespace_for(plan))
            result = calibration_report(pack, cases, *annotations, judge.compare, partition)
        result = signed({**result, "study_id": study.study_id, "plan_sha256": plan["plan_sha256"],
                         "development_plan_sha256": args.development_plan, "fixture_sha256": plan["fixture_sha256"],
                         "annotations": annotations}, "review_sha256")
        path = artifact(study.workspace, "calibration-results", result["review_sha256"], "report.json")
        sealed(path, result)
        print(f'Gate passed: {result["gate_passed"]} | {result["review_sha256"]} | {path}')
    elif args.command == "freeze":
        report = report_at(study, args.approve_review)
        result = signed({"schema": "aoe-judge-freeze-v1", "study_id": study.study_id, "provenance": study.provenance,
                         "judge": study.judge, "review_sha256": report["review_sha256"],
                         "fixture_sha256": report["fixture_sha256"]}, "freeze_sha256")
        path = artifact(study.workspace, "freezes", result["freeze_sha256"], "freeze.json")
        sealed(path, result)
        print(f'Judge frozen | {result["freeze_sha256"]} | {path}')
    elif args.command == "audit":
        fixed, rows, extra, _ = study.requests()
        from .report import audit
        result = audit(study, {"fixed_cell": len(fixed), "row": len(rows),
                               "conditional_cell": len(extra.keys() - fixed.keys())})
        path = artifact(study.workspace, "audit", study.study_id, "audit.json")
        sealed(path, result)
        print(canonical(result["summary"]).decode("utf-8"))
        print(path)
    else:
        plan = (plan_at(study, args.plan, allow_saved_calibration=args.command == "status")
                if args.plan else None)
        path = budget_path(study, plan["fixture_sha256"] if plan else None)
        if args.command == "status":
            if plan is None or not path.exists():
                print("No selected plan has dispatched judge requests.")
                return
            with Ledger(path, read_only=True) as ledger:
                result = ledger.snapshot()
                rows = [item for item in result["attempts"] if item["plan"] == plan["plan_sha256"]]
                print(f'{plan["phase"]} | {dict(Counter(r["state"] for r in rows))} | '
                      f'estimated USD {money(sum(r["spent"] for r in rows))} | '
                      f'reserved USD {money(sum(r["reserved"] for r in rows))}')
            return
        cases, decisions, usage = evaluate_with_plan(study, path, plan)
        from .report import export
        calibration = None
        if plan and plan["phase"] == "reevaluation":
            config = frozen_at(study, plan["freeze_sha256"])
            calibration = report_at(study, config["review_sha256"])
        output = export(study, cases, decisions, usage, plan, calibration, html=args.command == "report")
        print(output)
