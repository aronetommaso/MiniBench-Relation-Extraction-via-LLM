"""Sequential execution, authorization and recovery of experiment attempts."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter
import re

import benchmark
import evaluate
from evaluation.common import canonical, digest_bytes, fingerprint, strict_json

from .accounting import CampaignStop, Ledger, Observer, pricing_table, summarize_resources
from .persistence import Journal, atomic, now, save
from .planning import LIMITS, resolved, validate_id


def experiment_root(identifier):
    parent = benchmark.RESULTS.resolve()
    path = parent / validate_id(identifier)
    if path.resolve() != path:
        raise ValueError("unsafe experiment directory")
    return path


def locate(path):
    path = path.resolve()
    if path != experiment_root(path.name):
        raise ValueError("experiment path must be directly under results/")
    return path


def validate_freeze(plan):
    freeze = plan["pilot_freeze"]
    required = {"schema_version", "pilot_experiment_id", "pilot_manifest_sha256", "dataset_snapshots", "conditions_sha256",
                "pricing_sha256", "test_limits", "evaluation_protocol", "evaluation_config_sha256", "analysis_config_sha256"}
    if not isinstance(freeze, dict) or set(freeze) - (required | {"calibration"}) or required - set(freeze) or freeze["schema_version"] != "pilot-freeze-v1":
        raise ValueError("live tests require a valid pilot-freeze-v1 artifact")
    for field in ("dataset_snapshots", "conditions_sha256", "pricing_sha256"):
        if freeze[field] != plan[field]:
            raise ValueError(f"pilot freeze mismatch: {field}")
    if freeze["test_limits"] != plan["resource_limits"]:
        raise ValueError("pilot freeze mismatch: test limits")
    if any(not isinstance(freeze[k], str) or not re.fullmatch(r"[0-9a-f]{64}", freeze[k])
           for k in ("evaluation_config_sha256", "analysis_config_sha256", "pilot_manifest_sha256")):
        raise ValueError("invalid freeze artifact digest")
    if freeze["evaluation_protocol"] not in {"full-schema-deterministic-v1", "full-schema-calibrated-v1"}:
        raise ValueError("freeze must name a supported primary AOE protocol")
    if freeze["evaluation_protocol"] == "full-schema-calibrated-v1":
        calibration = freeze.get("calibration")
        if (not isinstance(calibration, dict) or calibration.get("passed") is not True
                or not isinstance(calibration.get("report_path"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", str(calibration.get("report_sha256")))):
            raise ValueError("hybrid primary requires a recorded passed calibration")
    pilot = experiment_root(freeze["pilot_experiment_id"])
    if freeze["evaluation_protocol"] == "full-schema-calibrated-v1":
        report = evaluate.child_path(pilot, calibration["report_path"]).read_bytes()
        if digest_bytes(report) != calibration["report_sha256"] or strict_json(report).get("passed") is not True:
            raise ValueError("the referenced calibration report was not verified")
    contents = (pilot / "experiment_manifest.json").read_bytes()
    if digest_bytes(contents) != freeze["pilot_manifest_sha256"]:
        raise ValueError("pilot manifest digest differs from the freeze")
    prior = strict_json(contents)
    if (prior.get("run_mode") != "live" or prior.get("split") != "pilot" or prior.get("conditions_sha256") != plan["conditions_sha256"]
            or prior.get("dataset_snapshots") != plan["dataset_snapshots"] or prior.get("pricing_sha256") != plan["pricing_sha256"]):
        raise ValueError("pilot manifest does not prove a matching live pilot")
    from types import SimpleNamespace

    runs, *_ = evaluate.load_runs(SimpleNamespace(experiment=pilot, synthetic=False, method=None, instance_id=None, run_id=None))
    if (len(runs) != len(prior["planned_runs"]) or len(runs) != prior.get("pilot_full_matrix_count")
            or any(raw["status"] in evaluate.PENDING or raw.get("run_mode") != "live" for _, _, raw, _ in runs)):
        raise ValueError("pilot must contain terminal primary attempts for the complete matching matrix")


def authorize(plan, *, live, approved_hash=None, allow_test=False):
    if not live:
        if approved_hash or allow_test:
            raise ValueError("live authorization is invalid for a simulated campaign")
        return pricing_table(plan["pricing"])
    if approved_hash != plan["execution_plan_hash"] or plan["provenance"]["benchmark_dirty_state"]:
        raise ValueError("live execution requires approval of the exact plan hash and a clean Git checkout")
    if LIMITS - {"instance_timeout_seconds"} - plan["resource_limits"].keys():
        raise ValueError("live execution requires positive campaign attempt, duration and monetary limits")
    prices = pricing_table(plan["pricing"], live=True)
    for run in plan["planned_runs"]:
        needed = {(run["provider"], run["model"], "generation")}
        if run["sub_model"]:
            needed.add((run["provider"], run["sub_model"], "generation"))
        if run["embedding_model"]:
            needed.add(("openai", run["embedding_model"], "embedding"))
        if needed - prices.keys():
            raise ValueError("pricing coverage is incomplete for the frozen plan")
    if plan["configuration"]["split"] == "test":
        if not allow_test:
            raise ValueError("test execution requires --allow-test")
        validate_freeze(plan)
    elif allow_test:
        raise ValueError("--allow-test applies only to a test campaign")
    return prices


def keys_for(plan, live):
    if not live:
        return {}, None
    keys = {}
    for run in plan["planned_runs"]:
        provider, model = run["provider"], run["model"]
        if provider not in keys:
            _, keys[provider] = benchmark.live_settings(benchmark.ROOT / ".env", model, provider)
    embedding = (keys.get("openai") or benchmark.embedding_key(benchmark.ROOT / ".env")) if any(
        run["embedding_model"] is not None for run in plan["planned_runs"]) else None
    return keys, embedding


def initial_files(root, plan, checks, *, live):
    if (root / "campaign.json").exists():
        raise ValueError("experiment already exists, use --resume")
    started = datetime.now(timezone.utc)
    seconds = plan["resource_limits"].get("campaign_timeout_seconds")
    campaign = {"schema_version": "campaign-v1", "plan_sha256": plan["execution_plan_hash"], "mode": "live" if live else "dry-run",
                "started_at": started.isoformat(), "deadline_at": (started + timedelta(seconds=seconds)).isoformat() if seconds else None,
                "approved_plan_sha256": plan["execution_plan_hash"] if live else None}
    save(root / "configuration.json", plan["configuration"], immutable=True)
    save(root / "execution_plan.json", plan, immutable=True)
    save(root / "preflight.json", checks)
    save(root / "campaign.json", campaign, immutable=True)
    return campaign


def load_frozen(root):
    plan = strict_json((root / "execution_plan.json").read_bytes())
    expected = plan.pop("execution_plan_hash")
    if (plan["schema_version"] != "execution-plan-v1" or fingerprint(plan) != expected or plan["experiment_id"] != root.name
            or strict_json((root / "configuration.json").read_bytes()) != plan["configuration"]):
        raise ValueError("frozen plan or configuration integrity check failed")
    from .planning import CONFIGURATION_IDS

    run_ids = [run["run_id"] for run in plan["planned_runs"]]
    if (len(set(run_ids)) != len(run_ids) or any(not re.fullmatch(r"[0-9a-f]{64}", run_id) for run_id in run_ids)
            or any(run["configuration_id"] not in CONFIGURATION_IDS for run in plan["planned_runs"])):
        raise ValueError("invalid frozen run identities")
    campaign = strict_json((root / "campaign.json").read_bytes())
    if (campaign["schema_version"] != "campaign-v1" or campaign["plan_sha256"] != expected or campaign["mode"] not in {"live", "dry-run"}
            or campaign["approved_plan_sha256"] != (expected if campaign["mode"] == "live" else None)):
        raise ValueError("campaign authorization metadata differs from the frozen plan")
    started = datetime.fromisoformat(campaign["started_at"])
    seconds = plan["resource_limits"].get("campaign_timeout_seconds")
    if campaign["deadline_at"] != ((started + timedelta(seconds=seconds)).isoformat() if seconds else None):
        raise ValueError("campaign deadline differs from the frozen limits")
    return {**plan, "execution_plan_hash": expected}, campaign


def campaign_deadline(campaign):
    if campaign["deadline_at"] is None:
        return None
    return perf_counter() + (datetime.fromisoformat(campaign["deadline_at"]) - datetime.now(timezone.utc)).total_seconds()


def prediction_path(root, run, attempt_id):
    return root / "predictions" / run["configuration_id"] / f"{run['run_id']}-{attempt_id}.jsonl"


def uncertain(events):
    intents = {event["call_id"] for event, _ in events if event["event_type"] == "dispatch_intended"}
    results = {event["call_id"]: payload["disposition"] for event, payload in events if event["event_type"] == "dispatch_outcome"}
    return bool(intents - results.keys() or "delivery_unknown" in results.values())


def wrapped(run, attempt, mode, state, result):
    return {"schema_version": "run-v1", "run_id": run["run_id"], "attempt_id": attempt["attempt_id"],
            "attempt": attempt["attempt"], "run_mode": mode, "execution_state": state, "result": result}


def partial_result(run, state, reason):
    return {**{field: run.get(field) for field in evaluate.IDENTITY_FIELDS}, "status": state, "prediction": None,
            "error": {"message": reason}, "raw_response": None, "calls": [], "usage": None}


def seal(root, run, journal, wrapper):
    journal.emit("prediction_prepared", wrapper, phase="attempt", status=wrapper["execution_state"])
    atomic(prediction_path(root, run, journal.attempt_id), canonical(wrapper) + b"\n", immutable=True)


def check_prediction(run, attempt, mode, wrapper):
    if (wrapper["schema_version"] != "run-v1" or wrapper["run_id"] != run["run_id"] or wrapper["attempt_id"] != attempt["attempt_id"]
            or wrapper["attempt"] != attempt["attempt"] or wrapper["run_mode"] != mode
            or wrapper["execution_state"] not in {"success", "failed", "interrupted", "delivery_unknown"}
            or any(wrapper["result"].get(field) != run.get(field) for field in evaluate.IDENTITY_FIELDS)):
        raise ValueError("prediction identity differs from the frozen plan")


def restore(root, plan, campaign, ledger, *, repair):
    all_attempts = {}
    planned = {run["run_id"] for run in plan["planned_runs"]}
    attempts_root = root / "attempts"
    if attempts_root.exists() and any(p.name not in planned for p in attempts_root.iterdir()):
        raise ValueError("unexpected run directory")
    for run in plan["planned_runs"]:
        run_id = run["run_id"]
        attempts = []
        for directory in sorted((attempts_root / run_id).glob("a*")):
            attempt_id = f"a{len(attempts) + 1:04d}"
            if directory.name != attempt_id or not directory.is_dir() or directory.is_symlink():
                raise ValueError("invalid attempt directory or nonconsecutive attempt IDs")
            attempt_path = directory / "attempt.json"
            if not attempt_path.is_file():
                # Atomic attempt initialization may have created only its directory.
                if (directory / "events.jsonl").exists() or prediction_path(root, run, attempt_id).exists():
                    raise ValueError("attempt artifacts are missing their identity")
                continue
            attempt = strict_json(attempt_path.read_bytes())
            if (attempt["run_id"] != run_id or attempt["attempt_id"] != attempt_id or attempt["attempt"] != len(attempts) + 1
                    or attempt["previous_attempt_id"] != (attempts[-1]["attempt"]["attempt_id"] if attempts else None)):
                raise ValueError("attempt identity mismatch")
            journal = Journal(root, run_id, attempt_id)
            events = journal.read(repair=repair)
            for event, payload in events:
                ledger.replay(event["event_type"], payload)
            destination = prediction_path(root, run, attempt_id)
            prepared = [payload for event, payload in events if event["event_type"] == "prediction_prepared"]
            if len(prepared) > 1 or prepared and events[-1][0]["event_type"] != "prediction_prepared":
                raise ValueError("invalid terminal journal")
            if prepared:
                wrapper = prepared[0]
                check_prediction(run, attempt, campaign["mode"], wrapper)
                data = canonical(wrapper) + b"\n"
                if destination.exists() and destination.read_bytes() != data:
                    raise ValueError("prediction artifact digest mismatch")
                if repair:
                    atomic(destination, data, immutable=True)
            else:
                if destination.exists():
                    raise ValueError("unsealed prediction artifact")
                state = "delivery_unknown" if uncertain(events) else "interrupted"
                if repair:
                    wrapper = wrapped(run, attempt, campaign["mode"], state, partial_result(run, state, "Interrupted attempt recovered from its journal."))
                    seal(root, run, journal, wrapper)
                    events = journal.read()
                else:
                    wrapper = None
            state = wrapper["execution_state"] if wrapper else "delivery_unknown" if uncertain(events) else "interrupted"
            attempts.append({"attempt": attempt, "state": state, "events": events, "wrapper": wrapper})
        all_attempts[run_id] = attempts
    return all_attempts


def projections(root, plan, campaign, attempts, ledger, *, reason=None, active=None, write=True):
    index, resources, statuses = [], [], []
    breakdown = defaultdict(Counter)
    failures = Counter()
    for run in plan["planned_runs"]:
        entries = attempts[run["run_id"]]
        primary = entries[0] if entries else None
        state = primary["state"] if primary else "running" if active == run["run_id"] else "planned"
        statuses.append({"run_id": run["run_id"], "state": state,
                         "attempts": [{"attempt_id": entry["attempt"]["attempt_id"], "state": entry["state"]} for entry in entries]})
        key = (run["dataset"], run["configuration_id"], run["provider"], run["model"])
        breakdown[key][state] += 1
        if primary and primary["wrapper"] and state == "failed":
            failures[primary["wrapper"]["result"]["status"]] += 1
        for entry in entries:
            resources.append((run, entry["events"]))
            path = prediction_path(root, run, entry["attempt"]["attempt_id"])
            if path.exists():
                index.append({"path": path.relative_to(root).as_posix(), "sha256": digest_bytes(path.read_bytes())})
    summary = {"experiment_id": plan["experiment_id"], "run_mode": campaign["mode"], "planned_runs": len(statuses),
               "states": dict(sorted(Counter(row["state"] for row in statuses).items())), "attempts": sum(map(len, attempts.values())),
               "started_runs": sum(row["state"] != "planned" for row in statuses),
               "terminal_runs": sum(row["state"] in {"success", "failed"} for row in statuses),
               "pause_reason": reason, "current_run_id": active, "failure_categories": dict(failures),
               "embedding_cache_policy": plan["configuration"]["embedding_cache_policy"],
               "elapsed_seconds": (datetime.now(timezone.utc) - datetime.fromisoformat(campaign["started_at"])).total_seconds(),
               "by_configuration": [{**dict(zip(("dataset", "configuration_id", "provider", "model"), key)), "states": dict(counts)}
                                    for key, counts in breakdown.items()], "resources": summarize_resources(resources, ledger)}
    if write:
        count = None
        if plan["configuration"]["split"] == "pilot" and not plan["configuration"].get("instance_ids"):
            count = len(plan["planned_runs"])
        save(root / "experiment_manifest.json", {"schema_version": "experiment-v1", "experiment_id": plan["experiment_id"],
             "run_mode": campaign["mode"], "split": plan["configuration"]["split"], "created_at": campaign["started_at"],
             "configuration_hash": fingerprint(plan["configuration"]), "execution_plan_hash": plan["execution_plan_hash"],
             "dataset_snapshots": plan["dataset_snapshots"], "dataset_source_revisions": plan["dataset_source_revisions"],
             "provenance": plan["provenance"], "sandbox": plan["sandbox"], "resource_limits": plan["resource_limits"],
             "conditions_sha256": plan["conditions_sha256"], "pricing_sha256": plan["pricing_sha256"],
             "embedding_cache_policy": plan["configuration"]["embedding_cache_policy"], "pilot_full_matrix_count": count,
             "planned_runs": plan["planned_runs"], "predictions": index})
        save(root / "execution_status.json", {"runs": statuses, "current_run_id": active})
        save(root / "execution_summary.json", summary)
        save(root / "accounting" / "resource_summary.json", summary["resources"])
    return summary


def execute_attempt(root, run, input_record, plan, campaign, previous, ledger, keys, embedding_key):
    attempt = {"run_id": run["run_id"], "attempt": len(previous) + 1, "attempt_id": f"a{len(previous) + 1:04d}",
               "previous_attempt_id": previous[-1]["attempt"]["attempt_id"] if previous else None, "started_at": now()}
    journal = Journal(root, run["run_id"], attempt["attempt_id"], (*keys.values(), embedding_key))
    live = campaign["mode"] == "live"
    observer = Observer(journal, ledger, run, live=live)
    args = resolved(run["method_options"], run, run["dataset"], run["instance_id"], live=live)
    args.benchmark_revision = plan["provenance"]["benchmark_git_revision"]
    args.benchmark_dirty = plan["provenance"]["benchmark_dirty_state"]
    cache = root / "cache" / "embeddings"
    cache = cache / run["run_id"] / attempt["attempt_id"] if run["embedding_cache_policy"] == "cold_per_attempt" else cache / "shared"
    if run["embedding_cache_policy"] == "cold_per_attempt" and cache.exists():
        raise ValueError("cold attempt already has a cache namespace")
    save(journal.directory / "attempt.json", attempt, immutable=True)
    journal.emit("run_started", {"configuration_hash": run["configuration_hash"], "mode": campaign["mode"],
                                  "embedding_cache_policy": run["embedding_cache_policy"]}, status="running")
    stopped = None
    directory, id_key, row, _ = input_record
    try:
        result = benchmark.run_instance(args, directory, id_key, run["split"], row, run["model"], keys.get(run["provider"]),
                                        embedding_key, observer=observer, embedding_cache_dir=cache)
        state = "success" if result["status"] in {"success", "dry_run"} else "failed"
    except CampaignStop as error:
        result = partial_result(run, error.status, str(error))
        state = "interrupted"
        stopped = error.status
    events = journal.read()
    if state != "success" and uncertain(events):
        state = "delivery_unknown"
    result = journal.sanitized(result)
    journal.emit("termination", {"extraction_status": result["status"], "error": result.get("error")}, status=state)
    wrapper = wrapped(run, attempt, campaign["mode"], state, result)
    check_prediction(run, attempt, campaign["mode"], wrapper)
    seal(root, run, journal, wrapper)
    return {"attempt": attempt, "state": state, "events": journal.read(), "wrapper": wrapper}, stopped


def execute(root, plan, campaign, records, prices, *, retry=None, acknowledge=None):
    ledger = Ledger(plan["resource_limits"], prices, deadline=campaign_deadline(campaign))
    attempts = restore(root, plan, campaign, ledger, repair=True)
    keys, embedding = keys_for(plan, campaign["mode"] == "live")
    queue = [run for run in plan["planned_runs"] if not attempts[run["run_id"]]]
    if retry:
        history = attempts.get(retry)
        prior = history[-1] if history else None
        if not prior or prior["state"] == "success" or acknowledge != prior["attempt"]["attempt_id"]:
            raise ValueError("retry requires an eligible previous attempt and matching acknowledgement")
        queue = [run for run in plan["planned_runs"] if run["run_id"] == retry]
    elif acknowledge:
        raise ValueError("--ack-previous-attempt requires --retry")
    reason = None
    for run in queue:
        try:
            ledger.check_time()
            if ledger.unsafe:
                raise CampaignStop("campaign_exposure_unknown", "observed billing data exceeded the configured envelope")
            if campaign["mode"] == "live":
                kinds = ("generation", "embedding") if run["embedding_model"] else ("generation",)
                if any(ledger.attempts[kind] >= ledger.limits[f"max_{kind}_attempts"] for kind in kinds):
                    raise CampaignStop("campaign_attempt_limit", "campaign attempt budget exhausted")
                if ledger.remaining() <= 0:
                    raise CampaignStop("campaign_cost_limit", "remaining monetary budget is exhausted")
        except CampaignStop as error:
            reason = error.status
            break
        projections(root, plan, campaign, attempts, ledger, active=run["run_id"])
        entry, reason = execute_attempt(root, run, records[run["dataset"], run["instance_id"]], plan, campaign,
                                       attempts[run["run_id"]], ledger, keys, embedding)
        attempts[run["run_id"]].append(entry)
        print(f"[{run['execution_order']}/{len(plan['planned_runs'])}] {run['dataset']} {run['instance_id']} "
              f"{run['configuration_id']} {entry['state']} ({entry['wrapper']['result']['status']})", flush=True)
        if reason == "runner_instance_deadline":
            reason = None
        if reason:
            break
    return projections(root, plan, campaign, attempts, ledger, reason=reason)
