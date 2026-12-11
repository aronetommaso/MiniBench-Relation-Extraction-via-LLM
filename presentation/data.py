"""Assemble the offline exhibit from verified, archived MiniBench records."""

from collections import Counter, defaultdict
from decimal import Decimal
from functools import cache
from pathlib import Path
import re

from analysis.statistics import intervals, summarize
from analysis.storage import checked, inside
from evaluation.aoe_study import verify_signature
from evaluation.aoe_study.judge import CELL_RUBRIC, ROW_RUBRIC
from evaluation.common import dataset_artifact_hashes, digest_bytes, fingerprint, strict_json
from reporting.aoe_judge import (CELL, NORMALIZED, PRIMARY, REGIMES, ROW_CELL, receipts_for,
                                 request_ids, score_counts, verified_input)
from reporting.builder import redact, validate

METHODS = ("vcl", "deepread_bm25", "deepread_vector", "deepread_hybrid", "memagent", "rlm")
PROTOCOLS = (PRIMARY, NORMALIZED, CELL, ROW_CELL)
CAMPAIGN_REGIMES = dict(zip(REGIMES, ("baseline", "relaxed"), strict=True))
DATASETS = {"aoe": "table_extraction", "docred": "relation_extraction"}
USAGE = ("input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens", "cache_write_tokens")
PRIVATE_PATH = re.compile(r'''(?i)(?:[A-Z]:[\\/]+(?:Users|Documents and Settings)[\\/]+[^\\/\s"']+|/(?:home|Users)/[^/\s"']+)''')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def clean(value):
    """Remove credentials and personal path prefixes, preserving scientific text."""
    def paths(value):
        if isinstance(value, str):
            return PRIVATE_PATH.sub("[user-home]", value)
        if isinstance(value, list):
            return [paths(item) for item in value]
        if isinstance(value, dict):
            return {paths(key): paths(item) for key, item in value.items()}
        return value

    return paths(redact(value))


def checked_json(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        require(digest_bytes(raw) == checked(expected), f"Digest mismatch for {path.name}")
    return strict_json(raw)


class Archive:
    def __init__(self, base, spec, snapshots):
        self.root = inside(base, spec["analysis"])
        self.meta = validate(self.root)
        self.regime, self.split = spec["regime"], spec["split"]
        meta = self.meta
        require(meta["analysis_id"] == spec["analysis_id"] and meta["run_mode"] == "live"
                and not meta["synthetic"] and not meta["partial_notices"]
                and meta["dataset_snapshots"] == snapshots, "Archive identity, mode, or snapshot mismatch")
        self.roots = {name: Path(path) for name, path in meta["input_roots"].items()}
        self.data = self.read("dataset.json")
        self.items = {item["key"]: item for item in self.data["instances"] if item["split"] == self.split}
        self.plan = self.plan_for("experiment", meta["plan_sha256"], meta["experiment_manifest_sha256"])
        self.plans = {meta["experiment_id"]: self.plan}
        for name, source in meta["provenance"].get("report_assembly", {}).get("campaigns", {}).items():
            if name != meta["experiment_id"]:
                tail = self.plan_for("recovery_experiment", source["plan_sha256"], source["manifest_sha256"])
                require(tail["experiment_id"] == name and all(
                    tail[key] == self.plan[key] for key in ("conditions_sha256", "dataset_snapshots",
                                                            "pricing_sha256", "provenance", "sandbox")),
                        "Recovery does not match the archived frozen conditions")
                self.plans[name] = tail
        self.runs = {run["run_id"]: run for plan in self.plans.values() for run in plan["planned_runs"]}
        self.resources = self.read("resources.json")
        self.statistics = self.read("statistical_results.json")

    def read(self, name, lines=False):
        raw = inside(self.root, name).read_bytes()
        require(digest_bytes(raw) == self.meta["derived_artifacts"][name], f"Changed analysis artifact {name}")
        return [strict_json(line) for line in raw.splitlines() if line] if lines else strict_json(raw)

    @cache
    def instance(self, key):
        return self.read(f"instances/{checked(key)}.json")

    def plan_for(self, root, plan_id, manifest_digest):
        folder = self.roots[root]
        plan = checked_json(folder / "execution_plan.json")
        expected = plan.pop("execution_plan_hash")
        require(expected == plan_id == fingerprint(plan) and plan["dataset_snapshots"] == self.meta["dataset_snapshots"],
                "Frozen plan identity mismatch")
        manifest = checked_json(folder / "experiment_manifest.json", manifest_digest)
        require(manifest["execution_plan_hash"] == plan_id, "Experiment manifest does not bind frozen plan")
        return plan

    def trace_payload(self, identifier):
        ref = self.meta["inputs"][checked(identifier)]
        path = inside(self.roots[ref["root"]], ref["path"])
        return checked_json(path, identifier), ref["path"]

    def provenance(self):
        plan = self.plan
        return {"analysis_id": self.meta["analysis_id"], "archive": self.meta["experiment_id"],
                "plan_sha256": self.meta["plan_sha256"], "manifest_sha256": self.meta["experiment_manifest_sha256"],
                "evaluator": self.meta["evaluations"][PRIMARY]["sha256"], "statistical_settings": self.meta["settings"],
                "snapshots": self.meta["dataset_snapshots"], "code": plan["provenance"]["benchmark_git_revision"],
                "submodules": plan["provenance"]["submodule_revisions"], "sandbox": plan["sandbox"],
                "pricing_sha256": plan["pricing_sha256"], "historical_pricing": plan["pricing"],
                "recovery": self.meta["provenance"].get("report_assembly"),
                "conditions": {run["configuration_id"]: {"limits": run["effective_configuration"],
                                                          "prompt": run["prompt_version"]}
                               for run in plan["planned_runs"]},
                "resources": {k: self.resources["accounting"][k] for k in ("totals", "generation", "embedding")},
                "campaign_seconds": self.resources["campaign_elapsed_seconds"]}


def money(values):
    return float(sum((Decimal(str(value)) for value in values if value is not None), Decimal(0)))


def resource_row(row):
    resources = row["resources"]
    phases = resources["phases"]
    return {"known": float(row["cost_usd"]) if row["cost_usd"] is not None else None,
            "complete": row["cost_complete"], "seconds": row["latency_seconds"],
            "retained": float(resources["total"]["retained_usd"]),
            "generation": float(resources["generation"]["known_cost_usd"]),
            "index": money(p["known_cost_usd"] for p in phases if p["kind"] == "embedding" and p["phase"] == "document"),
            "query": money(p["known_cost_usd"] for p in phases if p["kind"] == "embedding" and p["phase"] == "query"),
            "attempts": {k: resources[k]["observed_attempts"] for k in ("generation", "embedding")},
            "usage": {k: resources["total"]["usage"][k] for k in USAGE}}


def catalog_row(archive, observation, case, semantic, receipt_states):
    native = observation
    run, score = case["run"], case["score"]
    plan = archive.runs[native["run_id"]]
    require(all(run[k] == plan[k] for k in ("instance_id", "dataset", "split", "dataset_snapshot",
                                            "effective_configuration", "configuration_id", "model", "prompt_version"))
            and native["attempt_id"] == "a0001" and native["run_id"] == run["run_id"]
            and case["attempts"][0]["attempt_id"] == native["attempt_id"],
            "Run does not match the archived primary attempt")
    scores = {native["protocol"]: {"status": native["evaluation_status"], "metrics": native["metrics"],
                                   "alignment": native["alignment_sensitivity"]}}
    if semantic:
        require(all(semantic[k] == score[k] for k in ("raw_reference", "gold_reference", "extraction_status"))
                and semantic["archive"]["split"] == archive.split
                and semantic["regime"] == REGIMES[plan["experimental_regime"]]
                and semantic["task"] == native["task"] and semantic["journal"] ==
                f'attempts/{run["run_id"]}/{native["attempt_id"]}/events.jsonl'
                and all(semantic["run"][k] == run[k] for k in ("instance_id", "dataset_snapshot",
                                                               "configuration_id", "repetition"))
                and score_counts(semantic["scores"][PRIMARY]) == native["metrics"], "Judge score binding mismatch")
        for protocol in PROTOCOLS:
            item = semantic["scores"][protocol]
            scores[protocol] = {"status": item["status"], "metrics": score_counts(item),
                                "alignment": (item.get("informative") or {}).get("alignment_sensitivity"),
                                "judgments": dict(Counter(receipt_states.get(key, "not_dispatched")
                                                          for key in request_ids(item)))}
    return {"id": run["run_id"], "attempt": native["attempt_id"], "instance": run["instance_id"],
            "key": native["instance_key"], "group": native["source_component"],
            "method": native["configuration_id"], "repetition": native["repetition"],
            "dataset": native["dataset"], "task": native["task"], "length": native["estimated_tokens"],
            "stratum": native["length_stratum"] or native["sampling_group"], "split": archive.split,
            "regime": archive.regime, "campaign": native.get("source_campaign", archive.meta["experiment_id"]),
            "scores": scores,
            "execution": native["execution_state"], "status": native["native_status"],
            "valid": native["prediction_valid"], "errors": Counter(error["category"] for error in case["errors"]),
            "relations": native["breakdowns"].get("relation_types", {}),
            "assessment": native["assessment_id"], "resources": resource_row(native)}


def compile_intervals(rows, settings):
    result = {}
    for regime in ("baseline", "relaxed"):
        for split in ("test", "pilot"):
            for dataset, protocols, metric, mode in (
                ("aoe", PROTOCOLS, "informative_cells_lower", "macro"),
                ("docred", ("docred-v1",), "relations", "micro"),
            ):
                scope = [x for x in rows if (x["regime"], x["split"], x["dataset"]) == (regime, split, dataset)]
                metrics = {protocol: {x["id"]: x["scores"][protocol]["metrics"][metric] for x in scope
                                      if metric in x["scores"][protocol]["metrics"] and
                                      sum(x["scores"][protocol]["metrics"][metric][:2]) > 0}
                           for protocol in protocols}
                paired = set.intersection(*(set(m) for m in metrics.values()))
                for protocol, values in metrics.items():
                    common = {key for key, n in Counter(x["key"] for x in scope if x["id"] in values).items() if n == 6}
                    for cohort in ("available", "paired", "common"):
                        selected = [x for x in scope if x["id"] in values and
                                    (cohort != "paired" or x["id"] in paired) and
                                    (cohort != "common" or x["key"] in common)]
                        for method in ("all", *METHODS):
                            group = [x for x in selected if method in ("all", x["method"])]
                            identity = "/".join((regime, split, dataset, protocol, cohort, method))
                            counts = [values[x["id"]] for x in group]
                            result[identity] = {**intervals([(x["group"], c) for x, c in zip(group, counts, strict=True)],
                                                          mode, settings, identity),
                                                "summary": summarize(counts)}
    return result


class Blocks(dict):
    def put(self, key, value, origin, original):
        reviewed = clean(value)
        record = {"value": reviewed, "origin": origin, "original_sha256": original,
                  "embedded_sha256": fingerprint(reviewed), "redacted": reviewed != value}
        previous = self.setdefault(key, record)
        require(previous["embedded_sha256"] == record["embedded_sha256"], "Conflicting embedded payload")
        return key


def case_block(archive, case, instance, judge, blocks, dataset_root):
    row = case["run"]
    attempt = case["attempts"][0]
    trace = archive.read(attempt["trace_path"])
    require((trace["run_id"], trace["attempt_id"], trace["journal_head"], len(trace["events"])) ==
            (row["run_id"], attempt["attempt_id"], attempt["journal_head"], attempt["event_count"]),
            "Trace binding differs from the primary attempt")
    previous, seen = None, set()
    for seq, event in enumerate(trace["events"], 1):
        committed = {k: val for k, val in event.items() if k not in {"sha256", "preview"}}
        require(event["sequence_number"] == seq and event["previous_sha256"] == previous
                and event["sha256"] == fingerprint(committed)
                and event["event_id"] == fingerprint([row["run_id"], attempt["attempt_id"], seq])
                and (event["parent_event_id"] is None or event["parent_event_id"] in seen), "Invalid journal event chain")
        previous = event["sha256"]
        seen.add(event["event_id"])
    require(previous == trace["journal_head"], "Journal head mismatch")
    refs = {event["payload_reference"] for event in trace["events"]}
    refs.update((attempt["prediction_ref"], trace["prepared"]))
    for ref in sorted(refs - {None}):
        if ref not in blocks:
            value, source = archive.trace_payload(ref)
            blocks.put(ref, value, source, ref)
    for document in instance["instance"]["documents"]:
        identifier = document["sha256"]
        if document.get("path") and identifier not in blocks:
            raw = inside(dataset_root, document["path"]).read_bytes()
            require(digest_bytes(raw) == identifier, "Source document digest mismatch")
            blocks.put(identifier, raw.decode("utf-8"), document["path"], identifier)
    data = {"instance": instance["instance"], "vocabulary": instance["vocabulary"], "case": case,
            "trace": trace, "judge": judge["scores"] if judge else None,
            "diagnostics": [d for d in instance["diagnostics"] if d["run_id"] == row["run_id"]]}
    return blocks.put(row["run_id"], data, attempt["trace_path"], archive.meta["derived_artifacts"][attempt["trace_path"]])


def assemble(config, root):
    require(config["schema"] == "minibench-presentation-config-v1", "Unknown presentation configuration")
    dataset_root = inside(root, config["dataset_root"])
    snapshots = {k: fingerprint(dataset_artifact_hashes(dataset_root / v)) for k, v in DATASETS.items()}
    archive_specs = config["archives"]
    require(len(archive_specs) == 4 and {(x["regime"], x["split"]) for x in archive_specs}
            == {(a, b) for a in ("baseline", "relaxed") for b in ("pilot", "test")}, "Expected four campaign scopes")
    archives = [Archive(root, spec, snapshots) for spec in archive_specs]
    judge_root = inside(root, config["judge_report"])
    manifest, seal, assessments, decisions, usage = verified_input(judge_root)
    assessments = [strict_json(line) for line in assessments.splitlines() if line]
    judges = {x["run"]["run_id"]: x for x in assessments}
    require(len(judges) == len(assessments), "Repeated judge assessment identity")
    request_keys = {key for x in assessments for s in x["scores"].values() for key in request_ids(s)}
    receipts, states, _, judge_model, _, _ = receipts_for(request_keys, decisions, manifest["plan_sha256"])
    judge_plan = checked_json(inside(judge_root.parents[1], f"plans/{checked(manifest['plan_sha256'])}/plan.json"))
    verify_signature(judge_plan, "plan_sha256")
    require(judge_plan["study_id"] == manifest["study_id"] and judge_plan["plan_sha256"] == manifest["plan_sha256"]
            and judge_plan["phase"] == "exploratory" and judge_plan["judge"]["model"] == judge_model,
            "Exploratory judge plan differs from the sealed decisions")
    receipt_states = {key: item["state"] for key, item in receipts.items()}
    blocks = Blocks()
    gallery = {checked(item["run"]): dict(item) for item in config["cases"]}
    require(len(gallery) == len(config["cases"]), "Repeated gallery case")
    rows, seen, judged, campaigns, leafs = [], set(), set(), {}, {}
    for archive in archives:
        scope = f"{archive.regime}/{archive.split}"
        meta = archive.meta
        native = archive.read("instance_metrics.jsonl", lines=True)
        expected = {"cases": sum(x["dataset"] == "aoe" for x in native),
                    "dataset_sha256": snapshots["aoe"], "evaluation_sha256": meta["evaluations"][PRIMARY]["sha256"],
                    "experiment_sha256": meta["experiment_manifest_sha256"], "regime": REGIMES[archive.plan["configuration"]["regime"]],
                    "split": archive.split}
        require(expected in manifest["provenance"]["archives"], "Judge export omits the archived campaign")
        require(CAMPAIGN_REGIMES[archive.plan["configuration"]["regime"]] == archive.regime
                and len(native) == meta["counts"]["planned_runs"] == (360 if archive.split == "test" else 66),
                "Incorrect campaign scope or size")
        chosen_recovery = set()
        for row in native:
            identifier = row["run_id"]
            require(identifier not in seen and row["split"] == archive.split and row["instance_key"] in archive.items,
                    "Duplicate extraction identity or incorrect split")
            seen.add(identifier)
            detail = archive.instance(row["instance_key"])
            case = next(c for c in detail["cases"] if c["run"]["run_id"] == identifier)
            semantic = judges.get(identifier)
            require((semantic is not None) == (row["dataset"] == "aoe"), "Incomplete AOE judge association")
            if semantic:
                judged.add(identifier)
            rows.append(catalog_row(archive, row, case, semantic, receipt_states))
            if row.get("source_campaign", meta["experiment_id"]) != meta["experiment_id"]:
                chosen_recovery.add(identifier)
            if identifier in gallery:
                gallery[identifier]["block"] = case_block(archive, case, detail, semantic, blocks, dataset_root)
                if semantic:
                    for key in sorted({k for s in semantic["scores"].values() for k in request_ids(s)} & receipts.keys()):
                        blocks.put(key, receipts[key], "judge_decisions.json", fingerprint(decisions[key]))
            if archive.split == "test" and row["configuration_id"] == "rlm":
                trace = archive.read(case["attempts"][0]["trace_path"])
                calls = sum(c["phase"] == "rlm_subcall" for c in trace["calls"])
                leafs.setdefault(archive.regime, []).append(calls)
        recovery = {r["run_id"] for name, p in archive.plans.items() if name != meta["experiment_id"]
                    for r in p["planned_runs"]}
        require(chosen_recovery == recovery and (not recovery or len(recovery) == 36), "Recovery selection mismatch")
        campaigns[scope] = archive.provenance()
    require(judged == judges.keys() and all("block" in case for case in gallery.values()),
            "Gallery or judge considerations do not bind archived runs")
    require(len({(r["regime"], r["split"], r["instance"], r["dataset"], r["method"], r["repetition"])
                  for r in rows}) == len(rows), "Repeated experimental slot")
    rows_by_id = {r["id"]: r for r in rows}
    metadata = {k: config[k] for k in ("title", "subtitle", "author", "supervisor", "institution")}
    metadata["config_sha256"] = fingerprint(config)
    result = {"schema": "minibench-presentation-v1", "metadata": metadata, "methods": METHODS,
              "rows": rows, "gallery": [{**case, "row": rows_by_id[key]} for key, case in gallery.items()],
              "gallery_events": sum(len(blocks[key]["value"]["trace"]["events"]) for key in gallery),
              "campaigns": campaigns, "datasets": archives[0].data["metadata"],
              "statistics": compile_intervals(rows, archives[0].meta["settings"]),
              "archived_statistics": {f"{a.regime}/{a.split}": a.statistics for a in archives},
              "leaf_calls": {k: {"runs": sum(n > 0 for n in v), "calls": sum(v), "planned": len(v)}
                             for k, v in leafs.items()},
              "judge": {"model": judge_model, "mode": manifest["evaluation_mode"], "manifest_sha256": seal,
                        "plan_sha256": manifest["plan_sha256"], "states": states, "usage": usage,
                        "row_rubric": ROW_RUBRIC, "cell_rubric": CELL_RUBRIC,
                        "configuration": judge_plan["judge"]},
              "blocks": {"count": len(blocks), "redactions": sorted(key for key, v in blocks.items() if v["redacted"])}}
    protected = {f"{a.regime}/{a.split}/{name}": path for a in archives for name, path in a.roots.items()}
    return clean(result), blocks, {"dataset": dataset_root, "judge": judge_root.parents[1], **protected}
