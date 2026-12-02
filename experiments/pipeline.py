"""Configuration, persistence, and artifact handoffs for the unified CLI."""

from datetime import datetime, timezone
from pathlib import Path
import os
import subprocess
import sys

import benchmark
from analysis.loader import EVALUATION_FILES, frozen, predictions, trajectories
from analysis.storage import Inputs, checked, file_hash, inside
from analyze_results import configuration as analysis_configuration
from evaluation.aoe import DETERMINISTIC
from evaluation.cells import validate_config as validate_evaluation_config
from evaluation.common import dataset_artifact_hashes, fingerprint, strict_json
from reporting.builder import validate as validate_analysis

from .accounting import pricing_table
from .persistence import save, writer_lock
from .planning import CONFIGURATION_IDS, configuration_id, provenance, validate_config, validate_id
from .runner import load_frozen

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATHS = ("pilot", "benchmark", "pricing", "evaluation", "analysis")
TERMINAL = {"success", "failed"}


def read(path):
    return strict_json(path.read_bytes())


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def load_master(path):
    master = read(path)
    required = {"schema_version", "pipeline_id", "simulation_experiment_id", *CONFIG_PATHS}
    if not isinstance(master, dict) or set(master) != required or master["schema_version"] != "pipeline-config-v1":
        raise ValueError("invalid pipeline-config-v1 fields")
    validate_id(master["pipeline_id"])
    validate_id(master["simulation_experiment_id"])
    paths, hashes = {}, {}
    for name in CONFIG_PATHS:
        value = master[name]
        if name == "pricing" and value is None:
            continue
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must reference a configuration file")
        paths[name] = (path.parent / value).resolve()
        hashes[name] = file_hash(paths[name])
    pilot = validate_config(read(paths["pilot"]))
    test = validate_config(read(paths["benchmark"]))
    if pilot["split"] != "pilot" or test["split"] != "test":
        raise ValueError("pipeline requires separate pilot and test configurations")
    if len({pilot["experiment_id"].casefold(), test["experiment_id"].casefold(),
            master["simulation_experiment_id"].casefold()}) != 3:
        raise ValueError("simulation, pilot, and test experiment IDs must be distinct")
    for config in (pilot, test):
        if (set(config["datasets"]) != set(benchmark.DATASETS) or len(config["backbones"]) != 1
                or config["regime"] != "native_workflow" or config["embedding_cache_policy"] != "cold_per_attempt"
                or {configuration_id(m) for m in config["methods"]} != CONFIGURATION_IDS
                or {"instance_ids", "method_ids"} & config.keys()):
            raise ValueError("the primary pipeline requires the complete native matrix and one backbone")
    for key in ("datasets", "methods", "backbones", "seed"):
        if pilot[key] != test[key]:
            raise ValueError(f"pilot and test must share the same {key}")
    pricing = read(paths["pricing"]) if "pricing" in paths else None
    pricing_table(pricing)
    validate_evaluation_config(read(paths["evaluation"]))
    analysis_configuration(paths["analysis"])
    simulation = {**pilot, "experiment_id": master["simulation_experiment_id"]}
    snapshot = {"schema_version": "pipeline-v1", "configuration": master, "configuration_sha256": fingerprint(master),
                "referenced_files": {name: {"path": str(path), "sha256": hashes[name]} for name, path in paths.items()}}
    return snapshot, paths, {"simulation": simulation, "pilot": pilot, "test": test}, pricing


def receipts(paths):
    return {str(p): file_hash(p) for p in paths}


def verify_receipts(value):
    for path, digest in value.items():
        if file_hash(Path(path)) != checked(digest):
            raise ValueError(f"pipeline artifact digest mismatch: {path}")


def verify_campaign(root, config, pricing, planned=None):
    """Read the real runner snapshot and inspect journals with the analysis reader."""
    if not (root / "campaign.json").is_file():
        return None
    with writer_lock(root, create=False):
        actual, campaign = load_frozen(root)
        if actual["configuration"] != config or actual["pricing"] != pricing or planned and actual != planned:
            raise ValueError("saved campaign differs from the selected pipeline plan")
        if not (root / "experiment_manifest.json").is_file():
            return {"complete": False, "mode": campaign["mode"]}
        source = Inputs({"experiment": root})
        manifest, sha, _, _, runs = frozen(source)
        raw, references = predictions(source, manifest, runs)
        attempts, _ = trajectories(source, runs, raw, lambda *_: None, partial=True)
        if not all(
                items and items[0]["execution_state"] in TERMINAL and (run_id, "a0001") in raw
                and all(a["prediction_ref"] and not a["torn_tail"] for a in items)
                for run_id, items in attempts.items()):
            return {"complete": False, "mode": campaign["mode"]}
        status_path = root / "execution_status.json"
        summary_path = root / "execution_summary.json"
        accounting_path = root / "accounting" / "resource_summary.json"
        if not all(p.is_file() for p in (status_path, summary_path, accounting_path)):
            return {"complete": False, "mode": campaign["mode"]}
        actual_status = read(status_path)
        expected_status = [{"run_id": run_id, "state": entries[0]["execution_state"],
                           "attempts": [{"attempt_id": a["attempt_id"], "state": a["execution_state"]} for a in entries]}
                           for run_id, entries in attempts.items()]
        if actual_status != {"runs": expected_status, "current_run_id": None}:
            return {"complete": False, "mode": campaign["mode"]}
        summary = read(summary_path)
        resource = read(accounting_path)
        records = [a for entries in attempts.values() for a in entries]
        if (resource != summary["resources"] or summary["planned_runs"] != len(runs)
                or summary["terminal_runs"] != len(runs) or summary["run_mode"] != campaign["mode"]):
            raise ValueError("campaign status or accounting projection is inconsistent")
        for field in ("observed_attempts", "logical_calls"):
            if resource["totals"][field] != sum(a["resources"]["total"][field] for a in records):
                raise ValueError(f"campaign accounting differs from recorded calls: {field}")
        if campaign["mode"] == "dry-run" and any(
                a["resources"]["total"]["observed_attempts"] or a["resources"]["total"]["unknown_delivery"]
                for a in records):
            raise ValueError("the simulation contains a provider dispatch")
        if (any(a["resources"]["total"]["unknown_delivery"] for a in records)
                or resource["totals"]["unresolved_intentions"]):
            return {"complete": False, "mode": campaign["mode"]}
        source.verify()
        return {"complete": True, "mode": campaign["mode"], "manifest_sha256": sha,
                "references": references, "run_ids": sorted(runs),
                "files": receipts([root / "experiment_manifest.json", root / "execution_plan.json",
                                   status_path, summary_path, accounting_path])}


def verify_evaluation(output, campaign, *, synthetic, config_sha256):
    path = output / "evaluation_manifest.json"
    manifest = read(path)
    identity = {k: v for k, v in manifest.items() if k not in {"derived_artifacts", "evaluation_id"}}
    if (manifest["schema_version"] != "evaluation-artifacts-v1" or manifest["evaluation_id"] != fingerprint(identity)
            or manifest["experiment_manifest_sha256"] != campaign["manifest_sha256"]
            or manifest["prediction_inputs"] != campaign["references"] or manifest["synthetic"] is not synthetic
            or manifest["protocol"] != DETERMINISTIC or manifest["selection"] or manifest["config_sha256"] != config_sha256
            or set(manifest["derived_artifacts"]) != set(EVALUATION_FILES)):
        raise ValueError("evaluation provenance differs from selected campaign or configuration")
    source = Inputs({"evaluation": output})
    for name, digest in manifest["derived_artifacts"].items():
        source.reference("evaluation", name, digest)
    scores = [row for _, row in source.rows("evaluation", "instance_scores.jsonl")]
    if (sorted(row["run_id"] for row in scores) != campaign["run_ids"]
            or any(row["attempt_id"] != "a0001" or row["evaluation_status"] != "scored" for row in scores)):
        raise ValueError("evaluation does not cover the terminal primary matrix")
    return path


def verify_analysis(output, campaign, evaluation, settings_sha256, synthetic):
    manifest = validate_analysis(output)
    if (manifest["experiment_manifest_sha256"] != campaign["manifest_sha256"]
            or manifest["evaluations"][DETERMINISTIC]["sha256"] != file_hash(evaluation)
            or manifest["settings_sha256"] != settings_sha256 or manifest["synthetic"] is not synthetic
            or manifest["partial_notices"]):
        raise ValueError("analysis provenance differs from selected evaluation")
    return output / "analysis_manifest.json"


def verify_report(output, analysis):
    path = output / "report_manifest.json"
    manifest = read(path)
    if (manifest["schema_version"] != "report-v1" or manifest["analysis_id"] != read(analysis)["analysis_id"]
            or "report.html" not in manifest["files"]):
        raise ValueError("report provenance differs from selected analysis")
    for relative, digest in manifest["files"].items():
        if file_hash(inside(output, relative)) != checked(digest):
            raise ValueError(f"report artifact digest mismatch: {relative}")
    return path


class Pipeline:
    def __init__(self, directory, snapshot):
        self.directory = directory
        self.manifest_path = directory / "pipeline_manifest.json"
        self.state_path = directory / "progress.json"
        self.snapshot = snapshot
        self.state = {"schema_version": "pipeline-progress-v1", "pipeline_sha256": fingerprint(snapshot),
                      "queue": [], "stages": {}}
        if self.manifest_path.exists():
            if read(self.manifest_path) != snapshot:
                raise ValueError("pipeline configuration changed; choose a new pipeline ID")
            persisted = read(self.state_path) if self.state_path.exists() else None
            if persisted is not None:
                if (persisted["schema_version"] != self.state["schema_version"]
                        or persisted["pipeline_sha256"] != self.state["pipeline_sha256"]):
                    raise ValueError("pipeline progress does not match the manifest")
                self.state = persisted

    def begin(self, stages=None):
        save(self.manifest_path, self.snapshot, immutable=True)
        for previous in self.state["stages"].values():
            if previous["state"] == "running":
                previous.update(state="interrupted", finished_at=timestamp())
        if stages is not None:
            self.state["queue"] = stages
        self.flush()

    def flush(self):
        save(self.state_path, self.state)

    def verify_inputs(self):
        verify_receipts({ref["path"]: ref["sha256"] for ref in self.snapshot["referenced_files"].values()})

    def output(self, name):
        stage = self.state["stages"].get(name, {})
        if stage.get("state") != "completed":
            raise ValueError(f"required pipeline stage is unavailable: {name}")
        verify_receipts(stage["files"])
        return Path(stage["output"])

    def run(self, name, input_id, action, confirm, *, regenerate=False):
        self.verify_inputs()
        stages = self.state["stages"]
        prior = stages.get(name, {})
        if prior.get("state") == "completed" and not regenerate:
            if prior["input_sha256"] != input_id:
                raise ValueError(f"stage inputs changed: {name}; use a fresh pipeline or regenerate derived outputs")
            verify_receipts(prior["files"])
            confirm(Path(prior["output"]))
            print(f"{name}: verified existing output", flush=True)
            return True
        number = prior.get("attempt", 0) + 1
        log = self.directory / "logs" / name / f"a{number:04d}"
        while log.exists():
            number += 1
            log = log.with_name(f"a{number:04d}")
        log.mkdir(parents=True, exist_ok=False)
        if prior:
            save(log / "previous.json", prior, immutable=True)
        stage = {"state": "running", "input_sha256": input_id, "attempt": number, "log": str(log),
                 "started_at": timestamp()}
        stages[name] = stage
        self.flush()
        print(f"{name}: running | {log}", flush=True)
        try:
            output, files = action(log)
            self.verify_inputs()
            confirm(output)
            stage.update(state="completed", output=str(output), files=receipts(files))
        except AwaitingApproval as error:
            stage.update(state="awaiting_approval", message=str(error))
            print(str(error), flush=True)
            return False
        except KeyboardInterrupt:
            stage.update(state="interrupted", message="Stage interrupted")
            raise
        except Exception as error:
            stage.update(state="failed", message=str(error))
            raise
        finally:
            stage["finished_at"] = timestamp()
            self.flush()
        print(f"{name}: completed", flush=True)
        return True


class AwaitingApproval(ValueError):
    """An expected pipeline stop before a paid dispatch."""


def command(log, args, *, label=None):
    """Use the current interpreter and persist child output without echoing provider data."""
    label = label or "command"
    out = log / f"{label}.stdout.log"
    err = log / f"{label}.stderr.log"
    environment = os.environ | {"PYTHONUTF8": "1"}
    with out.open("wb") as stdout, err.open("wb") as stderr:
        with subprocess.Popen([sys.executable, *map(str, args)], cwd=ROOT, env=environment,
                              stdout=stdout, stderr=stderr) as process:
            try:
                code = process.wait()
            except KeyboardInterrupt:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                raise
    if code in {130, -2, 0xC000013A, -1073741510}:
        raise KeyboardInterrupt
    return code, out
