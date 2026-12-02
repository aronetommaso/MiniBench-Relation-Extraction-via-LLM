"""Bind a live test plan to a verified live pilot and its review artifacts."""

from analysis.loader import EVALUATION_FILES, frozen, predictions
from analysis.storage import Inputs, checked, file_hash, inside
from evaluation.aoe import DETERMINISTIC
from evaluation.common import canonical, digest_bytes, fingerprint, strict_json
from experiments.persistence import atomic, writer_lock
from reporting.builder import validate as validate_analysis

CORE_FIELDS = {"schema_version", "pilot_experiment_id", "pilot_manifest_sha256", "dataset_snapshots",
               "conditions_sha256", "pricing_sha256", "test_limits", "evaluation_protocol",
               "evaluation_config_sha256", "analysis_config_sha256", "provenance_binding"}
BINDING_FIELDS = {"pilot_plan_sha256", "provenance_sha256", "pilot_review", "configuration_files"}


def configuration_binding(pilot, freeze, binding):
    files = binding["configuration_files"]
    if set(files) != {"evaluation", "analysis"}:
        raise ValueError("pilot freeze configuration inventory differs")
    for kind in ("evaluation", "analysis"):
        reference = files[kind]
        if set(reference) != {"path", "sha256"}:
            raise ValueError("invalid pilot freeze configuration reference")
        path = inside(pilot, reference["path"])
        data = path.read_bytes()
        digest = digest_bytes(data)
        effective = fingerprint(strict_json(data)) if kind == "analysis" else digest
        if digest != checked(reference["sha256"]) or effective != freeze[f"{kind}_config_sha256"]:
            raise ValueError(f"pilot freeze {kind} configuration digest mismatch")


def verified_review(pilot, expected, review):
    """Validate the saved evaluation and analysis of the entire primary pilot."""
    paths = {}
    for kind in ("evaluation", "analysis"):
        reference = review[kind]
        if set(reference) != {"manifest_path", "manifest_sha256"}:
            raise ValueError(f"invalid pilot {kind} reference")
        path = inside(pilot, reference["manifest_path"])
        if file_hash(path) != checked(reference["manifest_sha256"]):
            raise ValueError(f"pilot {kind} manifest digest mismatch")
        if path.name != f"{kind}_manifest.json":
            raise ValueError(f"invalid pilot {kind} manifest path")
        paths[kind] = path

    evaluation = strict_json(paths["evaluation"].read_bytes())
    identity = {k: v for k, v in evaluation.items() if k not in {"derived_artifacts", "evaluation_id"}}
    if (evaluation["schema_version"] != "evaluation-artifacts-v1" or evaluation["synthetic"] is not False
            or evaluation["protocol"] != DETERMINISTIC or evaluation["selection"]
            or evaluation["experiment_manifest_sha256"] != expected["pilot_manifest_sha256"]
            or evaluation["config_sha256"] != expected["evaluation_config_sha256"]
            or fingerprint(identity) != evaluation["evaluation_id"]
            or set(evaluation["derived_artifacts"]) != set(EVALUATION_FILES)):
        raise ValueError("pilot evaluation provenance is not the complete deterministic live pilot")
    inputs = Inputs({"evaluation": paths["evaluation"].parent, "experiment": pilot})
    for name, digest in evaluation["derived_artifacts"].items():
        inputs.reference("evaluation", name, digest)
    scores = list(inputs.rows("evaluation", "instance_scores.jsonl"))
    analysis = validate_analysis(paths["analysis"].parent)
    record = analysis["evaluations"].get(DETERMINISTIC, {})
    if (analysis["synthetic"] is not False or analysis["run_mode"] != "live" or analysis["partial_notices"]
            or analysis["experiment_manifest_sha256"] != expected["pilot_manifest_sha256"]
            or analysis["plan_sha256"] != expected["provenance_binding"]["pilot_plan_sha256"]
            or analysis["dataset_snapshots"] != expected["dataset_snapshots"]
            or fingerprint(analysis["provenance"]) != expected["provenance_binding"]["provenance_sha256"]
            or analysis["settings_sha256"] != expected["analysis_config_sha256"]
            or analysis["settings"]["primary_aoe_protocol"] != DETERMINISTIC
            or record.get("sha256") != review["evaluation"]["manifest_sha256"]
            or record.get("evaluation_id") != evaluation["evaluation_id"]):
        raise ValueError("pilot analysis does not prove review of the bound evaluation")
    return evaluation, [score for _, score in scores], analysis


def validate_bound_freeze(test_plan):
    from .runner import campaign_deadline, experiment_root, load_frozen, restore
    from .accounting import Ledger, pricing_table

    freeze = test_plan["pilot_freeze"]
    if not isinstance(freeze, dict) or set(freeze) != CORE_FIELDS or freeze["schema_version"] != "pilot-freeze-v1":
        raise ValueError("live tests require a provenance-bound pilot-freeze-v1 artifact")
    if freeze["evaluation_protocol"] != DETERMINISTIC:
        raise ValueError("live semantic calibration verification is unavailable")
    for field in ("dataset_snapshots", "conditions_sha256", "pricing_sha256"):
        if freeze[field] != test_plan[field]:
            raise ValueError(f"pilot freeze mismatch: {field}")
    if freeze["test_limits"] != test_plan["resource_limits"]:
        raise ValueError("pilot freeze mismatch: test limits")
    for key in ("evaluation_config_sha256", "analysis_config_sha256", "pilot_manifest_sha256", "pricing_sha256"):
        checked(freeze[key])
    binding = freeze["provenance_binding"]
    if set(binding) != BINDING_FIELDS or set(binding["pilot_review"]) != {"evaluation", "analysis"}:
        raise ValueError("invalid pilot freeze provenance binding")
    if binding["provenance_sha256"] != fingerprint(test_plan["provenance"]):
        raise ValueError("benchmark code or dependency provenance differs from the pilot freeze")
    pilot = experiment_root(freeze["pilot_experiment_id"])
    with writer_lock(pilot, create=False):
        plan, campaign = load_frozen(pilot)
        inputs = Inputs({"experiment": pilot})
        manifest, sha, _, _, runs = frozen(inputs)
        if (sha != freeze["pilot_manifest_sha256"] or campaign["mode"] != "live" or manifest["split"] != "pilot"
                or plan["execution_plan_hash"] != binding["pilot_plan_sha256"] or plan["provenance"] != test_plan["provenance"]
                or plan["tokenizer_sha256"] != test_plan["tokenizer_sha256"] or plan["sandbox"] != test_plan["sandbox"]
                or "instance_ids" in plan["configuration"] or "method_ids" in plan["configuration"]
                or len(runs) != manifest["pilot_full_matrix_count"]):
            raise ValueError("pilot freeze does not identify a complete matching live plan")
        for field in ("dataset_snapshots", "conditions_sha256", "pricing_sha256"):
            if plan[field] != test_plan[field]:
                raise ValueError(f"pilot plan mismatch: {field}")
        for field in ("datasets", "methods", "backbones", "embedding_cache_policy", "regime", "repetitions", "seed"):
            if plan["configuration"][field] != test_plan["configuration"][field]:
                raise ValueError(f"pilot and test configuration mismatch: {field}")
        raw, references = predictions(inputs, manifest, runs)
        ledger = Ledger(plan["resource_limits"], pricing_table(plan["pricing"], live=True),
                        deadline=campaign_deadline(campaign))
        attempts = restore(pilot, plan, campaign, ledger, repair=False)
        if any(not items or items[0]["state"] not in {"success", "failed"} or (run_id, "a0001") not in raw
               for run_id, items in attempts.items()):
            raise ValueError("pilot lacks sealed terminal primary attempts")
        if ledger.unsafe or set(ledger.intents) - ledger.outcomes.keys() or any(
                entry["disposition"] == "delivery_unknown" for entry in ledger.outcomes.values()):
            raise ValueError("pilot contains unresolved provider delivery or an out-of-envelope outcome")
        for run_id, items in attempts.items():
            for item in items:
                identity = (run_id, item["attempt"]["attempt_id"])
                journal = pilot / "attempts" / run_id / identity[1] / "events.jsonl"
                if (identity not in raw or item["wrapper"] is None or not journal.is_file()
                        or digest_bytes(canonical(item["wrapper"]) + b"\n") != raw[identity]["sealed_sha256"]):
                    raise ValueError("pilot attempt or journal was not sealed")
                with journal.open("rb") as stream:
                    stream.seek(-1, 2)
                    if stream.read(1) != b"\n":
                        raise ValueError("pilot journal has an incomplete tail")
        configuration_binding(pilot, freeze, binding)
        evaluation, scores, analysis = verified_review(pilot, freeze, binding["pilot_review"])
        if (evaluation["prediction_inputs"] != references
                or {k: v["snapshot_sha256"] for k, v in evaluation["datasets"].items()} != freeze["dataset_snapshots"]
                or analysis["counts"]["planned_runs"] != len(runs) or len(scores) != len(runs)
                or {row["run_id"] for row in scores} != runs.keys()):
            raise ValueError("pilot review coverage or prediction references differ from the live pilot")
        for score in scores:
            row = raw[(score["run_id"], "a0001")]
            if (score["attempt_id"] != "a0001" or score["synthetic"] is not False
                    or score["raw_reference"] != {k: row[k] for k in ("file_sha256", "line")}
                    or score["evaluation_status"] != "scored"):
                raise ValueError("pilot review contains an invalid primary assessment")


def build_freeze(pilot, test_plan, review, evaluation_config, analysis_config):
    from .runner import load_frozen

    plan, _ = load_frozen(pilot)
    review = {kind: {"manifest_path": path.resolve().relative_to(pilot.resolve()).as_posix(),
                     "manifest_sha256": file_hash(path)}
              for kind, path in review.items()}
    bound = {}
    for kind, source in (("evaluation", evaluation_config), ("analysis", analysis_config)):
        data = source.read_bytes()
        sha = digest_bytes(data)
        relative = f"analysis/freeze-configs/{kind}-{sha}.json"
        atomic(inside(pilot, relative), data, immutable=True)
        bound[kind] = {"path": relative, "sha256": sha}
    result = {"schema_version": "pilot-freeze-v1", "pilot_experiment_id": pilot.name,
              "pilot_manifest_sha256": file_hash(pilot / "experiment_manifest.json"),
              "dataset_snapshots": test_plan["dataset_snapshots"], "conditions_sha256": test_plan["conditions_sha256"],
              "pricing_sha256": test_plan["pricing_sha256"], "test_limits": test_plan["resource_limits"],
              "evaluation_protocol": DETERMINISTIC, "evaluation_config_sha256": file_hash(evaluation_config),
              "analysis_config_sha256": fingerprint(strict_json(analysis_config.read_bytes())),
              "provenance_binding": {"pilot_plan_sha256": plan["execution_plan_hash"],
                                     "provenance_sha256": fingerprint(test_plan["provenance"]),
                                     "pilot_review": review, "configuration_files": bound}}
    validate_bound_freeze({**test_plan, "pilot_freeze": result})
    return result
