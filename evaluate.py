"""Evaluate immutable MiniBench prediction artifacts offline."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory

from prompts import OUTPUT_KEYS, validate_prediction
from evaluation import aoe, docred
from evaluation.cells import validate_config
from evaluation.common import canonical, dataset_artifact_hashes, digest_bytes, fingerprint, metrics, strict_json
from evaluation.judge import FixtureJudge


ROOT = Path(__file__).resolve().parent
DATASETS = {"docred": ("relation_extraction", "id"), "aoe": ("table_extraction", "record_id")}
PENDING = {"planned", "running", "missing_run", "interrupted", "delivery_unknown"}
IDENTITY_FIELDS = ("dataset", "split", "instance_id", "method", "retrieval", "variant", "provider", "model", "sub_model", "embedding_model")
COMPARISON_FIELDS = tuple(field for field in IDENTITY_FIELDS if field != "instance_id")
SCHEMA_VERSION = "evaluation-artifacts-v1"


def read_jsonl(path, expected=None):
    data = path.read_bytes()
    sha = digest_bytes(data)
    if expected is not None and sha != expected:
        raise ValueError(f"prediction digest mismatch for {path.name}")
    rows = [(n, strict_json(line)) for n, line in enumerate(data.splitlines(), 1) if line.strip()]
    return sha, rows


def child_path(root, relative):
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError(f"path escapes artifact directory: {relative!r}")
    return path


def load_runs(args):
    manifest = None
    if args.experiment:
        path = args.experiment if args.experiment.is_file() else args.experiment / "experiment_manifest.json"
        manifest_bytes = path.read_bytes()
        manifest = strict_json(manifest_bytes)
        if manifest["schema_version"] != "experiment-v1":
            raise ValueError("unsupported experiment manifest schema")
        sources = [(child_path(path.parent, item["path"]), item["path"], item["sha256"]) for item in manifest["predictions"]]
        manifest_hash = digest_bytes(manifest_bytes)
    else:
        sources = [(path, path.name, None) for path in args.predictions]
        manifest_hash = None
    entries, files = [], []
    seen = set()
    for path, logical, expected in sources:
        if "-dry-run-" in path.name and not args.synthetic:
            raise ValueError(f"{path.name} requires --synthetic")
        sha, records = read_jsonl(path, expected)
        if sha in seen:
            raise ValueError("duplicate prediction file content")
        seen.add(sha)
        files.append({"path": logical, "sha256": sha, "records": len(records)})
        for line, item in records:
            if item.get("schema_version") == "run-v1":
                raw, run_id, attempt_id = item["result"], item["run_id"], item["attempt_id"]
                if item.get("run_mode") is not None:
                    raw = {**raw, "run_mode": item["run_mode"]}
                if item.get("execution_state") in PENDING:
                    raw = {**raw, "native_extraction_status": raw.get("status"), "status": item["execution_state"]}
                attempt = item["attempt"]
                if type(attempt) is not int or attempt < 1:
                    raise ValueError("invalid attempt number")
            elif "schema_version" not in item:
                raw = item
                run_id = raw.get("run_id") or fingerprint([sha, line])
                attempt_id, attempt = raw.get("attempt_id", "a0001"), 1
            else:
                raise ValueError("unsupported raw prediction schema")
            if not isinstance(run_id, str) or not run_id or not isinstance(attempt_id, str) or not attempt_id:
                raise ValueError("invalid run or attempt ID")
            entries.append((run_id, attempt_id, attempt, raw, {"file_sha256": sha, "line": line}))
    primary = {}
    seen_attempts = set()
    for run_id, attempt_id, attempt, raw, reference in entries:
        if (run_id, attempt) in seen_attempts:
            raise ValueError(f"duplicate attempt number for {run_id}")
        seen_attempts.add((run_id, attempt))
        if attempt == 1:
            primary[run_id] = (attempt_id, raw, reference)
    if manifest:
        planned = {}
        for run in manifest["planned_runs"]:
            run_id = run["run_id"]
            if run_id in planned:
                raise ValueError("duplicate planned run ID")
            planned[run_id] = run
        if set(run_id for run_id, *_ in entries) - planned.keys():
            raise ValueError("prediction references an unplanned run")
        for run_id, _, _, raw, _ in entries:
            if any(raw.get(field) != planned[run_id].get(field) for field in IDENTITY_FIELDS):
                raise ValueError(f"prediction identity differs from plan for {run_id}")
        for run_id, planned_run in planned.items():
            primary.setdefault(run_id, (None, {**planned_run, "status": "missing_run", "prediction": None}, None))
    if not manifest and set(run_id for run_id, *_ in entries) - primary.keys():
        raise ValueError("a prediction file has a retry without the primary attempt")
    filters = {name: getattr(args, name) for name in ("method", "instance_id", "run_id") if getattr(args, name) is not None}
    selected = [(key, attempt, raw, ref) for key, (attempt, raw, ref) in sorted(primary.items())
                if all(value == (key if name == "run_id" else raw.get(name)) for name, value in filters.items())]
    if not selected:
        raise ValueError("no runs match the selection")
    return selected, files, manifest, manifest_hash, filters


def load_datasets(root, runs, manifest):
    snapshots, records, annotations, vocabularies = {}, {}, {}, {}
    for dataset in sorted({raw["dataset"] for _, _, raw, _ in runs}):
        directory, id_key = DATASETS[dataset]
        path = root / directory
        artifacts = dataset_artifact_hashes(path)
        source = strict_json((path / "manifest.json").read_bytes())
        snapshot = {"revision": source["revision"], "manifest_sha256": artifacts["manifest.json"],
                    "snapshot_sha256": fingerprint(artifacts)}
        if manifest and manifest["dataset_snapshots"][dataset] != snapshot["snapshot_sha256"]:
            raise ValueError(f"dataset snapshot differs from the experiment manifest for {dataset}")
        snapshots[dataset] = {**snapshot, "directory": directory, "artifacts": artifacts}
        if dataset == "docred":
            vocabularies[dataset] = strict_json((path / "relations.json").read_bytes())
        else:
            approved = set()
            for item in source["documents"]:
                if artifacts.get(item["path"]) != item["sha256"]:
                    raise ValueError("AOE source document digest mismatch")
                approved.add((item["source_path"], item["path"]))
        for split in ("pilot", "test"):
            filename = f"{split}.jsonl"
            _, rows = read_jsonl(path / filename, artifacts[filename])
            expected = {item[id_key]: item for item in source["instances"][split]}
            if {entry[id_key] for _, entry in rows} != expected.keys():
                raise ValueError(f"dataset manifest and records differ for {dataset}/{split}")
            for line, record in rows:
                key = (dataset, split, record[id_key])
                if key in records or (dataset, "pilot", record[id_key]) in records:
                    raise ValueError(f"duplicate dataset record {record[id_key]}")
                if dataset == "aoe" and any((ref["source_path"], ref["path"]) not in approved for ref in record["documents"]):
                    raise ValueError(f"unverified AOE document reference in {record[id_key]}")
                records[key] = record
                annotations[key] = {"artifact": f"{directory}/{filename}", "sha256": artifacts[filename], "line": line,
                                    "manifest_metadata": expected[record[id_key]]}
    return snapshots, records, annotations, vocabularies


def evaluate_run(run, record, reference, vocabulary, config, protocol, evaluation_id, judge, synthetic):
    run_id, attempt_id, raw, raw_ref = run
    dataset, status = raw["dataset"], raw["status"]
    scope = fingerprint([evaluation_id, run_id, attempt_id])
    simulated = (status == "dry_run" or raw.get("simulated") is True or raw.get("run_mode") == "dry-run"
                 or any(call.get("simulated") is True or call.get("status") == "dry_run" for call in (raw.get("calls") or []))
                 or (raw.get("method_trace") or {}).get("simulated") is True)
    if simulated and not synthetic:
        raise ValueError(f"run {run_id} is simulated and requires --synthetic")
    score = {"assessment_id": scope, "run_id": run_id, "attempt_id": attempt_id, "synthetic": synthetic,
             **{field: raw.get(field) for field in IDENTITY_FIELDS}, "task": record.get("task", "docred"),
             "protocol": "docred-v1" if dataset == "docred" else protocol, "raw_reference": raw_ref,
             "gold_reference": reference, "extraction_status": status, "native_extraction_status": raw.get("native_extraction_status", status),
             "extraction_error": raw.get("error"),
             "prediction_valid": None, "end_to_end_empty_prediction": False}
    if dataset == "aoe":
        score["source_documents"] = record["documents"]
    if status in PENDING:
        return {**score, "evaluation_status": "evaluation_pending"}, [], [], []
    prediction = raw.get("prediction")
    valid = status in {"success", "dry_run"}
    if valid:
        task = {"dataset": dataset}
        if dataset == "docred":
            task.update(entities=record["vertexSet"], relations=vocabulary, sentence_count=len(record["sents"]))
        else:
            task["columns"] = record["table_schema"]["columns"]
        try:
            validate_prediction(task, prediction)
        except ValueError as error:
            valid = False
            score["prediction_validation_error"] = str(error)
    if not valid:
        prediction = {OUTPUT_KEYS[dataset]: []}
    score.update(prediction_valid=valid, end_to_end_empty_prediction=not valid, evaluation_status="scored")
    if dataset == "docred":
        value, relation_details = docred.evaluate(record, prediction, scope, vocabulary)
        return {**score, **value}, relation_details, [], []
    value, alignment, cells = aoe.evaluate(record, prediction, scope, config, protocol, judge)
    return {**score, **value}, [], alignment, cells


def summarize_metrics(rows):
    def summarize(items):
        series = {}
        for field in ("relations", "evidence_end_to_end", "evidence_conditional", "rows", "informative_cells", "fixed_slot_cells"):
            scores = [item[field] for item in items if item.get(field) is not None]
            choices = ("lower", "upper") if field in {"informative_cells", "fixed_slot_cells"} else (None,)
            for bound in choices:
                scored = [part for item in scores if (part := item.get(bound) if bound else item) is not None]
                if not scores:
                    continue
                values = [item["f1"] for item in scored if item["f1"] is not None]
                totals = [sum(item[key] for item in scored) for key in ("gold", "predicted", "credit")]
                series[f"{field}_{bound}" if bound else field] = {"macro_f1": mean(values) if values else None,
                            "macro_instances": len(values), "instances_with_counts": len(scored), "micro": metrics(*totals)}
        return series

    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in COMPARISON_FIELDS)].append(row)
    summary = []
    for key, items in groups.items():
        statuses = dict(sorted(Counter(item["evaluation_status"] for item in items).items()))
        valid = [item for item in items if item["prediction_valid"] is True]
        summary.append({**dict(zip(COMPARISON_FIELDS, key, strict=True)), "runs": len(items), "prediction_valid": len(valid),
                        "terminal_extraction_failure": sum(item["end_to_end_empty_prediction"] for item in items),
                        "evaluation_statuses": statuses, "end_to_end": summarize(items), "conditional_valid": summarize(valid),
                        "by_task": {task: summarize([item for item in items if item["task"] == task])
                                    for task in sorted({item["task"] for item in items})}})
    return summary


def publish(output, files):
    if output.exists():
        if output.is_dir() and {p.name for p in output.iterdir()} == files.keys() and all(
            (output / name).is_file() and (output / name).read_bytes() == data for name, data in files.items()
        ):
            return
        raise ValueError("evaluation output already exists with different artifacts")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".evaluation-", dir=output.parent) as tmp:
        staged = Path(tmp) / "artifacts"
        staged.mkdir()
        for name, data in files.items():
            (staged / name).write_bytes(data)
        staged.rename(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--predictions", type=Path, nargs="+")
    inputs.add_argument("--experiment", type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--config", default=ROOT / "configs" / "evaluation_v1.json", type=Path)
    parser.add_argument("--protocol", choices=aoe.PROTOCOLS, default=aoe.DETERMINISTIC)
    parser.add_argument("--method")
    parser.add_argument("--instance-id", "--instance")
    parser.add_argument("--run-id")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--judge-fixture", type=Path)
    parser.add_argument("--judge-cache", type=Path)
    args = parser.parse_args(argv)
    if args.judge_fixture and (not args.synthetic or args.protocol != aoe.HYBRID):
        parser.error("--judge-fixture requires --synthetic and the calibrated protocol")
    if args.judge_cache and not args.judge_fixture:
        parser.error("--judge-cache requires --judge-fixture")
    try:
        config_data = args.config.read_bytes()
        config = validate_config(strict_json(config_data))
        judge = FixtureJudge(args.judge_fixture, args.judge_cache) if args.judge_fixture else None
        runs, sources, manifest, manifest_hash, filters = load_runs(args)
        snapshots, records, annotations, vocabulary = load_datasets(args.dataset_root, runs, manifest)
        code = {file.relative_to(ROOT).as_posix(): digest_bytes(file.read_text(encoding="utf-8").encode("utf-8"))
                for file in [ROOT / "evaluate.py", *sorted((ROOT / "evaluation").glob("*.py")),
                             ROOT / "aoe_sampling.py", ROOT / "prompts.py"]}
        metadata = {"schema_version": SCHEMA_VERSION, "experiment_manifest_sha256": manifest_hash, "evaluator_source_hashes": code,
                    "prediction_inputs": sources, "datasets": snapshots, "protocol": args.protocol, "selection": filters,
                    "config_sha256": digest_bytes(config_data), "config": config,
                    "judge": judge.identity if judge else None, "synthetic": args.synthetic}
        evaluation_id = fingerprint(metadata)
        data = {"instance_scores.jsonl": [], "relation_scores.jsonl": [], "row_alignment.jsonl": [], "cell_scores.jsonl": []}
        for run in runs:
            raw = run[2]
            key = tuple(raw[field] for field in ("dataset", "split", "instance_id"))
            if key not in records:
                raise ValueError(f"prediction does not identify a record in the selected dataset: {key!r}")
            result = evaluate_run(run, records[key], annotations[key], vocabulary.get(raw["dataset"]),
                                  config, args.protocol, evaluation_id, judge, args.synthetic)
            for rows, value in zip(data.values(), result, strict=True):
                rows.extend(value if isinstance(value, list) else [value])
        data["judge_calls.jsonl"] = list(judge.calls.values()) if judge else []
        files = {name: b"".join(canonical(item) + b"\n" for item in rows) for name, rows in data.items()}
        scoring = data["instance_scores.jsonl"]
        files["summary.json"] = canonical(summarize_metrics(scoring)) + b"\n"
        files["evaluation_manifest.json"] = canonical({**metadata, "evaluation_id": evaluation_id,
                  "derived_artifacts": {name: digest_bytes(value) for name, value in files.items()}}) + b"\n"
        output = args.output or ROOT / "results" / "evaluations" / evaluation_id[:20]
        publish(output, files)
        print(f"Evaluation written to {output} ({len(scoring)} instances, 0 API calls)")
    except (OSError, ValueError, KeyError, TypeError, RecursionError, ArithmeticError, AttributeError) as error:
        print(f"evaluation: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
