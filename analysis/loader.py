"""Link the experiment, evaluator records, and original dataset by verified identity."""

from collections import defaultdict

from evaluate import DATASETS, IDENTITY_FIELDS, SCHEMA_VERSION
from evaluation.common import canonical, digest_bytes, fingerprint
from evaluation.aoe import PROTOCOLS
from experiments.runner import check_prediction

from .statistics import connected_groups
from .storage import ATTEMPT, checked, inside
from .trajectories import read_trajectory, resources

EVALUATION_FILES = ("summary.json", "instance_scores.jsonl", "relation_scores.jsonl",
                    "row_alignment.jsonl", "cell_scores.jsonl", "judge_calls.jsonl")
TERMINAL = {"success", "failed"}
CONDITION_FIELDS = ("method", "configuration_id", "method_options", "effective_configuration", "retrieval",
                    "sub_model", "embedding_model", "variant", "method_revision", "prompt_version", "provider", "model")


def unique(rows, key):
    result = {}
    for value in rows:
        identity = key(value)
        if identity in result:
            raise ValueError(f"duplicate artifact identity: {identity}")
        result[identity] = value
    return result


def frozen(inputs):
    manifest, manifest_hash = inputs.json("experiment", "experiment_manifest.json")
    plan, _ = inputs.json("experiment", "execution_plan.json")
    campaign, _ = inputs.json("experiment", "campaign.json")
    config, _ = inputs.json("experiment", "configuration.json")
    plan_hash = plan["execution_plan_hash"]
    if (manifest["schema_version"] != "experiment-v1" or plan["schema_version"] != "execution-plan-v1"
            or campaign["schema_version"] != "campaign-v1" or campaign["mode"] not in {"live", "dry-run"}
            or config != plan["configuration"] or fingerprint(config) != manifest["configuration_hash"]
            or fingerprint({k: v for k, v in plan.items() if k != "execution_plan_hash"}) != plan_hash
            or campaign["plan_sha256"] != plan_hash or plan["experiment_id"] != config["experiment_id"]
            or config["split"] != manifest["split"] or campaign["mode"] != manifest["run_mode"]
            or campaign["started_at"] != manifest["created_at"]
            or campaign["approved_plan_sha256"] != (plan_hash if campaign["mode"] == "live" else None)):
        raise ValueError("experiment and frozen campaign identities differ")
    for field in ("execution_plan_hash", "experiment_id", "dataset_snapshots", "dataset_source_revisions",
                  "planned_runs", "conditions_sha256", "pricing_sha256", "provenance", "sandbox", "resource_limits"):
        if manifest[field] != plan[field]:
            raise ValueError(f"experiment manifest differs from the frozen plan: {field}")
    if manifest["embedding_cache_policy"] != config["embedding_cache_policy"]:
        raise ValueError("experiment cache policy differs from the frozen plan")
    runs = unique(plan["planned_runs"], lambda row: checked(row["run_id"]))
    for order, run in enumerate(runs.values(), 1):
        identity = {k: v for k, v in run.items() if k not in {"run_id", "configuration_hash", "execution_order"}}
        condition = {k: run[k] for k in CONDITION_FIELDS}
        config_hash = fingerprint([condition, plan["resource_limits"], config["regime"], config["embedding_cache_policy"]])
        if (fingerprint([plan["experiment_id"], identity]) != run["run_id"] or run["configuration_hash"] != config_hash
                or order != run["execution_order"] or run["dataset_snapshot"] != plan["dataset_snapshots"][run["dataset"]]):
            raise ValueError(f"run identity differs from plan: {run['run_id']}")
    return manifest, manifest_hash, plan, campaign, runs


def load_datasets(inputs, manifest):
    instances, snapshots, descriptions, vocabularies, gold_refs = {}, {}, {}, {}, {}
    for dataset, expected in manifest["dataset_snapshots"].items():
        folder, id_key = DATASETS[dataset]
        directory = inside(inputs.roots["dataset"], folder)
        artifacts = {p.relative_to(directory).as_posix(): inputs.reference("dataset", p.relative_to(inputs.roots["dataset"]))
                     for p in sorted(directory.rglob("*")) if p.is_file()}
        if fingerprint(artifacts) != expected:
            raise ValueError(f"dataset snapshot differs from experiment: {dataset}")
        source, sha = inputs.json("dataset", f"{folder}/manifest.json", artifacts["manifest.json"])
        snapshots[dataset] = {"revision": source["revision"], "manifest_sha256": sha,
                              "snapshot_sha256": expected, "directory": folder, "artifacts": artifacts}
        descriptions[dataset] = {k: source[k] for k in ("revision", "sampling", "sampling_strategy", "token_estimator",
                                 "statistics", "source_group_policy", "structural_statistics") if k in source}
        if manifest["dataset_source_revisions"][dataset] != source["revision"]:
            raise ValueError(f"dataset revision differs from experiment: {dataset}")
        docmap = {}
        if dataset == "docred":
            vocabularies[dataset], _ = inputs.json("dataset", f"{folder}/relations.json")
        else:
            for doc in source["documents"]:
                pair = (doc["path"], doc["source_path"])
                if pair in docmap or artifacts.get(doc["path"]) != doc["sha256"]:
                    raise ValueError("invalid AOE document identity")
                docmap[pair] = doc
        for split in ("pilot", "test"):
            metadata = unique(source["instances"][split], lambda r: r[id_key])
            filename = f"{split}.jsonl"
            rows = inputs.rows("dataset", f"{folder}/{filename}", artifacts[filename])
            found = set()
            for line, row in rows:
                identifier = row[id_key]
                if identifier in found or any((dataset, which, identifier) in instances for which in ("pilot", "test")):
                    raise ValueError("duplicate dataset instance")
                found.add(identifier)
                meta = metadata[identifier]
                key = fingerprint([dataset, split, identifier])
                docs = []
                if dataset == "aoe":
                    for doc in row["documents"]:
                        original = docmap[doc["path"], doc["source_path"]]
                        docs.append({"name": doc["source_path"], "sha256": original["sha256"],
                                     "estimated_tokens": original["estimated_tokens"], "path": f"{folder}/{doc['path']}"})
                    lengths = {"gold_rows": len(row["answers"]), "schema_width": len(row["table_schema"]["columns"])}
                else:
                    lengths = {"sentences": len(row["sents"]), "entities": len(row["vertexSet"]),
                               "gold_relations": len(row["labels"]), "evidence_counts": meta.get("evidence_counts", {})}
                identity = (dataset, split, identifier)
                instances[identity] = {"key": key, "dataset": dataset, "split": split, "instance_id": identifier,
                                       "task": row.get("task", "docred"), "domain": row.get("domain"),
                                       "source_group": meta.get("source_group"), "length_stratum": meta.get("length_stratum"),
                                       "sampling_group": meta.get("group"), "estimated_tokens": meta.get("estimated_tokens"),
                                       "utf8_bytes": meta.get("utf8_bytes"), "document_count": len(docs) if docs else 1,
                                       "documents": docs, "gold": row, **lengths}
                gold_refs[identity] = {"artifact": f"{folder}/{filename}", "line": line, "sha256": artifacts[filename],
                                       "manifest_metadata": meta}
            if found != metadata.keys():
                raise ValueError(f"dataset manifest and rows differ: {dataset}/{split}")
    groups = connected_groups(list(instances.values()))
    for item in instances.values():
        item["source_component"] = groups[item["key"]]
    return instances, snapshots, descriptions, vocabularies, gold_refs


def predictions(inputs, manifest, runs):
    raw = {}
    provenance = []
    for item in manifest["predictions"]:
        sha = checked(item["sha256"])
        path = item["path"]
        if any(s["sha256"] == sha or s["path"] == path for s in provenance):
            raise ValueError("duplicate prediction artifact")
        count = 0
        for line, wrapper in inputs.rows("experiment", path, sha, content="prediction"):
            run = runs[wrapper["run_id"]]
            identifier = checked(wrapper["attempt_id"], ATTEMPT)
            number = wrapper["attempt"]
            if type(number) is not int or number < 1 or identifier != f"a{number:04d}":
                raise ValueError("invalid raw prediction attempt number")
            identity = (run["run_id"], identifier)
            if identity in raw:
                raise ValueError("duplicate prediction attempt")
            check_prediction(run, {"attempt": number, "attempt_id": identifier}, manifest["run_mode"], wrapper)
            result = wrapper["result"]
            raw[identity] = {"file_sha256": sha, "line": line, "prepared": fingerprint(wrapper),
                             "sealed_sha256": digest_bytes(canonical(wrapper) + b"\n"),
                             "state": wrapper["execution_state"], "status": result.get("status"),
                             "latency_seconds": result.get("latency_seconds"), "prediction": result.get("prediction"),
                             "error": result.get("error")}
            count += 1
        if not count:
            raise ValueError("indexed prediction file is empty")
        provenance.append({"path": path, "sha256": sha, "records": count})
    return raw, provenance


def trajectories(inputs, runs, raw, stage_trace, *, partial):
    root = inside(inputs.roots["experiment"], "attempts")
    if root.exists() and any(p.name not in runs for p in root.iterdir()):
        raise ValueError("attempt directory refers to an unplanned run")
    indexed = {}
    event_total = 0
    for run_id in runs:
        directory = inside(root, checked(run_id))
        alternatives = sorted(directory.iterdir()) if directory.is_dir() else []
        indexed[run_id] = []
        for number, attempt in enumerate(alternatives, 1):
            attempt_id = f"a{number:04d}"
            relative = f"attempts/{run_id}/{attempt_id}"
            if attempt.name != attempt_id or not attempt.is_dir() or attempt.is_symlink():
                raise ValueError("unexpected attempt directory")
            identity = (run_id, attempt_id)
            if not (attempt / "attempt.json").is_file() and not (attempt / "events.jsonl").exists() and identity not in raw and partial:
                continue
            meta, _ = inputs.json("experiment", f"{relative}/attempt.json")
            if (meta["run_id"] != run_id or meta["attempt_id"] != attempt_id or meta["attempt"] != number
                    or meta["previous_attempt_id"] != (f"a{number - 1:04d}" if number > 1 else None)):
                raise ValueError("journal attempt identity differs")
            trace = read_trajectory(inputs, run_id, attempt_id, f"{relative}/events.jsonl", partial=partial)
            prediction = raw.get(identity)
            if prediction and trace["prepared"] != prediction["sealed_sha256"]:
                raise ValueError(f"prediction seal differs from journal: {identity}")
            if not prediction and not partial:
                raise ValueError(f"unpublished attempt requires --allow-partial: {identity}")
            event_total += len(trace["events"])
            index = {"run_id": run_id, "attempt_id": attempt_id, "number": number,
                     "execution_state": prediction["state"] if prediction else trace["state"],
                     "journal_head": trace["journal_head"], "torn_tail": trace["torn_tail"],
                     "event_count": len(trace["events"]), "resources": resources(trace["calls"]),
                     "latency_seconds": prediction.get("latency_seconds") if prediction else None,
                     "elapsed_observed_seconds": trace["events"][-1]["relative_time_seconds"] if trace["events"] else None,
                     "prediction_ref": prediction["file_sha256"] if prediction else None,
                     "native_status": prediction["status"] if prediction else None,
                     "prediction": prediction["prediction"] if prediction else None,
                     "error": prediction["error"] if prediction else None}
            stage_trace(index, trace)
            indexed[run_id].append(index)
    if set(raw) - {(e["run_id"], e["attempt_id"]) for entries in indexed.values() for e in entries}:
        raise ValueError("indexed prediction lacks its attempt journal")
    return indexed, event_total


def detail_indexes(data, instances, raw, runs):
    scores = unique(data["instance_scores.jsonl"], lambda r: checked(r["assessment_id"]))
    relations = unique(data["relation_scores.jsonl"], lambda r: checked(r["relation_id"]))
    groups = unique(data["row_alignment.jsonl"], lambda r: checked(r["group_id"]))
    cells = unique(data["cell_scores.jsonl"], lambda r: checked(r["cell_id"]))
    judges = unique(data["judge_calls.jsonl"], lambda r: checked(r["judge_id"]))
    for key, judge in judges.items():
        if fingerprint([judge["request"], judge["identity"], "full-schema-calibrated-v1"]) != key:
            raise ValueError("judge call identity differs from recorded context")
    buckets = defaultdict(lambda: {"relations": [], "groups": [], "cells": [], "judges": {}})
    seen_edges = {}
    expected_cells = {}
    extent = {}
    for scope, score in scores.items():
        run = runs[score["run_id"]]
        instance = instances[tuple(run[k] for k in ("dataset", "split", "instance_id"))]
        pred = raw.get((run["run_id"], score["attempt_id"]), {}).get("prediction") if score["prediction_valid"] else None
        extent[scope] = (instance["gold"], pred or {})
    for row in relations.values():
        scope, triple = row["assessment_id"], row["triple"]
        gold, pred = extent[scope]
        h, _, t = triple
        g = gold["labels"]
        p = pred.get("relations", [])
        if (fingerprint([scope, "relation", triple]) != row["relation_id"]
                or not all(type(i) is int and 0 <= i < len(gold["vertexSet"]) for i in [h, t])):
            raise ValueError("invalid relation identity")
        for key, items in (("gold_occurrences", g), ("predicted_occurrences", p)):
            for idx, evidence in row[key]:
                if type(idx) is not int or not 0 <= idx < len(items):
                    raise ValueError("invalid relation occurrence")
                entry = items[idx]
                if [entry["h"], entry["r"], entry["t"]] != triple or evidence != entry["evidence"]:
                    raise ValueError("relation occurrence differs from referenced annotation")
        for i in set(row["gold_evidence"] + row["predicted_evidence"]):
            if type(i) is not int or not 0 <= i < len(gold["sents"]):
                raise ValueError("invalid relation evidence index")
        expected_gold = sorted({i for _, evidence in row["gold_occurrences"] for i in evidence})
        expected_pred = sorted(set(row["predicted_occurrences"][0][1])) if row["predicted_occurrences"] else []
        if row["gold_evidence"] != expected_gold or row["predicted_evidence"] != expected_pred:
            raise ValueError("relation evidence differs from occurrence records")
        expected_source = [{"index": i, "tokens": gold["sents"][i],
                            "official_gold": i in expected_gold, "predicted": i in expected_pred}
                           for i in sorted(set(expected_gold) | set(expected_pred))]
        if row["source_sentences"] != expected_source:
            raise ValueError("DocRED evidence text differs from the original sentences")
        buckets[scope]["relations"].append(row)
    for group in groups.values():
        scope, identifier = group["assessment_id"], group["group_id"]
        gold, pred = extent[scope]
        gs, ps = group["gold"], group["predicted"]
        for array, count in ((gs, len(gold["answers"])), (ps, len(pred.get("rows", [])))):
            if len(set(array)) != len(array) or not all(type(i) is int and 0 <= i < count for i in array):
                raise ValueError("invalid AOE row group membership")
        if "edges" in group:
            if fingerprint([scope, "alignment", gs, ps]) != identifier:
                raise ValueError("invalid AOE group identity")
            edge_map = unique(group["edges"], lambda e: checked(e["edge_id"]))
            for edge_id, edge in edge_map.items():
                g, p = edge["gold_row_index"], edge["predicted_row_index"]
                if g not in gs or p not in ps or edge_id in seen_edges or fingerprint([identifier, g, p]) != edge_id:
                    raise ValueError("invalid AOE edge identity")
                seen_edges[edge_id] = edge
                for cell_id in edge["cell_ids"]:
                    if cell_id in expected_cells:
                        raise ValueError("cell has multiple edges")
                    expected_cells[cell_id] = (identifier, edge_id, g, p)
            for objective, bounds in group["objectives"].items():
                if bounds["status"] != "exact":
                    continue
                for side in ("lower", "upper"):
                    edges = [edge_map[ref] for ref in bounds[f"{side}_edges"]]
                    if (len(edges) != group["cardinality"]
                            or any(len({e[k] for e in edges}) != len(edges) for k in ("gold_row_index", "predicted_row_index"))
                            or sum(e[objective] for e in edges) != bounds[f"{side}_units"]):
                        raise ValueError("invalid AOE assignment witness")
        else:
            g, p = next(iter(gs), None), next(iter(ps), None)
            if fingerprint([scope, "alignment", g, p]) != identifier:
                raise ValueError("invalid unmatched AOE group identity")
            for cell_id in group["cell_ids"]:
                if cell_id in expected_cells:
                    raise ValueError("cell has multiple groups")
                expected_cells[cell_id] = (identifier, None, g, p)
        buckets[scope]["groups"].append(group)
    if cells.keys() != expected_cells.keys():
        raise ValueError("AOE cells do not match referenced group membership")
    for cell_id, cell in cells.items():
        scope, name = cell["assessment_id"], cell["column"]
        g, p = cell["gold_row_index"], cell["predicted_row_index"]
        group, edge = cell["group_id"], cell["edge_id"]
        gold, pred = extent[scope]
        if (groups[group]["assessment_id"] != scope or expected_cells[cell_id] != (group, edge, g, p)
                or fingerprint([scope, "cell", g, p, name]) != cell_id
                or (g is not None and gold["answers"][g][name] != cell["gold_value"])
                or (p is not None and pred["rows"][p][name] != cell["predicted_value"])):
            raise ValueError("invalid AOE cell identity or value")
        judge_id = cell.get("judge_id")
        if judge_id:
            buckets[scope]["judges"][judge_id] = judges[judge_id]
        buckets[scope]["cells"].append(cell)
    return buckets


def evaluations(inputs, manifest, manifest_hash, snapshots, runs, raw, provenance, instances, gold_refs, *, partial):
    indexes, metadata = {}, {}
    for root in sorted(k for k in inputs.roots if k.startswith("evaluation")):
        info, sha = inputs.json(root, "evaluation_manifest.json")
        identity = {k: v for k, v in info.items() if k not in {"derived_artifacts", "evaluation_id"}}
        protocol = info["protocol"]
        if (info["schema_version"] != SCHEMA_VERSION or info["experiment_manifest_sha256"] != manifest_hash
                or fingerprint(identity) != info["evaluation_id"] or protocol not in PROTOCOLS
                or protocol in indexes or info["prediction_inputs"] != provenance
                or type(info["synthetic"]) is not bool
                or (manifest["run_mode"] == "dry-run" and not info["synthetic"])):
            raise ValueError("evaluation provenance differs from the experiment snapshot or protocol is duplicated")
        for dataset, snapshot in info["datasets"].items():
            if snapshot != snapshots[dataset]:
                raise ValueError(f"evaluation dataset snapshot differs: {dataset}")
        if set(info["derived_artifacts"]) != set(EVALUATION_FILES):
            raise ValueError("unexpected evaluation artifact inventory")
        inputs.reference(root, "summary.json", info["derived_artifacts"]["summary.json"])
        data = {n: [row for _, row in inputs.rows(root, n, info["derived_artifacts"][n])]
                for n in EVALUATION_FILES if n.endswith(".jsonl")}
        selected = info["selection"]
        if set(selected) - {"method", "instance_id", "run_id"}:
            raise ValueError("unsupported evaluation selection")
        expected = {key for key, run in runs.items() if all(run[k] == v for k, v in selected.items())}
        scores = unique(data["instance_scores.jsonl"], lambda r: r["run_id"])
        if set(scores) != expected or set(score["dataset"] for score in scores.values()) != info["datasets"].keys():
            raise ValueError("evaluation does not cover its declared selection")
        if set(scores) != runs.keys() and not partial:
            raise ValueError("filtered evaluation requires --allow-partial")
        for run_id, score in scores.items():
            run = runs[run_id]
            prediction = raw.get((run_id, "a0001"))
            attempt = "a0001" if prediction else None
            expected_ref = {name: prediction[name] for name in ("file_sha256", "line")} if prediction else None
            key = tuple(run[k] for k in ("dataset", "split", "instance_id"))
            if (any(run[k] != score.get(k) for k in IDENTITY_FIELDS)
                    or score["assessment_id"] != fingerprint([info["evaluation_id"], run_id, attempt])
                    or score["attempt_id"] != attempt or score["raw_reference"] != expected_ref
                    or score["gold_reference"] != gold_refs[key] or score["synthetic"] != info["synthetic"]
                    or score["protocol"] != (protocol if run["dataset"] == "aoe" else "docred-v1")):
                raise ValueError(f"evaluation assessment identity differs from inputs: {run_id}")
        indexes[protocol] = (scores, detail_indexes(data, instances, raw, runs))
        metadata[protocol] = {"evaluation_id": info["evaluation_id"], "sha256": sha, "selection": selected,
                              "config_sha256": info["config_sha256"], "synthetic": info["synthetic"],
                              "judge": info["judge"], "evaluator_source_hashes": info["evaluator_source_hashes"]}
    if not indexes:
        raise ValueError("at least one evaluation is required")
    if len({m["synthetic"] for m in metadata.values()}) != 1:
        raise ValueError("synthetic and live evaluations cannot share one report")
    return indexes, metadata
