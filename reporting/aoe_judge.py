"""Join verified exploratory AOE judgments to the archived extraction report."""

from collections import Counter, defaultdict

from analysis.storage import checked, inside
from evaluation.common import digest_bytes, fingerprint, strict_json

PRIMARY = "full-schema-deterministic-v1"
NORMALIZED = "full-schema-normalized-v1"
CELL = "full-schema-cell-judge-v1"
ROW_CELL = "full-schema-row-cell-judge-v1"
PROTOCOLS = (NORMALIZED, CELL, ROW_CELL)
FIELDS = {"rows": ("rows",), "informative": ("informative_cells_lower", "informative_cells_upper"),
          "fixed": ("fixed_slot_cells_lower", "fixed_slot_cells_upper")}
REGIMES = {"native_workflow": "resource_constrained_baseline", "ablation": "relaxed_resource_limits"}


def verified_input(root):
    manifest_bytes = (root / "manifest.json").read_bytes()
    manifest = strict_json(manifest_bytes)
    if (manifest["schema"] != "aoe-study-artifacts-v1" or manifest["evaluation_mode"] != "exploratory"
            or manifest["synthetic_judge"] is not False or manifest["primary_protocol"] != PRIMARY):
        raise ValueError("AOE overlay requires a live exploratory judge export with the same primary protocol")

    def read(name):
        data = inside(root, name).read_bytes()
        if digest_bytes(data) != checked(manifest["derived_artifacts"][name]):
            raise ValueError(f"AOE judge artifact digest mismatch: {name}")
        return data

    decisions, usage, comparisons = (strict_json(read(name)) for name in
                                     ("judge_decisions.json", "evaluation_resources.json", "comparisons.json"))
    plan = checked(manifest["plan_sha256"])
    if fingerprint([manifest["study_id"], plan, decisions, usage, comparisons]) != manifest["artifact_id"]:
        raise ValueError("AOE judge export identity mismatch")
    return manifest, digest_bytes(manifest_bytes), read("assessments.jsonl"), decisions, usage


def score_counts(result):
    counts = {}
    for field, names in FIELDS.items():
        scores = result.get(field)
        if scores is None:
            continue
        values = (scores,) if field == "rows" else (scores.get("lower"), scores.get("upper"))
        for name, value in zip(names, values, strict=True):
            if value is not None:
                counts[name] = [value[k] for k in ("gold", "predicted", "credit")]
    return counts


def request_ids(result):
    return {checked(row["request_id"]) for key in ("cells", "row_decisions") for row in result.get(key, [])
            if row.get("request_id") is not None}


def receipts_for(requests, decisions, plan):
    receipts, states, issues, models = {}, Counter(), Counter(), set()
    for identity in sorted(requests):
        entry = decisions.get(identity, {})
        stages = [entry[stage] for stage in ("count", "generate") if stage in entry]
        if not stages:
            states["not_dispatched"] += 1
            issues[identity] = "not_dispatched"
            continue
        for stage in stages:
            context = strict_json(stage["request"]["input"])
            if stage["plan"] != plan or fingerprint(context) != identity:
                raise ValueError("judge receipt differs from the verified plan or request context")
            models.add(stage["request"]["model"])
        last = stages[-1]
        decision = entry.get("decision")
        state = "abstain" if (decision or {}).get("verdict") == "abstain" else last["state"]
        if last["stage"] == "count" and state == "completed":
            state = "count_only"
        states[state] += 1
        if state != "completed":
            receipt = last.get("receipt") or {}
            issues[identity] = receipt.get("validation_error") or state
        receipts[identity] = {"request_id": identity, "state": state, "decision": decision,
                              "attempts": stages}
    spent = sum(stage["spent"] for r in receipts.values() for stage in r["attempts"])
    reserved = sum(stage["reserved"] for r in receipts.values() for stage in r["attempts"])
    if len(models) != 1:
        raise ValueError("AOE overlay must reference exactly one recorded judge model")
    return receipts, dict(states), issues, models.pop(), spent, reserved


def join(root, meta, observations, instance):
    manifest, manifest_sha, records, decisions, usage = verified_input(root)
    originals = [row for row in observations if row["dataset"] == "aoe" and row["protocol"] == PRIMARY]
    if not originals:
        raise ValueError("analysis has no primary AOE results")
    native = {row["run_id"]: row for row in originals}
    if len(native) != len(originals):
        raise ValueError("duplicate AOE run in analysis")
    scope = {(row["split"], REGIMES[row["experimental_regime"]]) for row in originals}
    if len(scope) != 1:
        raise ValueError("select an analysis for one split and resource regime")
    split, regime = scope.pop()
    evaluation = meta["evaluations"][PRIMARY]
    expected_archive = {"cases": len(native), "dataset_sha256": meta["dataset_snapshots"]["aoe"],
                        "evaluation_sha256": evaluation["sha256"],
                        "experiment_sha256": meta["experiment_manifest_sha256"], "regime": regime, "split": split}
    if expected_archive not in manifest["provenance"]["archives"]:
        raise ValueError("AOE judge export does not match the analysis archive")

    case_index = {c["run"]["run_id"]: c for key in sorted({r["instance_key"] for r in originals})
                  for c in instance(key)["cases"] if c["protocol"] == PRIMARY}
    seen, overlay, per_query, associations = set(), [], defaultdict(list), defaultdict(list)
    for line in records.splitlines():
        if not line.strip():
            continue
        data = strict_json(line)
        run = data["run"]
        if (run["split"], data["regime"]) != (split, regime):
            continue
        key = checked(run["run_id"])
        if key in seen or key not in native:
            raise ValueError("duplicate or unknown scoped AOE judge run")
        seen.add(key)
        original = native[key]
        case = case_index[key]
        if (run["dataset"] != "aoe" or run["instance_id"] != case["run"]["instance_id"]
                or any(run[k] != original[k] for k in ("configuration_id", "repetition", "experimental_regime"))
                or data["task"] != original["task"]
                or any(data[k] != case["score"][k] for k in ("raw_reference", "gold_reference"))
                or data["extraction_status"] != case["score"]["extraction_status"]
                or score_counts(data["scores"][PRIMARY]) != original["metrics"]):
            raise ValueError("AOE judge run or scoring inputs differ from the native analysis")
        instance_key = original["instance_key"]
        details = {p: data["scores"][p] for p in PROTOCOLS}
        per_query[instance_key].append({"run_id": key, "scores": details})
        for protocol, result in details.items():
            overlay.append({**original, "protocol": protocol, "evaluation_status": result["status"],
                            "metrics": score_counts(result), "breakdowns": {},
                            "alignment_sensitivity": (result.get("informative") or {}).get("alignment_sensitivity")})
            for identity in request_ids(result):
                associations[identity].append({"instance": instance_key, "run": key, "protocol": protocol})
    if seen != native.keys():
        raise ValueError("AOE judge export omits scoped runs")
    receipts, states, issues, model, spent, reserved = receipts_for(associations, decisions, manifest["plan_sha256"])
    coverage = {p: {"scored": sum("informative_cells_lower" in r["metrics"] and
                                  sum(r["metrics"]["informative_cells_lower"][:2]) > 0
                                  for r in overlay if r["protocol"] == p), "planned": len(native)} for p in PROTOCOLS}
    info = {"model": model, "mode": "exploratory", "primary_protocol": PRIMARY, "plan_sha256": manifest["plan_sha256"],
            "artifact_sha256": manifest_sha, "artifact_id": manifest["artifact_id"], "coverage": coverage,
            "scoped_ledger": {"states": states, "requests": len(associations), "estimated_usd": spent / 1e9,
                              "reserved_usd": reserved / 1e9},
            "campaign_ledger": usage}
    return {"info": info, "observations": overlay, "per_query": dict(per_query), "receipts": receipts,
            "issues": [{"request_id": key, "reason": reason, "links": associations[key]}
                       for key, reason in issues.items()]}
