"""Prepare the six-instance AOE pilot from local artifacts without provider calls."""

import argparse
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

from evaluation.aoe import DETERMINISTIC, evaluate
from evaluation.common import digest_bytes
from experiments.accounting import amount, pricing_table
from experiments.persistence import atomic, save

from .artifacts import load
from .main_UQ import EVALUATION_CONFIG, OUTPUT, ROOT, configuration, data_contract, preflight, select
from .pilot_analysis import PMD, alias_candidates, lookup_evidence

CONFIG = Path(__file__).parent / "configs" / "scientific_pilot.json"
CONDITIONS = ("DR-BASE", "DR-REPLAY", "DR-UQ", "DR-STOP")
DEFERRED = ("BMS-3", "BMS-3-STOP")
HISTORICAL = ROOT / "results" / "relaxed_resource_limits_combined_pilot_v1"
LIVE_MICRO_PILOTS = {"aoe-pmd-2usd", "aoe-pmd-2usd-structured-v2", "aoe-pmd-2usd-coverage", "aoe-pmd-2usd-stop", "aoe-pmd-kg-paired"}


def archive(source, destination):
    packages = []
    for path in sorted(source.glob("*/manifest.json")):
        manifest = load(path)
        root = path.parent
        if manifest.get("instances") != [PMD] and root.name not in LIVE_MICRO_PILOTS:
            continue
        if root.name not in LIVE_MICRO_PILOTS and manifest.get("live"):
            continue
        files = [file for file in sorted(root.rglob("*")) if file.is_file() and not file.is_symlink()
                 and not set(file.relative_to(root).parts) & {".writer.lock", "embedding-cache", ".env", "__pycache__"}]
        path = destination / (root.name + ".zip")
        inventory = {file.relative_to(root).as_posix(): digest_bytes(file.read_bytes()) for file in files}
        if not path.exists():
            buffer = BytesIO()
            with ZipFile(buffer, "w", ZIP_DEFLATED) as zipped:
                for file in files:
                    zipped.write(file, file.relative_to(root).as_posix())
            atomic(path, buffer.getvalue(), immutable=True)
        with ZipFile(path) as zipped:
            verified = {name: digest_bytes(zipped.read(name)) for name in zipped.namelist()}
        if inventory != verified:
            raise ValueError(f"archive verification failed or source has changed: {root.name}")
        packages.append({"id": root.name, "live": bool(manifest.get("live")), "zip": path.name,
                         "sha256": digest_bytes(path.read_bytes()), "files": verified})
    if missing := LIVE_MICRO_PILOTS - {row["id"] for row in packages}:
        raise ValueError("missing live PMD archives: " + ", ".join(sorted(missing)))
    save(destination / "inventory.json", {"experiments": packages}, immutable=True)
    return packages


def historical_runs(records):
    ids = {record["record_id"] for record in records}
    data = {}
    for path in sorted((HISTORICAL / "predictions/deepread_vector").glob("*.jsonl")):
        result = load(path)["result"]
        if result["instance_id"] in ids:
            data[result["instance_id"]] = result
    if data.keys() != ids:
        raise ValueError("historical Vector traces do not cover the six pilot instances")
    return data


def alignment_audit(records, historical, source, destination):
    protocol_config = load(EVALUATION_CONFIG)
    report = []
    for record in records:
        case = record["record_id"]
        names, blocks = lookup_evidence(record)
        examples = {"phase-I-vector": historical[case]["prediction"]}
        if case == PMD:
            for run in sorted(LIVE_MICRO_PILOTS - {"aoe-pmd-kg-paired"}):
                for path in sorted((source / run / "instances" / case).glob("trajectories/*/sample-*.json")):
                    if not path.name.endswith(".graph.json"):
                        examples[f"{run}/{path.parent.name}/{path.name}"] = load(path)["prediction"]
        entries = {}
        for tag, prediction in examples.items():
            if prediction is None:
                continue
            metrics, groups, _ = evaluate(record, prediction, case + "/" + tag, protocol_config, DETERMINISTIC)
            entries[tag] = {"row_f1_original": metrics["rows"]["f1"], "alignment_groups": groups,
                            "review_pairs": alias_candidates(record, prediction, {"alignment": groups}, blocks)}
        report.append({"instance_id": case, "task": record["task"], "sources": names, "examples": entries})
    save(destination, {"protocol": DETERMINISTIC, "posthoc_only": True, "cases": report,
                       "reviewed_findings": [
                           {"instance_id": PMD, "judgment": "equivalent method identifiers",
                            "basis": "The original source uses HetNet as its method identifier; the prediction attaches an expansion to the same identifier. Preserve the deterministic evaluator's exact method-key decision."},
                           {"instance_id": "academic_OpenBookQA_1_en", "judgment": "unresolved method/title candidates",
                            "basis": "Phase-I Vector has two unmatched gold rows and two extra rows. Keep original row matching for scoring."},
                           {"instance_id": "medical_eb-12-139_table4_5_en", "judgment": "ambiguous source identity",
                            "basis": "Multiple rows share an aligned source key. Preserve the evaluator's assignment bounds."},
                           {"instance_id": "medical_fmed-12-1607970_table_5_en", "judgment": "ambiguous source identity",
                            "basis": "A filename identifies a source document and may correspond to multiple cases."}]})


def phase_unit(resources, phases):
    rows = [row for row in resources["by_phase"] if row["phase"] in phases]
    count = sum(row["observed_attempts"] for row in rows)
    if not count or any(not row["cost_complete"] for row in rows):
        raise ValueError("incomplete historical billing receipts for operational estimate")
    return sum((amount(row["estimated_cost_usd"]) for row in rows), Decimal(0)) / count


def operational_cost(source, historical, cfg, bound):
    reference = cfg["condition"] == "DR-BASE"
    stop = cfg["adaptive_stop"]
    archive_id = "aoe-pmd-2usd-stop" if stop else "aoe-pmd-2usd-structured-v2"
    resources = load(source / archive_id / "resources.json")
    policy_unit = phase_unit(resources, {"policy"})
    final_unit = phase_unit(resources, {"final_generation"})
    query_unit = phase_unit(resources, {"query"})
    historical_usage = [call["usage"] for run in historical.values() for call in run["calls"] if call.get("usage")]

    def percentile(field):
        values = sorted(item[field] for item in historical_usage if item.get(field) is not None)
        return values[(9 * len(values) + 9) // 10 - 1]

    pricing = load(ROOT / cfg["pricing"])
    rates = pricing_table(pricing)
    generation = rates[cfg["provider"], cfg["model"], "generation"]
    embedding = rates["openai", cfg["embedding_model"], "embedding"]
    ppm = Decimal(1_000_000)
    uncached_upper_rate = max(amount(generation["input_rate"]), amount(generation["cache_write_rate"]))
    historical_units = [(amount(generation["input_rate"]) * row["input_tokens"] -
                        (amount(generation["input_rate"]) - amount(generation["cached_input_rate"])) * (row.get("cached_tokens") or 0) +
                        amount(generation["output_rate"]) * row["output_tokens"]) / ppm for row in historical_usage]
    cautious_unit = (uncached_upper_rate * percentile("input_tokens") +
                     amount(generation["output_rate"]) * max(cfg.get(key, cfg["max_output_tokens"])
                         for key in ("max_policy_output_tokens", "max_final_output_tokens"))) / ppm
    index = Decimal(bound["cold_index_tokens"]) * amount(embedding["input_rate"]) / ppm
    workload = {}
    for case, entry in historical.items():
        tools = [event for event in entry["method_trace"]["events"] if event["event"] == "tool_call"]
        policy = entry["api_attempts"] if reference else len(tools) + 1 + int(stop)
        workload[case] = {"policy": cfg["trajectories"] * min(cfg["max_policy_calls"], policy),
                          "separate_finals": 0 if reference else cfg["trajectories"] * cfg["generations"],
                          "queries": cfg["trajectories"] * min(cfg["max_elementary_actions"],
                                      sum(event["tool"] == "vector_search" for event in tools) + int(stop))}
    point = index + sum((row["policy"] * (median(historical_units) if reference else policy_unit)
                         + row["separate_finals"] * final_unit + row["queries"] * query_unit
                         for row in workload.values()), Decimal(0))
    cautious = bound["max_generation_calls"] * max(cautious_unit, policy_unit, final_unit) + amount(bound["embedding_projection_upper_usd"])
    return {"scenario_central_usd": str(point), "scenario_cautious_usd": str(cautious), "cold_index_usd": str(index),
            "scenario_workload": workload, "receipt_source": archive_id,
            "historical_workload_source": HISTORICAL.name, "historical_policy_token_p90": percentile("input_tokens"),
            "cautious_input_cost_basis": "historical p90 measured input at the higher uncached rate",
            "contractual_reserve_upper_usd": bound["combined_projection_upper_usd"],
            "concurrent_admission_headroom_usd": bound["finalization_and_concurrent_policy_headroom_per_instance_usd"]}


def prepare(source, destination):
    if destination.exists() and (destination / "manifest.json").exists():
        raise ValueError("choose a fresh preparation directory")
    records = select("pilot", None)
    packages = archive(source, destination / "micro-pilot-archive")
    historical = historical_runs(records)
    alignment_audit(records, historical, source, destination / "alignment_audit.json")
    results = {}
    for condition in CONDITIONS + DEFERRED:
        config = configuration(CONFIG, condition)
        save(destination / "conditions" / f"{condition}.json", config, immutable=True)
        if condition in DEFERRED:
            continue
        rates = pricing_table(load(ROOT / config["pricing"]))
        bound = preflight(config, records, rates)
        if any("error" in row for row in bound["cold_index"]):
            raise ValueError(f"infeasible cold index in {condition}")
        results[condition] = {"preflight": bound, "operational": operational_cost(source, historical, config, bound)}
    save(destination / "preflight.json", results, immutable=True)
    report = ["# Scientific AOE pilot preflight", "",
              "Each arm starts with its own cold index. Operational costs are scenarios from archived receipts and workloads.", "",
              "| Condition | Max generation requests | Central USD | Cautious USD | Concurrent admission headroom USD | Contractual upper USD |",
              "|---|---:|---:|---:|---:|---:|"]
    for condition, row in results.items():
        cost = row["operational"]
        report.append(f"| {condition} | {row['preflight']['max_generation_calls']} | {amount(cost['scenario_central_usd']):.4f} | "
                      f"{amount(cost['scenario_cautious_usd']):.4f} | {amount(cost['concurrent_admission_headroom_usd']):.4f} | "
                      f"{amount(cost['contractual_reserve_upper_usd']):.4f} |")
    report.extend(["", "Admission headroom excludes prior reconciled spend and query embeddings. The cautious scenario uses historical "
                   "p90 input, the configured output cap, and all allowed generation requests.", "",
                   "The pilot compares selected tables and all samples separately. DR-STOP vs DR-UQ is paired by AOE instance, with a second view excluding PMD."])
    atomic(destination / "preflight.md", ("\n".join(report) + "\n").encode())
    save(destination / "manifest.json", {"dataset": data_contract("pilot", records), "instance_ids": [r["record_id"] for r in records],
                                         "conditions": list(CONDITIONS), "prepared_only": list(DEFERRED),
                                         "archived_experiments": len(packages), "paid_calls": 0}, immutable=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)
    print(args.output / "preflight.md")


if __name__ == "__main__":
    main()
