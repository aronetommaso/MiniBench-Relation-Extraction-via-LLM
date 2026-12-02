"""Write offline AOE source and benchmark feasibility reports under results/."""

import argparse
from collections import Counter
import json

import aoe_sampling
import benchmark
import build_dataset as builder
from embeddings import EmbeddingSettings, Embeddings, MAX_TEXT_TOKENS
from llm import DEFAULT_GEMINI_MODEL, DEFAULT_OPENAI_MODEL, LLM, measure_request
from methods import deepread_adapter as deepread, memagent_adapter as memagent, rlm_adapter as rlm, vcl_adapter as vcl
from methods.rlm_runtime.client import DEFAULT_MAX_ROUNDS, Governor
from methods.rlm_runtime.engine import create_engine
from methods.rlm_runtime.worker import FrameError, init_frame
from prompts import OUTPUT_KEYS, task_instructions
from tokenization import VOCABULARY_FILE, load_tokenizer


COMPATIBLE = "compatible_with_current_static_limits"
RISK = "potential_runtime_budget_risk"
VIOLATION = "known_static_limit_violation"
UNKNOWN = "not_determinable_before_execution"
MODELS = {"gemini": DEFAULT_GEMINI_MODEL, "openai": DEFAULT_OPENAI_MODEL}


def inspect_deepread(task, documents, tokenizer, embeddings):
    index, names = deepread.build_index(task, documents)
    bm25 = index.bm25_search(query=task["query"], top_k=2)
    extract = deepread.load_upstream()["index.embedding"].extract_embedding_inputs
    counts, problems, seen = [], [], set()
    tokens = batches = 0
    for doc_id, nodes in index.nodes_by_doc.items():
        texts, positions = extract({"nodes": list(nodes.values())})
        if not texts:
            problems.append({"document": names[doc_id], "empty_index": True})
        local = [len(tokenizer.encode_ordinary(text)) for text in texts]
        counts.extend(local)
        identity = builder.sha256(builder.json_bytes([texts, positions]))
        if identity not in seen:
            seen.add(identity)
            tokens += sum(local)
            batches += sum(1 for _ in embeddings._batches(texts, local))
        problems.extend({"document": names[doc_id], "tokens": count, **position}
                        for count, position in zip(local, positions, strict=True) if count > MAX_TEXT_TOKENS)
    limits = embeddings.settings
    reasons = [name for name, exceeds in (
        ("invalid_embedding_input", problems), ("cold_indexing_request_limit", batches > limits.max_api_attempts),
        ("cold_indexing_token_limit", tokens > limits.max_input_tokens),
    ) if exceeds]
    no_margin = batches == limits.max_api_attempts or tokens == limits.max_input_tokens
    status = VIOLATION if reasons else RISK if no_margin else COMPATIBLE
    return {
        "bm25_status": COMPATIBLE if bm25["ok"] else VIOLATION, "vector_status": status, "hybrid_status": status,
        "trajectory": UNKNOWN, "paragraphs": len(counts), "max_paragraph_tokens": max(counts, default=0),
        "embedding_input_problems": problems, "cold_indexing_tokens": tokens, "cold_indexing_batches": batches,
        "cold_indexing_limit_reasons": reasons, "cold_indexing_leaves_no_query_margin": no_margin,
    }


def inspect_full(task, documents, provider, model, **limits):
    simulated = json.dumps({OUTPUT_KEYS[task["dataset"]]: []})
    vcl_client = LLM(model=model, provider=provider, simulated_response=simulated, **limits)
    vcl.extract(task, documents, vcl_client)
    call, = vcl_client.calls
    return {"status": VIOLATION if call["would_exceed_input_limit"] else COMPATIBLE,
            "estimated_input_tokens": call["estimated_input_tokens"], "rendered_prompt_utf8_bytes": call["input_utf8_bytes"]}


def inspect_memory(task, documents, provider, model, tokenizer, mem_config, mem_upstream, **limits):
    simulated = json.dumps({OUTPUT_KEYS[task["dataset"]]: []})
    mem_client = LLM(model=model, provider=provider, simulated_response=simulated,
                     **{"max_rounds": memagent.DEFAULT_MAX_ROUNDS, **limits})
    plan = memagent.plan_instance(task, documents, mem_client, mem_config, mem_upstream, tokenizer).trace
    preflight = plan["preflight"]
    exceeds = any(preflight[key] for key in ("round_limit_exceeded", "known_request_limit_exceeded", "known_total_limit_exceeded"))
    risk = preflight["potential_request_limit_exceeded"] or preflight["potential_total_limit_exceeded"]
    memory = {key: plan[key] for key in ("serialized_document_tokens", "task_instruction_tokens", "chunk_count",
                                         "planned_generation_calls", "max_chunk_reference_tokens", "preflight")}
    memory["status"] = VIOLATION if exceeds else RISK if risk else COMPATIBLE
    return memory


def inspect_rlm(task, documents, provider, model, config, **limits):
    simulated = json.dumps({OUTPUT_KEYS[task["dataset"]]: []})
    client = LLM(model=model, provider=provider, simulated_response=simulated,
                 **{"max_rounds": DEFAULT_MAX_ROUNDS, **limits})
    context = rlm.serialize_context(documents)
    system = rlm.root_system_prompt(config, client)
    engine = create_engine(Governor(client, config, {}, rlm.LEAF_SYSTEM), system, len(documents))
    messages = engine._setup_prompt(context, task_instructions(task))
    root_bytes, estimate = measure_request(client.text_request(messages, client.max_output_tokens))
    try:
        ipc_bytes = len(init_frame("a" * 32, context))
    except FrameError:
        ipc_bytes = None
    exceeds = ipc_bytes is None or estimate > min(client.max_input_tokens, client.max_total_input_tokens)
    recursive = {"status": VIOLATION if exceeds else COMPATIBLE, "trajectory": UNKNOWN,
                 "serialized_context_utf8_bytes": len(context.encode("utf-8")), "initial_ipc_frame_bytes": ipc_bytes,
                 "initial_root_request_utf8_bytes": root_bytes, "initial_root_estimated_input_tokens": estimate}
    return recursive


def inspect_provider(task, documents, provider, model, tokenizer, mem_config, mem_upstream):
    return {"vcl": inspect_full(task, documents, provider, model),
            "memagent": inspect_memory(task, documents, provider, model, tokenizer, mem_config, mem_upstream),
            "rlm": inspect_rlm(task, documents, provider, model, rlm.RLMConfig())}


def feasibility(data_root):
    tokenizer_path = benchmark.CACHE / "tokenizers" / VOCABULARY_FILE
    tokenizer = load_tokenizer(tokenizer_path)
    embeddings = Embeddings(EmbeddingSettings(), api_key=None, simulated=True, cache_dir=benchmark.CACHE,
                            tokenizer_path=tokenizer_path)
    mem_config = memagent.MemAgentConfig(tokenizer_path=tokenizer_path)
    mem_upstream = memagent.load_upstream()
    for dataset, (folder, id_key) in benchmark.DATASETS.items():
        path = data_root / folder
        manifest = json.loads((path / "manifest.json").read_bytes())
        for split in ("pilot", "test"):
            estimates = {item[id_key]: item["estimated_tokens"] for item in manifest["instances"][split]}
            for record in benchmark.read_records(path, split):
                task, documents = benchmark.prepare_input(dataset, record, path)
                yield {
                    "dataset": dataset, "split": split, "record_id": record[id_key],
                    "estimated_source_tokens": estimates[record[id_key]],
                    "deepread": inspect_deepread(task, documents, tokenizer, embeddings),
                    "providers": {provider: inspect_provider(task, documents, provider, model, tokenizer, mem_config, mem_upstream)
                                  for provider, model in MODELS.items()},
                }


def write_audit(output, audit, matrix, docred_dir):
    manifest = audit["manifest"]
    stats = {name: aoe_sampling.structural_statistics(items) for name, items in audit["populations"].items()}
    reuse = {name: aoe_sampling.repeated_details(items) for name, items in audit["populations"].items()}
    summary = {
        "sampling": manifest["sampling"], "strategy": manifest["sampling_strategy"],
        "source_dataset_revision": manifest["source_dataset_revision"], "source_evaluator_revision": manifest["source_evaluator_revision"],
        "length_strata_boundaries": manifest["length_strata_boundaries"], "actual_length_quotas": manifest["actual_length_quotas"],
        "source_availability": manifest["source_availability"], "excluded": manifest["excluded"], "split_overlap": manifest["overlap"],
        "selected": audit["selected"], "statistics": stats, "source_reuse": reuse,
        "historical_comparison_scope": "baseline records present in this eligible pool",
        "docred_artifact_sha256": {file.name: builder.sha256(file.read_bytes())
                                  for file in sorted(docred_dir.iterdir()) if file.is_file()},
        "feasibility_instances": len(matrix),
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("aoe_eligible_candidates.jsonl", builder.jsonl_bytes(audit["eligible"])),
        ("aoe_sampling_summary.json", builder.json_bytes(summary, pretty=True)),
        ("aoe_selection_diff.json", builder.json_bytes(manifest["selection_diff"], pretty=True)),
        ("method_feasibility.jsonl", builder.jsonl_bytes(matrix)),
    ):
        (output / name).write_bytes(data)

    table = ["# Compact AOE dataset audit", "", "Reproduced from the pinned cache and checked byte for byte.", "",
             "| Population | Task | Instances | Document refs / paths / contents | Rows | Cells | Non-key | Missing | Tokens |",
             "|---|---|---:|---|---:|---:|---:|---:|---:|"]
    for population, tasks in stats.items():
        for task, row in tasks.items():
            table.append(f"| {population} | {task} | {row['instances']} | {row['document_references']} / "
                         f"{row['distinct_source_paths']} / {row['distinct_document_contents']} | {row['gold_row_count']} | "
                         f"{row['gold_cell_count']} | {row['non_key_cell_count']} | {row['missing_cell_count']} | {row['lengths']['total']:,} |")
    table.extend(["", "## AOE test compatibility", "", "| Record | Cold indexing tokens | Batches | Constraint |",
                  "|---|---:|---:|---|"])
    for row in matrix:
        checks = row["deepread"]
        if row["dataset"] == "aoe" and row["split"] == "test" and checks["vector_status"] != COMPATIBLE:
            reason = ", ".join(checks["cold_indexing_limit_reasons"]) or "No cold-cache margin for query embeddings"
            table.append(f"| {row['record_id']} | {checks['cold_indexing_tokens']:,} | {checks['cold_indexing_batches']} | {reason} |")
    table.extend(["", "See the sampling summary for all quantiles, source overlaps, groups and type declarations. "
                  "The JSONL matrix covers all selected DocRED and AOE records. "
                  "RLM and DeepRead trajectories depend on execution. No inference provider was contacted.", ""])
    (output / "aoe_dataset_audit.md").write_bytes("\n".join(table).encode("utf-8"))


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.parse_args()
    aoe_path = builder.DATA / builder.OUTPUTS["aoe"]
    saved = json.loads((aoe_path / "manifest.json").read_bytes())
    if saved.get("sampling_strategy") != aoe_sampling.STRATEGY:
        options.error("Build the compact AOE dataset before auditing it.")
    audit = {}
    artifacts, manifest = builder.build_aoe(saved["sampling"], False, audit=audit)
    builder.validate_selection(manifest)
    artifacts["manifest.json"] = builder.json_bytes(manifest, pretty=True)
    builder.validate_artifacts(aoe_path, artifacts)
    matrix = list(feasibility(builder.DATA))
    output = benchmark.RESULTS / "dataset_audit"
    write_audit(output, audit, matrix, builder.DATA / "relation_extraction")
    print(f"Audited {len(audit['eligible'])} eligible AOE records and {len(matrix)} benchmark instances in {output}")


if __name__ == "__main__":
    main()
