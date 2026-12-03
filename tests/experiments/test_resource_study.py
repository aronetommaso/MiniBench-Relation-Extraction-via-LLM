from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

import benchmark
import methodology_audit as methodology
import resource_comparison as comparison
import resource_study as study
from embeddings import EmbeddingError, EmbeddingSettings, Embeddings
from evaluation.common import digest_bytes
from experiments import planning
from experiments.accounting import CampaignStop, Ledger, pricing_table
from experiments.planning import build_plan
from experiments.runner import authorize


def test_screening_uses_real_pilot_plans_and_preserves_approval(monkeypatch):
    planned = []
    pricing = study.strict_json((study.ROOT / study.spec()["pricing"]).read_bytes())
    provenance = planning.provenance()
    monkeypatch.setattr(planning, "provenance", lambda: provenance)
    for condition, config in study.screening_configs():
        if condition["id"] in {"embed150k", "embed100k_control"}:
            continue
        plan, _ = build_plan(config, benchmark.DATA, pricing=pricing)
        planned.extend(plan["planned_runs"])
        assert plan["configuration"]["embedding_cache_policy"] == "cold_per_attempt"
        assert plan["resource_limits"]["max_embedding_attempts"] > 0
        assert len(plan["planned_runs"]) == len(condition["methods"]) * len(condition["instances"])
        with pytest.raises(ValueError, match="exact plan hash"):
            authorize(plan, live=True)
    assert len(planned) == len({row["run_id"] for row in planned}) == 25
    for row in planned:
        assert row["split"] == "pilot" and row["model"] == "gpt-6-luna"
        condition = row["effective_configuration"]
        if condition.get("embeddings"):
            assert condition["embeddings"]["batch_size"] == 32
            assert condition["embeddings"]["model"] == "text-embedding-3-small"
            assert condition["retrieval_top_k"] == 2
        if row["configuration_id"] == "rlm":
            assert condition["max_rounds"] == 30
            assert condition["rlm"]["max_subcalls"] == 20
            assert condition["rlm"]["max_subcall_output_tokens"] == condition["max_output_tokens"]
        if row["configuration_id"] == "memagent":
            assert condition["chunk_size"] == 5000 and condition["max_memory_output_tokens"] == 4096


def test_combined_keeps_homogeneous_output_and_update_budget():
    args = SimpleNamespace(split="pilot", experiment_id="relaxed_resource_limits_pilot_fixture", output_tokens=16384,
                           embedding_attempts=64, embedding_tokens=150_000, memory_size=4096, rlm_iterations=20,
                           rlm_input_tokens=400_000, max_cost_usd="2.00", max_generation_attempts=837,
                           memory_update_output_tokens=16384, rlm_total_generation_calls=40,
                           max_embedding_attempts=1408, deadline=14400)
    config = study.combined_config(args)
    pricing = study.strict_json((study.ROOT / study.spec()["pricing"]).read_bytes())
    plan, _ = build_plan(config, benchmark.DATA, pricing=pricing)
    rows = plan["planned_runs"]
    assert len([r for r in rows if r["dataset"] == "docred"]) == 30
    assert len([r for r in rows if r["dataset"] == "aoe"]) == 36
    assert plan["configuration"]["embedding_cache_policy"] == "cold_per_attempt"
    assert {r["effective_configuration"]["max_output_tokens"] for r in rows} == {16384}
    assert {r["effective_configuration"]["max_input_tokens"] for r in rows} == {120000}
    mem = next(r["effective_configuration"] for r in rows if r["configuration_id"] == "memagent")
    assert (mem["memory_size"], mem["max_memory_output_tokens"], mem["chunk_size"], mem["max_rounds"]) == (4096, 16384, 5000, 32)
    rlm = next(r["effective_configuration"] for r in rows if r["configuration_id"] == "rlm")
    assert (rlm["max_rounds"], rlm["max_total_input_tokens"], rlm["rlm"]["max_iterations"],
            rlm["rlm"]["max_subcalls"], rlm["rlm"]["max_subcall_output_tokens"]) == (40, 400000, 20, 20, 16384)
    assert rlm["rlm"]["timeout"] == 600 and rlm["rlm"]["sub_model"] == "gpt-6-luna"
    vector = next(r["effective_configuration"] for r in rows if r["configuration_id"] == "deepread_vector")
    assert (vector["retrieval_top_k"], vector["max_rounds"]) == (2, 10)
    assert vector["embeddings"] == {"batch_size": 32, "max_api_attempts": 64, "max_input_tokens": 150000,
                                    "model": "text-embedding-3-small"}

    ledger = Ledger(plan["resource_limits"], pricing_table(pricing, live=True))
    payload = {"model": "gpt-6-luna", "max_output_tokens": 16384}
    assert ledger.reserve("generation", "openai", payload) == ("0.274788", 1_050_000, 16_384)
    assert ledger.reserve("embedding", "openai", {"model": "text-embedding-3-small"}, 150_000)[0] == "0.003"
    ledger.reconciled = Decimal("1.466")
    assert ledger.reserve("generation", "openai", payload)[0] == "0.274788"
    ledger.reconciled = Decimal("1.725213")
    with pytest.raises(CampaignStop, match="required reservation"):
        ledger.reserve("generation", "openai", payload)


def test_embedding_budget_changes_preserve_hard_paragraph_limit():
    fits = study.embedding_candidates(91_974, 37, [])
    assert [r["remaining_requests"] for r in fits] == [-13, -13, 27, 27, 91, 91]
    assert [r["remaining_tokens"] for r in fits[:2]] == [8026, 58026]
    assert not any(row["eligible"] for row in study.embedding_candidates(8510, 1, [{"tokens": 8510}]))
    tokenizer_path = study.TOKENIZER
    if not tokenizer_path.is_file():
        pytest.skip("local tokenizer required")
    client = Embeddings(EmbeddingSettings(max_input_tokens=150_000, max_api_attempts=128), api_key=None,
                        simulated=True, cache_dir=Path("."), tokenizer_path=tokenizer_path)
    with pytest.raises(EmbeddingError, match="8,192"):
        client._count([" hello" * 8510], [{"doc_id": 5, "node_id": 8, "paragraph_id": 0}])
    assert not client.calls


def test_memory_rejection_and_provider_usage_remain_distinct():
    trace = {"configuration": {"memory_size": 1024}, "chunks": [{"reference_tokens": 5000}, {"reference_tokens": 20}],
             "memory_updates": [{"chunk_id": 1, "status": "memory_limit_exceeded", "memory_before": "a",
                                 "reference_tokens": 1026, "raw_memory": "original", "accepted_memory": None}]}
    update, = study.memory_updates({}, trace, SimpleNamespace(encode_ordinary=list))
    assert update["remaining_after_attempt"] == 20
    assert update["remaining_after_accepted_updates"] == 5020
    assert update["excess"] == 2 and update["raw_memory"] == "original"
    call = study.generation_call({"usage": {"output_tokens": 4096, "reasoning_tokens": 3935}, "raw_response": "abc"})
    assert call["output_tokens_excluding_reported_reasoning"] == 161
    assert call["visible_response_utf8_bytes"] == 3
    assert study.generation_call({"usage": {"output_tokens": 4096}})["output_tokens_excluding_reported_reasoning"] is None


def test_rlm_repeated_inspection_is_distinct_from_submission():
    trace = {"root_calls": 10, "subcalls": 0, "root_iterations": [{}] * 10,
             "repl_executions": [{"code": "print(context[:10])", "status": "completed", "final_submission": False, "cell": 1},
                                 {"code": "print(context[:10])", "status": "completed", "final_submission": False, "cell": 2},
                                 {"code": "answer['ready'] = True", "status": "recoverable_error",
                                  "final_submission": False, "cell": 3}]}
    row = study.rlm_diagnostics({"status": "max_iterations_reached"}, trace, [])
    assert row["repeated_print_context_cell_ids"] == [1, 2]
    assert row["answer_variable_mention_cell_ids"] == [3]
    assert row["accepted_submission_cells"] == [] and row["errored_cells"] == [3]


def test_methodology_context_and_scale_require_reviewed_identity():
    context = {"dataset": "OpenBookQA", "metric": "accuracy", "split": "test",
               "gold_scale": "percentage_points", "predicted_scale": "proportion"}
    assert methodology.numeric("78.2", "0.782 accuracy on OpenBookQA (test)", context) == "equal_verified_numeric"
    assert methodology.numeric("78.2", "0.782 accuracy on OpenBookQA (dev)", context) == "incorrect_context"
    assert methodology.numeric("78.2", "0.782 error rate on OpenBookQA (test)", context) == "incorrect_context"
    assert methodology.numeric("78.2", "0.782 accuracy on PubMedQA (test)", context) == "incorrect_context"
    assert methodology.numeric("78.2", "0.782 accuracy on OpenBookQA", context) == "unresolved_numeric_context"
    assert methodology.numeric("78.2", "78.2% accuracy on OpenBookQA", None) == "unresolved_numeric_context"
    assert methodology.numeric("78.2", "train 78.2, test 75.1", context) == "unresolved_numeric_representation"
    assert methodology.numeric("78.2", "78.2%", None) == "unresolved_numeric_context"
    assert methodology.numeric("0.782", ".782", None) == "equal_reported_scalar"
    pmd = context | {"dataset": "PMD", "metric": "IoU", "gold_scale": "proportion"}
    for prediction in ("IoU: 0.690 on PMD", "IoU: 0.690 on the PMD dataset", "PMD IoU: 0.690"):
        assert methodology.numeric("0.69", prediction, None) == "unresolved_numeric_context"
        assert methodology.numeric("0.69", prediction, pmd) == "unresolved_numeric_context"
        assert methodology.numeric("0.69", prediction, pmd | {"allow_implicit_split": True}) == "equal_verified_numeric"
    assert methodology.numeric("0.69", "PMD IoU: 0.690 (train)", pmd | {"allow_implicit_split": True}) == "incorrect_context"


def test_methodology_alignment_missing_values_and_review_evidence(tmp_path):
    a = {"paper_name": "A study.md", "method": "Method-Large", "result": "1", "models_and_settings": ""}
    b = a | {"paper_name": "A study", "models_and_settings": "T5"}
    doc = {"source_path": "academic/A study.md", "path": "source.md"}
    assert next(iter(methodology.align([a], [b], [doc]).values())) == ([0], [0])
    assert len(methodology.align([a], [b | {"method": "Method-Base"}], [doc])) == 2
    assert len(methodology.align([a], [b], [])) == 2
    policies = {"result": {}, "models_and_settings": {"": "blank", "not reported": "not_reported"}}
    record = {"answers": [a], "documents": [doc], "benchmark_name": "task"}
    rows = list(methodology.cells(record, {"rows": [b, b]}, "scope", policies, {}, lambda _: None))
    assert len(rows) == 6 and {r["status"] for r in rows} == {"unresolved_row_alignment"}
    assert methodology.classify("models_and_settings", "", "T5", policies["models_and_settings"], None) == "unresolved_addition"
    assert methodology.classify("models_and_settings", "No improvement", "No improvement", {}, None) == "equal_normalized_text"
    source = b"The model settings use T5."
    (tmp_path / "source.md").write_bytes(source)
    decision = {"status": "supported_addition", "source_path": doc["source_path"], "excerpt": "settings use T5",
                "rationale": "The paper explicitly identifies T5 as its backbone."}
    checked = methodology.evidence(decision, record, {"source.md": digest_bytes(source)}, tmp_path)
    assert methodology.classify("models_and_settings", "not reported", "T5", policies["models_and_settings"],
                                checked) == "supported_addition"
    with pytest.raises(ValueError, match="excerpt"):
        methodology.evidence(decision | {"excerpt": "settings use mT5"}, record, {"source.md": digest_bytes(source)}, tmp_path)


def test_paired_statistics_expose_denominators_and_protect_fixed_options():
    default = {"configuration_id": "deepread_vector", "split": "pilot", "dataset": "aoe", "repetition": 1,
               "provider": "openai", "model": "gpt-6-luna", "sub_model": None, "embedding_model": "e",
               "method_revision": "a", "prompt_version": "v", "latency_seconds": 1.1,
               "effective_configuration": {"retrieval_top_k": 2, "embeddings": None},
               "resources": {"generation": None, "embedding": None}}
    def row(run, instance, valid, f1, state="success"):
        return default | {"run_id": run, "experiment_id": run[0], "configuration_hash": run[0], "instance_id": instance,
                          "valid": valid, "counts": {"f1": f1} if f1 is not None else None, "state": state,
                          "failure": "embedding_attempt_budget_exceeded" if state == "failed" else None}

    left = [row("a1", "first", True, .5), row("a2", "second", False, 0, "failed")]
    right = [row("b1", "first", True, .6), row("b2", "second", True, .4)]
    groups, pairs = comparison.pairing(left, right)
    group, = groups
    assert len(pairs) == 2 and group["paired"]["n"] == 1
    assert group["paired"]["f1_delta"] == pytest.approx(.1)
    assert group["baseline"]["end_to_end"] == {"n": 2, "f1": .25}
    assert group["baseline"]["conditional"] == {"n": 1, "f1": .5}
    assert group["completion_delta"] == .5 and group["recovered"] == 1
    bad = deepcopy(right)
    bad[0]["effective_configuration"]["retrieval_top_k"] = 3
    with pytest.raises(ValueError, match="incompatible"):
        comparison.pairing(left, bad)
    with pytest.raises(ValueError, match="complete terminal matrices"):
        comparison.pairing(left, right[:1], combined=True)


def test_combined_pairing_allows_new_resource_limits_but_preserves_fixed_options():
    ref_memory = {"memory_size": 1024, "max_memory_output_tokens": 4096, "chunk_size": 5000, "max_rounds": 32}
    new_memory = ref_memory | {"memory_size": 4096, "max_memory_output_tokens": 16384}
    ref_rlm = {"max_rounds": 30, "max_total_input_tokens": 250000,
               "rlm": {"max_iterations": 10, "max_subcall_output_tokens": 4096, "max_subcalls": 20}}
    new_rlm = {"max_rounds": 40, "max_total_input_tokens": 400000,
               "rlm": {"max_iterations": 20, "max_subcall_output_tokens": 16384, "max_subcalls": 20}}
    for reference, relaxed in [(ref_memory, new_memory), (ref_rlm, new_rlm)]:
        assert comparison.fixed_configuration(reference) != comparison.fixed_configuration(relaxed)
        assert comparison.fixed_configuration(reference, True) == comparison.fixed_configuration(relaxed, True)
    assert comparison.fixed_configuration(ref_memory, True) != comparison.fixed_configuration(new_memory | {"chunk_size": 3000}, True)
    new_rlm["rlm"]["max_subcalls"] = 25
    assert comparison.fixed_configuration(ref_rlm, True) != comparison.fixed_configuration(new_rlm, True)


def test_offline_comparison_links_named_regimes(tmp_path):
    a = {"end_to_end": {"f1": .31, "n": 2}, "conditional": {"f1": .62, "n": 1}, "planned": 2, "valid": 1,
         "generation": {"estimated_cost_usd": "0.01", "retained_reservations_usd": "0.001"},
         "embedding": {"estimated_cost_usd": "0.02", "retained_reservations_usd": "0"},
         "latency": {"median_seconds": 6.5}, "failures": {"memory_limit_exceeded": {"count": 1}}}
    summary = {"regimes": {"baseline": comparison.BASELINE, "relaxed": comparison.RELAXED},
               "experiment_ids": ["archive", "relaxed"],
               "groups": [{"dataset": "aoe", "method": "memagent", "baseline": a, "relaxed": a,
                           "paired": {"n": 1, "f1_delta": 0.0}}]}
    a["generation"]["usage"] = {"reasoning_tokens": {"known_subtotal": 123, "complete": False}}
    pair = {"key": ["aoe", "pilot", "example", "memagent", 1],
            "baseline": {"run_id": "original", "valid": True, "failure": None, "counts": {"f1": .62}, "latency_seconds": 1.5},
            "relaxed": {"run_id": "changed", "valid": True, "failure": None, "counts": {"f1": .62}, "latency_seconds": 2.5}}
    html = comparison.html_report(summary, tmp_path / "comparison",
                                  [(comparison.BASELINE, tmp_path / "base report.html"),
                                   (comparison.RELAXED, tmp_path / "relaxed report.html")], [pair], combined=True)
    assert b"resource_constrained_baseline" in html and b"relaxed_resource_limits" in html
    assert b"../base%20report.html" in html and b"memory_limit_exceeded (1)" in html
    assert b"123*" in html and b"run=changed&amp;tab=traces" in html and b"changes several limits jointly" in html
