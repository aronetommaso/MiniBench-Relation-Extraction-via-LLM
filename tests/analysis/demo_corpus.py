"""Materialize independent, explicitly synthetic reporting fixtures with evaluator artifacts."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import evaluate
from analysis.storage import write_json, write_rows
from evaluation.common import digest_bytes, strict_json
from experiments.accounting import Ledger
from experiments.persistence import Journal, save
from experiments.planning import build_plan
from experiments.runner import initial_files, projections, seal, wrapped

RELATIONS = {"P1": "works with", "P2": "studies"}
SCHEMA = {"columns": [{"name": "Trial", "about": "Trial identifier"},
                      {"name": "result", "about": "Fictional quality measurement"},
                      {"name": "models_and_settings", "about": "Fictional experimental setting"}]}
SENTINEL = '</script><img src="https://invalid.example/pixel" onerror="window.fixtureExecuted=true">'


def materialize_dataset(root, extent, large):
    for dataset, (folder, key) in evaluate.DATASETS.items():
        dest = root / folder
        dest.mkdir(parents=True)
        rows, metadata, docs = [], [], []
        for i in range(extent):
            identifier = f"synthetic-{dataset}-{i + 1:02d}"
            if dataset == "aoe":
                body = f"# Fictional report {i + 1}\n\nTrial Atlas used quiet setting and bright setting. Its result was 0.690.\n\n" + SENTINEL
                if large:
                    body += ("\n\nThis repeated block represents a long source submitted to a synthetic extractor. " * 2200)
                data = body.encode()
                sha = digest_bytes(data)
                path = f"documents/{sha}.md"
                target = dest / path
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(data)
                name = f"fictional/{identifier}.md"
                doc = {"source_path": name, "path": path, "sha256": sha,
                       "estimated_tokens": (len(data) + 3) // 4, "utf8_bytes": len(data)}
                docs.append(doc)
                row = {key: identifier, "task": "academic_1", "domain": "academic",
                       "query": "List the result and settings for the fictional trials.", "table_schema": SCHEMA,
                       "key_columns": ["Trial"], "answers": [
                           {"Trial": "Atlas", "result": "0.690", "models_and_settings": "quiet setting"},
                           {"Trial": "Atlas", "result": "0.690", "models_and_settings": "bright setting"},
                           {"Trial": "Boreal", "result": "N/A", "models_and_settings": "No improvement"},
                       ], "documents": [doc]}
                meta = {key: identifier, "task": row["task"], "domain": row["domain"], "source_group": f"fictional-{i}",
                        "source_documents": [name], "length_stratum": "medium", **{k: doc[k] for k in ("estimated_tokens", "utf8_bytes")}}
            else:
                row = {key: identifier, "title": f"Fictional peers {i + 1}",
                       "sents": [["Ari", "works", "with", "Bea", "."], ["Bea", "studies", "clouds", "."]],
                       "vertexSet": [[{"name": "Ari", "sent_id": 0, "pos": [0, 1], "type": "PER"}],
                                     [{"name": "Bea", "sent_id": 0, "pos": [3, 4], "type": "PER"}]],
                       "labels": [{"h": 0, "r": "P1", "t": 1, "evidence": [0]}]}
                meta = {key: identifier, "group": "synthetic", "estimated_tokens": 13, "utf8_bytes": 49,
                        "evidence_counts": {"1": 1}}
            rows.append(row)
            metadata.append(meta)
        write_rows(dest / "pilot.jsonl", rows)
        write_rows(dest / "test.jsonl", [])
        if dataset == "docred":
            write_json(dest / "relations.json", RELATIONS)
        write_json(dest / "manifest.json", {"revision": "independent-fiction-v1", "instances": {"pilot": metadata, "test": []},
                                           "documents": docs, "sampling": {"kind": "synthetic"}, "statistics": {}})


def prediction(run, gold):
    method = run["configuration_id"]
    if run["dataset"] == "docred":
        if method == "deepread_vector":
            return {"relations": [{"h": 1, "r": "P2", "t": 0, "evidence": [1]}]}
        if method == "deepread_bm25":
            return {"relations": [{"h": 0, "r": "P1", "t": 1, "evidence": []}]}
        return {"relations": [dict(row) for row in gold["labels"]]}
    original = [dict(row) for row in gold["answers"]]
    if method == "vcl":
        return {"rows": [original[1], original[0], original[2]]}
    if method == "deepread_bm25":
        return {"rows": [original[0], {"Trial": "Boreal", "result": None, "models_and_settings": "No improvement"}]}
    if method == "deepread_vector":
        return {"rows": [original[0], dict(original[0]), original[1], original[2], dict(original[0], Trial="Extra")]}
    if method == "memagent":
        return {"rows": [dict(original[0], models_and_settings="quiet-mode setup"), original[1], original[2]]}
    if method == "rlm":
        return {"rows": [dict(original[0], result="0.609"), original[1], original[2]]}
    return {"rows": original}


def fake_trace(journal, run, body, result, state, ledger):
    method = run["configuration_id"]
    phase = "full_document" if method == "vcl" else "agent_generation"
    call = journal.run_id + "/fixture"
    journal.emit("inference_input", {"task": {"dataset": run["dataset"]}, "documents": [{"text": body}]})
    phase = {"rlm": "rlm_root", "memagent": "memory_update"}.get(method, phase)
    req = journal.emit("generation_request", {"provider": run["provider"], "requested_model": run["model"],
                       "request": {"input": [{"role": "user", "content": body + "\n" + journal.run_id}]}},
                       status="simulated" if state != "delivery_unknown" else "prepared", phase=phase, call_id=call)
    if state == "delivery_unknown":
        intent = {"call_id": call, "kind": "generation", "reservation_usd": "0.010", "input_cap": 1000, "output_cap": 128}
        journal.emit("dispatch_intended", intent, parent=req, phase=phase, call_id=call)
        ledger.replay("dispatch_intended", intent)
        return
    if state == "interrupted":
        return
    journal.emit("generation_response", {"raw_response": result or "Fictional invalid JSON " + SENTINEL, "simulated": True},
                 parent=req, phase=phase, call_id=call, duration=0.11, status="dry_run")
    if method.startswith("deepread"):
        journal.emit("document_index", {"nodes": [{"doc_id": "1", "node_id": "1", "paragraph_count": 3}], "directory": "Fictional results"})
        search = journal.emit("retrieval_request", {"round": 1, "args": {"query": "Atlas result"}, "tool": "search"}, parent=req)
        journal.emit("retrieval_result", {"round": 1, "tool": "search", "ok": True, "result": {
            "results": [{"ref": {"doc_id": "1", "node_id": "1", "paragraph_indexes": [0]}, "score": 0.75}]}}, parent=search)
        journal.emit("document_read", {"round": 1, "tool": "read_section", "ok": True, "result": {
            "ref": {"doc_id": "1", "node_id": "1", "paragraph_indexes": [0]}, "paragraphs": ["Atlas 0.690"]}}, parent=search)
    if method == "memagent":
        end = len(body.encode())
        journal.emit("memory_plan", {"serialized_context": body, "chunks": [{"byte_start": 0, "byte_end": end}]})
        journal.emit("memory_update", {"chunk_id": 1, "memory_before": "Atlas context\nAtlas 0.690",
                     "accepted_memory": "Atlas context\nBoreal N/A", "raw_memory": "Atlas context\nBoreal N/A",
                     "reference_tokens": 12, "memory_capacity": 1024, "chunk": {"byte_start": 0, "byte_end": end}}, parent=req)
    if method == "rlm":
        root = journal.emit("root_iteration", {"iteration": 1}, phase="rlm_root")
        cell = journal.emit("repl_cell_start", {"root_iteration": 1, "cell": 1, "code": "print('Atlas sample')"},
                            parent=root, phase="repl")
        leaf = journal.emit("generation_request", {"request": {"input": "Read the fictional result"},
                            "provider": run["provider"], "requested_model": run["model"]}, parent=cell,
                            call_id=call + "/leaf", phase="rlm_subcall", status="simulated")
        journal.emit("generation_response", {"raw_response": "Atlas 0.690", "simulated": True},
                     parent=leaf, call_id=call + "/leaf", phase="rlm_subcall")
        journal.emit("repl_execution", {"cell": 1, "root_iteration": 1, "stdout": "Atlas sample", "discarded_characters": 0},
                     parent=cell, phase="repl")
        journal.emit("final_submission", {"cell": 1, "content": result}, parent=cell, phase="repl")


def materialize(output, extent=3, large=False):
    data = output / "data"
    materialize_dataset(data, extent, large)
    config = strict_json((ROOT / "configs" / "pilot_v1.json").read_bytes())
    config.update(experiment_id="fictional_reporting_cases", limits={"max_cost_usd": "1.00"})
    config.pop("instance_ids", None)
    experiment = output / config["experiment_id"]
    plan, inputs = build_plan(config, data)
    checks = {"runs": {r["run_id"]: {"status": "compatible_with_known_static_limits"} for r in plan["planned_runs"]}}
    for run in plan["planned_runs"]:
        if run["instance_id"].endswith("-03") and run["configuration_id"] == "deepread_bm25":
            checks["runs"][run["run_id"]] = {"status": "known_static_incompatibility", "reason": "Fictional input limit"}
    experiment.mkdir()
    (experiment / ".writer.lock").touch()
    campaign = initial_files(experiment, plan, checks, live=False)
    ledger = Ledger(plan["resource_limits"], {})
    attempts = {}
    for run in plan["planned_runs"]:
        _, _, gold, _ = inputs[run["dataset"], run["instance_id"]]
        run_id = run["run_id"]
        id_num = int(run["instance_id"].rsplit("-", 1)[1])
        mode = run["configuration_id"]
        forced = {(2, "vcl"): "invalid_json", (2, "deepread_hybrid"): "delivery_unknown",
                  (2, "memagent"): "interrupted", (3, "deepread_bm25"): "input_too_large"}.get((id_num, mode))
        if id_num == 3 and mode == "deepread_vector":
            attempts[run_id] = []
            continue
        body = (data / "table_extraction" / gold["documents"][0]["path"]).read_text(encoding="utf-8") if run["dataset"] == "aoe" else gold["title"]
        result = {k: run.get(k) for k in evaluate.IDENTITY_FIELDS}
        entries = []
        for number in range(1, 3 if forced=="invalid_json" else 2):
            native = forced if number==1 and forced else "dry_run"
            state = ("success" if native == "dry_run" else native if native in {"interrupted", "delivery_unknown"} else "failed")
            pred = prediction(run, gold) if state=="success" else None
            attempt_id = f"a{number:04d}"
            attempt = {"run_id": run_id, "attempt_id": attempt_id, "attempt": number, "started_at": campaign["started_at"],
                       "previous_attempt_id": "a0001" if number>1 else None}
            journal = Journal(experiment, run_id, attempt_id)
            save(journal.directory / "attempt.json", attempt)
            journal.emit("run_started", {"mode": "dry-run", "configuration_hash": run["configuration_hash"]})
            if native != "input_too_large":
                fake_trace(journal,run,body,pred,state,ledger)
            wrapper = wrapped(run,attempt,"dry-run",state,{**result,"prediction":pred,"status":native,
                              "error":None if pred else {"message":"Fictional issue"},
                              "raw_response":pred or SENTINEL,"latency_seconds":0.1+id_num/1000})
            journal.emit("termination", {"extraction_status": native}, status=state)
            seal(experiment,run,journal,wrapper)
            entries.append({"attempt":attempt,"wrapper":wrapper,"state":state,"events":journal.read()})
        attempts[run_id] = entries
    projections(experiment, plan, campaign, attempts, ledger)
    evaluation = output / "deterministic"
    common = ["--experiment",str(experiment),"--dataset-root",str(data),"--synthetic"]
    if evaluate.main([*common,"--output",str(evaluation)]):
        raise ValueError("could not create fixture evaluation")
    hybrid = output / "hybrid"
    if not large:
        fixtures = output / "judge_fixture.jsonl"
        variants = [("quiet setting", "bright setting"), ("bright setting", "quiet setting"),
                    ("quiet setting", "quiet-mode setup"), ("bright setting", "quiet-mode setup")]
        write_rows(fixtures, [{"context": {"task": "academic_1", "query": "List the result and settings for the fictional trials.",
                                          "column": "models_and_settings", "description": "Fictional experimental setting",
                                          "gold": gold, "prediction": pred},
                              "response": {"verdict": "partial" if pairing == 2 else "unrelated",
                                           "score": 0.5 if pairing == 2 else 0,
                                           "explanation": "The wording overlaps in the synthetic rubric." if pairing == 2
                                           else "The fictional settings differ."}}
                             for pairing, (gold, pred) in enumerate(variants)])
        if evaluate.main([*common,"--protocol","full-schema-calibrated-v1","--judge-fixture",str(fixtures),"--output",str(hybrid)]):
            raise ValueError("could not create fixture hybrid evaluation")
    return experiment,evaluation,hybrid,data


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--scale",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True)
    materialize(args.output,30 if args.scale else 3,args.scale)
