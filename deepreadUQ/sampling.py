"""Run an original DeepRead reference or nested exploration and replay jobs."""

from collections import Counter
from copy import copy
import json

from benchmark import CACHE, parse_prediction
from embeddings import EmbeddingError, EmbeddingSettings, Embeddings
from evaluation.common import strict_json, digest_bytes
from experiments.accounting import CampaignStop
from experiments.persistence import save
from llm import LLM
from methods import deepread_adapter as adapter
from tokenization import VOCABULARY_FILE

from .artifacts import load
from .checkpoints import candidate_union, checkpoint_diagnostic, observed_candidates
from .exploration import explore, generate_answer
from .features import Evidence
from .scheduler import schedule
from .reliability import enabled, can_retry, error_category, integrity, restore_prefix, snapshot_writer, recorded_calls
from .table_graph import REPRESENTATIONS, graph_version, table_to_graph


def get_client(config, api_key, observer, *, method_config=None, final=False):
    output_key = "max_final_output_tokens" if final else "max_policy_output_tokens"
    return LLM(model=config["model"], api_key=api_key, provider=config["provider"], observer=observer,
               max_input_tokens=config["max_input_tokens"], max_output_tokens=config.get(output_key, config["max_output_tokens"]),
               max_rounds=1 if final else config["max_policy_calls"],
               max_total_input_tokens=config["max_input_tokens"] if final else config["max_policy_input_tokens"],
               method_config=method_config)


def retrieval(config, api_key, observer):
    client = None
    if config["retriever"] != "bm25":
        client = Embeddings(EmbeddingSettings(model=config["embedding_model"], batch_size=config["embedding_batch_size"],
                            max_input_tokens=config["max_embedding_tokens"], max_api_attempts=config["max_embedding_attempts"]),
                           api_key=api_key, simulated=not config["live"], cache_dir=config.get("embedding_cache_dir", CACHE / "embeddings"),
                            tokenizer_path=CACHE / "tokenizers" / VOCABULARY_FILE, observer=observer)
    return adapter.RetrievalConfig(config["retriever"], config["retrieval_top_k"], client)


def synthetic_table(columns, task_name, trajectory_id, generation_id):
    identity = {"Cited paper title", "Referencing paper title", "paper_name", "method", "source_doc"}
    row = {name: f"Fixture {name}" if name in identity else "" for name in columns}
    target = next((name for name in columns if name not in identity), columns[0])
    row[target] = str(10 * trajectory_id + generation_id) if task_name == "academic_1" else f"Fixture {trajectory_id}.{generation_id}"
    return json.dumps({"rows": [row]})


def response_status(task, raw, call, *, partial=False):
    provider_status = call.get("status")
    if provider_status in {"completed", "incomplete"} and raw is not None:
        status, prediction, error = parse_prediction(task, raw)
        if status == "success":
            state = "partial" if partial or provider_status == "incomplete" else "valid" if prediction["rows"] else "valid_empty"
            return state, prediction, None
        return status, prediction, error
    return provider_status or "provider_error", None, call.get("error")


def final_validity(sample, *, eligible):
    """Describe the final answer independently of exploration and legacy sample status."""
    if not eligible:
        return "not_attempted"
    prediction = sample.get("prediction")
    if prediction is not None:
        return "valid" if prediction["rows"] else "valid_empty"
    if sample["status"] in {"invalid_json", "invalid_schema"}:
        return sample["status"]
    return "failed"


def graph_path(path, representation):
    return path.with_suffix(f".{representation}.graph.json")


def save_sample(path, sample, schema_name, columns, query):
    if sample["prediction"] is not None:
        for representation in REPRESENTATIONS:
            graph = table_to_graph(sample["prediction"], schema_name, columns, representation=representation, query=query)
            save(graph_path(path, representation), graph, immutable=True)
    save(path, sample, immutable=True)
    return sample


def _generate_sample_once(path, operation, store, config, api_key, task, schema_name, frozen, trajectory_id,
                    generation_id, *, partial=False, phase="final_generation", exploration_termination=None):
    if path.exists():
        return load(path)
    observer = store.observer(operation)
    client = get_client(config, api_key, observer, final=True)
    raw, prediction, error = None, None, None
    if operation in store.interrupted:
        status = store.interrupted[operation]
        if enabled(config):
            calls = recorded_calls(store, operation)
            if calls:
                client.calls = calls
                raw = calls[-1].get("raw_response")
                status, prediction, error = response_status(task, raw, calls[-1], partial=partial)
    else:
        simulated = None if config["live"] else synthetic_table(config["columns"], schema_name, trajectory_id, generation_id)
        try:
            raw = generate_answer(frozen, client, simulated=simulated, phase=phase)
        except CampaignStop as stop:
            if enabled(config) and stop.status in {
                    "campaign_cost_limit", "finalization_budget_reserved", "campaign_deadline", "runner_instance_deadline"}:
                # Leave the slot pending so an explicitly authorized resume can continue it.
                raise
            status, error = stop.status, str(stop)
        else:
            last = client.calls[-1]
            raw = last.get("raw_response", raw)
            status, prediction, error = response_status(task, raw, last, partial=partial)
            outcome = store.ledger.outcomes.get(last.get("observation_id"), {})
            if outcome.get("disposition") == "delivery_unknown":
                status = "delivery_unknown"
    sample = {"trajectory_id": trajectory_id, "generation_id": generation_id, "status": status,
              "prediction": prediction, "raw_response": raw, "error": error, "calls": client.calls}
    sample.update(exploration_termination=exploration_termination, final_validity=final_validity(sample, eligible=True),
                  final_provider_status=client.calls[-1].get("status") if client.calls else None)
    return save_sample(path, sample, schema_name, config["columns"], task["query"])


def generate_sample(path, operation, store, config, api_key, task, schema_name, frozen, trajectory_id,
                    generation_id, *, partial=False, phase="final_generation", exploration_termination=None):
    if not enabled(config):
        return _generate_sample_once(path, operation, store, config, api_key, task, schema_name, frozen,
                                     trajectory_id, generation_id, partial=partial, phase=phase,
                                     exploration_termination=exploration_termination)
    if path.exists():
        return load(path)
    attempts = []
    allowance = config.get("final_attempt_allowance", 2)
    for number in range(1, allowance + 1):
        attempt_operation = f"{operation}.a{number}"
        attempt_path = path.parent / "final-attempts" / str(generation_id) / f"attempt-{number}.json"
        result = _generate_sample_once(attempt_path, attempt_operation, store, config, api_key, task, schema_name,
                                       frozen, trajectory_id, generation_id, partial=partial, phase=phase,
                                       exploration_termination=exploration_termination)
        attempts.append({"number": number, "path": str(attempt_path.relative_to(path.parent)), "status": result["status"]})
        store.release_final_slot(attempt_operation)
        if not can_retry(result, store):
            break
    result = {**result, "runtime_protocol": "reliability-v1", "attempts": attempts,
              "state_sha256": digest_bytes(frozen),
              "structural_integrity": integrity(result.get("prediction"), schema_name)}
    for number in range(1, allowance + 1):
        store.release_final_slot(f"{operation}.a{number}")
    return save_sample(path, result, schema_name, config["columns"], task["query"])


def baseline(task, documents, schema, config, store, path, operation, api_key, embedding_key):
    if path.exists():
        return load(path)
    observer = store.observer(operation)
    client = get_client(config, api_key, observer, method_config=retrieval(config, embedding_key, observer))
    client.simulated_response = None if config["live"] else json.dumps({"rows": []})
    raw, prediction, error = None, None, None
    status = store.interrupted.get(operation)
    if status is None:
        try:
            action_cap = config["max_elementary_actions"] if config["base_match_action_budget"] else None
            raw = adapter.extract(task, documents, client, max_elementary_actions=action_cap)
        except CampaignStop as stop:
            status, error = stop.status, str(stop)
        else:
            status = client.method_trace["termination_reason"]
            if status == "final_answer":
                final = client.calls[-1]
                status, prediction, error = response_status(task, raw, {**final, "status": "completed"})
            else:
                error = client.method_trace.get("error")
    sample = {"trajectory_id": 1, "generation_id": 1, "status": status, "prediction": prediction,
              "raw_response": raw, "error": error, "trace": client.method_trace, "calls": client.calls}
    reason = client.method_trace.get("termination_reason") or status
    sample.update(exploration_termination=reason, final_validity=final_validity(sample, eligible=reason == "final_answer"),
                  final_provider_status=client.calls[-1].get("status") if reason == "final_answer" and client.calls else None)
    return save_sample(path, sample, schema, config["columns"], task["query"])


def build_sample_graphs(directory, record, trajectories, generations, *, graphs_output=None):
    groups = {name: [[] for _ in range(trajectories)] for name in REPRESENTATIONS}
    selected, statuses = dict.fromkeys(REPRESENTATIONS), Counter()
    columns = [column["name"] for column in record["table_schema"]["columns"]]
    for i in range(1, trajectories + 1):
        for j in range(1, generations + 1):
            path = directory / "trajectories" / str(i) / f"sample-{j}.json"
            if not path.exists():
                statuses["unavailable"] += 1
                continue
            sample = load(path)
            statuses[sample["status"]] += 1
            if sample["prediction"] is not None:
                for name in REPRESENTATIONS:
                    artifact = graph_path(path, name)
                    graph = load(artifact) if artifact.exists() else None
                    if graph is None or graph["version"] != graph_version(name):
                        graph = table_to_graph(sample["prediction"], record["task"], columns, representation=name, query=record["query"])
                    if graphs_output is not None:
                        save(graph_path(graphs_output / str(i) / f"sample-{j}.json", name), graph, immutable=True)
                    groups[name][i - 1].append(graph)
                    if i == 1 and j == 1:
                        selected[name] = graph
    return groups, statuses, selected


def run_instance(task, documents, schema, config, store, directory, api_key, embedding_key):
    instance_id = directory.name
    config = {**config, "columns": [column["name"] for column in task["columns"]]}
    if config["condition"] == "DR-BASE":
        baseline(task, documents, schema, config, store, directory / "trajectories" / "1" / "sample-1.json",
                 f"{instance_id}.base", api_key, embedding_key)
        return

    if config["live"] and not config.get("defer_finalization"):
        slots = {f"{instance_id}.t{i}.g{j}" for i in range(1, config["trajectories"] + 1)
                                   for j in range(1, config["generations"] + 1)
                                   if not (directory / "trajectories" / str(i) / f"sample-{j}.json").exists()
                                   and f"{instance_id}.t{i}.g{j}" not in store.interrupted}
        if enabled(config):
            attempt_slots = set()
            for i in range(1, config["trajectories"] + 1):
                for j in range(1, config["generations"] + 1):
                    slot = f"{instance_id}.t{i}.g{j}"
                    if slot not in slots:
                        continue
                    for a in (1, 2):
                        attempt = directory / "trajectories" / str(i) / "final-attempts" / str(j) / f"attempt-{a}.json"
                        if not attempt.exists():
                            attempt_slots.add(f"{slot}.a{a}")
            slots = attempt_slots
        store.reserve_final_slots(slots)

    index = sources = None
    index_operation = f"{instance_id}.index"
    indexed_path = directory / "index.json"
    index_error = None
    if any(not (directory / "trajectories" / str(i) / "trace.json").exists()
           and not (enabled(config) and f"{instance_id}.t{i}" in store.interrupted)
           for i in range(1, config["trajectories"] + 1)):
        index, sources = adapter.build_index(task, documents)
        observer = store.observer(index_operation)
        if config["retriever"] != "bm25":
            if index_operation in store.interrupted:
                def no_redispatch(*args, **kwargs):
                    raise CampaignStop(store.interrupted[index_operation], "index replay can only use cached vectors")

                observer.admit = no_redispatch
            try:
                settings = retrieval(config, embedding_key, observer)
                adapter._prepare_vector_index(index, settings)
                index._vec_matrix.setflags(write=False)
                if not indexed_path.exists():
                    save(indexed_path, settings.embeddings.summary(), immutable=True)
            except (EmbeddingError, CampaignStop) as error:
                index_error = {"termination": error.status, "termination_detail": str(error)}

    def run_trajectory(trajectory_id):
        location = directory / "trajectories" / str(trajectory_id)
        trace_path = location / "trace.json"
        operation = f"{instance_id}.t{trajectory_id}"
        observer = store.observer(operation)
        if trace_path.exists():
            trace = load(trace_path)
        else:
            trace = None
            frozen = None
            if operation in store.interrupted:
                trace = {"termination": store.interrupted[operation], "events": [], "policy_calls": 0, "actions": 0}
                prefix = restore_prefix(store, operation) if enabled(config) else None
                if prefix:
                    from .exploration import freeze
                    reason = store.interrupted[operation]
                    observed = any(e["kind"] == "observation" and e["result"].get("ok") for e in prefix["events"])
                    blocked = prefix["calls"] and error_category(prefix["calls"][-1]) in {
                        "provider_block", "bad_request", "authorization"}
                    if observed and not blocked:
                        frozen = freeze(prefix["task"], prefix["directory"], prefix["events"], reason)
                    trace.update(events=prefix["events"], calls=prefix["calls"], actions=prefix["actions"],
                                 policy_calls=prefix["policy_calls"], partial=True, coverage=prefix["coverage"],
                                 termination_kind="technical", recovered_prefix=frozen is not None,
                                 resumed_from_snapshot=prefix["sha256"])
            elif index_error:
                trace = {**index_error, "events": [], "policy_calls": 0, "actions": 0}
            else:
                local_index = copy(index)
                if config["retriever"] != "bm25":
                    adapter.bind_vector_search(local_index, retrieval(config, embedding_key, observer))
                client = get_client(config, api_key, observer)
                final = get_client(config, api_key, None, final=True)
                evidence = Evidence(local_index, sources, config)
                checkpoints = []

                def run_checkpoint(snapshot, triggers, round_id, event_offset, policy_calls):
                    if len(checkpoints) >= config["max_checkpoints"]:
                        return None
                    number = len(checkpoints) + 1
                    root = location / "checkpoints" / str(number)
                    save(root / "state.json", strict_json(snapshot), immutable=True)
                    observed = [{"coordinate": list(ref), "text": text} for ref, text in sorted(evidence.texts.items())]
                    save(root / "observed_evidence.json", observed, immutable=True)
                    graphs = []
                    checkpoint_statuses = Counter()
                    for j in range(1, config["checkpoint_samples"] + 1):
                        path = root / f"sample-{j}.json"
                        sample = generate_sample(path, f"{operation}.c{number}.g{j}", store, config, api_key, task, schema,
                                                 snapshot, trajectory_id, j, phase="online_checkpoint",
                                                 exploration_termination="checkpoint")
                        checkpoint_statuses[sample["status"]] += 1
                        if sample["prediction"] is not None:
                            graphs.append(load(graph_path(path, "normalized")))
                    candidates = observed_candidates(evidence.texts, sources, schema, config["columns"], task["query"])
                    diagnostic = checkpoint_diagnostic(graphs, candidates, config["columns"], checkpoint_statuses, triggers)
                    diagnostic.update(checkpoint_id=number, round=round_id, event_offset=event_offset,
                                      policy_calls_before_feedback=policy_calls)
                    if config.get("checkpoint_union_shadow"):
                        save(root / "candidate_union_shadow.json", candidate_union(candidates, graphs), immutable=True)
                    save(root / "conditional_feedback.json", diagnostic, immutable=True)
                    checkpoints.append(diagnostic)
                    return diagnostic

                frozen, trace = explore(task, local_index, sources, client, final, config, evidence, trajectory_id,
                                        run_checkpoint, lambda row: observer.emit("trajectory_event", row, phase="exploration"),
                                        snapshot_writer(location, observer, config) if enabled(config) else None)
                trace.update(checkpoints=checkpoints, calls=client.calls)
            if frozen is not None:
                save(location / "terminal_state.json", strict_json(frozen), immutable=True)
            trace.update(trajectory_id=trajectory_id, instance_id=instance_id, frozen=frozen is not None)
            save(trace_path, trace, immutable=True)

        if config.get("defer_finalization"):
            return
        for j in range(1, config["generations"] + 1):
            path = location / f"sample-{j}.json"
            if path.exists():
                continue
            sample_operation = f"{operation}.g{j}"
            if trace["frozen"]:
                generate_sample(path, sample_operation, store, config, api_key, task, schema,
                                (location / "terminal_state.json").read_bytes(), trajectory_id, j, partial=trace["partial"],
                                exploration_termination=trace["termination"])
            else:
                save(path, {"trajectory_id": trajectory_id, "generation_id": j, "status": trace["termination"],
                            "prediction": None, "raw_response": None, "error": trace.get("termination_detail"), "calls": [],
                            "exploration_termination": trace["termination"], "final_validity": "not_attempted",
                            "final_provider_status": None}, immutable=True)
            if config["live"]:
                store.release_final_slot(sample_operation)
                if enabled(config):
                    for a in (1, 2):
                        store.release_final_slot(f"{sample_operation}.a{a}")

    schedule(run_trajectory, range(1, config["trajectories"] + 1), config["concurrency"])
