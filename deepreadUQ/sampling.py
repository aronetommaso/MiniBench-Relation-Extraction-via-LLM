"""Run an original DeepRead reference or nested exploration and replay jobs."""

from collections import Counter
from copy import copy
import json

from benchmark import CACHE, parse_prediction
from embeddings import EmbeddingError, EmbeddingSettings, Embeddings
from evaluation.common import strict_json
from experiments.accounting import CampaignStop
from experiments.persistence import save
from llm import LLM
from methods import deepread_adapter as adapter
from tokenization import VOCABULARY_FILE

from .artifacts import load
from .exploration import explore, generate_answer
from .features import Evidence
from .scheduler import schedule
from .table_graph import table_to_graph
from .uncertainty import analyze


def get_client(config, api_key, observer, *, method_config=None, final=False):
    return LLM(model=config["model"], api_key=api_key, provider=config["provider"], observer=observer,
               max_input_tokens=config["max_input_tokens"], max_output_tokens=config["max_output_tokens"],
               max_rounds=1 if final else config["max_policy_calls"],
               max_total_input_tokens=config["max_input_tokens"] if final else config["max_policy_input_tokens"],
               method_config=method_config)


def retrieval(config, api_key, observer):
    client = None
    if config["retriever"] != "bm25":
        client = Embeddings(EmbeddingSettings(model=config["embedding_model"], batch_size=config["embedding_batch_size"],
                            max_input_tokens=config["max_embedding_tokens"], max_api_attempts=config["max_embedding_attempts"]),
                            api_key=api_key, simulated=not config["live"], cache_dir=CACHE / "embeddings",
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


def save_sample(path, sample, schema_name, columns):
    if sample["prediction"] is not None:
        graph = table_to_graph(sample["prediction"], schema_name, columns)
        save(path.with_suffix(".graph.json"), graph, immutable=True)
    save(path, sample, immutable=True)
    return sample


def generate_sample(path, operation, store, config, api_key, task, schema_name, frozen, trajectory_id,
                    generation_id, *, partial=False, phase="final_generation"):
    if path.exists():
        return load(path)
    observer = store.observer(operation)
    client = get_client(config, api_key, observer, final=True)
    raw, prediction, error = None, None, None
    if operation in store.interrupted:
        status = store.interrupted[operation]
    else:
        simulated = None if config["live"] else synthetic_table(config["columns"], schema_name, trajectory_id, generation_id)
        try:
            raw = generate_answer(frozen, client, simulated=simulated, phase=phase)
        except CampaignStop as stop:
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
    return save_sample(path, sample, schema_name, config["columns"])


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
    return save_sample(path, sample, schema, config["columns"])


def build_sample_graphs(directory, trajectories, generations):
    groups, statuses, first_graph = [], Counter(), None
    for i in range(1, trajectories + 1):
        graphs = []
        for j in range(1, generations + 1):
            path = directory / "trajectories" / str(i) / f"sample-{j}.json"
            if not path.exists():
                statuses["unavailable"] += 1
                continue
            sample = load(path)
            statuses[sample["status"]] += 1
            if sample["prediction"] is not None:
                graph = load(path.with_suffix(".graph.json"))
                graphs.append(graph)
                if i == 1 and j == 1:
                    first_graph = graph
        groups.append(graphs)
    return groups, statuses, first_graph


def run_instance(task, documents, schema, config, store, directory, api_key, embedding_key):
    instance_id = directory.name
    config = {**config, "columns": [column["name"] for column in task["columns"]]}
    if config["condition"] == "DR-BASE":
        baseline(task, documents, schema, config, store, directory / "trajectories" / "1" / "sample-1.json",
                 f"{instance_id}.base", api_key, embedding_key)
        return

    if config["live"]:
        store.reserve_final_slots({f"{instance_id}.t{i}.g{j}" for i in range(1, config["trajectories"] + 1)
                                   for j in range(1, config["generations"] + 1)
                                   if not (directory / "trajectories" / str(i) / f"sample-{j}.json").exists()
                                   and f"{instance_id}.t{i}.g{j}" not in store.interrupted})

    index = sources = None
    index_operation = f"{instance_id}.index"
    indexed_path = directory / "index.json"
    index_error = None
    if any(not (directory / "trajectories" / str(i) / "trace.json").exists()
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

                def run_checkpoint(snapshot, triggers):
                    if len(checkpoints) >= config["max_checkpoints"]:
                        return None
                    number = len(checkpoints) + 1
                    root = location / "checkpoints" / str(number)
                    save(root / "state.json", strict_json(snapshot), immutable=True)
                    graphs = []
                    checkpoint_statuses = Counter()
                    for j in range(1, config["checkpoint_samples"] + 1):
                        path = root / f"sample-{j}.json"
                        sample = generate_sample(path, f"{operation}.c{number}.g{j}", store, config, api_key, task, schema,
                                                 snapshot, trajectory_id, j, phase="online_checkpoint")
                        checkpoint_statuses[sample["status"]] += 1
                        if sample["prediction"] is not None:
                            graphs.append(load(path.with_suffix(".graph.json")))
                    report = analyze([graphs], include_pairwise=False)
                    diagnostic = {"triggers": triggers, "status_counts": dict(checkpoint_statuses),
                                  "graph_entropy_bits": report["graph"]["u_tot"], "valid_samples": len(graphs),
                                  "cell_entropy_bits": [{"record_key": cell["record_key"], "column": cell["column"],
                                                         "entropy_bits": cell["u_tot"]} for cell in report["cells"]]}
                    save(root / "entropy.json", diagnostic, immutable=True)
                    checkpoints.append(diagnostic)
                    return diagnostic

                frozen, trace = explore(task, local_index, sources, client, final, config, evidence, trajectory_id,
                                        run_checkpoint, lambda row: observer.emit("trajectory_event", row, phase="exploration"))
                trace.update(checkpoints=checkpoints, calls=client.calls)
            if frozen is not None:
                save(location / "terminal_state.json", strict_json(frozen), immutable=True)
            trace.update(trajectory_id=trajectory_id, instance_id=instance_id, frozen=frozen is not None)
            save(trace_path, trace, immutable=True)

        for j in range(1, config["generations"] + 1):
            path = location / f"sample-{j}.json"
            if path.exists():
                continue
            sample_operation = f"{operation}.g{j}"
            if trace["frozen"]:
                generate_sample(path, sample_operation, store, config, api_key, task, schema,
                                (location / "terminal_state.json").read_bytes(), trajectory_id, j, partial=trace["partial"])
            else:
                save(path, {"trajectory_id": trajectory_id, "generation_id": j, "status": trace["termination"],
                            "prediction": None, "raw_response": None, "error": trace.get("termination_detail"), "calls": []}, immutable=True)
            if config["live"]:
                store.release_final_slot(sample_operation)

    schedule(run_trajectory, range(1, config["trajectories"] + 1), config["concurrency"])
