"""Run one extraction method against the local DocRED and AOE samples."""

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

from embeddings import EMBEDDING_MODELS, MAX_BATCH_ITEMS, Embeddings, EmbeddingSettings
from llm import (
    CHAT_INPUT_ESTIMATOR, DEFAULT_GEMINI_MODEL, DEFAULT_MAX_INPUT_TOKENS, DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_MAX_ROUNDS, DEFAULT_MAX_TOTAL_INPUT_TOKENS, DEFAULT_OPENAI_MODEL, INPUT_ESTIMATOR,
    LLM, aggregate_usage, embedding_key, live_settings,
)
from methods import deepread_adapter, memagent_adapter, rlm_adapter, vcl_adapter
from methods.rlm_runtime.client import DEFAULT_MAX_ROUNDS as RLM_MAX_ROUNDS
from prompts import DOCRED_QUERY, OUTPUT_KEYS, validate_prediction
from tokenization import VOCABULARY_FILE


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CACHE = ROOT / "cache"
DATASETS = {"docred": ("relation_extraction", "id"), "aoe": ("table_extraction", "record_id")}
MENTION_FIELDS = ("name", "pos", "sent_id", "type")
METHODS = {
    "vcl": (vcl_adapter.extract, vcl_adapter.VCL_REVISION, vcl_adapter.VCL_PROMPT_VERSION),
    "deepread": (deepread_adapter.extract, deepread_adapter.DEEPREAD_REVISION, deepread_adapter.DEEPREAD_PROMPT_VERSION),
    "memagent": (memagent_adapter.extract, memagent_adapter.MEMAGENT_REVISION, memagent_adapter.MEMAGENT_PROMPT_VERSION),
    "rlm": (rlm_adapter.extract, rlm_adapter.REVISION, rlm_adapter.RLM_PROMPT_VERSION),
}


def read_records(directory, split):
    with (directory / f"{split}.jsonl").open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def select_records(directory, id_key, instance, split, live):
    if split == "pilot":
        return [(split, record) for record in read_records(directory, split)]

    candidates = ("pilot",) if live else ("pilot", "test")
    for current_split in candidates:
        for record in read_records(directory, current_split):
            if record[id_key] == instance:
                return [(current_split, record)]
    if live:
        raise ValueError(f"Live runs require an explicit pilot ID. '{instance}' is not in the pilot split.")
    raise ValueError(f"Instance '{instance}' was not found in the pilot or test split.")


def prepare_input(dataset, record, directory):
    """Project only the allowed inference fields into the method interface."""
    if dataset == "docred":
        sentences = record["sents"]
        task = {
            "dataset": dataset,
            "query": DOCRED_QUERY,
            "sentence_count": len(sentences),
            "entities": [
                [{key: mention[key] for key in MENTION_FIELDS} for mention in cluster]
                for cluster in record["vertexSet"]
            ],
            "relations": json.loads((directory / "relations.json").read_bytes()),
        }
        text = "\n".join(f"[{index}] {' '.join(tokens)}" for index, tokens in enumerate(sentences))
        return task, [{"name": record["title"], "type": "text", "text": text}]

    task = {
        "dataset": dataset,
        "query": record["query"],
        "columns": [{key: column[key] for key in ("name", "about")} for column in record["table_schema"]["columns"]],
    }
    documents = []
    document_root = (directory / "documents").resolve()
    for reference in record["documents"]:
        path = (directory / reference["path"]).resolve()
        if not path.is_relative_to(document_root):
            raise ValueError("AOE document reference must resolve inside the dataset's documents directory.")
        documents.append({
            "name": PurePosixPath(reference["source_path"]).name,
            "type": "markdown",
            "text": path.read_bytes().decode("utf-8"),
        })
    return task, documents


def _unique_object(pairs):
    value = {}
    for key, element in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = element
    return value


def parse_prediction(task, raw):
    payload = raw
    if isinstance(raw, str):
        fenced = re.fullmatch(
            r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```",
            raw.strip(),
            re.IGNORECASE | re.DOTALL,
        )
        if fenced:
            payload = fenced[1]
    try:
        prediction = json.loads(payload, object_pairs_hook=_unique_object)
        # Python accepts non-finite numbers that are not valid JSON.
        json.dumps(prediction, allow_nan=False)
    except (ValueError, TypeError, RecursionError) as error:
        return "invalid_json", None, {"message": str(error)}
    try:
        validate_prediction(task, prediction)
    except ValueError as error:
        return "invalid_schema", None, {"message": str(error)}
    return "success", prediction, None


def run_instance(args, directory, id_key, split, record, model, api_key, embedding_api_key=None, *,
                 observer=None, embedding_cache_dir=None):
    started = perf_counter()
    extract, revision, prompt_version = METHODS[args.method]
    deepread = args.method == "deepread"
    memagent = args.method == "memagent"
    rlm = args.method == "rlm"
    multi_call = deepread or memagent or rlm
    simulated = None if args.live else json.dumps({OUTPUT_KEYS[args.dataset]: []})
    method_config = None
    embeddings = None
    if deepread:
        if args.embedding_settings is not None:
            embeddings = Embeddings(
                args.embedding_settings, api_key=embedding_api_key, simulated=not args.live,
                cache_dir=embedding_cache_dir if embedding_cache_dir is not None else CACHE / "embeddings",
                tokenizer_path=CACHE / "tokenizers" / VOCABULARY_FILE, observer=observer,
            )
        method_config = deepread_adapter.RetrievalConfig(args.retrieval, args.retrieval_top_k, embeddings)
        prompt_version = method_config.prompt_version
    elif memagent:
        method_config = memagent_adapter.MemAgentConfig(
            chunk_size=args.chunk_size, memory_size=args.memory_size,
            max_memory_output_tokens=args.max_memory_output_tokens, tokenizer_path=CACHE / "tokenizers" / VOCABULARY_FILE,
        )
    elif rlm:
        method_config = args.rlm_config
    llm = LLM(
        model=model,
        api_key=api_key,
        provider=args.provider,
        simulated_response=simulated,
        max_input_tokens=args.max_input_tokens,
        max_output_tokens=args.max_output_tokens,
        max_rounds=args.max_rounds,
        max_total_input_tokens=args.max_total_input_tokens,
        method_config=method_config, observer=observer,
    )
    raw = prediction = None
    error = None
    try:
        task, documents = prepare_input(args.dataset, record, directory)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        status, error = "input_error", {"message": str(exc)}
    else:
        if observer is not None:
            observer.emit("inference_input", {"task": task, "documents": documents}, status="prepared")
        try:
            raw = extract(task, documents, llm)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as exc:
            status, error = "extraction_error", {"message": str(exc)}
        else:
            if multi_call:
                status = llm.method_trace["termination_reason"]
                error = llm.method_trace.get("error")
                if status == "final_answer":
                    status = "completed" if args.live else "dry_run"
            elif len(llm.calls) != 1:
                status, error = "extraction_error", {"message": "Expected one VCL LLM invocation."}
            else:
                call = llm.calls[0]
                status, error = call["status"], call["error"]
            if status in {"completed", "dry_run"}:
                parsed_status, prediction, error = parse_prediction(task, raw)
                if parsed_status != "success" or status == "completed":
                    status = parsed_status

    call = llm.calls[-1] if llm.calls else {}
    result = {
        "instance_id": record[id_key],
        "dataset": args.dataset,
        "split": split,
        "method": args.method,
        "provider": args.provider,
        "model": model,
        "reported_model": call.get("reported_model"),
        "status": status,
        "prediction": prediction,
        "raw_response": raw,
        "usage": call.get("usage"),
        "llm_calls": len(llm.calls),
        "api_attempts": sum(entry["api_attempts"] for entry in llm.calls),
        "latency_seconds": perf_counter() - started,
        "error": error,
        "input_utf8_bytes": call.get("input_utf8_bytes"),
        "estimated_input_tokens": call.get("estimated_input_tokens"),
        "input_token_estimator": INPUT_ESTIMATOR,
        "would_exceed_input_limit": call.get("would_exceed_input_limit"),
        "max_input_tokens": args.max_input_tokens,
        "max_output_tokens": args.max_output_tokens,
        "method_revision": revision,
        "benchmark_revision": args.benchmark_revision,
        "benchmark_dirty": args.benchmark_dirty,
        "prompt_version": prompt_version,
        "calls": llm.calls,
    }
    if multi_call:
        result.update(
            reported_model=next(
                (turn["reported_model"] for turn in reversed(llm.calls)
                 if turn.get("reported_model") and (not rlm or turn.get("phase") == "rlm_root")), None
            ),
            usage=aggregate_usage(llm.calls),
            input_utf8_bytes=sum(turn["input_utf8_bytes"] for turn in llm.calls if turn.get("input_accepted")),
            estimated_input_tokens=llm.accepted_input_tokens,
            input_token_estimator=CHAT_INPUT_ESTIMATOR,
            would_exceed_input_limit=any(turn["would_exceed_input_limit"] for turn in llm.calls),
            max_total_input_tokens=args.max_total_input_tokens,
            max_rounds=args.max_rounds,
            method_trace=llm.method_trace,
        )
    if deepread:
        result.update(
            retrieval=method_config.mode,
            retrieval_top_k=method_config.top_k,
            embedding_api_attempts=0,
        )
        if embeddings is not None:
            info = llm.method_trace.get("embeddings") or embeddings.summary()
            result.update(
                embedding_provider=info["provider"], embedding_model=info["model"],
                embedding_api_attempts=info["api_attempts"], embedding_usage={"input_tokens": info["input_tokens"]},
            )
    elif memagent:
        result["variant"] = "without_rl"
        if llm.method_trace.get("preflight", {}).get("known_request_limit_exceeded"):
            result["would_exceed_input_limit"] = True
    elif rlm:
        sub_model = method_config.resolve(args.provider, model)
        result.update(
            variant="depth_1", sub_model=sub_model, model_policy="homogeneous" if sub_model == model else "heterogeneous",
        )
        if status == "input_too_large":
            result["would_exceed_input_limit"] = True
    else:
        result["vcl_revision"] = revision
    return result


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def benchmark_git_state():
    git = ["git", "-C", str(ROOT)]
    try:
        revision = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
        status = subprocess.run([*git, "status", "--porcelain"], check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return revision.stdout.strip(), bool(status.stdout.strip())


def benchmark_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=tuple(METHODS))
    parser.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--instance")
    selection.add_argument("--split", choices=["pilot"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Simulate the LLM call (default).")
    mode.add_argument("--live", action="store_true", help="Send one explicitly selected pilot to the provider.")
    parser.add_argument("--provider", choices=("gemini", "openai"), default="gemini")
    parser.add_argument("--model", help="Override the selected provider's model in live mode.")
    parser.add_argument("--max-input-tokens", type=positive_int, default=DEFAULT_MAX_INPUT_TOKENS)
    parser.add_argument("--max-output-tokens", type=positive_int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument("--max-rounds", type=positive_int,
                        help="Generation limit (defaults: DeepRead 10, MemAgent 32, RLM 30 total calls).")
    parser.add_argument(
        "--max-total-input-tokens", type=positive_int, default=DEFAULT_MAX_TOTAL_INPUT_TOKENS,
        help="Cumulative input-token estimate limit for DeepRead, MemAgent and RLM.",
    )
    defaults = EmbeddingSettings()
    parser.add_argument("--retrieval", choices=deepread_adapter.RETRIEVAL_MODES, help="DeepRead retrieval (default: bm25).")
    parser.add_argument("--retrieval-top-k", type=positive_int, help="DeepRead search hits (default: 2).")
    parser.add_argument("--embedding-model", choices=EMBEDDING_MODELS, help=f"Embedding model (default: {defaults.model}).")
    parser.add_argument("--embedding-batch-size", type=positive_int, help=f"Maximum inputs per batch (default: {defaults.batch_size}).")
    parser.add_argument("--max-embedding-input-tokens", type=positive_int,
                        help=f"Cumulative indexing and query tokens (default: {defaults.max_input_tokens}).")
    parser.add_argument("--max-embedding-api-attempts", type=positive_int,
                        help=f"Maximum indexing and query requests (default: {defaults.max_api_attempts}).")
    memory_defaults = memagent_adapter.MemAgentConfig()
    parser.add_argument("--chunk-size", type=positive_int, help=f"MemAgent chunk tokens (default: {memory_defaults.chunk_size}).")
    parser.add_argument("--memory-size", type=positive_int,
                        help=f"MemAgent visible memory tokens (default: {memory_defaults.memory_size}).")
    parser.add_argument("--max-memory-output-tokens", type=positive_int,
                        help=f"MemAgent update output budget (default: {memory_defaults.max_memory_output_tokens}).")
    rlm_defaults = rlm_adapter.RLMConfig()
    rlm_options = ("sub_model", "max_iterations", "max_subcalls", "max_subcall_output_tokens",
                   "request_timeout", "cell_timeout", "timeout")
    group = parser.add_argument_group("RLM options")
    group.add_argument("--rlm-sub-model", help="Leaf model from the selected provider (default: root model).")
    for field in rlm_options[1:]:
        group.add_argument(f"--rlm-{field.replace('_', '-')}", type=positive_int,
                           help=f"RLM {field.replace('_', ' ')} (default: {getattr(rlm_defaults, field)}).")
    return parser


def resolve_options(args):
    """Resolve method defaults for either entry point without reading credentials."""
    defaults = EmbeddingSettings()
    memory_defaults = memagent_adapter.MemAgentConfig()
    rlm_options = ("sub_model", "max_iterations", "max_subcalls", "max_subcall_output_tokens",
                   "request_timeout", "cell_timeout", "timeout")
    memagent = args.method == "memagent"
    rlm = args.method == "rlm"
    if not memagent and any((args.chunk_size, args.memory_size, args.max_memory_output_tokens)):
        raise ValueError("Chunk and memory options require --method memagent.")
    if not rlm and any(getattr(args, f"rlm_{field}") is not None for field in rlm_options):
        raise ValueError("RLM options require --method rlm.")
    if rlm:
        args.rlm_config = rlm_adapter.RLMConfig(**{
            field: value for field in rlm_options if (value := getattr(args, f"rlm_{field}")) is not None
        })
    round_defaults = {"memagent": memagent_adapter.DEFAULT_MAX_ROUNDS, "rlm": RLM_MAX_ROUNDS}
    args.max_rounds = args.max_rounds or round_defaults.get(args.method, DEFAULT_MAX_ROUNDS)
    args.chunk_size = args.chunk_size or memory_defaults.chunk_size
    args.memory_size = args.memory_size or memory_defaults.memory_size
    args.max_memory_output_tokens = args.max_memory_output_tokens or memory_defaults.max_memory_output_tokens
    embedding_options = (args.embedding_model, args.embedding_batch_size,
                         args.max_embedding_input_tokens, args.max_embedding_api_attempts)
    if args.method != "deepread" and any((args.retrieval, args.retrieval_top_k, *embedding_options)):
        raise ValueError("Retrieval and embedding options require --method deepread.")
    args.retrieval = args.retrieval or "bm25"
    args.retrieval_top_k = args.retrieval_top_k or 2
    args.embedding_settings = None
    if args.retrieval == "bm25":
        if any(embedding_options):
            raise ValueError("Embedding options require --retrieval vector or hybrid.")
    else:
        if args.embedding_batch_size is not None and args.embedding_batch_size > MAX_BATCH_ITEMS:
            raise ValueError(f"--embedding-batch-size must be at most {MAX_BATCH_ITEMS}.")
        args.embedding_settings = EmbeddingSettings(
            model=args.embedding_model or defaults.model,
            batch_size=args.embedding_batch_size or defaults.batch_size,
            max_input_tokens=args.max_embedding_input_tokens or defaults.max_input_tokens,
            max_api_attempts=args.max_embedding_api_attempts or defaults.max_api_attempts,
        )
    return args


def main(argv=None):
    parser = benchmark_parser()
    args = parser.parse_args(argv)
    if args.live and not args.instance:
        parser.error("--live requires one explicit pilot --instance.")
    try:
        resolve_options(args)
    except ValueError as exc:
        parser.error(str(exc))
    directory, id_key = DATASETS[args.dataset]
    directory = DATA / directory
    embedding_api_key = None
    try:
        records = select_records(directory, id_key, args.instance, args.split, args.live)
        if args.live:
            model, api_key = live_settings(ROOT / ".env", args.model, args.provider)
            if args.embedding_settings is not None:
                embedding_api_key = api_key if args.provider == "openai" else embedding_key(ROOT / ".env")
        else:
            default_models = {"gemini": DEFAULT_GEMINI_MODEL, "openai": DEFAULT_OPENAI_MODEL}
            model = args.model or (default_models[args.provider] if args.method != "vcl" else None)
            api_key = None
        if args.method == "rlm":
            args.rlm_config.resolve(args.provider, model)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    args.benchmark_revision, args.benchmark_dirty = benchmark_git_state()
    RESULTS.mkdir(parents=True, exist_ok=True)
    run_mode = "live" if args.live else "dry-run"
    ok = True
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", prefix=f"{args.dataset}-{args.method}-{run_mode}-",
        suffix=".jsonl", dir=RESULTS, delete=False,
    ) as stream:
        for split, record in records:
            result = run_instance(args, directory, id_key, split, record, model, api_key, embedding_api_key)
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            estimate = result["estimated_input_tokens"]
            size = f" | {estimate:,} estimated input tokens" if estimate is not None else ""
            if result["would_exceed_input_limit"]:
                size += " | above input limit"
            extra = f' | {result["embedding_api_attempts"]} embedding API attempts' if "embedding_model" in result else ""
            print(f'{result["instance_id"]} | {result["status"]}{size} | {result["api_attempts"]} API attempts{extra}')
            if result["error"]:
                print(json.dumps(result["error"], ensure_ascii=True), file=sys.stderr)
            ok &= result["status"] in {"dry_run", "success"}
    print(f"Results saved to {stream.name}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
