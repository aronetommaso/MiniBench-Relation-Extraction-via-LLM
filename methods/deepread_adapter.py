"""Run the pinned DeepRead agent with local retrieval and contiguous section reading."""

import builtins
from copy import deepcopy
from time import perf_counter
from dataclasses import dataclass
from functools import cache
from importlib.util import module_from_spec, resolve_name, spec_from_file_location
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import FunctionType

from embeddings import EmbeddingError, Embeddings
from llm import API_URLS
from prompts import PROMPT_VERSION, SYSTEM_INSTRUCTIONS, task_instructions


DEEPREAD_ROOT = Path(__file__).resolve().parents[1] / "external" / "DeepRead"
DEEPREAD_REVISION = "25360c9f109cdcd29785bbef7e6a36963b50b374"
DEEPREAD_PROMPT_VERSION = f"deepread-bm25-v2/{PROMPT_VERSION}"
RETRIEVAL_MODES = ("bm25", "vector", "hybrid")
READ_SECTION_GUIDANCE = (
    "Pass exactly one doc_id and one node_id from the directory or search results to read_section. "
    "Use a separate structured tool call for each node. After a lookup error, use an ID from the returned list."
)
AGENT_SETTINGS = {
    "neighbor_window": (0, 0),
    "enable_multimodal": False,
    "enable_semantic": False,
    "disable_regex": True,
    "disable_read": False,
    "tool_fallback": False,
    "enable_reasoning": False,
}
UPSTREAM_MODULES = (
    "agent.runner", "agent.llm", "index.embedding", "index.markdown_parser", "prompt.system",
    "tool.bm25_search", "tool.fallback", "tool.hybrid_search", "tool.read_section",
    "tool.regex_search", "tool.retrieval", "tool.schema", "tool.semantic_retrieval",
    "tool.utils", "tool.vector_search",
)
UPSTREAM_PACKAGES = {"agent", "index", "prompt", "tool"}


@dataclass(frozen=True)
class RetrievalConfig:
    mode: str = "bm25"
    top_k: int = 2
    embeddings: Embeddings | None = None

    @property
    def tool(self):
        return f"{self.mode}_search"

    @property
    def prompt_version(self):
        if self.mode == "bm25":
            return DEEPREAD_PROMPT_VERSION
        return f"deepread-{self.mode}-v1/{PROMPT_VERSION}"

    def agent_settings(self):
        settings = {
            **AGENT_SETTINGS, f"{self.mode}_topk": self.top_k,
            "enable_vector": self.mode == "vector", "enable_hybrid": self.mode == "hybrid",
            "disable_bm25": self.mode != "bm25",
        }
        if self.mode == "hybrid":
            settings.update(hybrid_bm25_weight=0.5, hybrid_vector_weight=0.5,
                            hybrid_topk_bm25=30, hybrid_topk_vec=30)
        return settings


@cache
def load_upstream():
    paths = {name: Path(*name.split(".")).with_suffix(".py") for name in UPSTREAM_MODULES}
    git = ["git", "-C", str(DEEPREAD_ROOT)]
    try:
        revision = subprocess.run(
            [*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Cannot read the DeepRead revision. Initialize external/DeepRead and check Git.") from error
    if revision != DEEPREAD_REVISION:
        raise RuntimeError(f"Expected DeepRead revision {DEEPREAD_REVISION}, found {revision}")
    diff = subprocess.run(
        [*git, "diff", "--quiet", DEEPREAD_REVISION, "--", *(p.as_posix() for p in paths.values())],
        check=False, capture_output=True,
    )
    if diff.returncode:
        raise RuntimeError("The required DeepRead files differ from the pinned revision")

    modules = {}

    def local_import(target, globals=None, locals=None, fromlist=(), level=0):
        absolute = resolve_name("." * level + target, globals["__package__"]) if level else target
        if absolute.split(".")[0] in UPSTREAM_PACKAGES:
            if not fromlist or absolute not in paths:
                raise ImportError(f"Unexpected internal DeepRead import: {absolute}")
            return load(absolute)
        return builtins.__import__(target, globals, locals, fromlist, level)

    def load(name):
        if name in modules:
            return modules[name]
        path = (DEEPREAD_ROOT / paths[name]).resolve()
        if not path.is_relative_to(DEEPREAD_ROOT):
            raise RuntimeError(f"DeepRead source is outside the pinned submodule: {name}")
        spec = spec_from_file_location(name, path)
        module = module_from_spec(spec)
        module.__dict__["__builtins__"] = {**vars(builtins), "__import__": local_import}
        # Read the pinned source without registering packages or writing submodule bytecode.
        exec(compile(spec.loader.get_source(name), str(path), "exec", dont_inherit=True), module.__dict__)
        modules[name] = module
        return module

    for name in UPSTREAM_MODULES:
        load(name)
    # Use DeepRead's local whitespace fallback for directory token estimates.
    modules["tool.utils"].tiktoken = None
    return modules


def _with_globals(function, **overrides):
    # Rebind just the adapter hooks in a private namespace for this execution.
    bound = FunctionType(function.__code__, {**function.__globals__, **overrides},
                         function.__name__, function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound


def build_index(task, documents):
    modules = load_upstream()
    sources = {str(i): document["name"] for i, document in enumerate(documents, 1)}
    if task["dataset"] == "docred":
        document, = documents
        nodes = [{
            "doc_id": "1", "id": "1", "title": document["name"],
            "paragraphs": document["text"].splitlines(), "children": [],
        }]
    else:
        parser = modules["index.markdown_parser"]
        detect_image = parser._extract_image

        def keep_image_line_as_text(line, md_dir):
            return line if detect_image(line, md_dir) is not None else None

        parse = _with_globals(parser.parse_markdown_to_corpus, _extract_image=keep_image_line_as_text)
        nodes = []
        with TemporaryDirectory(prefix="minibench-deepread-") as directory:
            for doc_id, document in zip(sources, documents):
                path = Path(directory) / f"{doc_id}.md"
                path.write_bytes(document["text"].encode("utf-8"))
                corpus = parse(str(path))
                if not corpus["nodes"]:
                    raise ValueError(f"Empty DeepRead corpus for {document['name']}")
                nodes.extend(dict(node, doc_id=doc_id) for node in corpus["nodes"])

    index = modules["tool.retrieval"].DocIndex(nodes, neighbor_window=AGENT_SETTINGS["neighbor_window"])
    return index, sources


class _AgentStop(BaseException):
    """Leave the upstream loop, which otherwise catches transport exceptions."""

    def __init__(self, status, error):
        self.status = status
        self.error = error


def _validate_tool_calls(calls, tools):
    seen = set()
    if not isinstance(calls, list):
        raise _AgentStop("invalid_tool_call", {"message": "Expected a list of structured tool calls."})
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict) or call.get("type") != "function":
            raise _AgentStop("invalid_tool_call", {"message": "Expected a structured function call."})
        name = function.get("name")
        if not isinstance(name, str) or name not in tools:
            raise _AgentStop("unexpected_tool", {"message": f"DeepRead tool is not enabled: {name!r}"})
        identifier = call.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise _AgentStop("invalid_tool_call", {"message": "Expected distinct, nonempty tool call IDs."})
        seen.add(identifier)


def _scripted_turn(index, answer, messages, search_tool):
    round_index = sum(message["role"] == "assistant" for message in messages)
    calls = []
    if round_index == 0:
        first_paragraphs = {}
        for paragraph in index.par_docs:
            if paragraph["tokens"]:
                first_paragraphs.setdefault(paragraph["doc_id"], paragraph)
        if set(first_paragraphs) != set(index.nodes_by_doc):
            raise _AgentStop("input_error", {"message": "No searchable text in a source document."})
        calls = [
            (search_tool, {"query": " ".join(paragraph["tokens"][:4]), "scope": "doc", "doc_id": doc_id})
            for doc_id, paragraph in first_paragraphs.items()
        ]
    elif round_index == 1:
        for message in messages:
            if message["role"] != "tool":
                continue
            result = json.loads(message["content"])
            hits = result.get("results")
            if not hits:
                raise _AgentStop("extraction_error", {"message": f"Scripted {search_tool} returned no hits."})
            reference = hits[0]["ref"]
            start = reference["paragraph_indexes"][0]
            calls.append(("read_section", {
                "doc_id": reference["doc_id"], "node_id": reference["node_id"],
                "start_paragraph": start, "end_paragraph": start + 2,
            }))

    if not calls:
        return {"choices": [{"message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}]}
    tool_calls = [
        {
            "id": f"dry-{round_index + 1}-{index}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
        }
        for index, (name, arguments) in enumerate(calls, 1)
    ]
    return {"choices": [{
        "message": {"role": "assistant", "content": None, "tool_calls": tool_calls},
        "finish_reason": "tool_calls",
    }]}


def _prepare_vector_index(index, config):
    modules = load_upstream()
    module = modules["index.embedding"]
    embeddings = config.embeddings
    if embeddings is None:
        raise EmbeddingError("embedding_input_error", "Configure an embedding client for Vector or Hybrid.")

    def build(corpus, directory, transport):
        build_embeddings = _with_globals(module.build_embeddings, http_embed=transport)
        return build_embeddings(
            corpus, output_dir=directory, basename="document", embedding_model=embeddings.settings.model,
            embedding_batch_size=embeddings.settings.batch_size, embed_base_url=API_URLS["openai"], embed_api_key=None,
        )["vector_store"]

    try:
        embeddings.prepare_index(index, module.extract_embedding_inputs, build, DEEPREAD_REVISION)
    except OSError as error:
        raise EmbeddingError("embedding_cache_error", str(error)) from error

    bind_vector_search(index, config)


def bind_vector_search(index, config):
    """Attach query transport to an index whose document vectors are already prepared."""
    modules = load_upstream()
    embeddings = config.embeddings

    def query_embeddings(*, inputs, **_):
        try:
            return embeddings.embed(inputs, phase="query")
        except EmbeddingError as error:
            raise _AgentStop(error.status, error.details) from error

    vector_search = _with_globals(modules["tool.vector_search"].vector_search, http_embeddings=query_embeddings)

    def require_result(result):
        if not result["ok"]:
            raise _AgentStop("retrieval_error", {"message": result["error"]})
        return result

    def vector(**options):
        return require_result(vector_search(index, **options))

    index.vector_search = vector
    if config.mode == "hybrid":
        bm25 = index.bm25_search

        def hybrid_bm25(**options):
            return require_result(bm25(**options))

        index.bm25_search = hybrid_bm25


def extract(task, documents, llm, *, max_elementary_actions=None):
    """Execute the original agent loop and return the provider's final or partial text."""
    observer = llm.observer
    indexed_at = perf_counter()
    index, sources = build_index(task, documents)
    config = llm.method_config or RetrievalConfig()
    settings = config.agent_settings()
    allowed_tools = {config.tool, "read_section"}
    events = []
    trace = {
        "configuration": {**settings, "retrieval": config.mode, "retrieval_top_k": config.top_k,
                          "max_rounds": llm.max_rounds},
        "upstream_agent": "agent.runner.run_agent",
        "upstream_search": f"tool.{config.tool}.{config.tool}",
        "prompt_version": config.prompt_version,
        "source_documents": sources,
        "directory": index.overview(),
        "events": events,
        "executed_rounds": 0,
        "termination_reason": None,
    }
    llm.method_trace = trace
    if observer is not None:
        observer.emit("document_index", {"sources": sources, "directory": trace["directory"],
                      "nodes": [{"doc_id": doc_id, "node_id": node_id, "paragraph_count": len(node.get("paragraphs", []))}
                                for doc_id, nodes in index.nodes_by_doc.items() for node_id, node in nodes.items()]},
                      phase="index", status="completed", duration=perf_counter() - indexed_at)
    original_read_section = index.read_section

    def read_section(doc_id, node_id, start_paragraph, end_paragraph, include_images=True):
        result = original_read_section(doc_id, node_id, start_paragraph, end_paragraph, include_images)
        if not result["ok"]:
            valid_nodes = index.nodes_by_doc.get(str(doc_id))
            result["hint"] = READ_SECTION_GUIDANCE
            if valid_nodes:
                result["valid_node_ids"] = list(valid_nodes)
            else:
                result["valid_doc_ids"] = list(index.nodes_by_doc)
        return result

    index.read_section = read_section

    class Logger:
        round = 0
        tool_started = None

        def log(self, event, **payload):
            self.round = payload.get("round", self.round)
            events.append({"event": event, "round": self.round, **deepcopy(payload)})
            if observer is None:
                return
            parent = observer.parents.get(("round", self.round))
            if event == "tool_call":
                self.tool_started = perf_counter()
                observer.active_tool = observer.emit("retrieval_request", events[-1], phase="retrieval", status="started", parent=parent)
            elif event == "tool_result":
                kind = "document_read" if payload.get("tool") == "read_section" else "retrieval_result"
                observer.emit(kind, events[-1], phase="retrieval", status="completed" if payload.get("ok") else "failed",
                              parent=observer.active_tool, duration=None if self.tool_started is None else perf_counter() - self.tool_started)
                observer.active_tool = None
            elif event not in {"llm_request", "llm_response"}:
                observer.emit("final_submission" if event == "final_answer" else "deepread_event", events[-1], phase="deepread", parent=parent)

    logger = Logger()
    original_prompt = load_upstream()["prompt.system"].build_system_prompt
    actions_dispatched = 0

    def build_system_prompt(doc_index, tool_names, enable_reasoning):
        structure = original_prompt(doc_index, tool_names, enable_reasoning=enable_reasoning)
        names = "\n".join(f"- {doc_id}: {name}" for doc_id, name in sources.items())
        return (
            f"{structure}\n\n## Source documents\n{names}\n\n{READ_SECTION_GUIDANCE}\n\n"
            f"{SYSTEM_INSTRUCTIONS}\nReturn the final JSON without Markdown formatting."
        )

    def transport(*, payload, **_):
        nonlocal actions_dispatched
        tools = payload["tools"]
        if {tool["function"]["name"] for tool in tools} != allowed_tools:
            raise _AgentStop("unexpected_tool", {"message": "DeepRead advertised an unexpected tool schema."})
        simulate = None
        if llm.simulated_response is not None:
            def simulate(messages):
                return _scripted_turn(index, llm.simulated_response, messages, config.tool)

        try:
            response = llm.chat(payload["messages"], tools, simulate=simulate)
        except Exception as error:
            raise _AgentStop("provider_error", {
                "type": type(error).__name__, "message": "DeepRead chat transport failed.",
            }) from error
        call = llm.calls[-1]
        if response is None:
            raise _AgentStop(call["status"], call["error"])
        calls = response["choices"][0]["message"].get("tool_calls") or []
        _validate_tool_calls(calls, allowed_tools)
        if max_elementary_actions is not None and actions_dispatched + len(calls) > max_elementary_actions:
            logger.log("block_rejected", planned=len(calls), remaining=max_elementary_actions - actions_dispatched)
            raise _AgentStop("action_budget", {"message": "Tool block exceeds the remaining elementary action budget."})
        actions_dispatched += len(calls)
        return response

    run = _with_globals(
        load_upstream()["agent.runner"].run_agent, http_chat_completions=transport,
        build_system_prompt=build_system_prompt,
    )
    try:
        if config.mode != "bm25":
            embedded_at = perf_counter()
            _prepare_vector_index(index, config)
            if observer is not None:
                observer.emit("embedding_index", phase="index", status="completed", duration=perf_counter() - embedded_at)
            # Only the local hooks handle authentication. A sentinel prevents
            # upstream from consulting its separate embedding environment.
            settings.update(embedding_model=config.embeddings.settings.model, embed_api_key="local-transport",
                            embed_base_url=API_URLS["openai"])
        run(
            model=llm.model, base_url=API_URLS[llm.provider], doc_index=index, user_question=task_instructions(task),
            logger=logger, max_rounds=llm.max_rounds, **settings,
        )
    except EmbeddingError as error:
        trace.update(termination_reason=error.status, error=error.details)
        logger.log("agent_stopped", reason=error.status, error=error.details)
    except _AgentStop as error:
        trace.update(termination_reason=error.status, error=error.error)
        if llm.calls and "status" not in llm.calls[-1]:
            llm.calls[-1].update(status=error.status, error=error.error)
        logger.log("agent_stopped", reason=error.status, error=error.error)
    else:
        trace["termination_reason"] = events[-1]["event"]
        if trace["termination_reason"] == "max_rounds_reached":
            trace["error"] = {"message": "DeepRead exhausted its rounds without a final answer."}

    trace["executed_rounds"] = sum(event["event"] == "llm_request" for event in events)
    if config.embeddings is not None:
        trace["embeddings"] = config.embeddings.summary()
    return llm.calls[-1].get("raw_response") if llm.calls else None
