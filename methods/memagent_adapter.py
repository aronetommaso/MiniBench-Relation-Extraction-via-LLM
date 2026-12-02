"""Adapt the pinned MemAgent quickstart to bounded, stateless extraction."""

import ast
from dataclasses import dataclass
import json
from pathlib import Path
from string import Formatter
import subprocess

from llm import measure_request
from prompts import PROMPT_VERSION, SOURCE_INSTRUCTIONS, SYSTEM_INSTRUCTIONS, document_blocks, task_instructions
from tokenization import REFERENCE_ENCODING, VOCABULARY_FILE, TokenizerError, load_tokenizer


ROOT = Path(__file__).resolve().parents[1]
MEMAGENT_ROOT = ROOT / "external" / "MemAgent"
MEMAGENT_REVISION = "ef4219b23499a069cb00e5daff4c426d4c600851"
MEMAGENT_PROMPT_VERSION = f"memagent-prompt-only-v1/{PROMPT_VERSION}"
DEFAULT_CHUNK_SIZE = 5_000
DEFAULT_MEMORY_SIZE = 1_024
DEFAULT_MAX_MEMORY_OUTPUT_TOKENS = 4_096
DEFAULT_MAX_ROUNDS = 32
BOXED_REQUIREMENT = r" and put the answer in \boxed{{}}"
# Maximum JSON-escaped byte length of a token in the pinned cl100k_base vocabulary.
MAX_TOKEN_JSON_BYTES = 128


@dataclass(frozen=True)
class MemAgentConfig:
    chunk_size: int = DEFAULT_CHUNK_SIZE
    memory_size: int = DEFAULT_MEMORY_SIZE
    max_memory_output_tokens: int = DEFAULT_MAX_MEMORY_OUTPUT_TOKENS
    tokenizer_path: Path = ROOT / "cache" / "tokenizers" / VOCABULARY_FILE


@dataclass(frozen=True)
class Quickstart:
    update: str
    final: str
    no_memory: str
    chunk_size: int
    max_new: int


def load_upstream():
    """Verify and extract literal definitions without importing the quickstart."""
    path = MEMAGENT_ROOT / "quickstart.py"
    git = ["git", "-C", str(MEMAGENT_ROOT)]
    try:
        revision = subprocess.check_output([*git, "rev-parse", "HEAD"], stderr=subprocess.PIPE).decode().strip()
        if revision != MEMAGENT_REVISION:
            raise RuntimeError(f"Expected MemAgent revision {MEMAGENT_REVISION}, found {revision}.")
        pinned = subprocess.check_output([*git, "show", f"{MEMAGENT_REVISION}:quickstart.py"], stderr=subprocess.PIPE)
        current = path.read_bytes()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Cannot read the pinned MemAgent quickstart. Initialize external/MemAgent.") from error
    if current.replace(b"\r\n", b"\n") != pinned.replace(b"\r\n", b"\n"):
        raise RuntimeError("The MemAgent quickstart differs from the pinned revision.")

    required = {"TEMPLATE": str, "TEMPLATE_FINAL": str, "NO_MEMORY": str,
                "RECURRENT_CHUNK_SIZE": int, "RECURRENT_MAX_NEW": int}
    values = {}
    try:
        for node in ast.parse(pinned, filename=str(path)).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in required:
                    value = ast.literal_eval(node.value)
                    if name in values or type(value) is not required[name] or not value or (
                        type(value) is int and value < 1
                    ):
                        raise ValueError(f"Invalid literal {name}")
                    values[name] = value
        for name, expected in [("TEMPLATE", ["chunk", "memory", "prompt"]), ("TEMPLATE_FINAL", ["memory", "prompt"])]:
            fields = [(field, spec, conv) for _, field, spec, conv in Formatter().parse(values[name]) if field is not None]
            if sorted(field for field, _, _ in fields) != expected or any(spec or conv for _, spec, conv in fields):
                raise ValueError(f"Unexpected placeholders in {name}")
        if values["TEMPLATE_FINAL"].count(BOXED_REQUIREMENT) != 1:
            raise ValueError("Expected the original boxed-answer requirement")
        return Quickstart(values["TEMPLATE"], values["TEMPLATE_FINAL"], values["NO_MEMORY"],
                          values["RECURRENT_CHUNK_SIZE"], values["RECURRENT_MAX_NEW"])
    except (KeyError, SyntaxError, TypeError, ValueError) as error:
        raise RuntimeError(f"Invalid literal definitions in the pinned MemAgent quickstart: {error}") from error


@dataclass(frozen=True)
class Chunk:
    text: str
    byte_start: int
    byte_end: int
    token_start: int
    token_end: int
    reference_tokens: int
    source_refs: tuple[str, ...]


def serialize_context(documents):
    blocks, sources = [], []
    byte_start = 0
    for document, (ref, block) in zip(documents, document_blocks(documents), strict=True):
        byte_end = byte_start + len(block.encode("utf-8"))
        sources.append({
            "source_ref": ref, "source_name": document["name"], "source_type": document["type"],
            "byte_start": byte_start, "byte_end": byte_end,
        })
        blocks.append(block)
        byte_start = byte_end + 2
    return "\n\n".join(blocks), sources


def chunk_context(context, sources, tokenizer, chunk_size):
    """Split the serialized context into consecutive, independently decodable chunks."""
    if chunk_size < 1 or not context:
        raise ValueError("MemAgent requires a nonempty context and a positive chunk size.")
    data = context.encode("utf-8")
    offsets = [0]
    for token in tokenizer.encode_ordinary(context):
        offsets.append(offsets[-1] + len(tokenizer.decode_single_token_bytes(token)))

    chunks = []
    start = 0
    while start < len(offsets) - 1:
        stop = min(start + chunk_size, len(offsets) - 1)
        byte_start = offsets[start]
        while stop > start:
            byte_end = offsets[stop]
            if byte_end == len(data) or data[byte_end] & 0xC0 != 0x80:
                text = data[byte_start:byte_end].decode("utf-8")
                count = len(tokenizer.encode_ordinary(text))
                if count <= chunk_size:
                    break
            stop -= 1
        else:
            raise ValueError(f"Chunk size {chunk_size} cannot preserve a UTF-8 boundary at byte {byte_start}.")
        refs = tuple(s["source_ref"] for s in sources if s["byte_start"] < byte_end and s["byte_end"] > byte_start)
        chunks.append(Chunk(text, byte_start, byte_end, start, stop, count, refs))
        start = stop

    if "".join(chunk.text for chunk in chunks) != context:
        raise ValueError("MemAgent chunks do not reconstruct the source context.")
    return chunks


@dataclass(frozen=True)
class RunPlan:
    chunks: list[Chunk]
    updates: list[str]
    final_task: str
    trace: dict


def _update_messages(upstream, config, problem, chunk, memory):
    system = (
        f"{SOURCE_INSTRUCTIONS}\nUpdate the previous memory using the current section. Output only free-form "
        f"memory of at most {config.memory_size} tokens measured with cl100k_base. Preserve relevant details "
        "from earlier sections and retain incomplete evidence that may help later. Keep the source references, "
        "supporting sentence indices, entity and relation identifiers, names, values and units needed for the task. "
        "Do not present a final answer at this stage."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": upstream.update.format(prompt=problem, chunk=chunk.text, memory=memory)},
    ]


def _final_messages(upstream, task, memory):
    template = upstream.final.replace(BOXED_REQUIREMENT, "")
    return [
        {"role": "system", "content": SYSTEM_INSTRUCTIONS},
        {"role": "user", "content": template.format(prompt=task, memory=memory)},
    ]


def plan_instance(task, documents, llm, config, upstream, tokenizer):
    """Plan every request and bound its known input cost without generating text."""
    context, sources = serialize_context(documents)
    chunks = chunk_context(context, sources, tokenizer, config.chunk_size)
    update_task = task_instructions(task, include_output_contract=False)
    final_task = task_instructions(task)
    names = {source["source_ref"]: source["source_name"] for source in sources}
    problems = [
        update_task + "\n\nSources in this section\n" + json.dumps(
            [{"source_ref": ref, "source_name": names[ref]} for ref in chunk.source_refs], ensure_ascii=False,
        )
        for chunk in chunks
    ]

    requests = []
    for index, (chunk, problem) in enumerate(zip(chunks, problems, strict=True), 1):
        messages = _update_messages(upstream, config, problem, chunk, upstream.no_memory if index == 1 else "")
        requests.append(("memory_update", index, messages, config.max_memory_output_tokens, chunk.text))
    requests.append(("final_generation", None, _final_messages(upstream, final_task, ""), llm.max_output_tokens, ""))

    bounds = []
    for index, (phase, chunk_id, messages, output_limit, body) in enumerate(requests):
        byte_count, minimum = measure_request(llm.text_request(messages, output_limit))
        unknown_memory = config.memory_size * MAX_TOKEN_JSON_BYTES if index else 0
        source_bytes = len(json.dumps(body, ensure_ascii=False).encode("utf-8")) - 2
        bounds.append({
            "phase": phase, "chunk_id": chunk_id, "minimum_estimated_input_tokens": minimum,
            "upper_bound_estimated_input_tokens": (byte_count + unknown_memory + 3) // 4,
            "static_overhead_utf8_bytes": byte_count - source_bytes,
        })
    min_total = sum(item["minimum_estimated_input_tokens"] for item in bounds)
    max_total = sum(item["upper_bound_estimated_input_tokens"] for item in bounds)
    preflight = {
        "requests": bounds, "minimum_estimated_input_tokens": min_total,
        "upper_bound_estimated_input_tokens": max_total,
        "static_overhead_utf8_bytes": sum(item["static_overhead_utf8_bytes"] for item in bounds),
        "round_limit_exceeded": len(requests) > llm.max_rounds,
        "known_request_limit_exceeded": any(item["minimum_estimated_input_tokens"] > llm.max_input_tokens for item in bounds),
        "known_total_limit_exceeded": min_total > llm.max_total_input_tokens,
        "potential_request_limit_exceeded": any(
            item["upper_bound_estimated_input_tokens"] > llm.max_input_tokens for item in bounds
        ),
        "potential_total_limit_exceeded": max_total > llm.max_total_input_tokens,
    }
    trace = {
        "source_documents": sources,
        "serialized_document_tokens": chunks[-1].token_end,
        "task_instruction_tokens": len(tokenizer.encode_ordinary(final_task)),
        "memory_task_instruction_tokens": len(tokenizer.encode_ordinary(update_task)),
        "chunk_count": len(chunks), "planned_generation_calls": len(requests),
        "max_chunk_reference_tokens": max(chunk.reference_tokens for chunk in chunks),
        "chunks": [
            {"chunk_id": index, "source_refs": chunk.source_refs, "byte_start": chunk.byte_start,
             "byte_end": chunk.byte_end, "token_start": chunk.token_start, "token_end": chunk.token_end,
             "reference_tokens": chunk.reference_tokens, "status": "pending"}
            for index, chunk in enumerate(chunks, 1)
        ],
        "preflight": preflight,
    }
    return RunPlan(chunks, problems, final_task, trace)


def _stop(trace, status, error):
    trace.update(termination_reason=status, error=error)


def _scripted_memory(index, capacity, tokenizer):
    text = f"Synthetic memory for chunk {index}."
    return text if len(tokenizer.encode_ordinary(text)) <= capacity else str(index)


def extract(task, documents, llm):
    """Process every chunk with a single overwritten memory, then answer once."""
    config = llm.method_config or MemAgentConfig()
    trace = {
        "configuration": {
            "chunk_size": config.chunk_size, "memory_size": config.memory_size,
            "max_memory_output_tokens": config.max_memory_output_tokens, "max_output_tokens": llm.max_output_tokens,
            "tokenizer": REFERENCE_ENCODING, "overlap": 0, "memory_strategy": "overwrite",
            "max_rounds": llm.max_rounds, "max_input_tokens": llm.max_input_tokens,
            "max_total_input_tokens": llm.max_total_input_tokens,
        },
        "prompt_version": MEMAGENT_PROMPT_VERSION,
        "processed_chunks": 0, "memory_updates": [], "final_memory": None, "final_generation": None,
        "termination_reason": None, "simulated": llm.simulated_response is not None,
    }
    llm.method_trace = trace
    try:
        upstream = load_upstream()
        trace["upstream"] = {"revision": MEMAGENT_REVISION, "chunk_size": upstream.chunk_size,
                             "max_new_tokens": upstream.max_new}
        tokenizer = load_tokenizer(config.tokenizer_path)
        plan = plan_instance(task, documents, llm, config, upstream, tokenizer)
    except TokenizerError as error:
        _stop(trace, "tokenizer_error", {"message": str(error)})
        return None
    except RuntimeError as error:
        _stop(trace, "upstream_error", {"message": str(error)})
        return None
    except ValueError as error:
        _stop(trace, "input_error", {"message": str(error)})
        return None

    trace.update(plan.trace)
    if llm.observer is not None:
        llm.observer.emit("memory_plan", {"serialized_context": "".join(chunk.text for chunk in plan.chunks), **plan.trace},
                          phase="memory_update", status="prepared")
    preflight = trace["preflight"]
    for flag, status, message in [
        ("round_limit_exceeded", "max_rounds_reached",
         f"MemAgent requires {trace['planned_generation_calls']} rounds, limit is {llm.max_rounds}."),
        ("known_request_limit_exceeded", "input_too_large",
         "A planned MemAgent request exceeds the estimated input limit before adding generated memory."),
        ("known_total_limit_exceeded", "total_input_budget_exceeded",
         "The known MemAgent requests exceed the estimated cumulative input limit."),
    ]:
        if preflight[flag]:
            _stop(trace, status, {"message": message})
            return None

    memory = upstream.no_memory
    for index, (chunk, problem, chunk_trace) in enumerate(zip(plan.chunks, plan.updates, trace["chunks"], strict=True), 1):
        messages = _update_messages(upstream, config, problem, chunk, memory)
        simulated = _scripted_memory(index, config.memory_size, tokenizer) if trace["simulated"] else None
        updated = llm.generate(messages, max_output_tokens=config.max_memory_output_tokens,
                               phase="memory_update", simulate=simulated)
        call = llm.calls[-1]
        status, error = call["status"], call["error"]
        raw = call.get("raw_response")
        count = len(tokenizer.encode_ordinary(raw)) if isinstance(raw, str) else None
        if status == "completed":
            if not updated or not updated.strip():
                status, error = "empty_memory", {"message": "MemAgent returned an empty memory."}
            elif count > config.memory_size:
                status, error = "memory_limit_exceeded", {
                    "message": f"Visible memory has {count} tokens, limit is {config.memory_size}.",
                    "reference_tokens": count, "memory_size": config.memory_size,
                }
        trace["memory_updates"].append({
            "round": call["round"], "chunk_id": index, "call_index": len(llm.calls) - 1,
            "memory_before": memory, "raw_memory": raw, "accepted_memory": updated if status == "completed" else None,
            "reference_tokens": count, "status": status, "error": error,
        })
        chunk_trace["status"] = status
        if llm.observer is not None:
            call_id = call.get("observation_id")
            llm.observer.emit("memory_update", {**trace["memory_updates"][-1], "chunk": chunk_trace,
                              "memory_capacity": config.memory_size}, phase="memory_update", status=status,
                              call_id=call_id, parent=llm.observer.parents.get(call_id), sources=chunk.source_refs)
        if status != "completed":
            _stop(trace, status, error)
            return None
        memory = updated
        trace["processed_chunks"] += 1
        trace["final_memory"] = memory

    result = llm.generate(_final_messages(upstream, plan.final_task, memory), max_output_tokens=llm.max_output_tokens,
                          phase="final_generation", simulate=llm.simulated_response)
    call = llm.calls[-1]
    trace["final_generation"] = {
        "round": call["round"], "call_index": len(llm.calls) - 1, "status": call["status"], "error": call["error"],
        "raw_response": call.get("raw_response"),
    }
    if llm.observer is not None:
        call_id = call.get("observation_id")
        llm.observer.emit("memory_final", {**trace["final_generation"], "final_memory": memory}, phase="final_generation",
                          status=call["status"], call_id=call_id, parent=llm.observer.parents.get(call_id))
    if call["status"] == "completed":
        trace["termination_reason"] = "final_answer"
        return result
    _stop(trace, call["status"], call["error"])
    return call.get("raw_response")
