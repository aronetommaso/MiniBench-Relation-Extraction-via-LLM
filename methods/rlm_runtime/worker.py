"""Framed REPL worker. The host uses only the codec in this module."""

import io
from itertools import islice
import json
import sys
from contextlib import redirect_stderr, redirect_stdout


VERSION = 1
FRAME_BYTES = 1 << 20
ANSWER_BYTES = 256 << 10
FEEDBACK_CHARS = 8_000
VARIABLES = 128


class FrameError(ValueError):
    pass


def frame(message):
    try:
        body = json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (ValueError, TypeError, RecursionError) as error:
        raise FrameError("The message cannot be encoded as UTF-8 JSON.") from error
    if not 0 < len(body) <= FRAME_BYTES:
        raise FrameError(f"IPC body is {len(body)} bytes. Maximum is {FRAME_BYTES}.")
    return len(body).to_bytes(4, "big") + body


def _read_exact(stream, size):
    data = bytearray()
    while len(data) < size:
        chunk = stream.read(size - len(data))
        if not chunk:
            raise EOFError("IPC stream closed before the frame was complete.")
        data.extend(chunk)
    return data


def write_packet(stream, packet):
    remaining = memoryview(packet)
    while remaining:
        written = stream.write(remaining)
        if not written:
            raise OSError("IPC stream closed before the packet was written.")
        remaining = remaining[written:]
    stream.flush()


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise FrameError("IPC object contains a duplicate key.")
        result[key] = value
    return result


def _reject_constant(_):
    raise FrameError("IPC JSON contains a non-finite constant.")


def read_frame(stream):
    size = int.from_bytes(_read_exact(stream, 4), "big")
    if not 0 < size <= FRAME_BYTES:
        raise FrameError(f"Invalid incoming IPC body length {size}.")
    try:
        message = json.loads(_read_exact(stream, size).decode("utf-8"),
                             object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except FrameError:
        raise
    except (ValueError, RecursionError) as error:
        raise FrameError("Invalid IPC JSON.") from error
    if not isinstance(message, dict):
        raise FrameError("Unexpected IPC message type.")
    return message


def init_frame(run, context):
    return frame({"v": VERSION, "op": "init", "run": run, "context": context})


class _Capture(io.TextIOBase):
    def __init__(self, budget):
        self.budget = budget
        self.parts = []

    def write(self, text):
        remaining, dropped = self.budget
        accepted = min(remaining, len(text))
        if accepted:
            self.parts.append(text[:accepted])
        self.budget[:] = remaining - accepted, dropped + len(text) - accepted
        return len(text)

    def value(self):
        return "".join(self.parts)


def main():
    incoming, outgoing = sys.stdin.buffer, sys.stdout.buffer
    initialization = read_frame(incoming)
    run = initialization["run"]
    namespace = {"context": initialization["context"], "answer": {"content": "", "ready": False}}

    def send(op, **fields):
        write_packet(outgoing, frame({"v": VERSION, "op": op, "run": run, **fields}))

    cell = sequence = 0

    def query_batch(prompts, model=None):
        nonlocal sequence
        sequence += 1
        send("leaf", cell=cell, id=sequence, prompts=prompts, model=model)
        reply = read_frame(incoming)
        if (reply.get("op"), reply.get("run"), reply.get("cell"), reply.get("id")) != (
            "leaf_reply", run, cell, sequence,
        ):
            raise FrameError("Unexpected leaf response.")
        return reply["texts"]

    def query(prompt, model=None):
        return query_batch([prompt], model)[0]

    def variable_names():
        visible = (name for name in namespace if isinstance(name, str) and not name.startswith("_") and len(name) <= 64)
        return list(islice(visible, VARIABLES))

    namespace.update(llm_query=query, llm_query_batched=query_batch, SHOW_VARS=lambda: ", ".join(variable_names()))
    send("ready")
    accepted_content = ""
    while True:
        message = read_frame(incoming)
        if message.get("op") == "close":
            return
        if message.get("op") != "execute" or message.get("run") != run:
            raise FrameError("Unexpected worker command.")
        cell, sequence = message["cell"], 0
        budget = [FEEDBACK_CHARS, 0]
        stdout, stderr = _Capture(budget), _Capture(budget)
        ok, final, final_error = True, None, None
        try:
            with redirect_stdout(stdout), redirect_stderr(stderr):
                exec(compile(message["code"], "<repl>", "exec"), namespace, namespace)
        except Exception as error:
            ok = False
            namespace["answer"] = {"content": accepted_content, "ready": False}
            stderr.write(f"{type(error).__name__}: {error}")
        if ok:
            answer = namespace.get("answer")
            if type(answer) is dict:
                content = answer.get("content")
                ready = answer.get("ready")
                if ready is True:
                    if type(content) is not str:
                        final_error = "invalid_submission"
                    else:
                        try:
                            if len(content.encode("utf-8")) <= ANSWER_BYTES:
                                final = content
                            else:
                                final_error = "final_answer_too_large"
                        except UnicodeError:
                            final_error = "invalid_submission"
                elif type(content) is str:
                    accepted_content = content
        send("result", cell=cell, ok=ok, stdout=stdout.value(), stderr=stderr.value(),
             discarded=budget[1], variables=variable_names(), final=final, final_error=final_error)


if __name__ == "__main__":
    main()
