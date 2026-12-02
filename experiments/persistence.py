"""Crash-recoverable local experiment artifacts."""

from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from evaluation.common import canonical, digest_bytes, fingerprint, strict_json


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic(path, data, *, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"immutable artifact differs: {path.name}")
        return
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def save(path, data, *, immutable=False):
    atomic(path, canonical(data) + b"\n", immutable=immutable)


@contextmanager
def writer_lock(root, *, create=True):
    if create:
        root.mkdir(parents=True, exist_ok=True)
    with (root / ".writer.lock").open("a+b" if create else "r+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            def lock():
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)

            def unlock():
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def lock():
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def unlock():
                fcntl.flock(stream, fcntl.LOCK_UN)
        try:
            lock()
        except OSError as error:
            raise ValueError("experiment already has a writer") from error
        try:
            yield
        finally:
            unlock()


class PersistenceFailure(BaseException):
    """Stop before another dispatch, including through adapters that catch Exception."""


class Journal:
    def __init__(self, root, run_id, attempt_id, secrets=()):
        self.root, self.run_id, self.attempt_id = root, run_id, attempt_id
        self.directory = root / "attempts" / run_id / attempt_id
        self.path = self.directory / "events.jsonl"
        self.secrets = tuple(sorted(set(filter(None, secrets)), key=len, reverse=True))
        self.sequence, self.previous = 0, None
        self.start = perf_counter()

    def sanitized(self, value):
        if isinstance(value, dict):
            return {self.sanitized(k): self.sanitized(v) for k, v in value.items()
                    if k.lower() not in {"authorization", "api_key", "x-api-key", "proxy-authorization", "x-goog-api-key"}}
        if isinstance(value, (tuple, list)):
            return [self.sanitized(item) for item in value]
        if isinstance(value, str):
            for secret in self.secrets:
                value = value.replace(secret, "<redacted>")
        return value

    def emit(self, event_type, payload=None, *, phase=None, status=None, call_id=None, parent=None, duration=None, sources=()):
        try:
            reference = None
            redacted = False
            if payload is not None:
                clean = canonical(self.sanitized(payload))
                redacted = clean != canonical(payload)
                reference = digest_bytes(clean)
                atomic(self.root / "payloads" / "sha256" / f"{reference}.json", clean, immutable=True)
            sequence = self.sequence + 1
            event = {"schema_version": "event-v1", "event_id": fingerprint([self.run_id, self.attempt_id, sequence]),
                     "run_id": self.run_id, "attempt_id": self.attempt_id, "sequence_number": sequence,
                     "parent_event_id": parent, "call_id": call_id, "event_type": event_type, "phase": phase, "status": status,
                     "timestamp": now(), "relative_time_seconds": perf_counter() - self.start, "duration_seconds": duration,
                     "source_references": self.sanitized(sources), "payload_reference": reference, "payload_redacted": redacted,
                     "previous_sha256": self.previous}
            sha = fingerprint(event)
            self.directory.mkdir(parents=True, exist_ok=True)
            with self.path.open("ab") as stream:
                stream.write(canonical({**event, "sha256": sha}) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
            self.sequence, self.previous = sequence, sha
            return event["event_id"]
        except (OSError, ValueError, TypeError) as error:
            raise PersistenceFailure("could not durably record an experiment event") from error

    def read(self, *, repair=False):
        if not self.path.exists():
            return []
        data = self.path.read_bytes()
        end = data.rfind(b"\n") + 1
        previous, events = None, []
        for sequence, line in enumerate(data[:end].split(b"\n")[:-1], 1):
            stored = strict_json(line)
            sha = stored.pop("sha256")
            identity = fingerprint([self.run_id, self.attempt_id, sequence])
            if (stored["schema_version"] != "event-v1" or stored["event_id"] != identity or stored["run_id"] != self.run_id
                    or stored["attempt_id"] != self.attempt_id or stored["sequence_number"] != sequence
                    or stored["previous_sha256"] != previous or fingerprint(stored) != sha):
                raise ValueError("journal identity or hash chain failure")
            ref = stored["payload_reference"]
            payload = None
            if ref is not None:
                if len(ref) != 64 or any(c not in "0123456789abcdef" for c in ref):
                    raise ValueError("invalid journal payload reference")
                contents = (self.root / "payloads" / "sha256" / f"{ref}.json").read_bytes()
                if digest_bytes(contents) != ref:
                    raise ValueError("journal payload digest mismatch")
                payload = strict_json(contents)
            events.append((stored, payload))
            previous = sha
        if end != len(data) and repair:
            tail = data[end:]
            atomic(self.directory / "recovery" / f"{digest_bytes(tail)}.partial", tail, immutable=True)
            with self.path.open("r+b") as stream:
                stream.truncate(end)
                stream.flush()
                os.fsync(stream.fileno())
        if repair and events:
            last = events[-1][0]
            elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(last["timestamp"])).total_seconds()
            self.start = perf_counter() - last["relative_time_seconds"] - max(0, elapsed)
        self.sequence, self.previous = len(events), previous
        return events
