"""Bounded OpenAI embeddings and the local DeepRead document cache."""

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
from openai import APIError

import llm
import tokenization


EMBEDDING_MODELS = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072}
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_EMBEDDING_BATCH_SIZE = 32
DEFAULT_MAX_EMBEDDING_INPUT_TOKENS = 100_000
DEFAULT_MAX_EMBEDDING_API_ATTEMPTS = 24
MAX_TEXT_TOKENS = 8192
MAX_BATCH_TOKENS = 300_000
MAX_BATCH_ITEMS = 2048
ENCODING = tokenization.REFERENCE_ENCODING
PARAGRAPH_VERSION = "deepread-paragraphs-v1"


class EmbeddingError(Exception):
    def __init__(self, status, message, **details):
        super().__init__(message)
        self.status = status
        self.details = {"message": message, **details}


def load_tokenizer(path):
    try:
        return tokenization.load_tokenizer(path)
    except tokenization.TokenizerError as error:
        raise EmbeddingError("embedding_tokenizer_error", str(error)) from error


@dataclass(frozen=True)
class EmbeddingSettings:
    model: str = DEFAULT_EMBEDDING_MODEL
    batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE
    max_input_tokens: int = DEFAULT_MAX_EMBEDDING_INPUT_TOKENS
    max_api_attempts: int = DEFAULT_MAX_EMBEDDING_API_ATTEMPTS


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _vectors(value, rows, dimensions, *, normalized=False):
    try:
        matrix = np.asarray(value)
        if matrix.shape != (rows, dimensions) or matrix.dtype.kind not in "fiu":
            raise ValueError(f"Expected an embedding matrix with shape ({rows}, {dimensions}).")
        with np.errstate(over="ignore", invalid="ignore"):
            norms = np.linalg.norm(matrix.astype(np.float32), axis=1)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("Embedding vectors must be finite and nonzero.")
        if normalized and (matrix.dtype != np.float16 or not np.allclose(norms, 1, atol=0.01)):
            raise ValueError("Expected normalized float16 embeddings.")
        return matrix
    except (ValueError, TypeError, OverflowError) as error:
        raise EmbeddingError("invalid_embeddings", str(error)) from error


def _load_matrix(path, metadata):
    try:
        with np.load(path, allow_pickle=False) as stored:
            if stored["metadata"].item() != _canonical(metadata):
                return None, "invalid"
            return _vectors(
                stored["matrix"], len(metadata["coordinates"]), metadata["dimensions"], normalized=True,
            ), "hit"
    except FileNotFoundError:
        return None, "miss"
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile, EmbeddingError):
        return None, "invalid"


def _save_matrix(path, metadata, matrix):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".index-", delete=False) as stream:
        pending = Path(stream.name)
        try:
            np.savez(stream, metadata=_canonical(metadata), matrix=matrix)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            pending.replace(path)
        except BaseException:
            stream.close()
            pending.unlink(missing_ok=True)
            raise


class Embeddings:
    def __init__(self, settings, *, api_key, simulated, cache_dir, tokenizer_path, observer=None):
        self.settings = settings
        self.dimensions = EMBEDDING_MODELS[settings.model]
        self._api_key = api_key
        self.simulated = simulated
        self.cache_dir = cache_dir
        self.tokenizer_path = tokenizer_path
        self.tokenizer = None
        self.tokens = 0
        self.attempts = 0
        self.calls = []
        self.documents = []
        self.observer = observer

    def summary(self):
        phases = {}
        for phase in ("document", "query"):
            calls = [call for call in self.calls if call["phase"] == phase]
            attempts = [call for call in calls if call["api_attempts"]]
            reported = [call["usage_input_tokens"] for call in attempts]
            phases[phase] = {
                "api_attempts": len(attempts),
                "input_tokens": sum(reported) if reported and all(v is not None for v in reported) else None,
                "counted_input_tokens": sum(call["counted_input_tokens"] for call in calls),
                "latency_seconds": sum(call["latency_seconds"] for call in calls),
            }
        contributing_phases = [phase for phase in phases.values() if phase["api_attempts"]]
        reported = [phase["input_tokens"] for phase in contributing_phases]
        return {
            "provider": "openai", "model": self.settings.model, "dimensions": self.dimensions,
            "tokenizer": ENCODING, "simulated": self.simulated,
            "max_text_tokens": MAX_TEXT_TOKENS, "max_batch_tokens": MAX_BATCH_TOKENS,
            "batch_size": self.settings.batch_size, "max_input_tokens": self.settings.max_input_tokens,
            "max_api_attempts": self.settings.max_api_attempts,
            "api_attempts": sum(phase["api_attempts"] for phase in contributing_phases),
            "input_tokens": sum(reported) if reported and all(v is not None for v in reported) else None,
            "cache_hits": sum(d["cache"] == "hit" for d in self.documents),
            "cache_misses": sum(d["cache"] in {"miss", "invalid"} for d in self.documents),
            "cached_document_embeddings": sum(d["vectors"] for d in self.documents if d["cache"] == "hit"),
            "new_document_embeddings": sum(d["vectors"] for d in self.documents if d["cache"] in {"miss", "invalid"}),
            "simulated_document_embeddings": sum(d["vectors"] for d in self.documents if d["cache"] == "simulated"),
            "documents": self.documents, "calls": self.calls, **phases,
        }

    def _count(self, texts, references):
        if self.tokenizer is None:
            self.tokenizer = load_tokenizer(self.tokenizer_path)
        counts = []
        for text, reference in zip(texts, references, strict=True):
            if not isinstance(text, str) or not text:
                raise EmbeddingError("embedding_input_error", "Expected a nonempty embedding input.", **reference)
            count = len(self.tokenizer.encode_ordinary(text))
            if count > MAX_TEXT_TOKENS:
                raise EmbeddingError(
                    "embedding_input_too_large",
                    f"Embedding input contains {count:,} tokens. The limit is {MAX_TEXT_TOKENS:,}.",
                    **reference, counted_input_tokens=count, max_input_tokens=MAX_TEXT_TOKENS,
                )
            counts.append(count)
        return counts

    def _batches(self, texts, counts):
        # Upstream builds document embeddings in item-count batches. A batch can
        # require additional requests to stay below OpenAI's total token limit.
        for start in range(0, len(texts), self.settings.batch_size):
            end = min(start + self.settings.batch_size, len(texts))
            first = start
            tokens = 0
            for offset in range(start, end):
                if tokens + counts[offset] > MAX_BATCH_TOKENS:
                    yield texts[first:offset], tokens
                    first, tokens = offset, 0
                tokens += counts[offset]
            yield texts[first:end], tokens

    def _check_budget(self, tokens, attempts):
        if self.tokens + tokens > self.settings.max_input_tokens:
            raise EmbeddingError(
                "embedding_input_budget_exceeded", "The cumulative embedding input token limit would be exceeded.",
                counted_input_tokens=self.tokens + tokens, max_input_tokens=self.settings.max_input_tokens,
            )
        if self.attempts + attempts > self.settings.max_api_attempts:
            raise EmbeddingError(
                "embedding_attempt_budget_exceeded", "The embedding request limit would be exceeded.",
                required_attempts=self.attempts + attempts, max_api_attempts=self.settings.max_api_attempts,
            )

    def _request(self, texts, tokens, phase, doc_id, references=()):
        self._check_budget(tokens, 1)
        self.tokens += tokens
        self.attempts += 1
        call = {
            "phase": phase, "doc_id": doc_id, "provider": "openai", "model": self.settings.model,
            "input_count": len(texts), "counted_input_tokens": tokens, "usage_input_tokens": None,
            "api_attempts": 0, "error": None, "simulated": self.simulated,
        }
        self.calls.append(call)
        payload = {"model": self.settings.model, "input": texts, "encoding_format": "float"}
        if self.observer is not None:
            call.update(dimensions=self.dimensions, source_references=references)
            self.observer.open("embedding", "openai", call, payload, simulated=self.simulated)
        started = perf_counter()
        try:
            if self.simulated:
                vectors = [
                    np.random.default_rng(int.from_bytes(sha256(text.encode("utf-8")).digest(), "big"))
                    .standard_normal(self.dimensions).tolist()
                    for text in texts
                ]
            else:
                options = {}
                if self.observer is not None:
                    deadline = self.observer.admit("embedding", "openai", call, payload)
                    if deadline is None:
                        raise EmbeddingError("embedding_request_timeout", "Request expired before dispatch.")
                    options["timeout"] = max(0.001, deadline - perf_counter())
                with llm.OpenAI(api_key=self._api_key, base_url=llm.API_URLS["openai"], max_retries=0, **options) as client:
                    if self.observer is not None and perf_counter() >= deadline:
                        self.observer.finish(call, disposition="not_sent", status="embedding_request_timeout")
                        raise EmbeddingError("embedding_request_timeout", "Request expired before dispatch.")
                    call["api_attempts"] = 1
                    response = client.embeddings.create(**payload)
                call["reported_model"] = response.model
                call["usage_input_tokens"] = getattr(response.usage, "prompt_tokens", None)
                if self.observer is not None:
                    self.observer.finish(call, disposition="response_received", status="received", reported_model=response.model,
                                         usage={"input_tokens": call["usage_input_tokens"], "total_tokens": getattr(response.usage, "total_tokens", None)},
                                         response={"vectors": len(response.data), "dimensions": self.dimensions})
                indexed = {entry.index: entry.embedding for entry in response.data}
                if (len(response.data) != len(texts)
                        or any(type(entry.index) is not int for entry in response.data)
                        or indexed.keys() != set(range(len(texts)))):
                    raise EmbeddingError("invalid_embeddings", "Embedding response indices do not match the inputs.")
                vectors = [indexed[index] for index in range(len(texts))]
            _vectors(vectors, len(texts), self.dimensions)
            return vectors
        except EmbeddingError as error:
            call["error"] = error.details
            raise
        except (APIError, ValueError, TypeError, AttributeError) as error:
            call["error"] = llm.api_error_details(error, self._api_key)
            if self.observer is not None and call["api_attempts"] and call["observation_id"] not in self.observer.ledger.outcomes:
                disposition = "response_received" if call["error"].get("http_status") is not None else "delivery_unknown"
                self.observer.finish(call, disposition=disposition, status="embedding_provider_error", response=call["error"])
            raise EmbeddingError("embedding_provider_error", **call["error"]) from error
        finally:
            call["latency_seconds"] = perf_counter() - started
            if self.observer is not None:
                resolved = call["observation_id"] in self.observer.ledger.outcomes
                call["status"] = "completed" if not call["error"] and (resolved or self.simulated) else "failed" if call["error"] else "interrupted"
                self.observer.result("embedding", call)

    def embed(self, texts, *, phase, doc_id=None, counts=None, references=()):
        try:
            if counts is None:
                counts = self._count(texts, [{"phase": phase, "doc_id": doc_id}] * len(texts))
            offset = 0
            vectors = []
            for batch, tokens in self._batches(texts, counts):
                end = offset + len(batch)
                vectors.extend(self._request(batch, tokens, phase, doc_id, references[offset:end]))
                offset = end
            return vectors
        except EmbeddingError as error:
            error.details.setdefault("phase", phase)
            error.details.setdefault("doc_id", doc_id)
            raise

    def prepare_index(self, index, extract_inputs, build_embeddings, upstream_revision):
        plans, matrices, coordinates = [], [], []
        available = {}
        new_tokens = new_requests = 0
        for doc_id, nodes in index.nodes_by_doc.items():
            corpus = {"nodes": list(nodes.values())}
            texts, local_coordinates = extract_inputs(corpus)
            if not texts:
                raise EmbeddingError("embedding_input_error", "Document has no embeddable text.", doc_id=doc_id)
            refs = [dict(ref, doc_id=doc_id) for ref in local_coordinates]
            counts = self._count(texts, refs)
            metadata = {
                "inputs_sha256": sha256(_canonical(texts).encode("utf-8")).hexdigest(),
                "model": self.settings.model, "dimensions": self.dimensions, "tokenizer": ENCODING,
                "coordinates": local_coordinates, "preprocessing": PARAGRAPH_VERSION, "upstream": upstream_revision,
            }
            key = sha256(_canonical(metadata).encode("utf-8")).hexdigest()
            path = self.cache_dir / f"{key}.npz"
            matrix, cache_status = (None, "simulated") if self.simulated else _load_matrix(path, metadata)
            if key not in available and matrix is None:
                new_tokens += sum(counts)
                new_requests += sum(1 for _ in self._batches(texts, counts))
            available.setdefault(key, matrix)
            plans.append((doc_id, corpus, texts, counts, refs, metadata, key, path, cache_status))

        self._check_budget(new_tokens, new_requests)
        with TemporaryDirectory(prefix="minibench-embeddings-") as directory:
            for doc_id, corpus, texts, counts, refs, metadata, key, path, cache_status in plans:
                matrix = available[key]
                if matrix is None:
                    batch_offset = 0

                    def http_embed(_model, batch, **_):
                        nonlocal batch_offset
                        end = batch_offset + len(batch)
                        if batch != texts[batch_offset:end]:
                            raise EmbeddingError("invalid_embeddings", "Unexpected upstream embedding input order.")
                        references = tuple(dict(ref, doc_id=doc_id) for ref in refs[batch_offset:end]) if self.observer else ()
                        result = self.embed(batch, phase="document", doc_id=doc_id, counts=counts[batch_offset:end], references=references)
                        batch_offset = end
                        return result

                    store = build_embeddings(corpus, Path(directory), http_embed)
                    with Path(store["id_map_path"]).open(encoding="utf-8") as stream:
                        if json.load(stream) != metadata["coordinates"]:
                            raise EmbeddingError("invalid_embeddings", "Unexpected upstream embedding coordinates.")
                    matrix = _vectors(np.load(store["matrix_path"], allow_pickle=False),
                                      len(refs), self.dimensions, normalized=True)
                    if not self.simulated:
                        _save_matrix(path, metadata, matrix)
                    available[key] = matrix
                elif not self.simulated:
                    cache_status = "hit"
                self.documents.append({
                    "doc_id": doc_id, "key": key, "cache": cache_status, "vectors": len(refs),
                    "counted_input_tokens": sum(counts), "inputs_sha256": metadata["inputs_sha256"],
                    "coordinates": refs,
                })
                if self.observer is not None:
                    self.observer.emit("embedding_index_document", self.documents[-1], phase="document", status=cache_status)
                matrices.append(matrix)
                coordinates.extend(refs)

        index._vec_matrix = np.concatenate(matrices, axis=0, dtype=np.float32)
        index._vec_idmap = coordinates
        index._vec_model_name = self.settings.model
        index._vec_normalized = True
