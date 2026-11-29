"""Load the benchmark's reference tokenizer from its verified local vocabulary."""

import base64
from hashlib import sha256
from types import FunctionType


REFERENCE_ENCODING = "cl100k_base"
VOCABULARY_FILE = f"{REFERENCE_ENCODING}.tiktoken"


class TokenizerError(ValueError):
    pass


def load_tokenizer(path):
    """Use the pinned tokenizer configuration with a local-only vocabulary reader."""
    from tiktoken import Encoding
    from tiktoken_ext.openai_public import cl100k_base

    def local_ranks(_url, expected_hash):
        try:
            data = path.read_bytes()
        except OSError as error:
            raise TokenizerError(
                f"Prepare the local {REFERENCE_ENCODING} vocabulary at {path} using the README instructions.",
            ) from error
        if sha256(data).hexdigest() != expected_hash:
            raise TokenizerError(f"Unexpected vocabulary SHA-256 at {path}.")
        return {base64.b64decode(token): int(rank)
                for token, rank in (line.split() for line in data.splitlines() if line)}

    factory = FunctionType(
        cl100k_base.__code__, {**cl100k_base.__globals__, "load_tiktoken_bpe": local_ranks},
        cl100k_base.__name__, cl100k_base.__defaults__, cl100k_base.__closure__,
    )
    return Encoding(**factory())
