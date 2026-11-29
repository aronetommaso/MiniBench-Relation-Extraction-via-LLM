import pytest
from tiktoken import Encoding

from methods import memagent_adapter as memagent
from methods.vcl_adapter import _context as vcl_context


@pytest.fixture
def tokenizer():
    return Encoding(
        name="byte-fixture", pat_str=r"(?s).", mergeable_ranks={bytes([n]): n for n in range(256)},
        special_tokens={"<|endoftext|>": 256},
    )


@pytest.mark.parametrize(("text", "size", "counts"), [
    ("abc", 5, [3]),
    ("abcdefghij", 5, [5, 5]),
    ("abcdefghijk", 5, [5, 5, 1]),
    ("", 5, None),
])
def test_chunk_boundaries(text, size, counts, tokenizer):
    if counts is None:
        with pytest.raises(ValueError, match="nonempty context"):
            memagent.chunk_context(text, [], tokenizer, size)
        return
    chunks = memagent.chunk_context(text, [], tokenizer, size)
    assert [chunk.reference_tokens for chunk in chunks] == counts
    assert "".join(chunk.text for chunk in chunks) == text
    assert [(chunk.token_start, chunk.token_end) for chunk in chunks] == [
        (index * size, index * size + count) for index, count in enumerate(counts)
    ]


def test_utf8_boundary_moves_back_and_unrepresentable_capacity_fails(tokenizer):
    context = "aé😀b"
    chunks = memagent.chunk_context(context, [], tokenizer, 4)
    assert [(chunk.text, chunk.byte_start, chunk.byte_end) for chunk in chunks] == [
        ("aé", 0, 3), ("😀", 3, 7), ("b", 7, 8),
    ]
    assert [chunk.reference_tokens for chunk in chunks] == [3, 4, 1]
    with pytest.raises(ValueError, match="cannot preserve a UTF-8 boundary"):
        memagent.chunk_context("😀", [], tokenizer, 3)


def test_ordered_document_spans_preserve_tables_sentence_indices_and_special_like_text(tokenizer):
    documents = [
        {"name": 'Résumé & "result"', "type": "text", "text": "[0] First sentence.\n[1] <|endoftext|>"},
        {"name": "tables.md", "type": "markdown", "text": "# Heading\n\n| Result | Unit |\n|---|---|\n| 3E-4 | µg |"},
    ]
    context, sources = memagent.serialize_context(documents)
    assert vcl_context(documents) == "Context:\n" + context
    assert context.index(documents[0]["text"]) < context.index(documents[1]["text"])
    size = sources[0]["byte_end"] + 3
    chunks = memagent.chunk_context(context, sources, tokenizer, size)
    assert chunks[0].source_refs == ("doc-1", "doc-2")
    assert chunks[1].source_refs == ("doc-2",)
    assert sum(chunk.reference_tokens for chunk in chunks) == len(context.encode("utf-8"))
    data = context.encode("utf-8")
    for source, original in zip(sources, documents, strict=True):
        block = data[source["byte_start"]:source["byte_end"]].decode()
        assert block.startswith(f'<DOC source_ref="{source["source_ref"]}"')
        assert original["text"] in block and source["source_name"] == original["name"]
    assert data[chunks[0].byte_end:chunks[1].byte_start] == b""
    assert b"".join(data[chunk.byte_start:chunk.byte_end] for chunk in chunks) == data


def test_context_larger_than_upstream_cutoff_reconstructs_its_middle(tokenizer):
    text = "a" * 65_000 + "MIDDLE" + "b" * 65_000
    chunks = memagent.chunk_context(text, [], tokenizer, 5000)
    assert len(chunks) == 27 and chunks[-1].reference_tokens == 6
    assert "".join(chunk.text for chunk in chunks) == text
