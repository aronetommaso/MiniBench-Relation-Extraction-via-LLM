"""Regression checks for the standalone scientific presentation."""

from base64 import b64decode
from gzip import decompress
import re

import pytest

from analysis.statistics import summarize
from evaluation.common import strict_json
from generate_presentation import ROOT, write_presentation
from presentation.data import Blocks, PROTOCOLS, assemble, checked_json, clean


def test_standalone_encoding_and_redaction(tmp_path):
    hostile = '</script><img src="https://invalid.example/" onerror="bad()">'
    path = r"C:\Users\Researcher\Documents\trace.json"
    assert clean({"text": path, "api_key": "test-key"}) == {"text": r"[user-home]\Documents\trace.json"}
    blocks = Blocks()
    key = "a" * 64
    blocks.put(key, {"text": hostile, "path": path}, "event.json", key)
    first, second = [tmp_path / f"{n}.html" for n in ("first", "second")]
    write_presentation(first, {"title": hostile, "scope": {"pilot": 1, "test": 2}}, blocks)
    write_presentation(second, {"scope": {"test": 2, "pilot": 1}, "title": hostile}, blocks)
    assert first.read_bytes() == second.read_bytes()
    html = first.read_text(encoding="utf-8")
    assert hostile not in html
    assert "connect-src 'none'" in html and "script-src 'sha256-" in html
    assert 'src="' not in html
    match = re.search(r'<script id="block-' + key + '" type="application/octet-stream">([^<]+)</script>', html)
    block = strict_json(decompress(b64decode(match[1])))
    assert block["value"]["text"] == hostile
    assert block["redacted"]
    assert block["original_sha256"] != block["embedded_sha256"]


def test_count_based_aggregation():
    counts = [[1, 1, 0.5], [8, 2, 1.0], [0, 0, 0]]
    score = summarize(counts)
    assert score["macro"] == pytest.approx(0.35)
    assert score["micro"]["f1"] == pytest.approx(0.25)
    assert score["n_scores"] == 2
    assert summarize([[0, 0, 0]])["macro"] is None


@pytest.fixture(scope="module")
def archived():
    config = checked_json(ROOT / "configs" / "presentation_v1.json")
    if any(not (ROOT / item["analysis"] / "analysis_manifest.json").is_file() for item in config["archives"]):
        pytest.skip("Archived campaigns are local research artifacts")
    return assemble(config, ROOT)


def test_archived_scores_and_coverage(archived):
    data, _, _ = archived
    assert len({row["id"] for row in data["rows"]}) == len(data["rows"]) == 852
    for regime, coverage in [("baseline", [180, 180, 136, 122]), ("relaxed", [175, 175, 117, 94])]:
        assert [data["statistics"][f"{regime}/test/aoe/{protocol}/available/all"]["n"]
                for protocol in PROTOCOLS] == coverage
    paired = [data["statistics"][f"relaxed/test/aoe/{protocol}/paired/all"] for protocol in PROTOCOLS]
    assert [row["n"] for row in paired] == [94] * 4
    assert [row["summary"]["macro"] for row in paired] == pytest.approx(
        [0.0794835, 0.0794835, 0.2228468, 0.2425394], abs=1e-7)
    assert [row["summary"]["micro"]["f1"] for row in paired] == pytest.approx(
        [0.0945584, 0.0945584, 0.1804936, 0.1845079], abs=1e-7)
    assert data["statistics"][f"relaxed/test/aoe/{PROTOCOLS[-1]}/common/all"]["n"] == 42
    assert data["statistics"]["relaxed/test/docred/docred-v1/common/memagent"]["n"] == 28
    assert data["judge"]["model"] == "gpt-5.6-luna"
    assert data["judge"]["mode"] == "exploratory"


def test_replay_catalog_preserves_all_references(archived):
    data, blocks, _ = archived
    assert len(data["gallery"]) == 18
    assert data["gallery_events"] == 914
    for item in data["gallery"]:
        trace = blocks[item["block"]]["value"]["trace"]
        assert trace["run_id"] == item["run"]
        assert [event["sequence_number"] for event in trace["events"]] == list(range(1, len(trace["events"]) + 1))
        assert all(event["payload_reference"] is None or event["payload_reference"] in blocks for event in trace["events"])
    assert data["leaf_calls"]["baseline"] == {"runs": 6, "calls": 15, "planned": 60}
    assert data["leaf_calls"]["relaxed"] == {"runs": 4, "calls": 6, "planned": 60}
