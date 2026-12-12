"""Offline regression tests for cache-preserving semantic completion."""

import json
from types import SimpleNamespace

import pytest

from evaluation.aoe_semantic_posthoc.protocol import request, validate
from evaluation.aoe_semantic_posthoc.runner import SETTINGS
from evaluation.aoe_semantic_recovery.completion import OverlayJudge, mapped_payload
from evaluation.aoe_study.judge import Ledger, convert_cost
from evaluation.common import fingerprint


CONTEXT = {"kind": "cell", "gold": "gold", "prediction": "other", "numeric_rule": None}
VERDICT = {"verdict": "unrelated", "rule": "no_overlap", "explanation": "Different facts.",
           "missing": [], "contradictions": [], "matches": [], "numeric": None}


class Transport:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def count(self, payload):
        self.calls.append("count")
        return 600, {}

    def generate(self, payload):
        self.calls.append("generate")
        if self.fail:
            raise OSError("simulated lost response")
        return {"model": SETTINGS["model"], "status": "completed", "text": json.dumps(VERDICT),
                "usage": {"input_tokens": 600, "output_tokens": 50}}

    def error(self, exc):
        return {"error": str(exc)}


def seal(context):
    return {"completion_sha256": "test", "jobs": {fingerprint([context, 0]): {
        "payload": mapped_payload(context, "invalid_response")}}}


def test_original_valid_verdict_never_dispatches(tmp_path):
    expected = validate(VERDICT, CONTEXT)
    transport = Transport()
    base = SimpleNamespace(compare=lambda *args: expected)
    with Ledger(tmp_path / "completion.sqlite3") as ledger:
        ledger.authorize("test", convert_cost("1"), False)
        assert OverlayJudge(base, ledger, seal(CONTEXT), transport).compare(CONTEXT) == expected
        assert transport.calls == []
        assert ledger.db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 0


@pytest.mark.parametrize("fail", [False, True])
def test_completion_resume_reuses_verdict_and_retains_unknown(tmp_path, fail):
    transport = Transport(fail)
    base = SimpleNamespace(compare=lambda *args: None)
    path = tmp_path / "completion.sqlite3"
    with Ledger(path) as ledger:
        ledger.authorize("test", convert_cost("1"), False)
        first = OverlayJudge(base, ledger, seal(CONTEXT), transport).compare(CONTEXT)
    with Ledger(path) as ledger:
        ledger.authorize("test", convert_cost("1"), True)
        second = OverlayJudge(base, ledger, seal(CONTEXT), transport).compare(CONTEXT)
        assert first == second
        assert transport.calls == ["count", "generate"]
        assert bool(ledger.totals("test")[1]) == fail


def test_format_guidance_preserves_all_original_grades_and_context():
    context = {**CONTEXT, "gold": "82.8", "prediction": "Accuracy 82.8%", "numeric_rule": {"kind": "numeric"}}
    old = request(context, SETTINGS)
    new = mapped_payload(context, "invalid_response")
    assert new["text"] == old["text"]
    assert new["input"] == old["input"]
    assert new["model"] == old["model"]
    assert new["instructions"].startswith(old["instructions"])
    assert mapped_payload(context, "never_dispatched") == old
