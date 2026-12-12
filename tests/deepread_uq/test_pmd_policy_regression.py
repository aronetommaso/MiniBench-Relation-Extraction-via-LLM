import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark import parse_prediction, prepare_input
from deepreadUQ import exploration, main_UQ
from deepreadUQ.artifacts import load
from deepreadUQ.table_graph import normalize_prediction, table_to_graph
from deepreadUQ.uncertainty import analyze
from evaluation.aoe import DETERMINISTIC, evaluate
from llm import LLM
from methods.deepread_adapter import build_index


@pytest.fixture(scope="module")
def archive():
    return load(Path(__file__).with_name("pmd_micro_pilot_raw.json"))


def test_archived_concatenated_policy_decisions_recover_only_one_action(archive):
    record = main_UQ.select("pilot", [archive["instance_id"]])[0]
    task, documents = prepare_input("aoe", record, main_UQ.AOE)
    index, _ = build_index(task, documents)
    coordinates = {(doc, node) for doc, nodes in index.nodes_by_doc.items() for node in nodes}
    config = main_UQ.configuration(None)
    for item in archive["policy_decisions"]:
        with pytest.raises(json.JSONDecodeError):
            json.loads(item["raw"])
        decision, diagnostics = exploration.parse_decision(item["raw"])
        assert diagnostics["discarded_suffix_chars"] > 0
        actions = exploration.validate_actions(decision, index, config, 1, coordinates)
        assert len(actions) == 1
        assert actions[0]["action"] in {"SEARCH", "READ"}


def test_first_proposal_cannot_bypass_block_action_budget_or_stop_exclusivity():
    index = SimpleNamespace(nodes_by_doc={})
    config = main_UQ.configuration(None, "BMS-3")
    head = {"action": "SEARCH", "args": {"query": "PMD"}}
    stop = {"action": "STOP", "reason": "finished"}
    suffix = json.dumps({"actions": [head]})
    for actions in ([head, head], [stop, head]):
        decision, _ = exploration.parse_decision(json.dumps({"actions": actions}) + suffix)
        with pytest.raises(ValueError):
            exploration.validate_actions(decision, index, config, 1, set())
    valid_stop, data = exploration.parse_decision(json.dumps(stop) + suffix)
    assert exploration.validate_actions(valid_stop, index, config, 0, set()) == [stop]
    assert data["discarded_suffix_chars"] == len(suffix)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        exploration.parse_decision('{"actions":[],"actions":[]}' + suffix)


@pytest.mark.parametrize("provider, model, key", [("openai", "gpt-6-luna", "text"), ("gemini", "gemini-3.1-flash-lite", "response_format")])
def test_structured_schema_for_policy_and_nullable_search_scope(provider, model, key):
    llm = LLM(model=model, provider=provider)
    config = main_UQ.configuration(None)
    schema = exploration.policy_schema(llm, config)
    assert schema["strict"] is True
    assert key in llm.text_request([], 100, response_schema=schema)
    assert key not in llm.text_request([], 100)
    assert exploration.policy_schema(LLM(model="unknown", provider=provider), config) is None
    decision, _ = exploration.parse_decision('{"actions":[{"action":"SEARCH","args":{"doc_id":null,"query":"PMD"}}]}')
    assert exploration.validate_actions(decision, SimpleNamespace(nodes_by_doc={}), config, 1, set()) == [
        {"action": "SEARCH", "args": {"query": "PMD"}}]


def test_archived_final_responses_separate_raw_and_normalized_metrics(archive):
    record = main_UQ.select("pilot", [archive["instance_id"]])[0]
    task, _ = prepare_input("aoe", record, main_UQ.AOE)
    columns = [column["name"] for column in task["columns"]]
    task_name, query = record["task"], archive["query"]
    original = [[parse_prediction(task, raw)[1] for raw in group] for group in archive["final_responses_by_trajectory"]]
    reference = original[0][0]
    config = load(main_UQ.EVALUATION_CONFIG)
    for mode, expected in (("raw", (1.5, 0.5, 1, 0.5)), ("normalized", (1, 0, 1, 1))):
        groups = [[table_to_graph(table, task_name, columns, representation=mode, query=query) for table in group] for group in original]
        stats = analyze(groups, groups[0][0])["graph"]
        prediction = {"rows": groups[0][0]["original_rows"]}
        score, *_ = evaluate(record, prediction, mode, config, DETERMINISTIC)
        assert (stats["u_tot"], stats["u_gen"], stats["u_exploration"], score["fixed_slot_cells"]["lower"]["f1"]) == expected
        assert score["rows"]["f1"] == 1
    assert reference["rows"][0]["result"] == "PMD IoU: 0.690"


def test_numeric_normalization_keeps_units_and_rejects_unrelated_prefixes():
    def normalized(value):
        return normalize_prediction({"rows": [{"result": value, "paper_name": " My  Paper "}]}, "academic_1",
                                    query="Give IoU on PMD")['rows'][0]

    assert normalized("PMD IoU: 69.00 %") == {"result": "69%", "paper_name": "my paper"}
    assert normalized("IoU: 0.690")["result"] == "0.69"
    assert normalized("Accuracy: 0.690")["result"] == "Accuracy: 0.690"
    assert normalized("Other IoU: 0.690")["result"] == "Other IoU: 0.690"
    assert normalized("PMD IoU: 0.69 or 0.72")["result"] == "PMD IoU: 0.69 or 0.72"


def test_followup_raw_metric_direction_glyph_does_not_change_iou(archive):
    record = main_UQ.select("pilot", [archive["instance_id"]])[0]
    task, _ = prepare_input("aoe", record, main_UQ.AOE)
    columns = [column["name"] for column in task["columns"]]
    outputs = archive["followup_final_responses_by_trajectory"]
    groups = [[table_to_graph(parse_prediction(task, raw)[1], record["task"], columns,
                              representation="normalized", query=archive["query"]) for raw in group] for group in outputs]
    assert {graph["original_rows"][0]["result"] for group in groups for graph in group} == {"0.69"}
    result = next(cell for cell in analyze(groups)["cells"] if cell["column"] == "result")
    assert result["u_tot"] == 0
    score, *_ = evaluate(record, {"rows": groups[0][0]["original_rows"]}, "replay", load(main_UQ.EVALUATION_CONFIG), DETERMINISTIC)
    assert score["fixed_slot_cells"]["lower"]["f1"] == pytest.approx(1 / 3)

@pytest.mark.parametrize("start,end", [(2, 2), (3, 2), (-1, 2), (0, -2)])
def test_invalid_read_interval_is_rejected_even_in_a_multi_step_block(start, end):
    config = main_UQ.configuration(None, "BMS-3")
    invalid = {"action": "READ", "args": {"doc_id": "1", "node_id": "2",
                                         "start_paragraph": start, "end_paragraph": end}}
    search = {"action": "SEARCH", "args": {"query": "evidence"}}
    index = SimpleNamespace(nodes_by_doc={"1": {"2": {}}})
    with pytest.raises(ValueError, match="invalid READ bounds"):
        exploration.validate_actions({"actions": [search, invalid]}, index, config, 2, {("1", "2")})
    invalid["args"].update(start_paragraph=0, end_paragraph=-1)
    assert exploration.validate_actions({"actions": [search, invalid]}, index, config, 2, {("1", "2")}) == [search, invalid]
    with pytest.raises(ValueError, match="provide 1 to 1 actions"):
        exploration.validate_actions({"actions": [search, invalid]}, index, config, 1, {("1", "2")})


def test_truncated_output_has_no_graph_usable_prediction():
    from deepreadUQ.sampling import final_validity, response_status

    task = {"dataset": "aoe", "columns": [{"name": "source_doc"}]}
    call = {"status": "incomplete", "usage": {"output_tokens": 4096}}
    status, prediction, error = response_status(task, '{"rows":[{"source_doc":"abc', call, partial=True)
    assert status == "invalid_json" and prediction is None
    assert "Unterminated string" in error["message"]
    assert final_validity({"status": status, "prediction": prediction}, eligible=True) == "invalid_json"
    status, prediction, _ = response_status(task, '{"rows":[{"source_doc":"abc"}]}', {"status": "completed"}, partial=True)
    assert status == "partial"
    assert final_validity({"status": status, "prediction": prediction}, eligible=True) == "valid"
