import json

import pytest

from deepreadUQ.artifacts import load
from deepreadUQ.main_UQ import EVALUATION_CONFIG, select
from deepreadUQ.refinement import ARMS, empirical_rarity, messages, parse_refinement, protected_path
from deepreadUQ.refinement_review import edits, evaluate_table, graph_key


def packet():
    record = select("pilot", ["academic_PMD_1_en"])[0]
    task = {"dataset":"aoe","query":record["query"],"columns":record["table_schema"]["columns"]}
    bundle = {"task":task,"schema":record["task"],"common":{"original_table":{"rows":[]},
                "evidence":[{"id":"E0001","text":"Observed excerpt."}],"sampled_graph_candidates":[]},
              "annotations":{"rows":{"R":{"u_tot":1.0,"u_gen":.25,"u_exploration":.75,"rarity":.4}},
                             "cells":{}}}
    return record,bundle


def test_refinement_conditions_share_candidates_evidence_model_instructions_and_draft():
    _,bundle = packet()
    frames = []
    for arm,fields in ARMS.items():
        system,user = messages(bundle,arm)
        instruction, payload = user["content"].split("\nArchived inputs\n",1)
        body = json.loads(payload)
        supplied = body.pop("local_uncertainty")
        if fields:
            assert set(supplied["rows"]["R"]) == set(fields)
        else:
            assert supplied is None
        frames.append((system,instruction,body))
    assert all(f==frames[0] for f in frames)
    assert "answers" not in json.loads(payload)
    assert empirical_rarity({"samples":4,"frequencies":[{"value":["text","x"],"probability":.75}]},["text","x"]) == .25


def test_refinement_citations_preserve_usable_table_and_reject_unseen_sources():
    record,bundle = packet()
    raw = json.dumps({"rows":[record["answers"][0]],"citations":[
        {"row":0,"column":None,"evidence_ids":["E0001"]},
        {"row":0,"column":[],"evidence_ids":["E0001"]},
        {"row":0,"column":None,"evidence_ids":["unseen"]}],"removed_rows":[]})
    result = parse_refinement(bundle,raw,{"status":"completed"})
    assert result["status"]=="valid"
    assert result["citations"]==[{"row":0,"column":None,"evidence_ids":["E0001"]}]
    assert result["invalid_annotations"]==2
    assert parse_refinement(bundle,'{"rows":[{"result":"unterminated',{"status":"incomplete"})["status"] == "invalid_json"


def test_refinement_audit_tracks_corrected_harmed_recovered_and_removed():
    record,bundle = packet()
    config = load(EVALUATION_CONFIG)
    missing, draft = record["answers"]
    old = {**draft,"result":"-100"}
    bundle["common"]["original_table"]={"rows":[old]}
    key = graph_key(bundle,old)
    bundle["annotations"]["rows"][key]={"u_tot":1.0,"u_gen":.25,"u_exploration":.75,"rarity":.4}
    bundle["annotations"]["cells"][key]={"result":bundle["annotations"]["rows"][key]}
    before = evaluate_table(record,bundle["common"]["original_table"],config,"normalized","before")
    outcome = {"prediction":{"rows":[draft,missing]},"citations":[{"row":0,"column":"result","evidence_ids":["E0001"]}]}
    diff = edits(record,bundle,before,outcome,config,"normalized","after")
    assert diff["recovered_rows"][0]["reference_row_index"]==0
    corrected = next(x for x in diff["corrected_cells"] if x["column"]=="result" and x["draft_row"]==0)
    assert corrected["uncertainty"]["u_exploration"]==.75 and corrected["evidence_ids"]==["E0001"]
    bundle["common"]["original_table"] = outcome["prediction"]
    before = evaluate_table(record,outcome["prediction"],config,"normalized","new-before")
    changed = {"prediction":{"rows":[old]},"removal_citations":[{"row":1,"column":None,"evidence_ids":["E0001"]}]}
    diff = edits(record,bundle,before,changed,config,"normalized","new-after")
    assert diff["incorrectly_removed_rows"][0]["evidence_ids"]==["E0001"]
    assert any(x["column"]=="result" and x["refined_row"]==0 for x in diff["new_cell_errors"])


def test_refinement_refuses_to_write_in_source_tree(tmp_path):
    with pytest.raises(ValueError,match="overlaps protected input"):
        protected_path(tmp_path/"derived",tmp_path)
