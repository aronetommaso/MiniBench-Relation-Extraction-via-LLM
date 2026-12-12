import json

from deepreadUQ.expanded_refinement import ARMS, SOURCE, bounded, packet, payload
from deepreadUQ.expanded_refinement_review import paired_bootstrap
from deepreadUQ.artifacts import load


def test_expanded_payload_keeps_frequencies_and_evidence_identical():
    cfg=load(SOURCE/"manifest.json")["config"]
    # This medical fixture contains repeated keys and long graph variants.
    case="medical_fmed-12-1607970_table_5_en"
    archive=load(SOURCE/"instances"/case/"uncertainty.normalized.json")
    bundle=packet(SOURCE,case,cfg)
    common=bundle["common"]
    dictionary=common["value_dictionary"]
    columns=common["row_column_order"]
    for row in common["sampled_graph_candidates"]:
        key=row["record_id"]
        options=[dict(zip(columns,(dictionary[i] for i in v),strict=True)) for v in row["row_alternatives"]]
        decoded=[["ROW_ABSENT"] if f["variants"] is None else [options[i] for i in f["variants"]]
                 for f in common["empirical_frequencies"]["rows"][key]]
        assert decoded == [f["value"] for f in archive["rows"][key]["frequencies"]]
    bounded_bundle,_=bounded(bundle,{**cfg,"max_final_output_tokens":8192})
    arms=[]
    for arm in ARMS:
        system,user=payload(bounded_bundle,arm)
        instruction, text=user["content"].split("\nArchived inputs\n",1)
        body=json.loads(text)
        signal=body.pop("local_uncertainty")
        if arm=="DR-REFINE-DECOMP":
            assert set(next(iter(signal["rows"].values())))=={"u_tot","u_gen","u_exploration"}
        else:
            assert signal is None
        arms.append((system,instruction,body))
    assert arms[0]==arms[1]
    assert arms[0][2]["empirical_frequencies"]["cells"]


def test_hierarchical_bootstrap_pairs_instances_before_sampling_generations():
    def row(value):
        return {mode:{"row_f1":value,"cell_f1":value} for mode in ("raw","normalized")}
    cohort=[{"task":"academic_0",ARMS[0]:[row(0)]*3,ARMS[1]:[row(1)]*3},
            {"task":"academic_1",ARMS[0]:[row(1)]*3,ARMS[1]:[row(1)]*3}]
    out=paired_bootstrap(cohort,"new",replicates=25)
    result=out["delta_decomp_minus_blind"]["normalized"]["cell_f1"]
    assert out["instances"]==2
    assert result["point"]==result["p025"]==result["p975"]==.5
