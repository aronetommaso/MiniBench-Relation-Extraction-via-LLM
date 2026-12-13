"""Regression coverage for the independent pre-live Decisions review."""

from copy import deepcopy
from pathlib import Path
import json

import pytest

from evaluation.common import fingerprint,strict_json,canonical
from evaluation.decisions.protocol import question,parse,merge_decision
from evaluation.decisions.client import DecisionCache,FixtureTransport
from evaluation.decisions.validation import (packing_comparison,packing_eligible,table_comparison,table_gate,
    critical_errors,evaluate_references,query_clustered_precision)
from experiments.persistence import save


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args,**kwargs):pytest.fail("provider calls forbidden in review regression tests")
    monkeypatch.setattr("openai.OpenAI",forbidden)
    monkeypatch.setattr("llm.OpenAI",forbidden)
    monkeypatch.setattr("llm.request_payload",forbidden)


def answer(q,label="equivalent",p=.99):
    return {"name":q["question_id"],"type":"choice","choice":label,"confidence":p,
        "probabilities":[{"value":v,"probability":p if v==label else (1-p)/(len(q["choices"])-1)} for v in q["choices"]]}


def receipt(p=.99):
    q=question({"query":"Shared","left":"Neural network","right":"Neural networks"},"entity")
    return parse(answer(q,p=p),q)


def test_same_argmax_crossing_frozen_merge_threshold_blocks_packing():
    r=packing_comparison({"q":receipt(.94)},{"q":receipt(.96)},{"q":"related"})
    assert r["agreement"]==1 and r["merge_authorized_agreement"]==0
    assert r["threshold_crossings_up"]==1 and r["synthetic_false_merges"]["newly_introduced"]==1
    assert r["max_absolute_probability_change"]==pytest.approx(.02)
    assert not packing_eligible([r],1)
    down=packing_comparison({"q":receipt(.96)},{"q":receipt(.94)},{"q":"equivalent"})
    assert down["threshold_crossings_down"]==1 and not packing_eligible([down],1)


def test_false_merge_blocks_packing_even_when_both_decisions_and_argmax_agree():
    r=packing_comparison({"q":receipt()},{"q":receipt()},{"q":"equivalent"},{"q":"distinct"})
    assert r["agreement"]==r["merge_authorized_agreement"]==1
    assert r["human_false_merges"]["grouped"]==1 and not packing_eligible([r],1)
    r=packing_comparison({"q":receipt()},{"q":receipt()},{"q":"equivalent"},{"q":"equivalent"})
    assert packing_eligible([r],1)


def test_row_f1_regression_cannot_hide_behind_unchanged_cell_f1():
    entries=[];outcomes={};historical={"tables":{}}
    for i in range(12):
        key=str(i);entries.append(({"slot":key,"record":{"record_id":str(i%6)}},))
        outcomes[key]={"status":"scored","rows":{"f1":.5},"fixed":{"lower":{"f1":.8}}}
        historical["tables"][key]={"semantic_row":{"f1":1.0},"semantic_cell":{"lower":{"f1":.8}}}
    m=table_comparison(entries,outcomes,historical)
    assert table_gate(m["semantic_cell"],definitive=False)
    assert not table_gate(m["semantic_row"],definitive=False)
    assert m["semantic_row"]["mean_absolute_f1_difference"]==.5


@pytest.mark.parametrize("path,label,category",[("row","different","false_identity"),
    ("text","contradictory","material_contradiction"),("numeric","contradictory","numeric_incompatibility")])
def test_critical_error_blocks_despite_small_mean_error(path,label,category):
    cases={"bad":("judge",{"path":path})}
    reviews={"bad":{"human_label":label,"human_credit":0}}
    # Even a small, wrong partial credit is an accepted critical contradiction.
    errors=critical_errors(cases,reviews,{}, {"bad":{"credit":1,"verdict":"partial"}})
    assert category in {e["category"] for e in errors}


def reference_fixture():
    eq=[];judge=[];reviews=[];decisions={};judged={};annotations={}
    for i in range(39):
        context={"query":"q"+str(i%3),"left":"A","right":"B"}
        c={"case_id":"e"+str(i),"kind":"entity","partition":"validation","instance":"q"+str(i%3),"context":context}
        eq.append(c);q=question(context,"entity");decisions[c["case_id"]]=parse(answer(q),q)
        annotations[c["case_id"]]={"label":"equivalent"}
        reviews.append({"case_id":c["case_id"],"suite":"equivalence","context":context,"human_label":"equivalent","review_status":"verified","reviewer":"Human"})
    for i in range(15):
        c={"case_id":"j"+str(i),"path":"text","context":{"kind":"cell","gold":"A","prediction":"A"},"reference":{"credit":100,"verdict":"equivalent"}}
        judge.append(c);judged[c["case_id"]]={"credit":100,"verdict":"equivalent"}
        reviews.append({"case_id":c["case_id"],"suite":"judge","context":c["context"],"human_label":"equivalent","human_credit":100,"review_status":"verified","reviewer":"Human"})
    assigned=[deepcopy(r) for r in reviews if r["case_id"] in {"e"+str(i) for i in range(36)}|{"j"+str(i) for i in range(12)}]
    table={"completed":12,"queries":6,"mean_absolute_f1_difference":0,"max_absolute_f1_difference":0,"rank_correlation":1}
    return {"cases":eq},{"cases":judge},annotations,decisions,judged,reviews,assigned,{"semantic_row":table,"semantic_cell":table}


def test_exact_initial_assignment_cannot_be_replaced_by_extra_reviews():
    eq,jp,ann,dec,judged,reviews,assignment,tables=reference_fixture()
    r=evaluate_references(eq,jp,ann,dec,judged,reviews,assignment=assignment,table_diagnostics=tables)
    assert r["exploratory_eligible"] and r["blind_assignment"]["additional_verified"]==6
    # Still 48 reviews, but three initial reviews are replaced with extra cases.
    subset=[r for r in reviews if r["case_id"] not in {"e0","e1","j0","j1","e2","j2"}]
    r=evaluate_references(eq,jp,ann,dec,judged,subset,assignment=assignment,table_diagnostics=tables)
    assert not r["exploratory_eligible"] and not r["preliminary_checks"]["exact_blind_assignment"]
    assert set(r["blind_assignment"]["missing"])=={"e0","e1","j0","j1","e2","j2"}


def test_critical_contradiction_gates_overall_validation_not_only_diagnostics():
    eq,jp,ann,dec,judged,reviews,assignment,tables=reference_fixture()
    r=next(r for r in reviews if r["case_id"]=="j0")
    r.update(human_label="contradictory",human_credit=0)
    judged["j0"]={"credit":1,"verdict":"partial"}
    result=evaluate_references(eq,jp,ann,dec,judged,reviews,assignment=assignment,table_diagnostics=tables)
    assert result["judge"]["human_mae"]<.01
    assert not result["preliminary_checks"]["no_critical_human_errors"] and not result["exploratory_eligible"]


def test_refusal_is_preserved_terminal_not_retried_and_importable(tmp_path):
    q=question({"query":"Q","left":"A","right":"B"},"entity")
    refusal={"type":"refusal","name":q["question_id"],"refusal":"Provider policy refusal"}
    transport=FixtureTransport({q["question_id"]:refusal})
    cache=DecisionCache(tmp_path/"a.db","plan",transport=transport);cache.authorize("1")
    for _ in range(3):cache.compare_all([q])
    r=cache.get(q)
    assert len(transport.calls)==1 and r["status"]=="refused" and r["raw_refusal"]==refusal
    assert merge_decision(r)["verification_status"]=="provider_refusal"
    assert cache.progress([q])["states"]=={"refused":1} and not cache.progress([q])["complete"]
    cache.close()
    other=DecisionCache(tmp_path/"b.db","plan")
    assert other.import_from(tmp_path/"a.db",q["namespace"])==1 and other.get(q)["status"]=="refused"
    other.close()


def test_partial_refusal_preserves_other_answers_and_never_retries_refused_question(tmp_path):
    qs=[question({"query":"Q","left":str(i),"right":"B"},"entity") for i in range(2)]
    t=FixtureTransport({qs[0]["question_id"]:answer(qs[0]),qs[1]["question_id"]:{"name":qs[1]["question_id"],"type":"refusal"}})
    c=DecisionCache(tmp_path/"cache.db","plan",transport=t);c.authorize("1")
    c.compare_all(qs);c.compare_all(qs)
    assert len(t.calls)==1 and c.get(qs[0])["status"]=="valid" and c.get(qs[1])["status"]=="refused"
    assert c.progress(qs)["states"]=={"valid":1,"refused":1}
    c.close()


def test_refusal_is_not_reasked_in_a_compatible_operational_phase(tmp_path):
    from deepreadUQ.decisions_pilot import decision_cache
    q=question({"query":"Q","left":"A","right":"B"},"entity")
    source=DecisionCache(tmp_path/"validation-verifier/comparisons.sqlite3","plan",transport=FixtureTransport({q["question_id"]:{"name":q["question_id"],"type":"refusal"}}))
    source.authorize("1");source.compare_all([q]);source.close()
    c,client=decision_cache({"plan_sha256":"plan"},tmp_path,"verification",None,False)
    c.transport=FixtureTransport({})
    c.compare_all([q])
    assert c.get(q)["status"]=="refused" and not c.transport.calls
    c.close()


def test_unmappable_refusal_is_retained_and_not_retried_as_a_technical_parse_error(tmp_path):
    q=question({"query":"Q","left":"A","right":"B"},"entity")
    t=FixtureTransport({q["question_id"]:{"name":None,"type":"refusal"}})
    c=DecisionCache(tmp_path/"cache.db","plan",transport=t);c.authorize("1")
    c.compare_all([q]);c.compare_all([q])
    assert len(t.calls)==1 and c.get(q) is None
    assert c.progress([q])["states"]=={"refusal_unmapped":1} and c.progress([q])["automatically_retryable"]==0
    c.close()


def test_query_bootstrap_preserves_clusters_and_wilson_is_not_overwritten():
    rows=[("one","equivalent",receipt()) for _ in range(30)]+[("two","distinct",receipt()) for _ in range(30)]
    ci=query_clustered_precision(rows,replicates=200)
    assert ci["clusters"]==2 and ci["p025"]==0 and ci["p975"]==1
    eq,jp,ann,dec,judged,reviews,assignment,tables=reference_fixture()
    r=evaluate_references(eq,jp,ann,dec,judged,reviews,assignment=assignment,table_diagnostics=tables)
    assert r["definitive_human_holdout"]["precision_ci_lower"]>.90
    assert r["definitive_human_holdout"]["precision_ci_lower"]!=.8
    assert r["definitive_human_holdout"]["query_clustered_precision"]["clusters"]==3


def smoke_fixture(prep):
    eq,jp,ann,dec,judged,reviews,assignment,tables=reference_fixture()
    # Actual annotation/correctness request shapes; no fields identifying a method.
    for c in eq["cases"]:c["context"].update(kind="entity",schema={})
    for c in jp["cases"]:c["context"].update(column={"name":"Result"},query="Query",numeric_rule=None)
    for r in assignment:r["context"]=deepcopy(next(c["context"] for c in (eq["cases"] if r["suite"]=="equivalence" else jp["cases"]) if c["case_id"]==r["case_id"]))
    save(prep/"equivalence-pack.json",eq);save(prep/"judge-pack.json",jp)
    save(prep/"human-audit-template.json",assignment)
    save(prep/"smoke.json",{"annotation_case":"e36","verifier_case":"e36","judge_case":"j12"})
    return {"plan_sha256":"plan"},eq,jp,assignment


def test_smoke_receipts_reused_without_extra_paid_slots_or_audit_exposure(tmp_path):
    from deepreadUQ.decisions_pilot import provider_smoke,batch_run,decision_cache,require_smoke
    from evaluation.decisions.adapters import annotation_request
    from experiments.batch_api import BatchQueue
    prep=tmp_path/"prep";root=tmp_path/"run"
    plan,eq,jp,assignment=smoke_fixture(prep)
    result=provider_smoke(plan,prep,root,None,live=False)
    assert result["complete"] and result["blind_audit_cases_exposed"]==0
    assert strict_json((root/"human-audit-assignment.json").read_bytes())==assignment
    assert list((root/"provider-smoke/responses/receipts").glob("*.jsonl"))
    # A simulated contract check never authorizes real bulk annotation.
    with pytest.raises(ValueError):require_smoke(plan,root)
    c=next(c for c in eq["cases"] if c["case_id"]=="e36")
    body=annotation_request(c["context"])
    results=batch_run(plan,root,"annotations",[{"slot":"e36","body":body}],None,False,
        lambda *args:pytest.fail("compatible smoke annotation was regenerated"),
        imports=[root/"provider-smoke/responses/comparisons.sqlite3"])
    assert results["e36"]["status"]=="completed"
    queue=BatchQueue(root/"annotations","plan",simulated=True)
    assert queue.ledger.db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]==0
    queue.close()
    cache,client=decision_cache(plan,root,"validation-verifier",None,False)
    q=question(c["context"],"entity")
    assert cache.get(q)["status"]=="valid"
    assert cache.ledger.db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]==0
    cache.close()


def test_smoke_fails_closed_when_true_usage_contract_is_missing_cache_fields(tmp_path,monkeypatch):
    from deepreadUQ.decisions_pilot import provider_smoke
    from experiments.batch_api import FixtureBatchTransport
    prep=tmp_path/"prep";root=tmp_path/"run";plan,*_=smoke_fixture(prep)
    original=FixtureBatchTransport.content
    def missing(self,file_id):
        rows=[strict_json(line) for line in original(self,file_id).splitlines()]
        for r in rows:r["response"]["body"]["usage"]["input_tokens_details"].pop("cache_write_tokens")
        return b"\n".join(canonical(r) for r in rows)
    monkeypatch.setattr(FixtureBatchTransport,"content",missing)
    result=provider_smoke(plan,prep,root,None,live=False)
    assert not result["complete"] and not (root/"provider-smoke/completion.json").exists()
    assert list((root/"provider-smoke/responses/receipts").glob("*.jsonl"))


def test_assignment_cannot_be_frozen_retroactively_after_luna_dispatch(tmp_path):
    from deepreadUQ.decisions_pilot import freeze_blind_assignment
    prep=tmp_path/"prep";root=tmp_path/"run";plan,*_=smoke_fixture(prep)
    q=question({"query":"Q","left":"A","right":"B"},"entity")
    c=DecisionCache(root/"validation-verifier/comparisons.sqlite3","plan",transport=FixtureTransport({q["question_id"]:answer(q)}))
    c.authorize("1");c.compare_all([q]);c.close()
    with pytest.raises(ValueError,match="retroactively"):
        freeze_blind_assignment(plan,prep,root)


def test_real_billing_reconciliation_and_import_never_duplicate_charges(tmp_path):
    from experiments.batch_api import BatchQueue,FixtureBatchTransport
    q=question({"query":"Q","left":"A","right":"B"},"entity")
    class Counted:
        def generate(self,body):
            raw=FixtureTransport({q["question_id"]:answer(q)}).generate(body)
            raw.pop("simulated");return raw
    cache=DecisionCache(tmp_path/"verifier.db","plan",transport=Counted());cache.authorize("1")
    cache.compare_all([q])
    assert tuple(cache.ledger.totals("plan"))==(10000,0)
    cache.close()
    body={"model":"gpt-6.1-terra","input":"test","max_output_tokens":2048}
    source=BatchQueue(tmp_path/"source","plan",transport=FixtureBatchTransport(lambda *args:'{}'),simulated=False)
    source.authorize("1");source.submit([{"slot":"one","body":body}]);source.collect()
    spent,held=source.ledger.totals("plan")
    assert spent>0 and held==0
    source.close()
    target=BatchQueue(tmp_path/"target","plan",transport=FixtureBatchTransport(lambda *args:pytest.fail("duplicate generation")),simulated=False)
    target.authorize("1")
    assert target.import_result(tmp_path/"source/comparisons.sqlite3","one",body)
    target.submit([{"slot":"one","body":body}])
    assert tuple(target.ledger.totals("plan"))==(0,0)
    target.close()


def test_recoverable_alignment_cannot_publish_completion_or_unlock_refinement(tmp_path,monkeypatch):
    from deepreadUQ import decisions_pilot as driver
    context={"query":"Q","schema":{},"kind":"entity","left":"Neural network","right":"Neural networks"}
    q=question(context,"entity");binding={"requests":{"one":context}}
    def align(plan,root,**kwargs):
        if kwargs.get("publish",True):save(root/"active-alignment.json",{"published":True})
        return binding
    monkeypatch.setattr(driver.core,"align",align)
    monkeypatch.setattr(driver,"fixtures_for",lambda *args,**kwargs:None)
    class Empty(FixtureTransport):
        def generate(self,body):
            raw=super().generate(body);raw["answers"]=[];return raw
    path=tmp_path/"verification/comparisons.sqlite3"
    first=True
    def factory(plan,root,phase,budget,live):
        nonlocal first
        cache=DecisionCache(path,"plan",transport=Empty({q["question_id"]:answer(q)}) if first else FixtureTransport({q["question_id"]:answer(q)}))
        cache.authorize("1")
        if first:
            native=cache.compare_all;calls=0
            def deferred(specs,**kwargs):
                nonlocal calls
                calls+=1
                if calls!=2:return native(specs,**kwargs)
            cache.compare_all=deferred
        first=False
        return cache,None
    monkeypatch.setattr(driver,"decision_cache",factory)
    result=driver.verifier({"plan_sha256":"plan"},tmp_path,None,live=False)
    assert not result["complete"] and result["automatically_retryable"]==1
    assert not (tmp_path/"verification/completion.json").exists() and not (tmp_path/"active-alignment.json").exists()
    with pytest.raises(ValueError,match="incomplete"):
        driver.refinement({"plan_sha256":"plan"},tmp_path,None,live=False)
    result=driver.verifier({"plan_sha256":"plan"},tmp_path,None,live=False)
    assert result["complete"] and (tmp_path/"verification/completion.json").exists()


def test_stale_completion_marker_cannot_override_new_incomplete_progress(tmp_path):
    from deepreadUQ.decisions_pilot import refinement
    save(tmp_path/"verification/completion.json",{"complete":True,"alignment_sha256":"old"})
    save(tmp_path/"verification/progress.json",{"complete":False,"automatically_retryable":1})
    with pytest.raises(ValueError,match="incomplete"):
        refinement({"plan_sha256":"plan"},tmp_path,None,live=False)
