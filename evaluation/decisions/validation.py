"""Development-only reference packs and distinct exploratory/freeze gates."""

from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import mean
import json

from evaluation.common import canonical, fingerprint, strict_json
from experiments.persistence import save
from .protocol import EQUIVALENCE, question, merge_decision

PRELIMINARY = {"verifier_min_audited_merges": 10, "verifier_false_merges": 0, "verifier_macro_f1": .80,
    "judge_coverage": .95, "judge_verdict_agreement": .85, "judge_credit_agreement": .80, "judge_mae": .10,
    "human_judge_within_quarter": 10, "human_judge_cases": 12, "tables_completed": 10,
    "table_queries": 5, "table_mean_absolute_f1_difference": .05,"critical_errors":0,
    "packing_class_agreement":.99,"packing_merge_agreement":.99,"packing_false_merges":0}
DEFINITIVE = {"verifier_precision": .98, "verifier_precision_ci_lower": .90, "verifier_min_merges": 35,
    "verifier_false_merge_rate": .02, "verifier_recall": .50, "judge_verdict_agreement": .90,
    "judge_credit_agreement": .85, "judge_mae": .075, "judge_kappa": .80, "judge_weighted_kappa": .85,
    "table_mean_absolute_difference": .02, "table_max_absolute_difference": .05, "table_rank_correlation": .90,
    "verifier_human_holdout": 180, "judge_human_audit": 90}


def build_equivalence_pack(plan, binding, records):
    calibration = set()
    by_task = defaultdict(list)
    for r in records:
        by_task[r["task"]].append(r["record_id"])
    rng = Random(42)
    for ids in by_task.values():
        calibration.add(rng.choice(sorted(ids)))
    output = []
    for r in records:
        case = r["record_id"]
        result = binding["results"][case]
        partition = "calibration" if case in calibration else "validation"
        count = 10 if partition == "calibration" else 20
        for kind, group in (("entity", "entities"), ("record", "records"), ("cell", "values")):
            items = list(result["alignment"][group]["items"].values())
            pool = []
            for a, b in combinations(items, 2):
                if a["scope"] != b["scope"]:
                    continue
                context = {"kind": kind, "scope": a["scope"], "query": r["query"], "schema": r["table_schema"],
                           "left": a["value"], "right": b["value"]}
                pool.append((context, "sampled_predictions"))
            # Explicit, labeled provenance for challenge controls when actual independent
            # entity/record pairs are sparse. These are not additional sampled predictions.
            for i, a in enumerate(items):
                b = deepcopy(a["value"])
                if isinstance(b, list) and b and b[0] == "text":
                    b[1] = " "+b[1]+"  "
                elif isinstance(b, dict):
                    b["conditions"] = {**b.get("conditions", {}), "controlled_split": ["test"]}
                else:
                    continue
                pool.append(({"kind": kind, "scope": a["scope"], "query": r["query"], "schema": r["table_schema"],
                              "left": a["value"], "right": b}, "controlled_perturbation"))
            unique = {fingerprint(ctx): (ctx, provenance) for ctx, provenance in pool}
            if not items:
                raise ValueError(f"no generated {kind} values available for {case}")
            index = 0
            while len(unique) < count:
                original = items[index % len(items)]
                changed = deepcopy(original["value"])
                if isinstance(changed, dict):
                    changed["conditions"] = {**changed.get("conditions", {}), "controlled_condition": [f"variant {index+1}"]}
                elif isinstance(changed, list) and changed and changed[0] == "text":
                    changed[1] += f" (controlled variant {index+1})"
                else:
                    changed = ["text", f"Controlled alternative {index+1}: {changed}"]
                context = {"kind": kind, "scope": original["scope"], "query": r["query"], "schema": r["table_schema"],
                           "left": original["value"], "right": changed}
                unique[fingerprint(context)] = context, "controlled_perturbation"
                index += 1
            ranked = sorted(unique, key=lambda key: fingerprint([42, key]))
            if len(ranked) < count:
                raise ValueError(f"insufficient distinct {kind} controls for {case}: {len(ranked)}/{count}")
            for key in ranked[:count]:
                context, provenance = unique[key]
                output.append({"case_id": key, "instance": case, "task": r["task"], "partition": partition,
                    "kind": kind, "context": context, "provenance": provenance,
                    "reference_type": "synthetic_provisional", "annotation": None})
    if len(output) != 270 or Counter(x["partition"] for x in output) != {"calibration": 90, "validation": 180}:
        raise ValueError("unexpected equivalence pack support")
    return {"version": "independent-equivalence-pack-v1", "seed": 42,
            "annotator": {"model": "gpt-6.1-terra", "backend": "responses_batch", "reasoning": "low", "max_output_tokens": 2048},
            "independence": "Independent from Luna, not from historical Terra correctness judgments; unreviewed labels remain synthetic.",
            "cases": output, "calibration_instances": sorted(calibration), "threshold": .95,
            "sensitivity": [.8, .9, .95, .99], "preliminary": PRELIMINARY, "definitive": DEFINITIVE}


def historical_judge_pack(root, records):
    from evaluation.aoe_study.judge import Ledger
    from evaluation.aoe_semantic_posthoc.protocol import validate, request
    from evaluation.aoe_semantic_posthoc.runner import SETTINGS, audit_fixtures
    base = root / "expanded-refinement-semantic-v1"
    old = strict_json((base / "plan.json").read_bytes())
    queries = {r["query"] for r in records}
    wanted = {fingerprint(request(row["context"], SETTINGS)): row["context"] for row in old["requests"].values()
              if not row["replica"] and row["context"].get("query") in queries
              and set(row["groups"]) & {"selected", "refinement"} and row["stages"] != ["edits"]}
    results = {}
    with Ledger(base / "semantic-judge.sqlite3", read_only=True) as db:
        for row in db.db.execute("SELECT request,receipt FROM attempts WHERE state='completed' AND stage IN ('generate','retry')"):
            context = wanted.get(fingerprint(strict_json(row["request"])))
            if context is None:
                continue
            raw = strict_json(row["receipt"])
            try:
                label = validate(strict_json(raw["text"]), context)
            except (ValueError, KeyError, TypeError):
                continue
            key = fingerprint(context)
            path = "row" if context["kind"] == "row" else "list" if isinstance(context["gold"], list) else "numeric" if context.get("numeric_rule") else "text"
            results[key] = {"case_id": key, "context": context, "path": path, "reference": label,
                            "reference_type": "historical_model", "provenance": "archived_final_answer"}
    for context, credit in audit_fixtures():
        if isinstance(context.get("gold"), list):
            key = fingerprint(context)
            results[key] = {"case_id": key, "context": context, "path": "list", "reference": {"credit": credit, "verdict": "partial"},
                            "reference_type": "controlled_expected", "provenance": "controlled_list_not_real_final_answer"}
    # Only two residual numeric historical cases have validated original receipts.
    # Add an explicit controlled conversion so the 12-case human audit has three
    # numeric cases; never present this fixture as an additional real observation.
    numeric_control={"kind":"cell","task":"academic_1","query":"Report accuracy; explicit percentages and fractions use the same rate scale.",
        "column":{"name":"result","about":"Accuracy as a fraction or explicit percentage"},"keys":[{"method":"Control"},{"method":"Control"}],
        "gold":"92%","prediction":"Accuracy: 0.92","numeric_rule":{"kind":"numeric","absolute_tolerance":"0.000001","relative_tolerance":"0.000001"}}
    key=fingerprint(numeric_control)
    results[key]={"case_id":key,"context":numeric_control,"path":"numeric","reference":{"credit":100,"verdict":"equivalent"},
        "reference_type":"controlled_expected","provenance":"controlled_numeric_not_real_final_answer"}
    groups = defaultdict(list)
    for key, row in sorted(results.items()):
        groups[row["path"]].append(row)
    selected = []
    while any(groups.values()) and len(selected) < 270:
        for group in groups.values():
            if group and len(selected) < 270:
                selected.append(group.pop(0))
    return {"version": "final-answer-backend-validation-v1", "cases": selected,
            "real_structured_lists_available": False, "sampling": "round-robin by path, development final answers only"}


def audit_template(equivalence, judge, *, full=False):
    by_kind = defaultdict(list)
    for c in equivalence["cases"]:
        by_kind[c["kind"]].append(c)
    chosen = []
    for group in by_kind.values():
        ranked = sorted(group, key=lambda c: fingerprint([42, c["case_id"]]))
        selected = []
        selected.extend(c for c in ranked if c not in selected)
        chosen.extend(selected if full else selected[:12])
    groups = defaultdict(list)
    for c in judge["cases"]:
        groups[c["path"]].append(c)
    judged = [c for group in groups.values() for c in sorted(group, key=lambda c: fingerprint([42, c["case_id"]]))[:None if full else 3]]
    return [{"case_id": c["case_id"], "suite": suite, "context": c["context"], "human_label": None,
             "human_credit": None, "critical_categories":[], "reviewer": None, "review_status": "unreviewed"}
            for suite, cases in (("equivalence", chosen), ("judge", judged)) for c in cases]


def categorical_metrics(pairs):
    if not pairs:
        return {"support": 0, "accuracy": None, "macro_f1": None}
    labels = sorted({v for pair in pairs for v in pair})
    scores = []
    for label in labels:
        tp = sum(a == b == label for a, b in pairs)
        fp = sum(a != label and b == label for a, b in pairs)
        fn = sum(a == label and b != label for a, b in pairs)
        scores.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
    confusion=[{"reference":a,"predicted":b,"count":sum(x==a and y==b for x,y in pairs)} for a in labels for b in labels]
    result={"support": len(pairs), "accuracy": mean(a == b for a, b in pairs), "macro_f1": mean(scores),"confusion":confusion}
    if "equivalent" in labels:
        tp=sum(a==b=="equivalent" for a,b in pairs)
        proposed=sum(b=="equivalent" for a,b in pairs);actual=sum(a=="equivalent" for a,b in pairs)
        result.update(equivalent_precision=tp/proposed if proposed else None,equivalent_recall=tp/actual if actual else None,
            false_merge_rate=(proposed-tp)/proposed if proposed else None,false_split_rate=(actual-tp)/actual if actual else None)
    return result


def evaluate_references(equivalence, judge, annotations, decisions, judge_results, reviews, *, simulated=False, table_diagnostics=None, assignment=None):
    cases = {c["case_id"]: (suite,c) for suite, pack in (("equivalence",equivalence),("judge",judge)) for c in pack["cases"]}
    if len({r["case_id"] for r in reviews}) != len(reviews):
        raise ValueError("duplicate human audit case")
    for review in reviews:
        if review["case_id"] not in cases:
            raise ValueError("unknown human audit case")
        suite, case = cases[review["case_id"]]
        if review.get("suite") != suite or review.get("context") != case["context"]:
            raise ValueError("human audit context or suite changed")
        if not isinstance(review.get("critical_categories",[]),list) or set(review.get("critical_categories",[])) - {"false_identity","material_contradiction","numeric_incompatibility"}:
            raise ValueError("unknown critical human audit category")
        if review.get("review_status")=="verified":
            allowed=EQUIVALENCE if suite=="equivalence" else ("same","different") if case["path"]=="row" else ("equivalent","partial","contradictory","unrelated")
            if not review.get("reviewer") or review.get("human_label") not in allowed:
                raise ValueError("verified human review needs reviewer and an allowed semantic label")
            if suite=="judge" and (type(review.get("human_credit")) not in (int,float) or not 0<=review["human_credit"]<=100):
                raise ValueError("verified human judge credit must use 0..100")
    all_human = {r["case_id"]: r for r in reviews if r.get("review_status") == "verified" and r.get("reviewer")}
    assigned={r["case_id"] for r in assignment or []}
    if assignment:
        if len(assigned)!=48 or Counter(r["suite"] for r in assignment)!={"equivalence":36,"judge":12}:
            raise ValueError("preliminary blind assignment must contain exactly 36 verifier and 12 judge cases")
        for r in assignment:
            if r["case_id"] not in cases or r["context"]!=cases[r["case_id"]][1]["context"] or r["suite"]!=cases[r["case_id"]][0]:
                raise ValueError("blind assignment differs from reference packs")
    human = {key:r for key,r in all_human.items() if key in assigned}
    additional={key:r for key,r in all_human.items() if key not in assigned}
    pairs, audited, brier = [], [], []
    sensitivities = {str(t): {"authorized": 0, "reference_equivalent": 0} for t in (.8, .9, .95, .99)}
    for case in equivalence["cases"]:
        receipt = decisions.get(case["case_id"])
        proposal = annotations.get(case["case_id"])
        if not receipt or receipt.get("status")!="valid" or not proposal:
            continue
        label = proposal["label"]
        pairs.append((label, receipt["selected_class"]))
        brier.append(sum((receipt["probabilities"][c] - int(label == c))**2 for c in EQUIVALENCE))
        for threshold, counts in sensitivities.items():
            if merge_decision(receipt, float(threshold))["merge_authorized"]:
                counts["authorized"] += 1
                counts["reference_equivalent"] += label == "equivalent"
        review = human.get(case["case_id"])
        if review and review["human_label"] in EQUIVALENCE:
            audited.append((review["human_label"], receipt))
    accepted = [(label, r) for label, r in audited if merge_decision(r)["merge_authorized"]]
    false = sum(label != "equivalent" for label, _ in accepted)
    hmetrics = categorical_metrics([(label, r["selected_class"]) for label, r in audited])
    jrows = [(case, judge_results.get(case["case_id"])) for case in judge["cases"]]
    known = [(case, r) for case, r in jrows if r is not None]
    differences = [abs(c["reference"]["credit"]-r["credit"])/100 for c, r in known]
    jhuman = [(human[c["case_id"]], r) for c, r in known if c["case_id"] in human and human[c["case_id"]].get("human_credit") is not None]
    if any(type(h["human_credit"]) not in (int, float) or not 0 <= h["human_credit"] <= 100 for h, _ in jhuman):
        raise ValueError("human credit must use the recorded 0..100 scale")
    j = {"support": len(known), "planned": len(jrows), "coverage": len(known)/len(jrows) if jrows else 0,
         "verdict_agreement": mean(c["reference"]["verdict"] == r["verdict"] for c, r in known) if known else None,
         "credit_agreement": mean(d == 0 for d in differences) if differences else None,
         "mae": mean(differences) if differences else None,
         "human_support": len(jhuman), "human_within_quarter": sum(abs(h["human_credit"]-r["credit"]) <= 25 for h, r in jhuman),
         "human_mae": mean(abs(h["human_credit"]-r["credit"])/100 for h, r in jhuman) if jhuman else None}
    j["historical_verdict_kappa"]=agreement_kappa([(c["reference"]["verdict"],r["verdict"]) for c,r in known])
    j["historical_credit_weighted_kappa"]=agreement_kappa([(c["reference"]["credit"],r["credit"]) for c,r in known],weighted=True)
    j["confusion"]=categorical_metrics([(c["reference"]["verdict"],r["verdict"]) for c,r in known])
    j["by_path"]={path:{"support":sum(c["path"]==path for c,r in known),
        "mae":mean(abs(c["reference"]["credit"]-r["credit"])/100 for c,r in known if c["path"]==path)
        if any(c["path"]==path for c,r in known) else None} for path in ("row","text","numeric","list")}
    checks = {"not_simulated": not simulated, "annotations_complete":len(annotations)==len(equivalence["cases"]),
        "exact_blind_assignment":len(assigned)==48 and set(human)==assigned,
        "human_verifier_support":len(audited)==36,"verifier_support": len(accepted) >= 10,
        "no_audited_false_merge": false == 0, "verifier_macro_f1": (hmetrics["macro_f1"] or 0) >= .8,
        "judge_coverage": j["coverage"] >= .95, "judge_agreement": (j["verdict_agreement"] or 0) >= .85,
        "credit_agreement": (j["credit_agreement"] or 0) >= .8, "credit_mae": j["mae"] is not None and j["mae"] <= .10,
        "human_judge_support": j["human_support"] == 12, "human_judge_agreement": j["human_within_quarter"] >= 10,
        "human_judge_mae": j["human_mae"] is not None and j["human_mae"] <= .10,
        **{"full_tables_"+metric:table_gate((table_diagnostics or {}).get(metric),definitive=False) for metric in ("semantic_row","semantic_cell")}}
    critical=critical_errors(cases,all_human,decisions,judge_results)
    checks["no_critical_human_errors"]=not critical
    holdout_rows = [(c["instance"],all_human[c["case_id"]]["human_label"],decisions[c["case_id"]]) for c in equivalence["cases"]
        if c["partition"]=="validation" and c["case_id"] in all_human and (decisions.get(c["case_id"]) or {}).get("status")=="valid"
        and all_human[c["case_id"]].get("human_label") in EQUIVALENCE]
    holdout=[(label,r) for case,label,r in holdout_rows]
    authorized = [(label,r) for label,r in holdout if merge_decision(r)["merge_authorized"]]
    true = sum(label=="equivalent" for label,r in authorized)
    n = len(authorized)
    precision = true/n if n else None
    # Wilson lower 95% bound: descriptive, not model-agreement evidence.
    wilson_lower = ((precision+1.96**2/(2*n)-1.96*((precision*(1-precision)/n+1.96**2/(4*n*n))**.5))/(1+1.96**2/n)) if n else None
    clustered=query_clustered_precision(holdout_rows)
    positives = sum(label=="equivalent" for label,r in holdout)
    recall = true/positives if positives else None
    extended_jhuman=[(all_human[c["case_id"]],r) for c,r in known if c["case_id"] in all_human]
    human_judge_pairs = [(h.get("human_label"),r["verdict"]) for h,r in extended_jhuman if h.get("human_label")]
    kappa = agreement_kappa(human_judge_pairs)
    credit_kappa = agreement_kappa([(h["human_credit"],r["credit"]) for h,r in extended_jhuman], weighted=True)
    td = table_diagnostics or {}
    definitive_checks = {"not_simulated":not simulated,"human_holdout":len(holdout)>=180,"authorized_merges":n>=35,
        "precision":precision is not None and precision>=.98,"precision_ci_wilson":wilson_lower is not None and wilson_lower>=.90,
        "precision_ci_query_clustered":clustered["p025"] is not None and clustered["p025"]>=.90,
        "false_merge_rate":precision is not None and 1-precision<=.02,"recall":recall is not None and recall>=.50,
        "human_judge_support":len(extended_jhuman)>=90,
        "human_verdict_agreement":bool(human_judge_pairs) and mean(a==b for a,b in human_judge_pairs)>=.90,
        "human_credit_agreement":bool(extended_jhuman) and mean(h["human_credit"]==r["credit"] for h,r in extended_jhuman)>=.85,
        "human_mae":bool(extended_jhuman) and mean(abs(h["human_credit"]-r["credit"])/100 for h,r in extended_jhuman)<=.075,
        "judge_kappa":kappa is not None and kappa>=.80,"judge_weighted_kappa":credit_kappa is not None and credit_kappa>=.85,
        **{"full_tables_"+metric:table_gate(td.get(metric),definitive=True) for metric in ("semantic_row","semantic_cell")}}
    definitive = all(definitive_checks.values()) and all(checks.values())
    partitions = {partition:categorical_metrics([(annotations[c["case_id"]]["label"],decisions[c["case_id"]]["selected_class"])
        for c in equivalence["cases"] if c["partition"]==partition and c["case_id"] in annotations and (decisions.get(c["case_id"]) or {}).get("status")=="valid"])
        for partition in ("calibration","validation")}
    calibration=[]
    for lower in (0,.2,.4,.6,.8):
        values=[(annotations[c["case_id"]]["label"]=="equivalent",decisions[c["case_id"]]["probabilities"]["equivalent"])
            for c in equivalence["cases"] if c["case_id"] in annotations and (decisions.get(c["case_id"]) or {}).get("status")=="valid"
            and lower<=decisions[c["case_id"]]["probabilities"]["equivalent"]<lower+.2+ (1e-9 if lower==.8 else 0)]
        calibration.append({"lower":lower,"upper":lower+.2,"support":len(values),"mean_probability":mean(p for y,p in values) if values else None,
            "synthetic_equivalent_rate":mean(y for y,p in values) if values else None})
    return {"threshold": .95, "synthetic_reference_metrics": categorical_metrics(pairs), "by_partition_synthetic":partitions,"human_verifier": hmetrics,
        "synthetic_calibration_bins":calibration,"verifier_coverage":len(pairs)/len(equivalence["cases"]) if equivalence["cases"] else 0,
        "self_evaluation_bias":"Luna generates and judges. Terra agreement is not evidence that self-evaluation bias is absent; cross-generator audit remains unavailable.",
        "audited_authorized_merges": len(accepted), "audited_false_merges": false,
        "brier_against_synthetic_proposals": mean(brier) if brier else None, "threshold_sensitivity": sensitivities,
        "judge": j, "preliminary_checks": checks, "exploratory_eligible": all(checks.values()),
        "blind_assignment":{"expected":len(assigned),"verified":len(human),"missing":sorted(assigned-set(human)),"additional_verified":len(additional),"additional_ids":sorted(additional)},
        "critical_errors":critical,"additional_review_critical_errors":[e for e in critical if e["case_id"] in additional],
        "definitive_checks":definitive_checks,"definitive_human_holdout":{"support":len(holdout),"merges":n,"precision":precision,"precision_ci_lower":wilson_lower,"query_clustered_precision":clustered,"recall":recall},
        "definitive_validated": definitive, "methodology_freeze": definitive,
        "definitive_targets": DEFINITIVE, "note": "Small human audit and model agreement cannot establish definitive validation."}


def agreement_kappa(pairs, *, weighted=False):
    if not pairs:
        return None
    labels = sorted({x for pair in pairs for x in pair})
    if len(labels)<2:
        return None
    weights = lambda a,b: ((labels.index(a)-labels.index(b))/(len(labels)-1))**2 if weighted else int(a!=b)
    actual = mean(weights(a,b) for a,b in pairs)
    left,right=Counter(a for a,b in pairs),Counter(b for a,b in pairs)
    expected=sum(left[a]*right[b]*weights(a,b) for a in labels for b in labels)/len(pairs)**2
    return 1-actual/expected if expected else None


def critical_errors(cases, reviews, decisions, judge_results):
    errors=[]
    for key,review in reviews.items():
        suite,case=cases[key]
        result=(decisions if suite=="equivalence" else judge_results).get(key)
        accepted=merge_decision(result)["merge_authorized"] if suite=="equivalence" else bool(result and result["credit"]>0)
        if suite=="judge" and case["path"]=="row" and result and result["verdict"]=="same":accepted=True
        if not accepted:continue
        categories=set(review.get("critical_categories",[]))
        if suite=="judge":
            if case["path"]=="row" and review["human_label"]=="different":categories.add("false_identity")
            if review["human_label"]=="contradictory":
                categories.add("material_contradiction")
                if case["path"]=="numeric":categories.add("numeric_incompatibility")
        elif review["human_label"]!="equivalent":
            context=case["context"]
            if case["kind"] in {"entity","record"}:categories.add("false_identity")
            from deepreadUQ.semantic_alignment import guards
            conflict=guards(context["left"],context["right"])
            if conflict in {"numeric_or_setting_conflict","unit_conflict"}:categories.add("numeric_incompatibility")
            if conflict=="negation_or_direction_conflict":categories.add("material_contradiction")
        for category in sorted(categories):
            errors.append({"case_id":key,"suite":suite,"category":category,"human_label":review["human_label"],
                "model_label":result.get("selected_class",result.get("verdict")),"credit":result.get("credit")})
    return errors


def query_clustered_precision(rows, *, replicates=2000, seed=42):
    """Resample complete queries, preserving within-query dependence of comparisons."""
    groups=defaultdict(list)
    for query,label,receipt in rows:
        groups[query].append((label,receipt))
    rng=Random(seed);draws=[]
    keys=sorted(groups)
    if len(keys)>=2:
        for _ in range(replicates):
            accepted=[label=="equivalent" for key in rng.choices(keys,k=len(keys)) for label,r in groups[key] if merge_decision(r)["merge_authorized"]]
            if accepted:draws.append(mean(accepted))
    draws.sort()
    return {"clusters":len(keys),"comparisons":len(rows),"replicates":replicates,"usable_replicates":len(draws),
        "p025":draws[int(.025*len(draws))] if draws else None,"p975":draws[min(len(draws)-1,int(.975*len(draws)))] if draws else None,
        "method":"query-cluster percentile bootstrap, ratio of authorized true merges",
        "limitation":"Only six development queries, three in the query-disjoint validation partition. Intervals are unstable and may degenerate when no false merges are observed; they cannot establish broad generalization."}


def table_gate(metrics, *, definitive):
    if not metrics or metrics.get("completed",0)<10 or metrics.get("queries",0)<5:return False
    error=metrics.get("mean_absolute_f1_difference")
    if error is None or error>(.02 if definitive else .05):return False
    return not definitive or (metrics.get("max_absolute_f1_difference") is not None and metrics["max_absolute_f1_difference"]<=.05
        and metrics.get("rank_correlation") is not None and metrics["rank_correlation"]>=.90)


def table_comparison(entries, outcomes, historical):
    from evaluation.final_answer_metrics import correlation
    output={}
    for metric in ("semantic_row","semantic_cell"):
        pairs={};queries=set()
        for slot,*_ in entries:
            key=slot["slot"];current=outcomes[key];old=historical["tables"][key]
            if current["status"]!="scored":continue
            a=current["rows"]["f1"] if metric=="semantic_row" else current["fixed"]["lower"]["f1"]
            b=old["semantic_row"]["f1"] if metric=="semantic_row" else old["semantic_cell"]["lower"]["f1"]
            if a is None or b is None:continue
            pairs[key]={"new":a,"historical":b,"difference":a-b,"instance":slot["record"]["record_id"]}
            queries.add(slot["record"]["record_id"])
        values=list(pairs.values());errors=[abs(v["difference"]) for v in values]
        output[metric]={"completed":len(values),"planned":len(entries),"queries":len(queries),"paired_slots":pairs,
            "mean_absolute_f1_difference":mean(errors) if errors else None,"max_absolute_f1_difference":max(errors) if errors else None,
            "rank_correlation":correlation([v["new"] for v in values],[v["historical"] for v in values]) if values else None}
    return output


def packing_comparison(reference, result, labels, human_labels=None):
    """Agreement of operational merges, not just the predicted argmax."""
    common=[key for key,r in result.items() if r and r.get("status")=="valid" and reference.get(key) and reference[key].get("status")=="valid"]
    changes=[]
    for key in common:
        a,b=reference[key],result[key]
        first,second=merge_decision(a)["merge_authorized"],merge_decision(b)["merge_authorized"]
        deltas={label:b["probabilities"][label]-a["probabilities"][label] for label in EQUIVALENCE}
        changes.append({"question_id":key,"argmax_equal":a["selected_class"]==b["selected_class"],"merge_equal":first==second,
            "baseline_merge":first,"grouped_merge":second,"crossed_up":not first and second,"crossed_down":first and not second,
            "probability_deltas":deltas,"total_variation":sum(abs(v) for v in deltas.values())/2,
            "equivalent_probability_delta":deltas["equivalent"],
            "baseline_p_equivalent":a["probabilities"]["equivalent"],"grouped_p_equivalent":b["probabilities"]["equivalent"]})
    def false_merges(references):
        supported=[r for r in changes if r["question_id"] in references]
        return {"support":len(supported),"baseline":sum(r["baseline_merge"] and references[r["question_id"]]!="equivalent" for r in supported),
            "grouped":sum(r["grouped_merge"] and references[r["question_id"]]!="equivalent" for r in supported),
            "newly_introduced":sum(r["crossed_up"] and references[r["question_id"]]!="equivalent" for r in supported)}
    return {"support":len(common),"agreement":mean(r["argmax_equal"] for r in changes) if changes else None,
        "merge_authorized_agreement":mean(r["merge_equal"] for r in changes) if changes else None,"threshold":.95,
        "threshold_crossings_up":sum(r["crossed_up"] for r in changes),"threshold_crossings_down":sum(r["crossed_down"] for r in changes),
        "mean_absolute_probability_change":mean(abs(v) for r in changes for v in r["probability_deltas"].values()) if changes else None,
        "max_absolute_probability_change":max((abs(v) for r in changes for v in r["probability_deltas"].values()),default=None),
        "mean_total_variation":mean(r["total_variation"] for r in changes) if changes else None,
        "synthetic_false_merges":false_merges(labels),"human_false_merges":false_merges(human_labels or {}),
        "effective_false_merges":false_merges({**labels,**(human_labels or {})}),"comparisons":changes}


def packing_eligible(records, support):
    return bool(records) and all(r["support"]==support and r["agreement"]>=.99 and r["merge_authorized_agreement"]>=.99
        and r["effective_false_merges"]["grouped"]==0 for r in records)
