"""Build blind calibration packs and verify independent annotations."""

from collections import Counter
from math import sqrt
from random import Random
import re
from statistics import mean

from ..common import fingerprint

CLASSES = {"row": ("same", "different", "abstain"),
           "cell": ("equivalent", "partial", "contradictory", "unrelated", "abstain")}
CELL_EXAMPLES = (
    ("equivalent", "No improvement in symptoms.", "Symptoms did not improve.", "Outcome", False),
    ("equivalent", "Accuracy: 0.82", "82% accuracy", "Reported accuracy", True),
    ("partial", ["A", "B", "C", "D"], ["A", "B", "C"], "Recorded interventions", False),
    ("partial", "Decreased pain and improved mobility.", "Pain decreased.", "Outcome", False),
    ("contradictory", "F1: 0.8 on test", "Accuracy: 0.8 on test", "Reported performance", True),
    ("contradictory", "No observed reaction.", "Severe reaction.", "Reaction", False),
    ("contradictory", "IoU: 0.74 on test", "IoU: 0.74 on validation", "Reported performance", True),
    ("unrelated", "Cites the source for the loss design.", "The authors used three GPUs.", "Citation context", False),
    ("abstain", "An ensemble reached 75%; a single model reached 72%.", "75%", "Single model accuracy", True),
    ("abstain", "Stable while receiving intervention X.", "Stable, timing unspecified.", "On-treatment status", False),
)


def synthetic(kind, verdict, index, partition):
    # Disjoint synthetic scenarios and evidence wording across partitions.
    code = f"{'Cedar' if partition == 'development' else 'Birch'}-{index:02d}"
    if kind == "row":
        if partition == "development":
            original = {"study": f"{code} evaluation", "condition": "single model on test split"}
            candidate = {"study": f"Evaluation {code}", "condition": {
                "same": "test, single model", "different": "ensemble on test split",
                "abstain": "test, model setting unspecified"}[verdict]}
        else:
            original = {"study": f"{code} follow-up", "condition": "after treatment ends"}
            candidate = {"study": f"Follow-up {code}", "condition": {
                "same": "post-treatment", "different": "during treatment",
                "abstain": "follow-up time unspecified"}[verdict]}
        return {"kind": "row", "task": "controlled_identity", "query": "Identify the stated study and condition.",
                "keys": [{"name": "study", "about": "Named study"}, {"name": "condition", "about": "Relevant setting"}],
                "gold": original, "prediction": candidate}
    pool = [example for example in CELL_EXAMPLES if example[0] == verdict]
    _, gold, pred, name, numeric = pool[index % len(pool)]
    if isinstance(gold, list):
        gold, pred = ([code + "-" + item for item in values] for values in (gold, pred))
    elif numeric:
        # The value pair varies as well as the case context. Preserve the percent/fraction relationship.
        offset = index + (60 if partition == "heldout" else 0)
        def replace_number(match):
            raw = match[0]
            is_fraction = raw.startswith("0.")
            shifted = (int(raw[2:] if is_fraction else raw) + offset) % 80 + 10
            return f"0.{shifted:02d}" if is_fraction else str(shifted)

        def shifted(text):
            return re.sub(r"0\.\d+|\d+(?=%)", replace_number, text)
        gold, pred = shifted(gold), shifted(pred)
        if partition == "heldout":
            gold, pred = "Held-out setting: " + gold, "Held-out setting: " + pred
    else:
        scope = "Initial visit" if partition == "development" else "Follow-up"
        gold, pred = f"{scope}, case {code}: {gold}", f"{scope} for {code}: {pred}"
    return {"kind": "cell", "task": "controlled_comparison",
            "query": f"Compare reported values for synthetic case {code}.",
            "column": {"name": name, "about": "The reported value for the stated condition."},
            "keys": [{"case": code}, {"case": code}], "gold": gold, "prediction": pred,
            "numeric_rule": {"kind": "numeric", "absolute_tolerance": "0.000001", "relative_tolerance": "0.000001"}
            if numeric else None}


def pair_id(context):
    return fingerprint([context["kind"], context["gold"], context["prediction"]])


def make_pack(pilot, seed):
    rng = Random(seed)
    by_source = {}
    seen = set()
    for source, context in sorted(pilot, key=lambda a: (a[0], fingerprint(a[1]))):
        identity = pair_id(context)
        if identity not in seen:
            by_source.setdefault(source, {}).setdefault(context["kind"], []).append(context)
            seen.add(identity)
    sources = sorted(by_source)
    rng.shuffle(sources)
    if len(sources) < 2:
        raise ValueError("calibration requires at least two distinct pilot source groups")
    middle = len(sources) // 2
    private, public, observations = [], [], set()
    for partition, groups in (("development", sources[:middle]), ("heldout", sources[middle:])):
        for kind, labels in CLASSES.items():
            raw = [(source, item) for source in groups for item in by_source[source].get(kind, [])]
            rng.shuffle(raw)
            pilot_count = min(12, len(raw))
            categories = (["same"] * 21 + ["different"] * 21 + ["abstain"] * 6 if kind == "row"
                          else [label for label in labels for _ in range(10)][:48])
            controlled = categories + [labels[i % len(labels)] for i in range(60 - pilot_count - len(categories))]
            cases = [(source, item, None) for source, item in raw[:pilot_count]]
            cases += [(f"fixture-{partition}", synthetic(kind, label, i, partition), label)
                      for i, label in enumerate(controlled)]
            rng.shuffle(cases)
            for i, (source, context, expected) in enumerate(cases):
                key = fingerprint(context)
                observation = pair_id(context)
                if observation in observations:
                    raise ValueError("duplicate calibration observation")
                observations.add(observation)
                public.append({"case_id": key, "context": context})
                private.append({"case_id": key, "context": context, "partition": partition, "source_group": source,
                                "controlled_verdict": expected, "repeated": partition == "heldout" and i < 24})
    rng.shuffle(public)
    pack = {"schema": "aoe-calibration-pack-v1", "seed": seed, "cases": public}
    return {**pack, "pack_sha256": fingerprint(pack)}, private


def human_label(value, kind):
    if not isinstance(value, dict) or set(value) != {"verdict", "score"} or value["verdict"] not in CLASSES[kind]:
        raise ValueError("invalid human annotation")
    verdict, credit = value["verdict"], value["score"]
    if verdict == "abstain":
        if credit is not None:
            raise ValueError("human abstention has a score")
    elif (type(credit) not in (int, float) or not 0 <= credit <= 1
          or (verdict in ("same", "equivalent") and credit != 1)
          or (verdict in ("different", "contradictory", "unrelated") and credit != 0)
          or (verdict == "partial" and not 0 < credit < 1)):
        raise ValueError("human verdict and score differ")
    return value


def reference(pack, cases, first, second, adjudication):
    expected = {case["case_id"]: case["context"]["kind"] for case in cases}
    for review in (first, second):
        if (review["pack_sha256"] != pack["pack_sha256"] or not isinstance(review["reviewer"], str)
                or not review["reviewer"].strip() or not isinstance(review["labels"], dict)
                or not expected.keys() <= review["labels"].keys()
                or not review["labels"].keys() <= {row["case_id"] for row in pack["cases"]}):
            raise ValueError("review does not match the calibration pack")
    if first["reviewer"].strip().casefold() == second["reviewer"].strip().casefold():
        raise ValueError("two distinct reviewers are required")
    disputes = {key for key in expected if first["labels"][key] != second["labels"][key]}
    if (adjudication["pack_sha256"] != pack["pack_sha256"] or not isinstance(adjudication["reviewer"], str)
            or not adjudication["reviewer"].strip() or not isinstance(adjudication["labels"], dict)
            or adjudication["labels"].keys() != disputes):
        raise ValueError("adjudication must cover exactly the current partition's reviewer disagreements")
    result = {}
    for key, kind in expected.items():
        a = human_label(first["labels"][key], kind)
        b = human_label(second["labels"][key], kind)
        result[key] = (a, b, human_label(adjudication["labels"][key], kind) if key in disputes else a)
    return result


def ratio(a, b):
    return a / b if b else None


def interval(k, n):
    if not n:
        return None
    share = k / n
    z = 1.959964
    center = (share + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * sqrt((share * (1 - share) + z * z / (4 * n)) / n) / (1 + z * z / n)
    return [max(0, center - margin), min(1, center + margin)]


def agreement(answers, kind):
    classes = (*CLASSES[kind], "unresolved")
    confusion = {a: dict.fromkeys(classes, 0) for a in classes}
    for left, right in answers:
        confusion[left["verdict"]][right["verdict"]] += 1
    n = len(answers)
    human = {a: sum(confusion[a].values()) for a in classes}
    predicted = {a: sum(confusion[b][a] for b in classes) for a in classes}
    observed = ratio(sum(confusion[a][a] for a in classes), n)
    expected = sum(human[a] * predicted[a] for a in classes) / n**2 if n else 1
    positive = "same" if kind == "row" else "equivalent"
    determinate = [a for a in CLASSES[kind] if a != "abstain"]
    denom = sum(human[a] for a in determinate)
    correct = sum(confusion[a][a] for a in determinate)
    false = sum(confusion[a][positive] for a in determinate if a != positive)
    negative = denom - human[positive]
    differences = [abs(a["score"] - b["score"]) for a, b in answers
                   if a["score"] is not None and b["score"] is not None]
    return {"count": n, "counts_by_human_class": human, "confusion_matrix": confusion, "agreement_all": observed,
            "cohens_kappa": (observed - expected) / (1 - expected) if expected != 1 else None,
            "agreement_determinate": ratio(correct, denom), "agreement_95_ci": interval(correct, denom),
            "false_equivalence_rate": ratio(false, negative), "false_equivalence_95_ci": interval(false, negative),
            "per_class": {a: {"precision": ratio(confusion[a][a], predicted[a]),
                              "recall": ratio(confusion[a][a], human[a])} for a in classes},
            "abstention_rate": ratio(predicted["abstain"], n), "unresolved_rate": ratio(predicted["unresolved"], n),
            "score_mae": mean(differences) if differences else None, "mae_count": len(differences)}


def calibration_report(pack, cases, first, second, adjudication, decision, partition):
    cases = [row for row in cases if row["partition"] == partition]
    references = reference(pack, cases, first, second, adjudication)
    scores = {}
    resolved = True
    for kind in CLASSES:
        cases_kind = [row for row in cases if row["context"]["kind"] == kind]
        reviewers, judgments, repeated = [], [], []
        for row in cases_kind:
            a, b, gold = references[row["case_id"]]
            primary = decision(row["context"], 0) or {"verdict": "unresolved", "score": None}
            resolved &= primary["verdict"] != "unresolved"
            reviewers.append((a, b))
            judgments.append((gold, primary))
            if row["repeated"]:
                replica = decision(row["context"], 1) or {"verdict": "unresolved", "score": None}
                resolved &= replica["verdict"] != "unresolved"
                repeated.append((primary, replica))
        judge = agreement(judgments, kind)
        count = judge["counts_by_human_class"]
        positive = "same" if kind == "row" else "equivalent"
        enough = (len(cases_kind) >= 30 and count[positive] >= 10 and
                  sum(count[c] for c in CLASSES[kind] if c not in (positive, "abstain")) >= 10
                  and (kind == "row" or all(count[c] >= 5 for c in ("partial", "contradictory", "unrelated"))))
        passed = (enough and judge["agreement_determinate"] is not None
                  and judge["agreement_determinate"] >= 0.8 and judge["false_equivalence_rate"] is not None
                  and judge["false_equivalence_rate"] <= 0.1)
        scores[kind] = {"judge_vs_adjudicated": judge, "reviewer_a_vs_b": agreement(reviewers, kind),
                        "repeat_stability": agreement(repeated, kind) if repeated else None,
                        "class_coverage_passed": enough, "thresholds_passed": passed}
    return {"schema": "aoe-calibration-report-v1", "partition": partition,
            "pack_sha256": pack["pack_sha256"], "reviewers": [first["reviewer"], second["reviewer"]],
            "review_hashes": [fingerprint(a) for a in (first, second, adjudication)],
            "adjudicated_cases": len(cases), "fully_observed": resolved, "metrics": scores,
            "gate_passed": partition == "heldout" and resolved and all(s["thresholds_passed"] for s in scores.values())}
