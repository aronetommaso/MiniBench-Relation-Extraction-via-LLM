"""Directed relation and sentence evidence scoring for saved DocRED outputs."""

from collections import defaultdict

from .common import fingerprint, metrics


def relations(rows, *, use_first):
    by_triple = defaultdict(list)
    for index, row in enumerate(rows):
        by_triple[row["h"], row["r"], row["t"]].append((index, row["evidence"]))
    return {key: ([(i, evidence) for i, evidence in items],
                  set(items[0][1]) if use_first else {sentence for _, evidence in items for sentence in evidence})
            for key, items in by_triple.items()}


def evaluate(record, prediction, scope, vocabulary):
    gold = relations(record["labels"], use_first=False)
    pred = relations(prediction["relations"], use_first=True)
    matched = gold.keys() & pred.keys()
    details = []
    for key in sorted(gold.keys() | pred.keys()):
        gs, ge = gold.get(key, ([], set()))
        ps, pe = pred.get(key, ([], set()))
        h, r, t = key
        labels = [[mention["name"] for mention in record["vertexSet"][i]] for i in (h, t)]
        details.append({"relation_id": fingerprint([scope, "relation", key]), "assessment_id": scope,
                        "triple": list(key), "head_mentions": labels[0], "tail_mentions": labels[1],
                        "relation_name": vocabulary[r], "gold_occurrences": gs, "predicted_occurrences": ps,
                        "duplicate_predictions": max(0, len(ps) - 1), "gold_evidence": sorted(ge),
                        "gold_evidence_group": ("none" if not ge else "single_sentence" if len(ge) == 1 else "multi_sentence") if gs else None,
                        "predicted_evidence": sorted(pe),
                        "classification": "true_positive" if gs and ps else "false_negative" if gs else "false_positive",
                        "evidence": metrics(len(ge), len(pe), len(ge & pe)),
                        "source_sentences": [{"index": i, "tokens": record["sents"][i],
                                              "official_gold": i in ge, "predicted": i in pe} for i in sorted(ge | pe)]})

    def evidence(keys):
        gs = sum(len(gold[key][1]) for key in keys if key in gold)
        ps = sum(len(pred[key][1]) for key in keys if key in pred)
        credit = sum(len(gold[key][1] & pred[key][1]) for key in matched & keys)
        return metrics(gs, ps, credit)

    return {
        "relations": metrics(len(gold), len(pred), len(matched)),
        "evidence_end_to_end": evidence(gold.keys() | pred.keys()), "evidence_conditional": evidence(matched),
        "duplicate_predictions": sum(item["duplicate_predictions"] for item in details),
        "true_positives": len(matched), "false_positives": len(pred) - len(matched), "false_negatives": len(gold) - len(matched),
    }, details
