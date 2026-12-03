"""Secondary, deterministic Methodology Performance audit with explicit evidence review."""

from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path, PurePosixPath
import re
import unicodedata

import benchmark
import evaluate
from evaluation.cells import column_policy, missing_kind
from evaluation.common import canonical, digest_bytes, fingerprint, strict_json
from prompts import validate_prediction


VERSION = "aoe-methodology-contextual-audit-v1"
TASK = "academic_1"
NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
VALUE = rf"(?P<number>{NUMBER})\s*(?P<percent>%?)"
METRIC = r"(?P<metric>accuracy|iou|f1|error rate)"
DATASET = r"(?P<dataset>[\w.-]+)"
SPLIT = r"(?:\s*\((?P<split>[^()]+)\))?"
SCALAR = re.compile(VALUE)
CONTEXTUAL = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    rf"{VALUE}\s+{METRIC}\s+on\s+(?:the\s+)?{DATASET}(?:\s+dataset)?{SPLIT}",
    rf"{METRIC}:\s*{VALUE}\s+on\s+(?:the\s+)?{DATASET}(?:\s+dataset)?{SPLIT}",
    rf"{DATASET}\s+{METRIC}:\s*{VALUE}{SPLIT}",
))
REVIEW_STATUSES = {"supported_addition", "unsupported_addition", "incorrect_value", "text_equivalent"}
SCALES = {"percentage_points", "proportion", "absolute"}


def register(sub):
    parser = sub.add_parser("methodology", help="Run the versioned secondary evidence audit.")
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--counterpart", type=Path, help="Required for test evaluation of both regimes together.")
    parser.add_argument("--reviews", type=Path, help="Optional independently verified source-evidence decisions.")
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(handler=run)


def text(value):
    return " ".join(unicodedata.normalize("NFC", value).split()).casefold()


def row_key(row, filenames):
    title, method = row["paper_name"], row["method"]
    if not isinstance(title, str) or not text(title) or not isinstance(method, str) or not text(method):
        return None
    title = text(title)
    if title.endswith(".md") and title in filenames:
        title = title[:-3]
    return title, text(method)


def align(gold, pred, documents):
    filenames = {text(PurePosixPath(doc["source_path"]).name) for doc in documents}
    groups = defaultdict(lambda: ([], []))
    for side, rows in enumerate((gold, pred)):
        for index, row in enumerate(rows):
            key = row_key(row, filenames)
            groups[key if key is not None else (None, side, index)][side].append(index)
    return groups


def parse_value(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    rendered = str(value).strip()
    scalar = SCALAR.fullmatch(rendered)
    context = next((match for rule in CONTEXTUAL if (match := rule.fullmatch(rendered))), None) if not scalar else None
    found = scalar or context
    if not found:
        return None
    labels = context.groupdict() if context else {}
    return {"number": Decimal(found["number"]), "percent": bool(found["percent"]),
            **{name: text(labels[name]) if labels.get(name) else None for name in ("metric", "dataset", "split")}}


def numeric(gold, prediction, context):
    expected, actual = parse_value(gold), parse_value(prediction)
    if not expected or not actual:
        return "unresolved_numeric_representation"
    if not expected["metric"] and not actual["metric"] and expected["percent"] == actual["percent"] and context is None:
        return "equal_reported_scalar" if expected["number"] == actual["number"] else "incorrect_value"
    if context is None:
        return "unresolved_numeric_context"
    for name in ("metric", "dataset", "split"):
        if any(value[name] is not None and value[name] != text(context[name]) for value in (expected, actual)):
            return "incorrect_context"
    missing_split = any(v["metric"] is not None and v["split"] is None for v in (expected, actual))
    if missing_split and text(context["split"]) != "unspecified" and not context.get("allow_implicit_split", False):
        return "unresolved_numeric_context"
    values = []
    for value, key in ((expected, "gold_scale"), (actual, "predicted_scale")):
        scale = context[key]
        if value["percent"] and scale != "percentage_points":
            return "incorrect_context"
        values.append(value["number"] / 100 if scale == "percentage_points" else value["number"])
    if (context["gold_scale"] == "absolute") != (context["predicted_scale"] == "absolute"):
        return "incorrect_context"
    return "equal_verified_numeric" if values[0] == values[1] else "incorrect_value"


def classify(column, gold, prediction, missing_policy, review):
    gold_missing, pred_missing = (missing_kind(value, missing_policy) for value in (gold, prediction))
    status = review.get("status") if review else None
    if gold_missing and pred_missing:
        return "both_missing"
    if gold_missing:
        return status if status in {"supported_addition", "unsupported_addition"} else "unresolved_addition"
    if pred_missing:
        return "missing_prediction"
    if status == "incorrect_value":
        return status
    if column == "result":
        return numeric(gold, prediction, review.get("context") if review else None)
    if isinstance(gold, str) and isinstance(prediction, str) and text(gold) == text(prediction):
        return "equal_normalized_text"
    return "equal_reviewed_text" if status == "text_equivalent" else "unresolved_text_equivalence"


def evidence(review, record, artifacts, directory):
    if not isinstance(review, dict) or set(review) - {"status", "context", "source_path", "excerpt", "rationale"}:
        raise ValueError("invalid methodology review")
    if not isinstance(review.get("rationale"), str) or not review["rationale"].strip():
        raise ValueError("methodology review requires a rationale")
    if review.get("status") not in REVIEW_STATUSES | {None} or (not review.get("status") and not review.get("context")):
        raise ValueError("invalid methodology review decision")
    if "context" in review:
        context = review["context"]
        required = {"metric", "dataset", "split", "gold_scale", "predicted_scale"}
        if (not isinstance(context, dict) or set(context) - {"allow_implicit_split"} != required
                or any(not isinstance(context[key], str) or not context[key].strip() for key in required)
                or type(context.get("allow_implicit_split", False)) is not bool
                or any(context[key] not in SCALES for key in ("gold_scale", "predicted_scale"))
                or text(context["dataset"]) != text(record["benchmark_name"])):
            raise ValueError("invalid verified metric, dataset, split or scale")
    exposed = [doc for doc in record["documents"] if doc["source_path"] == review.get("source_path")]
    excerpt = review.get("excerpt")
    if len(exposed) != 1 or not isinstance(excerpt, str) or not excerpt.strip():
        raise ValueError("methodology review needs a source passage from the instance")
    relative = exposed[0]["path"]
    source = evaluate.child_path(directory, relative).read_bytes()
    if digest_bytes(source) != artifacts[relative] or excerpt not in source.decode("utf-8"):
        raise ValueError("methodology review excerpt or source digest could not be verified")
    return review | {"source_sha256": artifacts[relative]}


def cells(record, prediction, assessment, policy, reviews, verify):
    gold, pred = record["answers"], prediction["rows"]
    for key, (gs, ps) in align(gold, pred, record["documents"]).items():
        alignment = ("ambiguous" if len(gs) > 1 or len(ps) > 1 else "aligned" if gs and ps else
                     "missing_row" if gs else "extra_row")
        # Preserve every occurrence. Ambiguous groups have no per-occurrence mapping.
        index_pairs = [(gs[0] if gs else None, ps[0] if ps else None)] if alignment != "ambiguous" else (
            [(g, None) for g in gs] + [(None, p) for p in ps])
        for gi, pi in index_pairs:
            for column in ("result", "models_and_settings"):
                g = gold[gi][column] if gi is not None else None
                p = pred[pi][column] if pi is not None else None
                ref = fingerprint([VERSION, assessment, gi, pi, column, g, p])
                review = verify(reviews.pop(ref)) if ref in reviews else None
                status = ("unresolved_row_alignment" if alignment == "ambiguous" else
                          classify(column, g, p, policy[column], review))
                yield {"cell_id": ref, "normalized_key": key, "alignment": alignment,
                       "group_gold_indices": gs, "group_prediction_indices": ps, "gold_row": gi, "predicted_row": pi,
                       "column": column, "gold": g, "prediction": p, "status": status, "review": review}


def run(args):
    from resource_study import BASELINE, load_campaign, output_directory
    output = output_directory(args.output)
    campaigns = [load_campaign(path) for path in [args.experiment, *([args.counterpart] if args.counterpart else [])]]
    main_manifest = campaigns[0][1]

    def keys(campaign):
        return {tuple(row[key] for key in ("dataset", "instance_id", "configuration_id", "repetition"))
                for row in campaign[3].values()}

    if main_manifest["split"] == "test" and (
        len(campaigns) != 2 or main_manifest["experiment_id"] != BASELINE["test"] or
        campaigns[1][0]["configuration"]["regime"] != "ablation" or
        keys(campaigns[1]) != keys(campaigns[0]) or
        any(raw["status"] in evaluate.PENDING for campaign in campaigns for _, _, raw, _ in campaign[4])
    ):
        raise ValueError("apply this secondary protocol to both terminal test regimes in one invocation")
    if any(campaign[1]["split"] != main_manifest["split"] or
           campaign[1]["dataset_snapshots"].get("aoe") != main_manifest["dataset_snapshots"].get("aoe") for campaign in campaigns):
        raise ValueError("methodology audit requires matched AOE snapshots and splits")
    policy_path = benchmark.ROOT / "configs/evaluation_v1.json"
    config = strict_json(policy_path.read_bytes())
    review_bytes = args.reviews.read_bytes() if args.reviews else None
    review = strict_json(review_bytes) if review_bytes else {"schema_version": VERSION, "cells": {}}
    if set(review) != {"schema_version", "cells"} or review["schema_version"] != VERSION or not isinstance(review["cells"], dict):
        raise ValueError("invalid methodology audit reviews file")
    remaining = dict(review["cells"])
    detail, summary = [], []
    for _, manifest, manifest_sha, runs, raw_rows in campaigns:
        snapshots, records, _, _ = evaluate.load_datasets(benchmark.DATA, raw_rows, manifest)
        for run_id, attempt, raw, _ in raw_rows:
            if raw["dataset"] != "aoe":
                continue
            record = records[("aoe", raw["split"], raw["instance_id"])]
            if record["task"] != TASK:
                continue
            prediction = raw.get("prediction")
            valid = raw["status"] == "success" and prediction is not None
            if valid:
                validate_prediction({"dataset": "aoe", "columns": record["table_schema"]["columns"]}, prediction)
            identity = {"experiment_id": manifest["experiment_id"], "instance_id": raw["instance_id"],
                        "run_id": run_id, "attempt_id": attempt, "configuration_id": runs[run_id]["configuration_id"],
                        "prediction_valid": valid, "extraction_status": raw["status"]}
            artifact = snapshots["aoe"]["artifacts"]
            directory = benchmark.DATA / snapshots["aoe"]["directory"]
            policies = {column["name"]: column_policy(config, TASK, column)[0] for column in record["table_schema"]["columns"]}
            result = list(cells(record, prediction if valid else {"rows": []}, [manifest_sha, run_id, attempt], policies,
                                remaining, lambda row: evidence(row, record, artifact, directory)))
            detail.extend({**identity, **item} for item in result)
            summary.append({**identity, "statuses": dict(Counter(item["status"] for item in result))})
    if remaining:
        raise ValueError(f"{len(remaining)} review cell IDs were not found in the selected campaigns")
    evaluate.publish(output, {"summary.json": canonical({"schema_version": VERSION, "scope": TASK, "secondary": True,
                                                         "source_manifests": [campaign[2] for campaign in campaigns],
                                                         "protocol_sha256": digest_bytes(Path(__file__).read_bytes()),
                                                         "missing_policy_sha256": digest_bytes(policy_path.read_bytes()),
                                                         "review_sha256": digest_bytes(review_bytes) if review_bytes else None,
                                                         "runs": summary}) + b"\n",
                              "cells.jsonl": b"".join(canonical(item) + b"\n" for item in detail)})
