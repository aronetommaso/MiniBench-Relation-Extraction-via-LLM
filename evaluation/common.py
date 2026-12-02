"""Stable artifact identities and metric arithmetic."""

import hashlib
import json


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def fingerprint(value):
    return digest_bytes(canonical(value))


def dataset_artifact_hashes(directory):
    return {file.relative_to(directory).as_posix(): digest_bytes(file.read_bytes())
            for file in sorted(directory.rglob("*")) if file.is_file()}


def strict_json(data):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    value = json.loads(data, object_pairs_hook=unique)
    canonical(value)
    return value


def metrics(gold, predicted, credit):
    """Returns a null score for an empty comparison and zero on either one-sided denominator."""
    return {
        "gold": gold, "predicted": predicted, "credit": credit,
        "precision": credit / predicted if predicted else (0.0 if gold else None),
        "recall": credit / gold if gold else (0.0 if predicted else None),
        "f1": 2 * credit / (gold + predicted) if gold + predicted else None,
    }


def metric_bounds(gold, predicted, lower_units, upper_units, status="exact"):
    if lower_units is None:
        return {"status": status, "gold": gold, "predicted": predicted, "lower": None, "upper": None,
                "alignment_sensitivity": None}
    lower = metrics(gold, predicted, lower_units / 2)
    upper = metrics(gold, predicted, upper_units / 2)
    sensitivity = None if lower["f1"] is None else upper["f1"] - lower["f1"]
    return {"status": status, "gold": gold, "predicted": predicted, "lower": lower, "upper": upper,
            "alignment_sensitivity": sensitivity}
