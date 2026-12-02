"""Versioned missingness, text and scalar comparison policies for AOE."""

from decimal import Decimal, DecimalException, localcontext
import re
import unicodedata

from .alignment import normalize_text
from .common import canonical


CATEGORIES = {"blank", "literal_na", "not_reported", "not_applicable"}
SCALAR = re.compile(r"([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\s*(%|[A-Za-zµμ°][\w/%^°·²³-]*)?")
OFFICIAL_SCALAR = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?%?")


def finite_decimal(value):
    number = Decimal(str(value))
    if not number.is_finite() or abs(number.adjusted()) > 1000:
        raise ValueError(f"unsupported decimal {value!r}")
    return number


def marker_map(rules):
    if not isinstance(rules, dict) or set(rules) - CATEGORIES:
        raise ValueError("unsupported missing-value category")
    result = {}
    for kind, markers in rules.items():
        if not isinstance(markers, list) or not all(isinstance(marker, str) for marker in markers):
            raise ValueError("missing-value markers must be lists of strings")
        for marker in markers:
            key = normalize_text(marker).casefold()
            if key in result and result[key] != kind:
                raise ValueError(f"ambiguous missing-value marker {marker!r}")
            result[key] = kind
    return result


def validate_config(config):
    if config["version"] != "evaluation-v1" or set(config) != {"version", "missing", "columns"}:
        raise ValueError("unsupported evaluation config")
    missing = config["missing"]
    if set(missing) != {"default", "tasks", "columns"}:
        raise ValueError("invalid missing-value config")
    default = missing["default"]
    marker_map(default)
    for rules in missing["tasks"].values():
        marker_map({**default, **rules})
    for task, columns in missing["columns"].items():
        for rules in columns.values():
            marker_map({**default, **missing["tasks"].get(task, {}), **rules})
    for columns in config["columns"].values():
        for rule in columns.values():
            kind = rule["kind"]
            fields = {"kind", "absolute_tolerance", "relative_tolerance", "unit_scales", "integer"}
            if kind not in {"exact", "numeric", "semantic", "unspecified"} or set(rule) - fields:
                raise ValueError("unsupported AOE column rule")
            if kind != "numeric" and set(rule) != {"kind"}:
                raise ValueError("numeric settings require a numeric column")
            if type(rule.get("integer", False)) is not bool:
                raise ValueError("integer must be a boolean")
            if any(finite_decimal(rule.get(name, "0.000001")) < 0 for name in ("absolute_tolerance", "relative_tolerance")):
                raise ValueError("numeric tolerances must be nonnegative")
            if any(finite_decimal(scale) <= 0 for scale in rule.get("unit_scales", {}).values()):
                raise ValueError("unit scales must be positive")
    return config


def column_policy(config, task, column):
    name = column["name"]
    missing = config["missing"]
    markers = marker_map({**missing["default"], **missing["tasks"].get(task, {}),
                          **missing["columns"].get(task, {}).get(name, {})})
    declared = {"exact_match": "exact", "fuzzy_match": "semantic"}.get(column.get("valid_type"), "unspecified")
    return markers, config["columns"].get(task, {}).get(name, {"kind": declared})


def missing_kind(value, markers):
    if value is None:
        return "null"
    if isinstance(value, str):
        return markers.get(normalize_text(value).casefold())
    return None


def scalar(value):
    if type(value) not in (int, float, str):
        return None
    match = SCALAR.fullmatch(str(value).strip())
    if not match:
        return None
    try:
        return finite_decimal(match[1]), match[2] or ""
    except (ValueError, DecimalException):
        return None


def numerical(gold, pred, rule):
    left, right = scalar(gold), scalar(pred)
    if left is None or right is None:
        return None, None, False, "non_comparable_numeric"
    a, ga = left
    b, pa = right
    with localcontext() as context:
        context.prec = 50
        if ga != pa:
            scales = rule.get("unit_scales", {})
            if ga not in scales or pa not in scales:
                return {"number": str(a), "unit": ga}, {"number": str(b), "unit": pa}, False, "incompatible_unit"
            a *= finite_decimal(scales[ga])
            b *= finite_decimal(scales[pa])
        if rule.get("integer", False):
            equal = a == b and a == a.to_integral_value()
        else:
            atol = finite_decimal(rule.get("absolute_tolerance", "0.000001"))
            rtol = finite_decimal(rule.get("relative_tolerance", "0.000001"))
            equal = abs(a - b) <= max(atol, rtol * max(abs(a), abs(b)))
    normalized = ({"number": str(a), "unit": ga if ga == pa else "configured_base"},
                  {"number": str(b), "unit": pa if ga == pa else "configured_base"})
    return *normalized, equal, "numeric_equal" if equal else "wrong_numeric_value"


def compare(gold, predicted, policy, *, semantic=False):
    markers, rule = policy
    gmissing, pmissing = missing_kind(gold, markers), missing_kind(predicted, markers)
    base = {"gold_missing_kind": gmissing, "predicted_missing_kind": pmissing,
            "normalized_gold": gold, "normalized_prediction": predicted, "judge_eligible": False}
    if gmissing or pmissing:
        equal = gmissing == pmissing
        label = "correct_missing" if equal else "missing_cell" if not gmissing else "extra_cell" if not pmissing else "wrong_missing_kind"
        return dict(base, method="missing_value", classification=label, informative_units=0, fixed_units=2 * equal,
                    normalized_gold=gmissing if gmissing else gold, normalized_prediction=pmissing if pmissing else predicted)

    kind = rule["kind"]
    if kind == "numeric":
        ng, np, equal, label = numerical(gold, predicted, rule)
        if label == "non_comparable_numeric" and isinstance(gold, str) and isinstance(predicted, str):
            ng, np = normalize_text(gold), normalize_text(predicted)
            if ng == np:
                equal, label, kind = True, "exact_numeric_literal", "literal_text"
    else:
        def normalize(value):
            if not isinstance(value, str):
                return value
            return unicodedata.normalize("NFC", value).strip() if kind == "exact" else normalize_text(value)

        ng, np = normalize(gold), normalize(predicted)
        equal = canonical(ng) == canonical(np)
        label = "correct_cell" if equal else "wrong_categorical_value" if kind == "exact" else "wrong_textual_value"
    eligible = semantic and kind == "semantic" and not equal and isinstance(gold, str) and isinstance(predicted, str)
    units = None if eligible else 2 * equal
    return dict(base, method=kind if kind != "unspecified" else "normalized_text", classification=label,
                normalized_gold=ng, normalized_prediction=np, judge_eligible=eligible, informative_units=units, fixed_units=units)


def official_numeric(value):
    if value is None or isinstance(value, str) and value.strip() in ("", "-"):
        return None
    if type(value) not in (str, int, float):
        raise ValueError("unsupported upstream numeric value")
    text = str(value).strip().replace(",", "")
    if not OFFICIAL_SCALAR.fullmatch(text):
        raise ValueError("unsupported upstream numeric value")
    value = float(text.rstrip("%"))
    if not -float("inf") < value < float("inf"):
        raise ValueError("unsupported upstream numeric value")
    return value / 100 if text.endswith("%") else value


def official_text(value):
    if type(value) not in (str, int, float, bool) and value is not None:
        raise ValueError("unsupported upstream text value")
    return "" if value is None else str(value).strip()


def compare_official(gold, predicted, *, numeric):
    if numeric:
        ng, np = official_numeric(gold), official_numeric(predicted)
        equal = ng == np if ng is None or np is None else abs(ng - np) <= 1e-6 + 1e-5 * abs(np)
    else:
        ng, np = official_text(gold), official_text(predicted)
        equal = ng == np
    return {"method": "upstream_numeric" if numeric else "upstream_exact", "classification": "correct_cell" if equal else "wrong_cell",
            "normalized_gold": ng, "normalized_prediction": np, "informative_units": None, "fixed_units": 2 * equal}
