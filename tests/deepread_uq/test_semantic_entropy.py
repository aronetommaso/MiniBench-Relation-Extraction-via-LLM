from copy import deepcopy
from itertools import combinations
from math import isclose

import pytest

from evaluation.common import canonical, fingerprint
from deepreadUQ.semantic_alignment import DEFAULT, VERSION, build_alignment, cluster, item, pair_context, semantic_graph
from deepreadUQ.semantic_uncertainty import calculate, associate_final
from deepreadUQ.table_graph import table_to_graph


COLUMNS = ["Cited paper title", "Referencing paper title", "Referenced content", "Label"]
SCHEMA = {"columns": [{"name": c} for c in COLUMNS]}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("unexpected API dispatch")
    monkeypatch.setattr("llm.request_payload", blocked)
    monkeypatch.setattr("llm.OpenAI", blocked)


def graph(value, *, count=1, title="Paper A"):
    row = dict(zip(COLUMNS, [title, "Paper B", value, "methodology"]))
    return table_to_graph({"rows": [row] * count}, "academic_0", COLUMNS, representation="normalized")


@pytest.mark.parametrize("groups", [lambda a, b: [[a, b], [a, b]], lambda a, b: [[a, a], [b]],
                                    lambda a, b: [[a], [], []], lambda a, b: [[], []]])
def test_original_shannon_identity_and_exact_decomposition(groups):
    data = groups(graph("Alpha"), graph("Beta"))
    result = calculate(data, "Extract", SCHEMA)
    a, b = result["structural"]["graph"], result["semantic"]["graph"]
    for field in ("u_tot", "u_gen", "u_exploration"):
        assert a[field] == b[field]
    if b["u_tot"] is not None:
        assert isclose(b["u_tot"], b["u_gen"] + b["u_exploration"], abs_tol=1e-12)
        assert b["u_exploration"] >= -1e-12
    else:
        assert b["samples"] == 0


def test_semantic_collapse_and_data_processing():
    cfg = deepcopy(DEFAULT)
    cfg["aliases"] = {"Referenced content": {"Uses a network": "Uses network"}}
    result = calculate([[graph("Uses a network")], [graph("Uses network")]], "Extract", SCHEMA, config=cfg)
    assert result["structural"]["graph"]["u_tot"] == 1
    assert result["semantic"]["graph"]["u_tot"] == 0
    for field in ("u_tot", "u_gen", "u_exploration"):
        assert result["semantic"]["graph"][field] <= result["structural"]["graph"][field]


def test_order_frequency_independence_and_missing_weights():
    a, b = graph("Alpha"), graph("Beta")
    x = calculate([[a, a], [b], []], "Extract", SCHEMA)
    y = calculate([[], [b], [a, a]], "Extract", SCHEMA)
    assert x["semantic"]["graph"]["u_tot"] == y["semantic"]["graph"]["u_tot"] == 1
    assert [f["probability"] for f in x["semantic"]["graph"]["frequencies"]] == [.5, .5]
    assert x["alignment"]["records"]["classes"] == y["alignment"]["records"]["classes"]
    z = build_alignment([[a, a, a, a], [b]], "Extract", SCHEMA)
    assert x["alignment"]["values"]["classes"] == z["values"]["classes"]


def test_complete_link_rejects_nontransitive_bridge():
    values = [item("cell", ["text", s], ["task", "record", "column"]) for s in ("shared alpha", "shared beta", "shared gamma")]
    items = {v["id"]: v for v in values}
    ordered = sorted(items)
    decisions = {}
    for a, b in combinations(ordered, 2):
        context = pair_context(items[a], items[b], "Query", SCHEMA)
        decisions[fingerprint([VERSION, context])] = {"verdict": "distinct" if (a, b) == (ordered[0], ordered[2]) else "equivalent"}
    result = cluster(items, "Query", SCHEMA, DEFAULT, decisions)
    assert len(result["classes"]) == 2
    assert result["mapping"][ordered[0]] != result["mapping"][ordered[2]]
    assert result["diagnostics"]["nontransitive_or_conflicting_equivalences"]


def test_multiplicity_and_presence_are_preserved():
    a = graph("Present")
    b = graph("Present", count=2)
    empty = table_to_graph({"rows": []}, "academic_0", COLUMNS, representation="normalized")
    result = calculate([[a, b], [empty]], "Extract", SCHEMA)
    assert sorted(len(next(iter(g["records"].values()))["rows"]) for g in result["semantic_graphs"][0]) == [1, 2]
    assert result["semantic"]["graph"]["classes"] == 3
    frame = next(iter(result["candidate_frame"].values()))
    assert frame["presence_value"]["record_presence_probability"] == .5
    assert isclose(frame["semantic"]["u_tot"], frame["presence_value"]["chain_rule_total"])


def test_new_final_value_does_not_change_frozen_classes():
    result = calculate([[graph("Uses a shared network")], [graph("Uses a shared network")]], "Extract", SCHEMA)
    before = fingerprint(result)
    target = graph("A novel unrelated statement")
    _, local = associate_final(target, result)
    entry = next(v for (k, col), v in local.items() if col == "Referenced content")
    assert entry["semantic_rarity"] == 1
    assert fingerprint(result) == before
    unknown_record = graph("Anything", title="Unseen paper")
    _, local = associate_final(unknown_record, result)
    assert all(v["semantic"] is None for v in local.values())


def test_splits_numerical_conversion_and_no_gold_access(monkeypatch):
    cols = ["paper_name", "method", "result", "models_and_settings"]
    def make(value, setting="test"):
        return table_to_graph({"rows": [{"paper_name": "Paper", "method": "M", "result": value,
                                        "models_and_settings": setting}]}, "academic_1", cols, representation="normalized")
    cfg = deepcopy(DEFAULT)
    cfg["numeric_conversions"] = {"result": "fraction-percent-rate"}
    result = calculate([[make("0.925")], [make("92.5%")]], "Accuracy", {"columns": cols}, config=cfg)
    assert result["semantic"]["graph"]["u_tot"] == 0
    original = calculate([[make("0.925")], [make("92.5%")]], "Accuracy", {"columns": cols})
    assert original["semantic"]["graph"]["classes"] == 2
    split = calculate([[make("0.925", "train split")], [make("0.925", "test split")]], "Accuracy", {"columns": cols})
    assert len(split["candidate_frame"]) == 2
    assert all(not c["comparable_projection"] for c in split["candidate_frame"].values())
    def no_file(*args, **kwargs):
        pytest.fail("semantic alignment attempted file access")
    monkeypatch.setattr("builtins.open", no_file)
    build_alignment([[graph("Value")]], "Query", SCHEMA)
    bad = {**graph("Value"), "gold": {}}
    with pytest.raises(ValueError, match="correctness"):
        build_alignment([[bad]], "Query", SCHEMA)


def test_entity_identity_is_global_but_relation_direction_is_preserved():
    left = graph("Shared evidence", title="World Health Organization (WHO)")
    right = graph("Shared evidence", title="WHO")
    result = calculate([[left], [right]], "Extract", SCHEMA)
    assert result["semantic"]["graph"]["classes"] == 1
    rows = [{"Cited paper title": "Paper B", "Referencing paper title": "WHO",
             "Referenced content": "Shared evidence", "Label": "methodology"}]
    reverse = table_to_graph({"rows": rows}, "academic_0", COLUMNS, representation="normalized")
    result = calculate([[left], [reverse]], "Extract", SCHEMA)
    assert result["semantic"]["graph"]["classes"] == 2
    assert len(result["semantic"]["edges"]) >= 2


@pytest.mark.parametrize("a,b", [("5 mg", "5 kg"), ("negative finding", "finding"),
    ("test accuracy 0.9", "training accuracy 0.9"), ("Model-2", "Model-3")])
def test_concrete_conflicts_block_even_a_false_positive_verifier(a, b):
    values = [item("cell", ["text", s], ["task", "record", "column"]) for s in (a, b)]
    context = pair_context(*sorted(values, key=lambda x: x["id"]), "Query", SCHEMA)
    decisions = {fingerprint([VERSION, context]): {"verdict": "equivalent"}}
    result = cluster({v["id"]: v for v in values}, "Query", SCHEMA, DEFAULT, decisions)
    assert len(result["classes"]) == 2


def test_missing_null_invalid_and_row_absence_are_different():
    from deepreadUQ.semantic_alignment import deterministic
    values = [[name] for name in ("ROW_ABSENT", "CELL_MISSING", "EXPLICIT_NULL", "INVALID_VALUE")]
    assert len({canonical(deterministic(v, "column", DEFAULT)) for v in values}) == 4
    result = calculate([[graph("Alpha"), graph("Beta")]], "Extract", SCHEMA)
    assert result["semantic"]["graph"]["u_exploration"] == 0
    assert all("conditional_distributions" in value for value in result["semantic"]["rows"].values())
    assert all("presence_value" in value for value in result["semantic"]["cells"])


def test_sensitivity_has_all_16_combinations_and_common_subsets():
    from deepreadUQ.semantic_uncertainty import sampling_sensitivity
    groups = [[graph("Alpha"), graph("Beta")] * 2 + [graph("Alpha")] for _ in range(5)]
    result = calculate(groups, "Extract", SCHEMA)
    data = sampling_sensitivity(groups, result)
    assert len(data["records"]) == 48
    assert len({(r["T"], r["N"]) for r in data["records"]}) == 16
    for row in data["records"]:
        assert len(row["indices"]) == row["T"]
        assert all(len(js) == row["N"] for _, js in row["indices"])


def test_medical_semantic_verification_is_separate_from_correctness():
    columns = ["source_doc", "Treatment", "Outcome"]
    def make(treatment):
        return table_to_graph({"rows": [{"source_doc": "Case.md", "Treatment": treatment, "Outcome": "Improved"}]},
                              "medical_0", columns, representation="normalized")
    groups = [[make("intravenous immunoglobulin")], [make("IV immunoglobulin")]]
    schema = {"columns": [{"name": c} for c in columns]}
    before = build_alignment(groups, "Extract treatments and outcomes", schema)
    decisions = {key: {"verdict": "equivalent", "reason": "Same supported treatment."}
        for key, context in before["requests"].items() if context["kind"] == "cell" and context["scope"][-1] == "Treatment"}
    assert decisions
    result = calculate(groups, "Extract treatments and outcomes", schema, decisions=decisions)
    assert result["semantic"]["graph"]["u_tot"] == 0
    assert result["structural"]["graph"]["u_exploration"] == 1
    assert result["alignment"]["provenance"] == "predictions-query-schema-only"


def test_target_exclusion_removes_its_candidate_before_assignment():
    selected, retained = graph("Only in target", title="Unique source"), graph("Retained", title="Other source")
    full = calculate([[selected, retained], [retained]], "Extract", SCHEMA)
    omitted = calculate([[retained], [retained]], "Extract", SCHEMA)
    assert len(omitted["alignment"]["records"]["items"]) < len(full["alignment"]["records"]["items"])
    before = fingerprint(omitted)
    _, mapped = associate_final(selected, omitted)
    assert all(c["semantic"] is None and c["semantic_rarity"] == 1 for c in mapped.values())
    assert fingerprint(omitted) == before
