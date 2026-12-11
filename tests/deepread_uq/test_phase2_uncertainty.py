import pytest

from deepreadUQ.table_graph import CELL_MISSING, EXPLICIT_NULL, ROW_ABSENT, graph_to_table, table_to_graph
from deepreadUQ.uncertainty import analyze, jaccard, sampling_diagnostics, shannon, variance


COLUMNS = ["paper_name", "method", "result", "models_and_settings"]


def row(paper="Paper", method="Method", score="82.5%", setting=None):
    return dict(paper_name=paper, method=method, result=score, models_and_settings=setting)


def graph(*rows):
    return table_to_graph({"rows": list(rows)}, "academic_1", COLUMNS)


@pytest.mark.parametrize("groups, expected", [
    ([["A", "A"], ["A", "A"]], (0, 0, 0, None)),
    ([["A", "A"], ["B", "B"]], (1, 0, 1, 1)),
    ([["A", "B"], ["A", "B"]], (1, 1, 0, 0)),
    ([["A", "A"], ["MISSING", "MISSING"]], (1, 0, 1, 1)),
    ([[], []], (None, None, None, None)),
])
def test_shannon_identities(groups, expected):
    stats = shannon(groups)
    assert tuple(stats[key] for key in ("u_tot", "u_gen", "u_exploration", "beta")) == expected
    assert stats["mean_kl_bits"] == stats["u_exploration"]


def test_missing_cells_and_unequal_success_counts():
    full, blank, absent = graph(row()), graph(row(score="")), graph()
    stats = analyze([[full, blank], [absent], []], full)
    result = next(cell for cell in stats["cells"] if cell["column"] == "result")
    frequencies = {item["value"][0]: item["probability"] for item in result["frequencies"]}
    assert frequencies == {ROW_ABSENT[0]: 0.5, CELL_MISSING[0]: 0.25, "number": 0.25}
    assert result["presence_probability"] == .25
    assert result["trajectories"] == 2
    assert stats["group_sizes"] == [2, 1, 0]


def test_duplicate_composite_keys_round_trip_and_units():
    a = row(score="82.5%", setting=["x", "y"])
    b = row(score="0.825", setting=["y", "x"])
    c = row(paper="Another paper", score="82.50 %")
    g = graph(a, b, c, c)
    assert graph_to_table(g) == {"rows": [a, b, c, c]}
    assert g["signature"] == graph(c, a, c, b)["signature"]
    assert graph(a)["signature"] != graph(b)["signature"]
    assert graph(c)["signature"] != graph(c, c)["signature"]
    assert any(value["ambiguous_key"] for value in g["records"].values())
    assert len(g["records"]) == 2
    assert any(edge[1] == "has_variant" for edge in g["edges"].values())
    assert graph(row(setting=None))["records"] != graph(row(setting=""))["records"]
    null = next(iter(graph(row())["records"].values()))["rows"][0]["models_and_settings"]
    assert null == EXPLICIT_NULL


def test_full_graph_entropy_is_joint_and_negative_variance_survives():
    a = graph(row(score=1, setting="x"))
    b = graph(row(score=2, setting="y"))
    result = analyze([[a, b], [a, b]])
    assert result["graph"]["u_tot"] == 1
    assert sum(cell["u_tot"] for cell in result["cells"]) == 2
    assert variance([[0, 1], [0, 1]], lambda x, y: (x - y) ** 2 / 2)["v_exploration"] == -.25
    assert jaccard(set(), set()) == 0
    assert jaccard({"a", "b"}, {"b"}) == .5


def test_sampling_diagnostics_are_seeded_and_support_cell_projections():
    groups = [[graph(row(score=1))] * 2, [graph(row(score=2))] * 2]
    diagnostics = sampling_diagnostics(groups, 20, 42)
    assert diagnostics == sampling_diagnostics(groups, 20, 42)
    assert diagnostics["graph"]["shuffled_labels"]["mean_bits"] < 1
    assert next(item for item in diagnostics["cells"] if item["column"] == "paper_name")["shuffled_labels"]["mean_bits"] == 0
