from collections import Counter
from io import BytesIO
import json
from zipfile import ZipFile

import pytest

import aoe_sampling as sampling
import build_dataset as builder


def identifier(task, name):
    if task == "medical_0":
        return f"medical_{name}_0_en"
    return f"academic_{name}_{task[-1]}_en"


def candidate(task, name, length, *, record_id=None, group=None, docs=None):
    record_id = record_id or identifier(task, name)
    keys = builder.AOE_KEY_COLUMNS[task]
    docs = docs or [(f"{task}/{name}.md", name)]
    label = "result" if task == "academic_1" else "value"
    columns = [{"name": key, "about": "Original description."} for key in [*keys, label]]
    columns[-1]["valid_type"] = "fuzzy_match"
    record = {
        "record_id": record_id, "language": "en", "benchmark_name": group or ("" if task == "academic_0" else name),
        "query": "Original query with punctuation?", "table_schema": {"columns": columns},
        "answers": [{**dict.fromkeys(keys, "an original key"), label: "  N/A  "}],
    }
    return {
        "id": record_id, "task": task, "domain": task.split("_")[0], "record": record,
        "estimated_tokens": length, "utf8_bytes": length * 4, "document_oids": {oid for _, oid in docs},
        "documents": [{"source_path": path, "oid": oid, "estimated_tokens": length, "utf8_bytes": length * 4}
                      for path, oid in docs],
    }


def mandatory():
    return [candidate("academic_1", "PMD", 5), candidate("medical_0", "fmed-12-1607970_table", 5,
                     record_id="medical_fmed-12-1607970_table_5_en")]


def select(candidates, pilot_size=6, test_size=30):
    settings = {**builder.DEFAULTS["aoe"], "pilot_size": pilot_size, "test_size": test_size}
    return sampling.select(candidates, settings, builder.AOE_KEY_COLUMNS, builder.rank)


def test_exact_quotas_mandatory_pilots_and_order_independence():
    pool = mandatory() + [candidate(task, f"{task}-{i}", i * 5 + 10) for task in sampling.TASKS for i in range(16)]
    selected, manifest, eligible = select(pool)
    reversed_selection = select(list(reversed(pool)))
    assert (selected, manifest, eligible) == reversed_selection
    assert Counter(row["task"] for row in selected["pilot"]) == dict.fromkeys(sampling.TASKS, 2)
    assert Counter(row["task"] for row in selected["test"]) == dict.fromkeys(sampling.TASKS, 10)
    assert sampling.MANDATORY_PILOTS.keys() <= {row["id"] for row in selected["pilot"]}
    assert all(value == {"short": 3, "medium": 4, "long": 3} for value in manifest["actual_length_quotas"].values())
    assert len(eligible) == 50


def test_custom_quotas_and_tied_tertiles():
    pilot, test = sampling.quotas({"pilot_size": 2, "test_size": 5})
    assert list(pilot.values()) == [0, 1, 1]
    assert list(test.values()) == [2, 2, 1]
    with pytest.raises(ValueError, match="mandatory pilots"):
        sampling.quotas({"pilot_size": 1, "test_size": 5})
    rows = [{"estimated_tokens": n, "info": {}} for n in (1, 2, 2, 2, 6, 9)]
    assert sampling.stratify({"academic_0": rows}) == {"academic_0": (2, 2)}
    assert [row["info"]["length_stratum"] for row in rows] == ["short"] * 4 + ["long"] * 2
    assert sampling.preferred_lengths(10) == (3, 4, 3)
    assert sampling.preferred_lengths(2) == (1, 1, 0)
    assert sampling.length_allocation((1, 9, 3), 10, (3, 4, 3)) == ((1, 6, 3), 4)
    assert sampling.length_allocation((0, 9, 0), 10, (3, 4, 3)) is None


def test_reallocation_with_an_undersupplied_stratum_is_recorded():
    pool = mandatory() + [candidate(task, f"{task}-{i}", 10) for task in sampling.TASKS for i in range(3)]
    selected, manifest, _ = select(pool, 2, 6)
    assert len(selected["test"]) == 6
    assert manifest["length_quota_deviation"] == 6
    assert manifest["length_quota_deviation_reason"]
    assert all(q == {"short": 2, "medium": 0, "long": 0} for q in manifest["actual_length_quotas"].values())


def test_source_path_alias_and_group_isolation():
    pilot = candidate("medical_0", "article_table1", 10, docs=[("medical/original.md", "original-oid")])
    tests = [
        candidate("medical_0", "alias", 9, docs=[("medical/other.md", "original-oid")]),
        candidate("medical_0", "same-path", 9, docs=[("medical/original.md", "other-oid")]),
        candidate("medical_0", "same-group", 9, record_id="medical_article_table1_10_en", group="article_table1"),
        candidate("medical_0", "eligible", 9),
    ]
    for item in [pilot, *tests]:
        item["info"] = sampling.describe(item, builder.AOE_KEY_COLUMNS[item["task"]])
    assert sampling.test_capacity({"medical_0": tests}, [pilot]) == {"medical_0": tests[-1:]}
    repeat = sampling.repeated_details([item["info"] for item in [pilot, tests[0], tests[2]]])
    assert repeat["content_aliases"] == {"original-oid": ["medical/original.md", "medical/other.md"]}
    assert repeat["shared_groups"] == {"medical_article_table1": ["medical_article_table1_0_en", "medical_article_table1_10_en"]}


def test_prefers_distinct_test_groups_when_length_quotas_allow_it():
    primary = mandatory()
    pool = primary + [candidate(task, f"{task}-{i}", 10) for task in sampling.TASKS[:2] for i in range(3)]
    pool += [candidate("medical_0", "shared", 10, record_id=f"medical_shared_{i}_en") for i in range(3)]
    pool += [candidate("medical_0", "other-table", 10)]
    selected, _, _ = select(pool, 2, 6)
    groups = [item["info"]["source_group"] for item in selected["test"] if item["task"] == "medical_0"]
    assert set(groups) == {"medical_shared", "medical_other-table"}


def test_duplicate_ids_and_ineligible_mandatory_pilot():
    candidates = mandatory()
    with pytest.raises(ValueError, match="duplicate eligible"):
        select(candidates + candidates[:1])
    with pytest.raises(ValueError, match="mandatory AOE pilots are ineligible"):
        select(candidates[:1])


def test_proven_isolation_infeasibility_and_bounded_search_are_distinct(monkeypatch):
    pool = mandatory() + [candidate("academic_0", "citation", 10), candidate("academic_1", "methodology", 10),
                          candidate("medical_0", "fmed-12-1607970_table", 10)]
    with pytest.raises(ValueError, match="no isolated assignment in the complete pilot space"):
        select(pool, 2, 3)
    pool += [candidate("academic_0", "second", 10), candidate("academic_0", "third", 10)]
    monkeypatch.setattr(sampling, "PILOT_SEARCH_LIMIT", 1)
    with pytest.raises(ValueError, match="bounded-search exhaustion after 1 pilot combination"):
        select(pool, 3, 3)


def test_aoe_candidate_diagnoses_malformed_schema_before_document_access():
    record = {**mandatory()[0]["record"], "table_schema": {"columns": ["invalid column"]}}
    assert builder.aoe_candidate(record, None, {}, {}, 100_000) == (None, ["invalid_table_schema"])


def test_staged_fixture_preserves_original_gold_schema_and_document_order(monkeypatch, tmp_path):
    records = [item["record"] for item in mandatory()]
    table_docs, medical_docs = ({f"{name}/{index}.md": f"# {name}\n\nText {index}.\n".encode() for index in (1, 0)}
                               for name in ("academic", "medical"))
    for record, docs in zip(records, (table_docs, medical_docs), strict=True):
        record.update(input_doc=[{"filename": path.split("/")[1]} for path in docs], doc_num=2,
                      evidence=[{"source": 1}], doc_length={"original": 84})
    packet = BytesIO()
    with ZipFile(packet, "w") as archive:
        for path, content in table_docs.items():
            archive.writestr(path, content)
    tree = [{"type": "file", "path": path, "size": len(content), "oid": builder.git_blob_oid(content)}
            for path, content in medical_docs.items()]
    pinned = {"all_AOE_tables.jsonl": builder.jsonl_bytes(records), "documents.tar": packet.getvalue(),
              "medical_tree.json": builder.json_bytes(tree)}
    monkeypatch.setattr(builder, "pinned_sources", lambda dataset, files, download: ({name: pinned[name] for name in files}, {}))
    monkeypatch.setattr(builder, "read_medical_document", lambda document, download: medical_docs[document["source_path"]])
    settings = {**builder.DEFAULTS["aoe"], "pilot_size": 2, "test_size": 0}
    audit = {}
    artifacts, manifest = builder.build_aoe(settings, False, audit=audit)
    assert (artifacts, manifest) == builder.build_aoe(settings, False)
    assert len(audit["eligible"]) == len(audit["selected"]["pilot"]) == 2
    assert audit["populations"]["eligible_pool"] == audit["populations"]["previous_pilot"]
    builder.validate_selection(manifest)
    artifacts["manifest.json"] = builder.json_bytes(manifest, pretty=True)
    builder.publish(tmp_path / "aoe", artifacts)
    builder.validate_artifacts(tmp_path / "aoe", artifacts)
    rows = [json.loads(line) for line in artifacts["pilot.jsonl"].splitlines()]
    for row, original, docs in zip(rows, records, (table_docs, medical_docs), strict=True):
        assert all(row[field] == original[field] for field in ("record_id", "query", "table_schema", "answers", "evidence"))
        assert row["source_metadata"]["input_doc"] == original["input_doc"]
        assert row["source_metadata"]["doc_length"] == original["doc_length"]
        assert [ref["source_path"] for ref in row["documents"]] == list(docs)
        assert [artifacts[ref["path"]] for ref in row["documents"]] == list(docs.values())
    assert manifest["structural_statistics"]["pilot"]["all"]["literal_na_cell_count"] == 2


def test_failed_publication_restores_previous_output(monkeypatch, tmp_path):
    target = tmp_path / "dataset"
    baseline = {"test.jsonl": b"old valid contents\n"}
    builder.publish(target, baseline)
    rename = type(target).rename

    def fail(source, destination):
        if source.name == "new":
            raise OSError("simulated publication failure")
        return rename(source, destination)

    monkeypatch.setattr(type(target), "rename", fail)
    with pytest.raises(OSError, match="simulated publication failure"):
        builder.publish(target, {"test.jsonl": b"new contents\n"})
    builder.validate_artifacts(target, baseline)
