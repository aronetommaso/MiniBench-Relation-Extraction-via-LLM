"""Deterministic AOE sampling and structural audit of the pinned release."""

from collections import Counter, defaultdict
from heapq import heappop, heappush
from itertools import combinations
import json
from statistics import mean, median


STRATEGY = "stratified-aoe-compact-v2"
BASELINE = "9a656122920f3fc0eaa77ee435aedbc5c41e9b34"
TASKS = ("academic_0", "academic_1", "medical_0")
STRATA = ("short", "medium", "long")
LENGTH_WEIGHTS = (3, 4, 3)
PILOT_SEARCH_LIMIT = 256
PILOT_BEAM_WIDTH = 32
MANDATORY_PILOTS = {"academic_PMD_1_en": "academic_1", "medical_fmed-12-1607970_table_5_en": "medical_0"}
PREVIOUS_TEST = frozenset({
    "academic_18_0_en", "academic_21_0_en", "academic_32_0_en", "academic_41_0_en",
    "academic_BoolQ_1_en", "academic_OpenBookQA_1_en", "academic_TimeQuestions_1_en", "academic_WikiHop_1_en",
    "medical_40121_2021_Article_495_table2_0_en", "medical_40121_2021_Article_495_table2_10_en",
    "medical_antibiotics-14-00365_table1_0_en", "medical_eb-12-139_table3_20_en",
})
OFFICIAL_TARGETS = {"academic_0": ["Referenced content", "Label"], "academic_1": ["result"], "medical_0": []}
OFFICIAL_NUMERIC = {"academic_0": [], "academic_1": ["result"], "medical_0": []}
COMPLEXITY_FIELDS = ("document_count", "gold_row_count", "schema_column_count", "informative_cell_count")
GROUP_POLICY = {
    "academic_0": "No reliable table group. Use source paths and document identity.",
    "academic_1": "Use the original nonempty benchmark_name as the target benchmark group.",
    "medical_0": "Remove the final numeric row offset and language only if the prefix agrees with benchmark_name.",
}
PRIORITIES = (
    "eligible pinned records and complete ordered documents", "retain mandatory pilots", "exact task quotas",
    "zero split overlap of IDs, source paths, document content and reliable groups", "minimum length-quota deviation",
    "minimize repeated groups, shared content across records, repeated paths and content within records",
    "maximize separate task-local coverage of document counts, row counts, widths and informative cell counts",
    "retain compatible baseline tests", "use seeded ranking for ties",
)


def nearest_rank(values, numerator, denominator):
    return values[(len(values) * numerator + denominator - 1) // denominator - 1]


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return {key: (0 if key == "total" else None) for key in (
            "total", "min", "max", "mean", "median", "p25", "p33", "p67", "p75", "p90",
        )}
    return {
        "total": sum(ordered), "min": ordered[0], "max": ordered[-1], "mean": round(mean(ordered), 3),
        "median": median(ordered),
        **{name: nearest_rank(ordered, a, b) for name, a, b in (
            ("p25", 1, 4), ("p33", 1, 3), ("p67", 2, 3), ("p75", 3, 4), ("p90", 9, 10),
        )},
    }


def source_group(record, task):
    name = record.get("benchmark_name")
    if task == "medical_0" and name:
        parts = record["record_id"].rsplit("_", 2)
        if len(parts) == 3:
            prefix, offset, language = parts
            if offset.isascii() and offset.isdecimal() and language == record["language"] and prefix == f"medical_{name}":
                return prefix
    if task == "academic_1" and name:
        return f"academic_1:{name}"
    return None


def cell_kind(value):
    if value is None:
        return "null"
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return "blank"
        if stripped.casefold() == "n/a":
            return "literal_na"
    return "informative"


def describe(candidate, key_columns):
    """Keep structural counts and source references without copying any gold text."""
    record = candidate["record"]
    task = candidate["task"]
    columns = record["table_schema"]["columns"]
    rows = record["answers"]
    documents = candidate["documents"]
    paths = [doc["source_path"] for doc in documents]
    filenames = {path.split("/", 1)[-1] for path in paths}
    cells = Counter(cell_kind(value) for row in rows for value in row.values())
    grouped_keys = Counter(json.dumps([row[key] for key in key_columns], sort_keys=True) for row in rows)
    missing_keys = Counter(cell_kind(row[key]) for row in rows for key in key_columns
                           if cell_kind(row[key]) != "informative")
    return {
        "record_id": candidate["id"], "task": task, "domain": candidate["domain"], "language": record["language"],
        "benchmark_name": record["benchmark_name"], "source_group": source_group(record, task),
        "document_count": len(paths), "unique_document_count": len(candidate["document_oids"]), "source_paths": paths,
        "document_content_oids": [doc["oid"] for doc in documents],
        "input_utf8_bytes": candidate["utf8_bytes"], "input_estimated_tokens": candidate["estimated_tokens"],
        "document_utf8_bytes": distribution(doc["utf8_bytes"] for doc in documents),
        "document_estimated_tokens": distribution(doc["estimated_tokens"] for doc in documents),
        "gold_row_count": len(rows), "schema_column_count": len(columns), "key_column_count": len(key_columns),
        "non_key_column_count": len(columns) - len(key_columns), "gold_cell_count": len(rows) * len(columns),
        "non_key_cell_count": len(rows) * (len(columns) - len(key_columns)),
        "nonempty_cell_count": cells["informative"] + cells["literal_na"], "informative_cell_count": cells["informative"],
        "blank_cell_count": cells["blank"], "null_cell_count": cells["null"], "literal_na_cell_count": cells["literal_na"],
        "missing_cell_count": cells["blank"] + cells["null"], "missing_key_cells": dict(sorted(missing_keys.items())),
        "duplicate_key_count": sum(n - 1 for n in grouped_keys.values()),
        "source_doc_exact_filename_mismatches": (
            sum(row["source_doc"] not in filenames for row in rows) if task == "medical_0" else None
        ),
        "source_doc_matches_stem_only": (
            sum(f"{row['source_doc']}.md" in filenames for row in rows) if task == "medical_0" else None
        ),
        "official_key_columns": key_columns, "official_target_columns": OFFICIAL_TARGETS[task],
        "official_numeric_columns": OFFICIAL_NUMERIC[task],
        "schema_non_key_columns": [col["name"] for col in columns if col["name"] not in key_columns],
        "explicit_valid_types": {col["name"]: col["valid_type"] for col in columns if "valid_type" in col},
        "explicit_exact_match_columns": [col["name"] for col in columns if col.get("valid_type") == "exact_match"],
        "explicit_fuzzy_match_columns": [col["name"] for col in columns if col.get("valid_type") == "fuzzy_match"],
        "unspecified_schema_type_columns": [col["name"] for col in columns if not col.get("valid_type")],
    }


def task_counts(items):
    counts = Counter(item["task"] for item in items)
    return {task: counts[task] for task in TASKS}


def quotas(settings):
    pilot = Counter(MANDATORY_PILOTS.values())
    if settings["pilot_size"] < sum(pilot.values()):
        raise ValueError(f"AOE must retain {sum(pilot.values())} mandatory pilots")
    for _ in range(settings["pilot_size"] - sum(pilot.values())):
        pilot[min(TASKS, key=pilot.__getitem__)] += 1
    per_task, remaining = divmod(settings["test_size"], len(TASKS))
    return {task: pilot[task] for task in TASKS}, {task: per_task + (i < remaining) for i, task in enumerate(TASKS)}


def preferred_lengths(count):
    total = sum(LENGTH_WEIGHTS)
    units = [divmod(weight * count, total) for weight in LENGTH_WEIGHTS]
    sizes = [whole for whole, _ in units]
    for i in sorted(range(len(STRATA)), key=lambda index: (-units[index][1], index))[:count - sum(sizes)]:
        sizes[i] += 1
    return tuple(sizes)


def stratify(groups):
    boundaries = {}
    for task, records in groups.items():
        values = sorted(item["estimated_tokens"] for item in records)
        first, second = (nearest_rank(values, part, 3) for part in (1, 2)) if values else (None, None)
        boundaries[task] = (first, second)
        for item in records:
            length = item["estimated_tokens"]
            item["info"]["length_stratum"] = STRATA[(length > first) + (length > second)]
    return boundaries


def repeated_sources(items):
    groups = Counter(item["info"]["source_group"] for item in items if item["info"]["source_group"] is not None)
    oids = Counter(oid for item in items for oid in item["document_oids"])
    paths = Counter(path for item in items for path in item["info"]["source_paths"])
    return (*(sum(n - 1 for n in values.values()) for values in (groups, oids, paths)),
            sum(item["info"]["document_count"] - item["info"]["unique_document_count"] for item in items))


def pilot_options(records, count, mandatory, seed, rank):
    ordered = sorted(records, key=lambda item: (item["estimated_tokens"], item["id"]))
    if count == 0:
        return [()], False
    values = [item["estimated_tokens"] for item in ordered]
    intervals = max(1, count - 1)
    targets = [nearest_rank(values, intervals + 2 * i, 5 * intervals) for i in range(count)]

    def score(picks):
        picks = sorted(picks)
        chosen = [ordered[i] for i in picks]
        distance = sum(abs(values[i] - target) for i, target in zip(picks, targets))
        coverage = sum(len({item["info"][key] for item in chosen}) for key in COMPLEXITY_FIELDS[:3])
        return (*repeated_sources(chosen), distance, -coverage,
                rank(seed, "aoe-pilot-v2", "\0".join(item["id"] for item in chosen)))

    fixed = tuple(i for i, item in enumerate(ordered) if item["id"] in mandatory)
    others = [i for i in range(len(ordered)) if i not in fixed]
    remaining = count - len(fixed)
    truncated = False
    if remaining <= 2:
        options = [(*fixed, *rest) for rest in combinations(others, remaining)]
    else:
        options = [fixed]
        for position in range(remaining):
            options = sorted({
                (*option, index) for option in options for index in others[:len(others) - remaining + position + 1]
                if len(option) == len(fixed) or index > option[-1]
            }, key=score)
            truncated |= len(options) > PILOT_BEAM_WIDTH
            options = options[:PILOT_BEAM_WIDTH]
    return [tuple(ordered[i] for i in sorted(option)) for option in sorted(options, key=score)], truncated


def test_capacity(groups, pilots):
    ids = {item["id"] for item in pilots}
    paths = {path for item in pilots for path in item["info"]["source_paths"]}
    contents = {oid for item in pilots for oid in item["document_oids"]}
    sources = {item["info"]["source_group"] for item in pilots if item["info"]["source_group"] is not None}
    return {
        task: [item for item in items if item["id"] not in ids and paths.isdisjoint(item["info"]["source_paths"])
               and contents.isdisjoint(item["document_oids"]) and item["info"]["source_group"] not in sources]
        for task, items in groups.items()
    }


def length_allocation(capacities, count, preferred):
    if sum(capacities) < count:
        return None
    choices = [(short, medium, count - short - medium)
               for short in range(min(capacities[0], count) + 1)
               for medium in range(min(capacities[1], count - short) + 1)
               if count - short - medium <= capacities[2]]

    def score(choice):
        distance = [abs(actual - target) for actual, target in zip(choice, preferred, strict=True)]
        return sum(distance), distance[1], distance[0], choice

    best = min(choices, key=score)
    return best, score(best)[0]


def choose_pilots(groups, pilot_quotas, test_quotas, preferred, seed, rank):
    options = []
    truncated = False
    for task in TASKS:
        task_options, reduced = pilot_options(groups[task], pilot_quotas[task], MANDATORY_PILOTS, seed, rank)
        options.append(task_options)
        truncated |= reduced
    origin = (0,) * len(TASKS)
    heap, seen = [(0, origin)], {origin}
    best = None
    visited = 0
    capacities = {}
    while heap and visited < PILOT_SEARCH_LIMIT:
        _, indices = heappop(heap)
        visited += 1
        pilots = [item for task_options, index in zip(options, indices, strict=True) for item in task_options[index]]
        available = test_capacity(groups, pilots)
        capacities = {task: tuple(sum(item["info"]["length_stratum"] == stratum for item in items) for stratum in STRATA)
                      for task, items in available.items()}
        allocations = {task: length_allocation(capacities[task], test_quotas[task], preferred[task]) for task in TASKS}
        if all(allocation is not None for allocation in allocations.values()):
            deviation = sum(allocation[1] for allocation in allocations.values())
            if best is None or deviation < best[0]:
                best = (deviation, pilots, available, capacities, {task: a[0] for task, a in allocations.items()})
            if deviation == 0:
                return (*best, visited, False)
        for position in range(len(TASKS)):
            neighbor = tuple(index + (i == position) for i, index in enumerate(indices))
            if neighbor not in seen and neighbor[position] < len(options[position]):
                seen.add(neighbor)
                heappush(heap, (sum(neighbor), neighbor))
    bounded = bool(heap) or truncated
    if best is None:
        reason = "bounded-search exhaustion" if bounded else "no isolated assignment in the complete pilot space"
        raise ValueError(f"AOE {reason} after {visited} pilot combinations. "
                         f"Test quotas {test_quotas}. Last eligible test capacities by stratum {capacities}")
    return (*best, visited, bounded)


def diversity(items):
    coverage = tuple(-sum(len({item["info"][field] for item in items if item["task"] == task}) for task in TASKS)
                     for field in COMPLEXITY_FIELDS)
    return (*repeated_sources(items), *coverage, -sum(item["id"] in PREVIOUS_TEST for item in items))


def choose_test(available, allocations, seed, rank):
    pools = {(task, stratum): [item for item in available[task] if item["info"]["length_stratum"] == stratum]
             for task in TASKS for stratum in STRATA}
    counts = {(task, stratum): allocations[task][i] for task in TASKS for i, stratum in enumerate(STRATA)}
    order = sorted(pools, key=lambda label: (len(pools[label]) - counts[label], label))
    labels = [label for label in order for _ in range(counts[label])]
    results = []
    for start in range(8):
        ranks = {item["id"]: rank(seed, f"aoe-test-v2-{start}", item["id"])
                 for items in available.values() for item in items}

        def score(items):
            return (*diversity(items), tuple(sorted(ranks[item["id"]] for item in items)))

        chosen, used = [], set()
        for label in labels if start % 2 == 0 else reversed(labels):
            selected = min((item for item in pools[label] if item["id"] not in used),
                           key=lambda item: score([*chosen, item]))
            chosen.append(selected)
            used.add(selected["id"])
        for _ in range(4):
            changed = False
            for position, previous in enumerate(chosen):
                used.remove(previous["id"])
                label = (previous["task"], previous["info"]["length_stratum"])
                chosen[position] = min((item for item in pools[label] if item["id"] not in used),
                                       key=lambda item: score([*chosen[:position], item, *chosen[position + 1:]]))
                changed |= chosen[position] is not previous
                used.add(chosen[position]["id"])
            if not changed:
                break
        results.append(chosen)
    best = min(results, key=lambda items: (diversity(items), tuple(sorted(
        rank(seed, "aoe-test-v2-final", item["id"]) for item in items))))
    return sorted(best, key=lambda item: (item["task"], STRATA.index(item["info"]["length_stratum"]),
                                          item["estimated_tokens"], item["id"]))


def select(candidates, settings, key_columns, rank):
    indexed = sorted(candidates, key=lambda item: item["id"])
    by_id = {item["id"]: item for item in indexed}
    if len(by_id) != len(indexed):
        raise ValueError("duplicate eligible AOE record IDs")
    missing = [key for key, task in MANDATORY_PILOTS.items() if key not in by_id or by_id[key]["task"] != task]
    if missing:
        raise ValueError(f"mandatory AOE pilots are ineligible: {', '.join(missing)}")
    pilot_quotas, test_quotas = quotas(settings)
    groups = {task: [{**item, "info": describe(item, key_columns[task])} for item in indexed if item["task"] == task]
              for task in TASKS}
    for task, items in groups.items():
        if len(items) < pilot_quotas[task] + test_quotas[task]:
            raise ValueError(f"AOE {task} needs {pilot_quotas[task]} pilot and {test_quotas[task]} test instances "
                             f"with only {len(items)} eligible")
    boundaries = stratify(groups)
    preferred = {task: preferred_lengths(count) for task, count in test_quotas.items()}
    deviation, pilot, available, capacities, actual, visited, bounded = choose_pilots(
        groups, pilot_quotas, test_quotas, preferred, settings["seed"], rank,
    )
    test = choose_test(available, actual, settings["seed"], rank)
    isolated = test_capacity({"test": test}, pilot)["test"]
    if (task_counts(pilot) != pilot_quotas or task_counts(test) != test_quotas or len(isolated) != len(test)
            or not MANDATORY_PILOTS.keys() <= {item["id"] for item in pilot}):
        raise ValueError("AOE selector violated a hard sampling constraint")
    test_ids = {item["id"] for item in test}
    def strata(mapping):
        return {task: dict(zip(STRATA, values, strict=True)) for task, values in mapping.items()}

    metadata = {
        "sampling_strategy": STRATEGY, "previous_benchmark_revision": BASELINE,
        "pilot_quotas": pilot_quotas, "test_quotas": test_quotas, "mandatory_pilot_ids": list(MANDATORY_PILOTS),
        "length_strata_boundaries": {task: dict(zip(("p33", "p67"), cuts, strict=True)) for task, cuts in boundaries.items()},
        "preferred_length_quotas": strata(preferred), "actual_length_quotas": strata(actual),
        "test_capacity_after_pilot": strata(capacities), "length_quota_deviation": deviation,
        "length_quota_deviation_reason": (
            "The selected pilots leave insufficient capacity in one or more preferred strata. "
            + ("The bounded search may omit alternative pilot assignments." if bounded else "All pilot choices were checked.")
            if deviation else None
        ),
        "pilot_combinations_visited": visited, "pilot_search_limit": PILOT_SEARCH_LIMIT, "pilot_search_bounded": bounded,
        "source_group_policy": GROUP_POLICY, "selection_priorities": PRIORITIES,
        "selection_constraints": [
            "English Academic and Medical records from the pinned release", "complete inputs within max_tokens",
            "valid original schema and gold", "mandatory pilots and exact task quotas",
            "zero split overlap by record ID, source path, document content and reliable source group",
        ],
        "selection_diff": {
            "retained_test_ids": sorted(test_ids & PREVIOUS_TEST), "added_test_ids": sorted(test_ids - PREVIOUS_TEST),
            "removed_test_ids": sorted(PREVIOUS_TEST - test_ids),
        },
    }
    eligible = [item["info"] for task in TASKS for item in groups[task]]
    return {"pilot": pilot, "test": test}, metadata, eligible


def repeated_details(items):
    paths, oids, groups, aliases, within = (defaultdict(set) for _ in range(5))
    for item in items:
        identifier = item["record_id"]
        if item["source_group"] is not None:
            groups[item["source_group"]].add(identifier)
        local = Counter(item["document_content_oids"])
        for path, oid in zip(item["source_paths"], item["document_content_oids"], strict=True):
            paths[path].add(identifier)
            oids[oid].add(identifier)
            aliases[oid].add(path)
            if local[oid] > 1:
                within[identifier].add(oid)
    return {name: {key: sorted(values) for key, values in sorted(mapping.items()) if len(values) > 1 or name == "within_instance"}
            for name, mapping in (("shared_paths", paths), ("shared_contents", oids), ("shared_groups", groups),
                                  ("content_aliases", aliases), ("within_instance", within))}


def summarize(items):
    groups = {item["source_group"] for item in items if item["source_group"] is not None}
    quantities = ("gold_row_count", "gold_cell_count", "non_key_cell_count", "nonempty_cell_count", "informative_cell_count",
                  "blank_cell_count", "null_cell_count", "literal_na_cell_count", "missing_cell_count", "duplicate_key_count")
    return {
        "instances": len(items), "document_references": sum(item["document_count"] for item in items),
        "distinct_source_paths": len({path for item in items for path in item["source_paths"]}),
        "distinct_document_contents": len({oid for item in items for oid in item["document_content_oids"]}),
        "identifiable_source_groups": len(groups), "unassigned_groups": sum(item["source_group"] is None for item in items),
        "lengths": distribution(item["input_estimated_tokens"] for item in items),
        "length_strata": {stratum: sum(item["length_stratum"] == stratum for item in items) for stratum in STRATA},
        "schema_widths": dict(sorted(Counter(item["schema_column_count"] for item in items).items())),
        "row_counts": dict(sorted(Counter(item["gold_row_count"] for item in items).items())),
        "document_counts": dict(sorted(Counter(item["document_count"] for item in items).items())),
        "explicit_valid_types": dict(sorted(Counter(str(kind) for item in items for kind in item["explicit_valid_types"].values()).items())),
        "unspecified_type_columns": sum(len(item["unspecified_schema_type_columns"]) for item in items),
        "missing_key_cells": sum(sum(item["missing_key_cells"].values()) for item in items),
        **{key: sum(item[key] for item in items) for key in quantities},
    }


def structural_statistics(items):
    return {"all": summarize(items), **{task: summarize([item for item in items if item["task"] == task]) for task in TASKS}}
