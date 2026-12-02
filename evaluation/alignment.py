"""Key-based AOE alignment and exact minimum and maximum cost assignments."""

from collections import Counter, defaultdict
from heapq import heappop, heappush
from pathlib import PurePosixPath
import re
import unicodedata

from .common import canonical


TITLE_COLUMNS = {"Cited paper title", "Referencing paper title", "paper_name"}


def normalize_text(value):
    return " ".join(unicodedata.normalize("NFC", value).split())


def key_value(value, name, filename_stems):
    if not isinstance(value, str):
        return value
    if name == "source_doc":
        value = unicodedata.normalize("NFC", value).strip()
        return filename_stems.get(value, value)
    value = normalize_text(value)
    return value.casefold() if name in TITLE_COLUMNS else value


def filename_aliases(names):
    stems = defaultdict(set)
    for name in names:
        path = PurePosixPath(name)
        if path.suffix == ".md":
            stems[path.stem].add(name)
    return {stem: next(iter(matches)) for stem, matches in stems.items() if len(matches) == 1 and stem not in names}


def make_keys(rows, columns, is_missing, aliases, *, normalized):
    keys = []
    for row in rows:
        values = [row[column] for column in columns]
        if any(is_missing(value, column) or isinstance(value, (dict, list))
               for value, column in zip(values, columns, strict=True)):
            keys.append(None)
        else:
            keys.append(tuple(key_value(value, column, aliases) for value, column in zip(values, columns, strict=True))
                        if normalized else tuple(values))
    return keys


def buckets(keys, indexes):
    grouped = defaultdict(list)
    for index in indexes:
        if keys[index] is not None:
            grouped[canonical(keys[index])].append(index)
    return grouped


def title_similarity(left, right):
    if left == right:
        return 1.0
    if (not isinstance(left, str) or not isinstance(right, str) or min(len(left), len(right)) < 8
            or re.findall(r"\d+", left) != re.findall(r"\d+", right)):
        return 0.0
    # Keep alternatives within 0.03 of the acceptance threshold for the margin check.
    width = max(len(left), len(right))
    allowed = width * 8 // 100
    if abs(len(left) - len(right)) > allowed:
        return 0.0
    previous = {j: j for j in range(allowed + 1)}
    for i, char in enumerate(left, 1):
        current = {0: i} if i <= allowed else {}
        for j in range(max(1, i - allowed), min(len(right), i + allowed) + 1):
            current[j] = min(previous.get(j, width) + 1, current.get(j - 1, width) + 1,
                             previous.get(j - 1, width) + (char != right[j - 1]))
        if min(current.values(), default=width) > allowed:
            return 0.0
        previous = current
    return 1 - previous.get(len(right), width) / width


def fuzzy_groups(gold_keys, pred_keys, remaining_g, remaining_p, columns):
    title_indices = [i for i, name in enumerate(columns) if name in TITLE_COLUMNS]
    if not title_indices:
        return []
    gold_counts = Counter(canonical(key) for key in gold_keys if key is not None)
    pred_counts = Counter(canonical(key) for key in pred_keys if key is not None)
    left = [i for i in sorted(remaining_g) if gold_keys[i] is not None and gold_counts[canonical(gold_keys[i])] == 1]
    right = [i for i in sorted(remaining_p) if pred_keys[i] is not None and pred_counts[canonical(pred_keys[i])] == 1]
    gold_options, pred_options = defaultdict(list), defaultdict(list)
    for g in left:
        for p in right:
            similarities = [title_similarity(a, b) if i in title_indices else float(canonical(a) == canonical(b))
                            for i, (a, b) in enumerate(zip(gold_keys[g], pred_keys[p], strict=True))]
            score = min(similarities)
            if score >= 0.92:
                gold_options[g].append((score, p))
                pred_options[p].append((score, g))

    def best(options):
        ordered = sorted(options, reverse=True)
        if ordered and ordered[0][0] >= 0.95 and (len(ordered) == 1 or ordered[0][0] - ordered[1][0] >= 0.03 - 1e-12):
            return ordered[0]
        return None

    groups = []
    for g, options in sorted(gold_options.items()):
        match = best(options)
        if match is not None:
            score, p = match
            if (reverse := best(pred_options[p])) is not None and reverse[1] == g:
                groups.append({"gold": [g], "predicted": [p], "strategy": "fuzzy_title", "similarity": score})
    return groups


def align_rows(gold_rows, pred_rows, columns, is_missing, filenames):
    aliases = filename_aliases(filenames)
    gold_raw, pred_raw = (make_keys(rows, columns, is_missing, aliases, normalized=False) for rows in (gold_rows, pred_rows))
    gold_keys, pred_keys = (make_keys(rows, columns, is_missing, aliases, normalized=True) for rows in (gold_rows, pred_rows))
    first, duplicates = {}, {}
    for i, row in enumerate(pred_rows):
        signature = canonical(row)
        if signature in first:
            duplicates[i] = first[signature]
        else:
            first[signature] = i
    remaining_g, remaining_p = set(range(len(gold_rows))), set(first.values())
    groups = []
    for stage, gkeys, pkeys in (("exact_key", gold_raw, pred_raw), ("normalized_key", gold_keys, pred_keys)):
        gb, pb = buckets(gkeys, sorted(remaining_g)), buckets(pkeys, sorted(remaining_p))
        for key in sorted(gb.keys() & pb.keys()):
            gs, ps = gb[key], pb[key]
            if stage == "exact_key" and (len(gs) != 1 or len(ps) != 1):
                continue
            groups.append({"gold": gs, "predicted": ps, "strategy": stage, "similarity": 1.0})
            remaining_g.difference_update(gs)
            remaining_p.difference_update(ps)
    for group in fuzzy_groups(gold_keys, pred_keys, remaining_g, remaining_p, columns):
        groups.append(group)
        remaining_g.difference_update(group["gold"])
        remaining_p.difference_update(group["predicted"])
    return groups, sorted(remaining_g), sorted(remaining_p), duplicates, gold_raw, pred_raw, gold_keys, pred_keys


def assignment(gold_count, pred_count, weights, *, maximize=False):
    """Send maximum flow at minimum cost. Costs use integer half-credit units."""
    if not weights:
        return 0, []
    if gold_count == pred_count == 1:
        return weights[0, 0], [(0, 0)]
    sink = gold_count + pred_count + 1
    graph = [[] for _ in range(sink + 1)]

    def add(src, dst, cost):
        edge = [dst, len(graph[dst]), 1, cost]
        graph[src].append(edge)
        graph[dst].append([src, len(graph[src]) - 1, 0, -cost])
        return edge

    for g in range(gold_count):
        add(0, g + 1, 0)
    for p in range(pred_count):
        add(gold_count + p + 1, sink, 0)
    offset = max(weights.values()) if maximize else 0
    edges = {(g, p): add(g + 1, gold_count + p + 1, offset - weight if maximize else weight)
             for (g, p), weight in sorted(weights.items())}
    # Initial costs are nonnegative. Shortest path potentials keep residual costs nonnegative.
    potential = [0] * len(graph)
    while True:
        distances = [float("inf")] * len(graph)
        parent = [None] * len(graph)
        distances[0] = 0
        queue = [(0, 0)]
        while queue:
            distance, node = heappop(queue)
            if distance != distances[node]:
                continue
            for index, (dst, _, capacity, cost) in enumerate(graph[node]):
                reduced = distance + cost + potential[node] - potential[dst]
                if capacity and reduced < distances[dst]:
                    distances[dst] = reduced
                    parent[dst] = node, index
                    heappush(queue, (reduced, dst))
        if parent[sink] is None:
            break
        for node, distance in enumerate(distances):
            if distance != float("inf"):
                potential[node] += distance
        dst = sink
        while dst:
            node, index = parent[dst]
            edge = graph[node][index]
            edge[2] = 0
            graph[dst][edge[1]][2] = 1
            dst = node
    pairs = [pair for pair, edge in edges.items() if not edge[2]]
    return sum(weights[pair] for pair in pairs), pairs
