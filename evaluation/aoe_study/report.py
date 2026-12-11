"""Paired AOE scientific summaries and offline drill-down reports."""

from collections import Counter, defaultdict
from html import escape
from os.path import relpath
from pathlib import Path
from statistics import mean
from urllib.parse import quote

from analysis.storage import file_hash, inside, publish, write_json, write_rows
from reporting.builder import asset_hash, redact

from . import EXPLORATORY
from .judge import money, request, token_cost, usd_reserve
from .protocols import BASE, CELL, NORMALIZED, PROTOCOLS, ROW_CELL
from ..cells import column_policy, missing_kind
from ..common import fingerprint, metrics

BASELINE = "resource_constrained_baseline"
RELAXED = "relaxed_resource_limits"
STEPS = ((BASE, NORMALIZED), (NORMALIZED, CELL), (CELL, ROW_CELL))
FIELDS = ("rows", "informative", "fixed")


def audit(study, request_counts):
    groups = defaultdict(Counter)
    causes = Counter()
    for case in study.cases:
        score, run = case["base"], case["run"]
        key = "/".join((run["split"], case["archive"]["regime"], score["task"]))
        group = groups[key]
        group["planned"] += 1
        if not case["table"]:
            group["extraction_pending"] += 1
            continue
        group["valid_predictions"] += int(score["prediction_valid"])
        group["known_extraction_failures"] += int(not score["prediction_valid"])
        group["zero_informative_f1"] += int(score["informative_cells"]["lower"]["f1"] == 0)
        group["matched_rows"] += score["rows"]["credit"]
        group["gold_rows"] += score["rows"]["gold"]
        group["predicted_rows"] += score["rows"]["predicted"]
        for cell in case["baseline_detail"]["cells"]:
            causes[(key, cell["column"], cell["classification"])] += 1
            if cell["edge_id"] and cell["column"] == "Referenced content":
                group["aligned_referenced_content_comparisons"] += 1
                group["aligned_referenced_content_with_credit"] += int(cell["informative_units"] > 0)
            if cell["edge_id"] and cell["classification"] == "non_comparable_numeric":
                group["aligned_noncomparable_numeric"] += 1
    totals = sum(groups.values(), Counter())
    fixed, rows, extra, _ = study.requests()
    settings = study.judge

    def forecast(contexts):
        rendered = [request(c, settings) for c in contexts]
        from ..common import canonical
        tokens = [(len(canonical(payload)) + 3) // 4 for payload in rendered]
        rates = settings["pricing"]
        est = sum(token_cost(n, rates["input_per_million"]) + token_cost(160, rates["output_per_million"]) for n in tokens)
        return {"potential_generation_requests": len(tokens), "potential_token_count_requests": len(tokens),
                "estimated_input_tokens": sum(tokens), "estimated_output_tokens_per_request": 160,
                "generation_estimate_usd": money(est),
                "generation_ceiling_usd": money(len(tokens) * usd_reserve(settings, settings["max_input_tokens"])),
                "token_count_max_usd": rates["count_max_usd"]}

    return {"schema": "aoe-validity-audit-v1", "study_id": study.study_id,
            "summary": {"archive_totals": dict(totals), "potential_unique_requests": request_counts,
                        "cell_only_forecast": forecast(fixed.values()),
                        "full_semantic_forecast": forecast((rows | extra | fixed).values())},
            "archive_provenance": study.provenance, "by_task": dict(groups),
            "classification_counts": [{"group": k, "column": c, "classification": label, "count": n}
                                      for (k, c, label), n in sorted(causes.items())]}


def metric(result, name, bound="lower", column=None):
    if column is not None:
        return (result.get("columns", {}).get(column, {}).get(name, {}).get(bound) or {}).get("f1")
    score = result.get(name) or {}
    return (score if name == "rows" else score.get(bound) or {}).get("f1")


def baseline_columns(case, config):
    score = case["scores"][BASE]
    if not score.get("cells"):
        return
    record = case["gold"]
    cols = score["columns"] = {}
    for col in record["table_schema"]["columns"]:
        name = col["name"]
        if name in record["key_columns"]:
            continue
        markers, _ = column_policy(config, case["task"], col)
        rows = (record["answers"], case["prediction"]["rows"])
        counts = {"informative": [sum(missing_kind(row[name], markers) is None for row in side) for side in rows],
                  "fixed": [len(side) for side in rows]}
        cols[name] = {profile: {**dict(zip(("gold", "predicted"), pair))} for profile, pair in counts.items()}
        for field in counts:
            unit = field + "_units"
            for bound in ("lower", "upper"):
                selected = {edge for group in score["groups"]
                            for edge in group.get("objectives", {}).get(unit, {}).get(bound + "_edges", [])}
                credit = sum(c[unit] for c in score["cells"] if c["column"] == name and c["edge_id"] in selected)
                cols[name][field][bound] = metrics(*counts[field], credit / 2)


def mean_score(values):
    return mean(values) if values else None


def pair_summary(items):
    values = [(a, b) for a, b in items if a is not None and b is not None]
    return {"paired": len(values), "eligible": len(items), "mean_delta": mean_score([b - a for a, b in values]),
            "left_mean": mean_score([a for a, _ in values]), "right_mean": mean_score([b for _, b in values])}


def summarize(cases):
    groups, across_regimes, column_groups = defaultdict(list), defaultdict(dict), defaultdict(list)
    for case in cases:
        r = case["run"]
        group = (r["split"], case["regime"], r["configuration_id"])
        groups[(*group, "All tasks")].append(case)
        groups[(*group, case["task"])].append(case)
        across_regimes[(r["split"], r["configuration_id"], r["instance_id"], r["repetition"])][case["regime"]] = case
        names = {name for result in case["scores"].values() for name in result.get("columns", {})}
        for name in names:
            column_groups[(*group, case["task"], name)].append(case)
    macro, changes, columns, breakdown = [], [], [], []
    dims = ("split", "regime", "method", "task")
    for group, items in sorted(groups.items()):
        key = dict(zip(dims, group, strict=True))
        for protocol in PROTOCOLS:
            statuses = Counter(case["scores"][protocol]["status"] for case in items)
            for name in FIELDS:
                values = [metric(c["scores"][protocol], name) for c in items]
                highs = [metric(c["scores"][protocol], name, "upper") for c in items]
                values = [v for v in values if v is not None]
                highs = [v for v in highs if v is not None]
                macro.append({**key, "protocol": protocol, "metric": name, "macro_lower": mean_score(values),
                              "macro_upper": mean_score(highs), "scored": len(values), "planned": len(items),
                              "states": dict(statuses)})
            events = Counter(cell.get("state", cell.get("classification"))
                             for case in items for cell in case["scores"][protocol].get("cells", []))
            breakdown.extend({**key, "protocol": protocol, "decision": name, "count": n}
                             for name, n in sorted(events.items()))
        for left, right in STEPS:
            for name in FIELDS:
                summary = pair_summary([(metric(c["scores"][left], name), metric(c["scores"][right], name)) for c in items])
                changes.append({**key, "left": left, "right": right, "metric": name, **summary})
    for group, items in sorted(column_groups.items()):
        for left, right in STEPS:
            for name in ("informative", "fixed"):
                col = group[-1]
                summary = pair_summary([(metric(c["scores"][left], name, column=col),
                                         metric(c["scores"][right], name, column=col)) for c in items])
                columns.append({**dict(zip(dims, group[:-1], strict=True)), "column": col, "left": left, "right": right,
                                "metric": name, **summary})
    resource = defaultdict(list)
    for (split, method, _, _), item in across_regimes.items():
        a, b = item[BASELINE], item[RELAXED]
        for protocol in PROTOCOLS:
            for name in FIELDS:
                pair = metric(a["scores"][protocol], name), metric(b["scores"][protocol], name)
                for task in ("All tasks", a["task"]):
                    resource[(split, method, task, protocol, name)].append(pair)
    resource = [{"split": s, "method": m, "task": t, "protocol": p, "metric": n, **pair_summary(values)}
                for (s, m, t, p, n), values in sorted(resource.items())]
    rank_groups = defaultdict(dict)
    for case in cases:
        r = case["run"]
        rank_groups[(r["split"], case["regime"])].setdefault((r["instance_id"], r["repetition"]), {})[
            r["configuration_id"]] = case
    rankings = []
    for (split, regime), items in sorted(rank_groups.items()):
        for protocol in PROTOCOLS:
            methods = sorted({m for row in items.values() for m in row})
            common = [row for row in items.values() if set(row) == set(methods) and
                      all(metric(c["scores"][protocol], "informative") is not None for c in row.values())]
            order = sorted((mean(metric(row[m]["scores"][protocol], "informative") for row in common), m)
                           for m in methods) if common else []
            order.sort(key=lambda pair: (-pair[0], pair[1]))
            ranks = {}
            for i, (f1, method) in enumerate(order, 1):
                ranks.setdefault(f1, i)
                rankings.append({"split": split, "regime": regime, "protocol": protocol, "method": method,
                                 "rank": ranks[f1], "macro_f1": f1, "common_cases": len(common), "planned": len(items)})
    return {"aggregates": macro, "evaluation_deltas": changes, "resource_deltas": resource, "column_deltas": columns,
            "rankings": rankings, "decision_breakdown": breakdown}


FILTER = """
const search = document.querySelector('#filter');
search?.addEventListener('input', () => {
    const terms = search.value.toLowerCase().trim().split(/\\s+/).filter(Boolean);
    for (const row of document.querySelectorAll('tr[data-filter]')) {
        const value = row.textContent.toLowerCase();
        row.hidden = !terms.every(term => value.includes(term));
    }
});
"""
STYLE = """
:root{color-scheme:light;--ink:#17263a;--sub:#41556f;--border:#ccd8e5;--accent:#125b76;--wash:#edf4fa}
*{box-sizing:border-box}body{margin:0;background:#f5f8fc;color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:1480px;margin:auto;padding:2rem clamp(1rem,4vw,4rem)}header{border-bottom:1px solid var(--border);padding-bottom:1rem}
h1{font-size:clamp(1.7rem,4vw,2.7rem);line-height:1.12;margin:.4rem 0}h2{font-size:1.25rem;margin:.5rem 0 1rem}
p{color:var(--sub)}a{color:var(--accent);text-underline-offset:.2em}nav{display:flex;flex-wrap:wrap;gap:.7rem 1rem;padding:1rem 0}
section,details{margin:1rem 0;background:white;border:1px solid var(--border);border-radius:.7rem;padding:1rem}
summary{cursor:pointer;font-weight:650}summary::marker{color:var(--accent)}
.scroll{overflow:auto;max-height:28rem}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:.5rem;border-bottom:1px solid var(--border);vertical-align:top}th{position:sticky;top:0;background:var(--wash);z-index:1}
input{display:block;width:min(36rem,100%);margin:.35rem 0;padding:.6rem;font:inherit;border:1px solid var(--border);border-radius:.4rem}
pre{margin:.65rem 0;white-space:pre-wrap;overflow-wrap:anywhere;max-height:34rem;overflow:auto;background:var(--wash);padding:.75rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(25rem,100%),1fr));gap:1rem}.grid section{margin:0}
"""
SKIP = ("provenance", "annotations")


def string(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return escape(str(redact(value)))


def link(label, url):
    return f'<a href="{escape(url, quote=True)}">{string(label)}</a>'


def table(rows, fields, links=None):
    if not rows:
        return "<p>No data available.</p>"
    links = links or {}
    headings = "".join(f"<th scope='col'>{string(k.replace('_', ' ').title())}</th>" for k in fields)
    body = "".join("<tr data-filter>" + "".join(
        f"<td>{links[k](row) if k in links else string(row.get(k))}</td>" for k in fields) + "</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></div>'


def blob(value):
    from json import dumps
    return "<pre>" + escape(dumps(redact(value), ensure_ascii=False, indent=2)) + "</pre>"


def detail(title, content):
    return f"<details><summary>{string(title)}</summary>{content}</details>"


def page(path, title, lead, body, navigation=""):
    csp = (f"default-src 'none'; script-src 'sha256-{asset_hash(FILTER)}'; style-src 'sha256-{asset_hash(STYLE)}'; "
           "base-uri 'none'; form-action 'none'")
    html = (f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
            f'<meta http-equiv="Content-Security-Policy" content="{csp}"><title>{string(title)}</title>'
            f'<style>{STYLE}</style><main><header><a href="#content">Skip to content</a><h1>{string(title)}</h1>'
            f'<p>{string(lead)}</p></header><nav aria-label="Report navigation">{navigation}</nav>'
            f'<div id="content">{body}</div></main><script>{FILTER}</script></html>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8", newline="\n")


def filter_control():
    return '<label for="filter">Filter tables</label><input id="filter" type="search" placeholder="Method, task, protocol, or instance">'


def judge_mode(plan):
    if plan is None:
        return "deterministic"
    return EXPLORATORY if plan["phase"] == EXPLORATORY else "calibrated"


def render_report(stage, output, study, cases, decisions, analysis, usage, plan, calibration):
    exploratory = judge_mode(plan) == EXPLORATORY
    exploratory_notice = ("Exploratory LLM-as-a-judge evaluation without human review. "
                          "The original deterministic protocol is the primary result.")
    experiments = defaultdict(list)
    for case in cases:
        r = case["run"]
        key = fingerprint([r["split"], r["instance_id"]])
        experiments[key].append(case)
    index = []
    for key, items in sorted(experiments.items()):
        r = items[0]["run"]
        record = items[0]["gold"]
        index.append({"instance": r["instance_id"], "split": r["split"], "task": record["task"], "runs": len(items), "key": key})
        sources = []
        for doc in record["documents"]:
            path = inside(study.dataset / "table_extraction", doc["path"])
            sha = file_hash(path)
            if path.stem != sha:
                raise ValueError(f"source digest mismatch: {path.name}")
            dest = stage / "sources" / f"{sha}.html"
            if not dest.exists():
                page(dest, doc["source_path"], "Original dataset document", "<pre>" + string(path.read_text(encoding="utf-8")) + "</pre>",
                     link("Study overview", "../report.html"))
            sources.append(link(doc["source_path"], f"../sources/{sha}.html"))
        run_sections = []
        for case in items:
            r = case["run"]
            archives = case["archive"]
            trace_links = []
            folder = output / "instances"
            if archives["report"]:
                native = study.root / archives["report"]
                parent = native.parent
                instance_key = fingerprint(["aoe", r["split"], r["instance_id"]])
                first_attempt = f"{r['run_id']}-a0001"
                for label, candidate in (("Original dashboard", native),
                                         ("Original query explorer", parent / f"instances/{instance_key}.html"),
                                         ("Original execution trace", parent / f"traces/{first_attempt}.html")):
                    if candidate.is_file():
                        trace_links.append(link(label, quote(Path(relpath(candidate, folder)).as_posix(), safe="/.")))
            if case["journal"]:
                journal = inside(study.root / archives["experiment"], case["journal"])
                trace_links.append(link("Raw execution journal", quote(Path(relpath(journal, folder)).as_posix(), safe="/.")))
            scores = [{"protocol": protocol, "status": score["status"], "row_f1": metric(score, "rows"),
                       "informative_lower": metric(score, "informative"), "informative_upper": metric(score, "informative", "upper"),
                       "fixed_lower": metric(score, "fixed"), "fixed_upper": metric(score, "fixed", "upper")}
                      for protocol, score in case["scores"].items()]
            provenance = {"run_id": r["run_id"], "extraction_status": case["extraction_status"],
                          "gold_reference": case["gold_reference"], "raw_reference": case["raw_reference"]}
            assessments = []
            for protocol, score in case["scores"].items():
                cells = []
                request_ids = set()
                for cell in score.get("cells", []):
                    judge_id = cell.get("request_id")
                    if judge_id:
                        request_ids.add(judge_id)
                    cells.append({"cell_id": cell["cell_id"], "column": cell["column"], "g": cell["gold_row_index"],
                                  "p": cell["predicted_row_index"], "gold": cell.get("gold", cell.get("gold_value")),
                                  "prediction": cell.get("prediction", cell.get("predicted_value")),
                                  "decision": cell.get("state", cell.get("classification")),
                                  "rule": cell.get("rule", cell.get("method")), "judge": judge_id})
                request_ids.update(row["request_id"] for row in score.get("row_decisions", []))
                trace = {identity: decisions[identity] for identity in sorted(request_ids) if identity in decisions}
                assessments.append(detail(protocol, table(cells, ("g", "p", "column", "gold", "prediction", "decision", "rule", "judge"),
                                                     {"judge": lambda row: link("Judge receipt", "#req-" + r["run_id"] + "-" + row["judge"])
                                                      if row["judge"] in trace else string(row["judge"])})
                                          + detail("Row matching and bounds", blob({k: score[k] for k in
                                                   ("groups", "row_decisions", "unmatched", "unresolved_row_components") if k in score}))
                                          + detail("Cell evidence and score denominators", blob({"cells": score.get("cells", []),
                                                                                                 "columns": score.get("columns", {})}))))
            receipts = {identity: decisions[identity] for identity in sorted({c.get("request_id")
                        for s in case["scores"].values() for c in [*s.get("cells", []), *s.get("row_decisions", [])]
                        if c.get("request_id") in decisions})}
            records = "".join(f'<div id="req-{r["run_id"]}-{identifier}">{detail(identifier, blob(value))}</div>'
                              for identifier, value in receipts.items())
            run_sections.append(f'<section id="{r["run_id"]}"><h2>{string(r["configuration_id"])} · {string(case["regime"])}</h2>'
                                + "<nav>" + " ".join(trace_links) + "</nav>"
                                + table(scores, ("protocol", "status", "row_f1", "informative_lower", "informative_upper", "fixed_lower", "fixed_upper"))
                                + detail("Provenance", blob(provenance)) + detail("Archived prediction", blob(case["prediction"]))
                                + "".join(assessments) + (detail("Judge decisions and requests", records) if receipts else "") + "</section>")
        notice = f"<p>{string(exploratory_notice)}</p>" if exploratory else ""
        page(stage / "instances" / f"{key}.html", r["instance_id"], record["query"],
             notice + "<section><h2>Sources</h2><nav>" + " ".join(sources) + "</nav>" + detail("Gold table and schema",
             blob({"keys": record["key_columns"], "schema": record["table_schema"], "rows": record["answers"]}))
             + "</section>" + "".join(run_sections), link("Study overview", "../report.html"))

    summary = table(analysis["aggregates"], ("split", "regime", "method", "task", "protocol", "metric", "macro_lower", "macro_upper",
                                            "scored", "planned"), {"method": lambda row: link(row["method"], "#queries")})
    pair_fields = ("split", "method", "task", "metric", "paired", "eligible", "left_mean", "right_mean", "mean_delta")
    labels = {"aggregates": "Protocol coverage and F1", "evaluation_deltas": "Paired evaluation changes",
              "resource_deltas": "Paired relaxed versus baseline changes", "column_deltas": "Paired column changes",
              "rankings": "Rankings on shared instances", "decision_breakdown": "Observed decision categories", "queries": "Query explorer"}
    synthetic = plan and plan["fixture_sha256"]
    if exploratory:
        disclaimer = exploratory_notice + " Semantic scores include currently resolved observations."
        if synthetic:
            disclaimer = "Synthetic judge fixture data. " + disclaimer
    else:
        disclaimer = ("Synthetic judge fixture data." if synthetic else "No live judge judgments are included."
                      if not plan else "Semantic results include only currently resolved observations.")
    body = filter_control() + (
        f'<section><h2>Study scope</h2><p>{string(disclaimer)} This is a post-hoc study of archived AOE predictions. '
        'Evaluation changes compare protocols on the same prediction. Resource changes compare paired regimes under the '
        'same protocol. Column credit follows the selected global alignment witness. Counts describe scored coverage.</p></section>'
    )
    views = {"aggregates": summary,
             "evaluation_deltas": table(analysis["evaluation_deltas"], (*pair_fields[:3], "regime", "left", "right", *pair_fields[3:])),
             "resource_deltas": table(analysis["resource_deltas"], (*pair_fields[:3], "protocol", *pair_fields[3:])),
             "column_deltas": table(analysis["column_deltas"], (*pair_fields[:3], "regime", "column", "left", "right", *pair_fields[3:])),
             "rankings": table(analysis["rankings"], ("split", "regime", "protocol", "method", "rank", "macro_f1", "common_cases", "planned")),
             "decision_breakdown": table(analysis["decision_breakdown"], ("split", "regime", "task", "method", "protocol", "decision", "count")),
             "queries": table(sorted(index, key=lambda x: (x["split"], x["instance"])), ("split", "instance", "task", "runs"),
                              {"instance": lambda row: link(row["instance"], f"instances/{row['key']}.html")})}
    body += "".join(f'<section id="{key}"><h2>{title}</h2>{views[key]}</section>' for key, title in labels.items())
    body += detail("Judge cost and coverage", blob(usage)) if usage else "<p>No judge requests dispatched for this report.</p>"
    if calibration:
        body += detail("Human calibration and agreement", blob({k: v for k, v in calibration.items() if k not in SKIP}))
    page(stage / "report.html", "AOE evaluation validity", "MiniBench · archived resource sensitivity experiments", body,
         " ".join(link(title, f"#{key}") for key, title in labels.items()))


def export(study, cases, decisions, usage, plan, calibration, *, html):
    for case in cases:
        baseline_columns(case, study.base_config)
    analysis = summarize(cases)
    analysis.update(evaluation_mode=judge_mode(plan), primary_protocol=BASE)
    if plan is None:
        analysis["rankings"] = [row for row in analysis["rankings"] if row["protocol"] in (BASE, NORMALIZED)]
    identity = fingerprint([study.study_id, plan["plan_sha256"] if plan else None, decisions, usage, analysis])
    output = study.workspace / ("reports" if html else "evaluations") / identity
    with publish(output) as stage:
        write_rows(stage / "assessments.jsonl", cases)
        write_json(stage / "comparisons.json", analysis)
        write_json(stage / "judge_decisions.json", decisions)
        write_json(stage / "evaluation_resources.json", usage)
        if html:
            render_report(stage, output, study, cases, decisions, analysis, usage, plan, calibration)
        derived = {p.relative_to(stage).as_posix(): file_hash(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        write_json(stage / "manifest.json", {"schema": "aoe-study-artifacts-v1", "study_id": study.study_id,
                                            "artifact_id": identity, "provenance": study.provenance,
                                            "plan_sha256": plan["plan_sha256"] if plan else None,
                                            "evaluation_mode": judge_mode(plan), "primary_protocol": BASE,
                                            "synthetic_judge": bool(plan and plan["fixture_sha256"]),
                                            "derived_artifacts": derived})
    return output / "report.html" if html else output / "manifest.json"
