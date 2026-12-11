/* Offline dashboards, case inspection, and replay. */

let replayTimer = null;
const metricOptions = {
    informative_cells_lower: "Informative Cell F1 (lower)", informative_cells_upper: "Informative Cell F1 (upper)",
    fixed_slot_cells_lower: "Fixed-slot Cell F1 (lower)", fixed_slot_cells_upper: "Fixed-slot Cell F1 (upper)",
    rows: "Row F1", relations: "Relation F1", evidence_end_to_end: "Evidence F1 (end-to-end)",
    evidence_conditional: "Evidence F1 (conditional)"
};
const options = (values, labels = {}) => values.map(v => [v, labels[v] ?? name(v)]);
const display = value => value == null ? "—" : typeof value === "object" ? JSON.stringify(value) : String(value);
const distinct = values => [...new Set(values)].sort();
const scopeString = q => [q.dataset.toUpperCase(), name(q.regime), name(q.split),
    protocols[q.protocol], q.cohort + " cohort", q.valid === "yes" ? "conditional on valid output" : "end-to-end"].join(" · ");

function scoreCounts(rows, key, type) {
    const valid = rows.filter(c => c && c[0] + c[1] > 0);
    if (!valid.length) return {n: 0, value: null, counts: [0, 0, 0]};
    const counts = [0, 1, 2].map(i => total(valid.map(c => c[i])));
    const [g, p, c] = counts;
    const value = {macro: () => mean(valid.map(([G, P, C]) => 2 * C / (G + P))),
        micro: () => 2 * c / (g + p), precision: () => p ? c / p : 0, recall: () => g ? c / g : 0};
    return {n: valid.length, value: value[type](), counts};
}

function queryRows(q, ignore = []) {
    const fields = ["dataset", "regime", "split", "task", "stratum", "method", "execution"];
    return data.rows.filter(row => fields.every(key => ignore.includes(key) || !q[key] || q[key] === "all" || row[key] === q[key])
        && (ignore.includes("valid") || q.valid !== "yes" || row.valid)
        && (ignore.includes("evaluation") || q.evaluation === "all" || !q.evaluation ||
            row.scores[q.protocol]?.status === q.evaluation)
        && (ignore.includes("search") || !q.search || (row.instance + " " + row.id).toLowerCase().includes(q.search.toLowerCase())));
}

function countsOf(row, q, protocol = q.protocol) {
    return q.relation && q.relation !== "all" ? row.relations[q.relation] : row.scores[protocol]?.metrics[q.metric];
}
const isDefined = c => c && c[0] + c[1] > 0;

function pairedSelection(q, selected) {
    const score = row => isDefined(countsOf(row, q));
    if (q.cohort === "paired" && q.dataset === "aoe") {
        return selected.filter(row => aoeProtocols.every(protocol => isDefined(countsOf(row, q, protocol))));
    }
    if (q.cohort === "paired" && q.dataset === "docred") {
        const partner = new Set(queryRows({...q, method: "all"}).filter(row => row.method === q.reference && score(row)).map(r => r.key));
        return selected.filter(r => score(r) && partner.has(r.key));
    }
    if (q.cohort === "common") {
        const groups = new Map();
        for (const row of queryRows(q, ["method"])) {
            if (!score(row)) continue;
            if (!groups.has(row.key)) groups.set(row.key, new Set());
            groups.get(row.key).add(row.method);
        }
        return selected.filter(r => groups.get(r.key)?.size === data.methods.length && score(r));
    }
    return selected;
}

function controls(q, redraw, view) {
    function choose(key, label, rows) {
        return select(label, rows, q[key], value => {
            q[key] = value;
            if (key === "dataset") {
                Object.assign(q, {protocol: q.dataset === "aoe" ? aoeProtocols[3] : "docred-v1",
                    metric: q.dataset === "aoe" ? "informative_cells_lower" : "relations", task: "all", stratum: "all",
                    type: q.dataset === "aoe" ? "macro" : "micro", relation: "all"});
            }
            if (key === "split" || key === "regime") q.stratum = "all";
            redraw({key});
        });
    }
    const root = queryRows(q, ["stratum", "task", "method", "evaluation", "execution", "valid", "search"]);
    const aoe = q.dataset === "aoe";
    const metric = aoe ? [["informative_cells_lower", "Informative · lower"], ["informative_cells_upper", "Informative · upper"],
        ["fixed_slot_cells_lower", "Fixed slots · lower"], ["fixed_slot_cells_upper", "Fixed slots · upper"], ["rows", "Row F1"]]
        : Object.entries(metricOptions).slice(5);
    const lengthOrGroup = distinct(root.map(r => r.stratum).filter(Boolean));
    const relationTypes = distinct(root.flatMap(r => Object.keys(r.relations)));
    return box("filters",
        view === "efficiency" ? choose("dataset", "Dataset", [["aoe", "AOE"], ["docred", "DocRED"]]) : null,
        choose("regime", "Resource regime", [["baseline", "Baseline"], ["relaxed", "Relaxed"]]),
        choose("split", "Split", [["test", "Test"], ["pilot", "Pilot"]]),
        aoe && view !== "sensitivity" ? choose("protocol", "Protocol", options(aoeProtocols, protocols)) : null,
        choose("metric", "Metric", metric),
        choose("type", "Aggregation", [["macro", "Macro F1"], ["micro", "Micro F1"], ["precision", "Precision"], ["recall", "Recall"]]),
        choose("cohort", "Cohort", [["available", "Available cases"], ["paired", aoe ? "Same runs · all protocols" : "Same documents vs reference"],
            ["common", "Common to all six methods"]]),
        !aoe && q.cohort === "paired" ? choose("reference", "Reference method", data.methods.map(m => [m, methods[m][0]])) : null,
        choose("method", "Method", [["all", "All methods"], ...data.methods.map(m => [m, methods[m][0]])]),
        aoe ? choose("task", "Task", [["all", "All tasks"], ...options(distinct(root.map(r => r.task)), taskNames)]) : null,
        choose("stratum", aoe ? "Length stratum" : "Sampling group", [["all", "All"], ...options(lengthOrGroup)]),
        !aoe && q.metric === "relations" ? choose("relation", "Relation", [["all", "All relations"], ...options(relationTypes)]) : null,
        choose("execution", "Execution", [["all", "All outcomes"], ...options(distinct(root.map(r => r.execution)))]),
        view !== "sensitivity" ? choose("evaluation", "Evaluation", [["all", "All statuses"],
            ...options(distinct(root.map(r => r.scores[q.protocol]?.status).filter(Boolean)))]) : null,
        choose("valid", "Prediction policy", [["all", "Archived end-to-end"], ["yes", "Conditional on valid"]]));
}

function chartBars(series, label, openRows) {
    const bars = series.filter(x => x.value != null);
    if (!bars.length) return p("No defined observations match these filters.");
    const max = Math.max(...bars.map(x => x.value), 0.001), w = 860, height = bars.length * 52 + 37;
    const chart = figure(label, "0 0 " + w + " " + height,
        [0, 0.25, 0.5, 0.75, 1].map(t => {
            const x = 225 + t * 490;
            return svg("g", {}, svg("path", {d: "M" + x + " 0 V" + (height - 29), class: "grid-line"}),
                svg("text", {x, y: height - 7, class: "axis", "text-anchor": "middle"}, fmt(t * max)));
        }),
        ...bars.map((r, i) => {
            const group = svg("g", {class: "bar-hit", role: "button", tabindex: "0", "aria-label": "Inspect " + r.label},
            svg("text", {x: 2, y: 29 + i * 52, class: "svg-label"}, r.label),
            svg("rect", {x: 225, y: 10 + i * 52, width: Math.max(1, r.value / max * 490), height: 23, rx: 2,
                fill: methods[r.key]?.[1] ?? "#6366F1"}),
            svg("text", {x: 730, y: 29 + i * 52, class: "svg-label"}, fmt(r.value) + " · n=" + r.n));
            group.addEventListener("click", () => openRows(r));
            group.addEventListener("keydown", event => {
                if (event.key === "Enter" || event.key === " ") { event.preventDefault(); openRows(r); }
            });
            return group;
        }));
    return box("chart", chart, table(["Group", "Score", "Scored / eligible", "Runs"], series.map(r =>
        [r.label, fmt(r.value), r.n + " / " + r.eligible, button("Inspect", () => openRows(r), "", {disabled: !r.rows.length})]), label));
}

function scatter(points, xLabel, yLabel, xValue, yValue) {
    const sample = points.map(row => ({row, x: xValue(row), y: yValue(row)}))
        .filter(x => Number.isFinite(x.x) && Number.isFinite(x.y));
    if (!sample.length) return p("No complete pairs for this plot.");
    const xMax = Math.max(...sample.map(x => x.x), 0.001), yMax = Math.max(...sample.map(x => x.y), 0.001);
    const chart = figure(yLabel + " by " + xLabel + ", " + sample.length + " points", "0 0 640 290",
        [0, 0.25, 0.5, 0.75, 1].map(t => svg("g", {},
            svg("path", {d: "M77 " + (234 - t * 209) + " H612", class: "grid-line"}),
            svg("text", {x: 73, y: 238 - t * 209, class: "axis", "text-anchor": "end"}, fmt(t * yMax, 2)),
            svg("text", {x: 77 + t * 535, y: 252, class: "axis", "text-anchor": "middle"}, fmt(t * xMax, 2)))),
        sample.map(({row, x, y}) => svg("circle", {cx: 77 + x / xMax * 535, cy: 234 - y / yMax * 209, r: 4.5,
            fill: methods[row.method][1], opacity: 0.8}, svg("title", {}, row.instance + " · " + fmt(x) + ", " + fmt(y)))),
        svg("text", {x: 340, y: 278, class: "axis", "text-anchor": "middle"}, xLabel),
        svg("text", {x: 86, y: 19, class: "axis"}, yLabel));
    return box("chart", chart, p(sample.length + " plotted runs · Method colors match the summary table."),
        detail("Accessible plot data", pager(sample, page => table(["Instance", "Method", xLabel, yLabel],
            page.map(({row, x, y}) => [row.instance, methods[row.method][0], fmt(x), fmt(y)])))));
}

function pager(items, renderPage, size = 25) {
    const host = box("paged");
    let offset = 0;
    function draw() {
        host.replaceChildren(renderPage(items.slice(offset, offset + size)));
        if (items.length > size) host.append(box("actions",
            button("Previous page", () => { offset -= size; draw(); }, "", {disabled: !offset}),
            p((offset + 1) + "–" + Math.min(offset + size, items.length) + " of " + items.length),
            button("Next page", () => { offset += size; draw(); }, "", {disabled: offset + size >= items.length})));
    }
    draw();
    return host;
}

function catalog(rows, q) {
    const filtered = box("stack");
    const draw = term => {
        const items = rows.filter(r => !term || r.instance.toLowerCase().includes(term) || r.id.includes(term));
        filtered.replaceChildren(pager(items, page => table(["Instance", "Method", "F1 or status", "Outcome", "Open"],
            page.map(r => {
                const c = countsOf(r, q);
                return [r.instance, methods[r.method][0], isDefined(c) ? fmt(2 * c[2] / (c[0] + c[1])) :
                    name(r.scores[q.protocol]?.status), name(r.status), button(gallery.has(r.id) ? "Case & replay" : "Run summary",
                    () => drill("case", r.id))];
            }))));
        if (!items.length) filtered.append(p("No matching runs."));
    };
    draw("");
    return panel("Query Explorer", p(rows.length + " runs in this selection. The labelled gallery includes full archived replay."),
        el("label", {class: "control"}, headline("span", "Find an instance or run ID"),
            el("input", {type: "search", placeholder: "e.g. docred-dev-0572", oninput: e => draw(e.target.value.toLowerCase())})),
        filtered);
}

function defaults(view) {
    const docred = view === "docred";
    return {dataset: docred ? "docred" : "aoe", regime: "relaxed", split: "test",
        protocol: docred ? "docred-v1" : aoeProtocols[3], metric: docred ? "relations" : "informative_cells_lower",
        type: docred ? "micro" : "macro", cohort: docred ? "common" : view === "sensitivity" || view === "efficiency" ? "paired" : "available",
        method: "all", task: "all", stratum: "all", execution: "all", evaluation: "all", valid: "all", reference: "vcl", relation: "all"};
}

function dashboard(view, host) {
    const q = filterMemory.get(view) ?? defaults(view);
    filterMemory.set(view, q);
    const inspect = box("stack");
    function openRows(group) {
        q.selection = {ids: group.rows.map(r => r.id), protocol: group.protocol ?? q.protocol};
        inspect.replaceChildren(catalog(group.rows, {...q, protocol: group.protocol ?? q.protocol}));
        inspect.scrollIntoView({block: "start"});
    }
    function draw(change) {
        if (change) delete q.selection;
        if (change?.key === "metric" && q.metric !== "relations") q.relation = "all";
        if (view === "sensitivity") q.protocol = aoeProtocols[3];
        const filtered = queryRows(q), cohort = pairedSelection(q, filtered), aoe = q.dataset === "aoe";
        const groupList = q.method === "all" ? data.methods : [q.method];
        const complete = filtered.filter(r => r.execution === "success").length;
        const totalScoped = queryRows(q, ["execution", "evaluation", "valid"]).length;
        const partitions = Object.entries(filtered.reduce((counts, row) => {
            counts[row.execution] = (counts[row.execution] ?? 0) + 1;
            return counts;
        }, {}));
        const metric = r => countsOf(r, q);
        const truth = r => {
            const c = metric(r);
            return isDefined(c) ? 2 * c[2] / (c[0] + c[1]) : null;
        };
        const reports = groupList.map(key => {
            const rows = cohort.filter(r => r.method === key);
            return {key, label: methods[key][0], ...scoreCounts(rows.map(metric), key, q.type), rows,
                eligible: filtered.filter(r => r.method === key).length};
        });
        const scope = p((view === "sensitivity" ? scopeString(q).replace(protocols[q.protocol], "Four AOE protocols")
            : scopeString(q)) + " · " + metricOptions[q.metric] + " · " + name(q.type));
        inspect.replaceChildren(...(q.selection ? [catalog(q.selection.ids.map(id => rowIndex.get(id)),
            {...q, protocol: q.selection.protocol})] : []));
        const header = [headline("h1", {aoe: "AOE results", docred: "DocRED results", sensitivity: "Evaluation sensitivity",
            efficiency: "Cost and efficiency"}[view]), controls(q, draw, view), scope];
        const coverage = box("metrics trio", metricCard(filtered.filter(r => isDefined(metric(r))).length + " / " + filtered.length, "Defined scores before pairing"),
            metricCard(cohort.filter(r => isDefined(metric(r))).length + " / " + filtered.length, "Defined scores in active cohort"),
            metricCard(complete + " / " + filtered.length, "Structurally successful", totalScoped + " in unfiltered outcome scope"));
        if (view === "sensitivity") {
            const series = aoeProtocols.map((protocol, i) => {
                const local = {...q, protocol};
                const all = queryRows(local);
                const selected = pairedSelection(local, all);
                return {key: String(i), label: protocols[protocol], ...scoreCounts(selected.map(r => countsOf(r, local)), q.metric, q.type),
                    eligible: all.length, rows: selected.filter(r => isDefined(countsOf(r, local))), protocol};
            });
            const line = series.every(x => x.value != null) ? figure("Score across four AOE evaluation protocols", "0 0 860 205",
                svg("path", {d: "M80 160 H800 M80 25 H800", class: "grid-line"}),
                svg("polyline", {points: series.map((r, i) => (95 + 215 * i) + "," + (160 - 130 * r.value)).join(" "),
                    class: "diagram-line"}),
                ...series.map((r, i) => svg("g", {}, svg("circle", {cx: 95 + 215 * i, cy: 160 - 130 * r.value, r: 6, fill: "#6366F1"}),
                    svg("text", {x: 95 + 215 * i, y: 141 - 130 * r.value, class: "svg-label", "text-anchor": "middle"}, fmt(r.value)),
                    svg("text", {x: 95 + 215 * i, y: 188, class: "axis", "text-anchor": "middle"}, r.label)))) : null;
            host.replaceChildren(...header, panel("Four protocols on archived predictions",
                p("Semantic results are exploratory. Available cohorts vary in coverage. Same-run pairs keep all four scores on identical extraction IDs."),
                line ? box("slope-chart", line) : null, coverage, chartBars(series, "Protocol comparison", openRows)),
                panel("Judgment availability", table(["Protocol", "Scored / eligible", "Pending, invalid, or other recorded states"], series.map(r => {
                    const pool = queryRows({...q, protocol: r.protocol});
                    const statuses = {};
                    for (const row of pool) for (const [k,v] of Object.entries(row.scores[r.protocol]?.judgments ?? {})) {
                        statuses[k] = (statuses[k] ?? 0) + v;
                    }
                    return [r.label, r.n + " / " + r.eligible, Object.entries(statuses).map(([k, v]) => name(k) + " " + v).join(" · ") || "No semantic requests"];
                })), p("Judgment associations may share a receipt. They describe coverage and must not be added as distinct provider requests.")),
                inspect, catalog(cohort, q));
            return;
        }
        if (view === "efficiency") {
            const matched = cohort.filter(row => isDefined(metric(row)) && row.resources.known != null);
            const resourceRows = groupList.map(method => {
                const rows = filtered.filter(r => r.method === method);
                const scored = matched.filter(r => r.method === method);
                const known = rows.map(r => r.resources.known).filter(v => v != null);
                return {method, rows, scored, known, estimate: total(known), quality: scoreCounts(scored.map(metric), q.metric, q.type).value,
                    matchCost: mean(scored.map(r => r.resources.known)), matchSeconds: mean(scored.map(r => r.resources.seconds).filter(x => x != null)),
                    success: rows.length ? rows.filter(r => r.execution === "success").length / rows.length : null};
            });
            const max = Math.max(...resourceRows.map(r => r.estimate), 0.001);
            const chart = figure("Known cost split into generation, document indexing, and query embeddings", "0 0 880 " + (resourceRows.length * 46 + 18),
                ...resourceRows.map((r, i) => {
                    const totals = ["generation", "index", "query"].map(k => total(r.rows.map(x => x.resources[k])));
                    let x = 215;
                    const rects = totals.map((v, j) => {
                        const width = 540 * v / max, rect = svg("rect", {x, y: 8 + i * 46, width, height: 22,
                            fill: ["#6366F1", "#0891B2", "#D97706"][j]},
                        svg("title", {}, ["Generation", "Index", "Query"][j] + " $" + fmt(v, 6)));
                        x += width; return rect;
                    });
                    return svg("g", {}, svg("text", {x: 3, y: 27 + i * 46, class: "svg-label"}, methods[r.method][0]), ...rects,
                        svg("text", {x: 765, y: 27 + i * 46, class: "svg-label"}, "$" + fmt(r.estimate, 4)));
                }));
            const comparable = resourceRows.filter(r => r.matchCost != null && r.quality != null);
            const sameKeys = comparable.length > 1 && comparable.every(r =>
                JSON.stringify(distinct(r.scored.map(x => x.key))) === JSON.stringify(distinct(comparable[0].scored.map(x => x.key)))
                && r.scored.every(x => x.resources.complete));
            const frontier = sameKeys ? comparable.filter(a => !comparable.some(b =>
                b.matchCost <= a.matchCost && b.quality >= a.quality && (b.matchCost < a.matchCost || b.quality > a.quality))) : [];
            host.replaceChildren(...header, coverage, panel("Historical extraction accounting", chart,
                p("Generation · Document index · Query embeddings. Known amounts are historical estimates. Unresolved reservations are shown separately."),
                table(["Method", "Known / mean / median", "Index / query", "Failed cost", "Retained", "Gen / embed attempts", "Median latency", "Incomplete cost"],
                    resourceRows.map(r => [methods[r.method][0], [r.estimate, mean(r.known), median(r.known)].map(v => fmt(v, 5)).join(" / "),
                        ["index", "query"].map(k => fmt(total(r.rows.map(x => x.resources[k])), 5)).join(" / "),
                        fmt(total(r.rows.filter(x => x.execution === "failed").map(x => x.resources.known)), 5),
                        fmt(total(r.rows.map(x => x.resources.retained)), 5),
                        ["generation", "embedding"].map(k => integer(total(r.rows.map(x => x.resources.attempts[k])))).join(" / "),
                        fmt(median(r.rows.map(x => x.resources.seconds).filter(v => v != null)), 1) + " s",
                        r.rows.filter(x => !x.resources.complete).length])),
                table(["Method", "Input tokens", "Output tokens", "Reasoning tokens", "Cached reads", "Cache writes", "Campaign elapsed"],
                    resourceRows.map(r => [methods[r.method][0], ...["input_tokens","output_tokens","reasoning_tokens","cached_tokens","cache_write_tokens"]
                        .map(k => integer(total(r.rows.map(x => x.resources.usage[k]?.subtotal))) +
                            (r.rows.some(x => (x.resources.usage[k]?.eligible ?? 0) > (x.resources.usage[k]?.recorded ?? 0)) ? " known" : "")),
                        fmt(data.campaigns[q.regime + "/" + q.split].campaign_seconds / 60, 1) + " min"])),
                p("AOE judge ledger, both regimes and splits: $" + fmt(data.judge.usage.reconciled_estimate_usd, 6) + " known. " +
                    "The campaign elapsed time covers both datasets.")),
                panel("Matched resource and quality points", p(sameKeys ? "Quality–cost frontier: " + frontier.map(r => methods[r.method][0]).join(", ") :
                    "A quality–cost frontier requires identical instance cohorts and complete cost records for each included method."),
                    table(["Method","Matched runs","F1 or selected quality metric","Mean cost","Mean latency","Completion in scope"], resourceRows.map(r =>
                        [methods[r.method][0], r.scored.length, fmt(r.quality), fmt(r.matchCost, 5), fmt(r.matchSeconds, 1), fmt(r.success, 3)])),
                    detail("Cost versus F1", scatter(matched, "Known USD", "Instance F1", r => r.resources.known, truth)),
                    detail("Latency versus F1", scatter(matched, "Attempt seconds", "Instance F1", r => r.resources.seconds, truth)),
                    detail("Tokens versus document length", scatter(filtered, "Estimated source tokens", "Reported input subtotal",
                        r => r.length, r => r.resources.usage.input_tokens?.subtotal)), detail("Completion versus cost",
                        scatter(resourceRows.map(r => ({...r, instance: methods[r.method][0]})), "Mean known USD", "Completion rate",
                            r => mean(r.known), r => r.success))), catalog(cohort, q));
            return;
        }
        const groupsKey = aoe ? "task" : "stratum";
        const groups = distinct(filtered.map(r => r[groupsKey]).filter(Boolean));
        const doIntervals = q.metric === (aoe ? "informative_cells_lower" : "relations") &&
            q.type === (aoe ? "macro" : "micro") && (q.cohort !== "paired" || aoe) &&
            [q.task, q.stratum, q.execution, q.evaluation, q.valid, q.relation].every(x => x === "all");
        const ciRows = reports.map(r => {
            const s = doIntervals ? data.statistics[[q.regime, q.split, q.dataset, q.protocol, q.cohort, r.key].join("/")] : null;
            return [r.label, s?.groups ?? distinct(r.rows.filter(x => truth(x) != null).map(x => x.group)).length,
                s?.interval?.map(x => fmt(x)).join(" – ") ?? (s ? name(s.interval_status) : "Interval unavailable for this filter"),
                fmt(mean(r.rows.map(x => x.scores[q.protocol]?.alignment).filter(x => x != null)))];
        });
        const stateCounts = {};
        for (const row of filtered) {
            const status = row.scores[q.protocol]?.status ?? "unavailable";
            stateCounts[status] = (stateCounts[status] ?? 0) + 1;
        }
        host.replaceChildren(...header, ...(aoe ? [p("Semantic scores are post-hoc and exploratory. Deterministic Full-Schema is the original experimental reference.")] : []),
            coverage, panel("Method comparison", chartBars(reports, metricOptions[q.metric], openRows)),
            panel(aoe ? "Task × method" : "Sampling group × method",
                table([aoe ? "Task" : "Sampling group", ...groupList.map(m => methods[m][0])], groups.map(group =>
                    [taskNames[group] ?? name(group), ...groupList.map(method => {
                        const part = cohort.filter(r => r[groupsKey] === group && r.method === method);
                        const s = scoreCounts(part.map(metric), q.metric, q.type);
                        return button(fmt(s.value) + " · n=" + s.n, () => openRows({rows: part}), "heat",
                            {disabled: !part.length, "data-level": String(Math.floor((s.value ?? 0) * 4))});
                    })]))),
            panel("Statistical and alignment uncertainty",
                table(["Method", "Source groups", "95% cluster bootstrap", "Mean alignment width"], ciRows),
                p("Alignment width measures the difference between lower and upper cell scores for an alignment. Bootstrap uncertainty concerns the source sample."),
                !aoe ? detail("Archived paired relation comparisons", docredPairs(q)) : null),
            panel("Completion and evaluation states", table(["Axis", "State", "Count / active scope"],
                [...partitions.map(([k, v]) => ["Execution", name(k), v + " / " + filtered.length]),
                    ...Object.entries(stateCounts).map(([k, v]) => ["Evaluation", name(k), v + " / " + filtered.length])]),
                detail("Native failure reasons", table(["Status", "Count"], Object.entries(filtered.reduce((c, r) => {
                    if (r.execution !== "success") c[r.status] = (c[r.status] ?? 0) + 1;
                    return c;
                }, {})).map(([k, v]) => [name(k), v])))),
            detail("Per-instance score and source length", scatter(cohort, "Estimated source tokens", "Instance F1", r => r.length, truth)),
            detail(aoe ? "Row versus Cell F1" : "Relation versus Evidence F1", scatter(cohort,
                aoe ? "Row F1" : "Relation F1", aoe ? "Informative Cell F1" : "Evidence F1",
                r => ratio(r.scores[q.protocol]?.metrics[aoe ? "rows" : "relations"]),
                r => ratio(r.scores[q.protocol]?.metrics[aoe ? "informative_cells_lower" : "evidence_end_to_end"]))),
            ...(aoe ? [detail("Micro versus macro on the same runs", table(["Method", "Micro F1", "Macro F1", "n"], reports.map(r =>
                [r.label, fmt(scoreCounts(r.rows.map(metric), q.metric, "micro").value),
                    fmt(scoreCounts(r.rows.map(metric), q.metric, "macro").value), r.n])))] : []),
            detail("Baseline versus relaxed on matched runs", regimePairs(q)),
            inspect, catalog(cohort, q));
    }
    draw();
}
const ratio = c => isDefined(c) ? 2 * c[2] / (c[0] + c[1]) : null;

function regimePairs(q) {
    const arms = ["baseline", "relaxed"].map(regime => {
        const scope = {...q, regime};
        return pairedSelection(scope, queryRows(scope));
    });
    const groups = (q.method === "all" ? data.methods : [q.method]).map(method => {
        const choose = rows => new Map(rows.filter(r => r.method === method && isDefined(countsOf(r, q)))
            .map(r => [[r.dataset, r.instance, r.repetition].join("/"), r]));
        const [left, right] = arms.map(choose);
        const keys = [...left.keys()].filter(k => right.has(k));
        const [b, r] = [left, right].map(side => scoreCounts(keys.map(k => countsOf(side.get(k), q)), q.metric, q.type).value);
        return [methods[method][0], keys.length, fmt(b), fmt(r), fmt(b == null || r == null ? null : r - b)];
    });
    return box("stack", p("The protocol and metric stay fixed. A pair shares an instance, configuration, and repetition. Differences describe the combined resource change."),
        table(["Method", "Matched n", "Baseline", "Relaxed", "Relaxed − baseline"], groups));
}

function docredPairs(q) {
    const configs = data.campaigns[q.regime + "/" + q.split].conditions;
    const scope = data.archived_statistics[q.regime + "/" + q.split].filter(s => s.stratum[0] === "docred" &&
        s.reference && Object.keys(s.scope).length === 0);
    const identity = new Map(data.rows.filter(r => r.regime === q.regime && r.split === q.split).map(r => [r.id, r.method]));
    return table(["Method", "Compared with", "Paired n", "Δ micro F1", "95% interval"],
        scope.filter(s => q.method === "all" || identity.get(s.cohorts[0]?.[0]) === q.method).map(s =>
            [methods[identity.get(s.cohorts[0]?.[0])]?.[0] ?? Object.keys(configs).length,
                methods[identity.get(s.cohorts[1]?.[0])]?.[0] ?? "Unavailable", s.n, fmt(s.point),
                s.interval?.map(x => fmt(x)).join(" – ") ?? name(s.interval_status)]));
}

function overview(host) {
    host.replaceChildren(headline("h1", "Slide overview"), box("actions", button("Print slide deck", printDeck)),
        box("gallery-grid", data.slides.map(([chapter, title], i) => button([
            headline("small", chapter), headline("strong", String(i + 1).padStart(2, "0") + " · " + title)
        ], () => slide(i + 1), "gallery-card"))));
}

function appendix(host) {
    host.replaceChildren(headline("h1", "Scientific appendix"),
        panel("Sources and pinned method implementations", data.bibliography.map(([title, explanation, url]) =>
            box("citation", headline("h3", title), p(explanation), el("a", {href: url, target: "_blank", rel: "noopener noreferrer"}, "Open reference")))),
        panel("Sampling and data boundaries", p("AOE uses English Citation Context, Methodology Performance, and Medical. The test target is three short, four medium, and three long instances per task. Source paths, content hashes, and identifiable groups separate pilot and test."),
            p("DocRED uses the human-annotated development split. The test samples ten entity- or mention-complex, ten single-evidence-dominant, and ten multi-evidence-dominant documents. Counts of evidence sentences describe the sample."),
            detail("Dataset revisions and statistics", pre(data.datasets))),
        panel("Score definitions", p("G = gold denominator, P = predicted denominator, C = matched credit. Precision = C / P; recall = C / G. A one-sided comparison receives zero credit on the empty side, and a comparison with both denominators empty is undefined."),
            p("Micro F1 = 2ΣC / Σ(G + P). Macro F1 = the mean of defined run-level F1. AOE informative counts apply task-specific missing-value policy. Fixed slots count each target column for each row."),
            p("Row F1 uses maximum-cardinality one-to-one matching of occurrences. At that cardinality, exact minimum and maximum cell credits give the alignment bounds. DocRED evidence is measured per directed triple and sentence; conditional evidence only includes matched triples."),
            p("Available-case scoring uses the observed scores. Same-run pairing intersects protocols. Common-method scoring intersects instance IDs across all six methods. Intervals use 2,000 source-cluster bootstrap draws, seed 42, and a minimum of eight source groups.")),
        panel("Judge rubric and coverage", p("The archived " + data.judge.model + " evaluation is exploratory. Independent human calibration was never completed."),
            detail("Row identity rubric", pre(data.judge.row_rubric)), detail("Cell credit rubric", pre(data.judge.cell_rubric)),
            detail("Judgment settings and historical ledger", pre({...data.judge, row_rubric: undefined, cell_rubric: undefined}))),
        panel("Campaign and recovery provenance", Object.entries(data.campaigns).map(([scope, record]) => detail(scope, pre(record)))),
        panel("Reproducibility and redactions",
            pre("python generate_presentation.py --config configs/presentation_v1.json --output results/presentation/minibench_presentation.html"),
            p("The file contains the run catalog and a preselected library of full replays. Archived event indices, payload bytes, and source references retain their provenance. Personal path prefixes and recognized credentials are redacted during packaging. Medical and other source text is archived benchmark material."),
            p("Redacted blocks: " + data.blocks.redactions.length + " of " + data.blocks.count + "."),
            detail("Redacted block identifiers", pre(data.blocks.redactions))));
}

const diagramDetails = {
    motivation: ["Evidence can live in a different section from a key or value.", "A nearby mention can be irrelevant to the requested experimental setting.",
        "The table must bind values to row identity. DocRED binds evidence to directed triples.", "The output contract and score define what recovery means."],
    pipeline: ["Dataset snapshots define the inference source and the gold. Pilot and test remain isolated.",
        "Every attempt records the effective configuration, resource ceilings and prompt version.",
        "The original Full-Schema evaluator compares predictions to gold. An exploratory judge adds separate AOE protocol scores.",
        "The archived prediction and counts remain traceable from every dashboard."],
    vcl: ["The adapter renders the full ordered source context.", "The pinned upstream estrai_semantico operator receives the shared extraction task.",
        "One generation request goes through the shared client.", "The returned text goes to structural validation."],
    deepread: ["The original parser and directory preserve addressable sections and paragraphs.",
        "The archived configuration exposes one search mode: BM25, cosine vector retrieval, or equal-weight normalized hybrid.",
        "read_section returns an explicitly selected source range. Search results and reads are tracked independently.",
        "The original agent loop is adapted to the benchmark’s structured extraction contract."],
    memagent: ["The upstream quickstart templates receive consecutive chunks at UTF-8 boundaries.",
        "A model update receives the retained visible state and the next chunk.", "The visible memory guard is separate from the provider output cap.",
        "The final call uses the retained memory. MiniBench uses the prompt-only variant and performs no reinforcement learning."],
    rlm: ["The pinned upstream RLM completion loop drives the root requests.", "The worker holds context in a persistent Python REPL with network disabled.",
        "The host may dispatch leaf calls at depth one. Root and leaf use the same backbone in the archived campaigns.",
        "An accepted cell writes the answer string and readiness flag. The shared validator evaluates the resulting structured prediction."]
};
function diagramView(host) {
    const {key, i} = filterMemory.get("diagram") ?? {key: "pipeline", i: 0};
    const ref = {vcl: 5, deepread: 2, memagent: 3, rlm: 4}[key];
    const architecture = flows[key][i][0];
    const tab = box("stack", p(diagramDetails[key][i]));
    const all = box("actions", flows[key].map(([label], j) => button(label, () => {
        filterMemory.set("diagram", {key, i: j}); diagramView(host);
    }, i === j ? "primary" : "")));
    if (ref != null) {
        const [title, description, url] = data.bibliography[ref];
        tab.append(p(description), el("a", {href: url, target: "_blank", rel: "noopener noreferrer"}, title));
    }
    host.replaceChildren(headline("h1", architecture), all, panel("MiniBench implementation", tab));
}

function galleryView(host) {
    host.replaceChildren(headline("h1", "Extraction case gallery"),
        p("The selected cases illustrate successful, partial, unresolved and failed executions from both regimes."),
        box("gallery-grid", data.gallery.map(item => {
            const row = item.row;
            return button([headline("small", methods[row.method][0] + " · " + name(row.regime)),
                headline("strong", row.instance), p(item.note), tag(name(row.status), row.execution)],
            () => drill("case", item.run), "gallery-card");
        })));
}

function caseHeader(row, title) {
    return box("case-head", headline("h1", title ?? row.instance),
        box("actions", tag(row.dataset.toUpperCase()), tag(methods[row.method][0]), tag(name(row.regime)),
            tag(name(row.split)), tag(name(row.status), row.execution)),
        el("p", {class: "ident"}, row.id + " / " + row.attempt));
}

function cellTable(columns, rows, side, focus) {
    return table(["Row", ...columns], rows.map((row, i) => [
        tag(i + 1), ...columns.map(column => button(display(row[column]), () => focus(side, i, column),
            "cell-button", {title: "Inspect " + side + " row " + (i + 1) + ", " + column, "data-cell": side + "/" + i + "/" + column}))
    ]), side + " table");
}

function rawBlock(id, title) {
    const content = el("details", null, el("summary", null, title));
    content.addEventListener("toggle", async () => {
        if (!content.open || content.children.length > 1) return;
        try {
            const item = await getBlock(id);
            content.append(item ? box("stack", pre(item.value), el("p", {class: "ident"}, item.origin + " · " + item.original_sha256),
                item.redacted ? p("This block includes a recorded packaging redaction.") : null) : p("No archived payload for this reference."));
        } catch (error) {
            content.append(p(error.message));
        }
    });
    return content;
}

function aoeCase(block, host) {
    const {instance, case: record, judge} = block;
    const gold = instance.gold, pred = record.attempts[0].prediction;
    const columns = gold.table_schema.columns.map(x => x.name);
    const inspector = panel("Cell and row inspector", p("Select a cell to inspect aligned occurrences and recorded credits."));
    const comparisons = box("case-comparison");
    const states = {"full-schema-deterministic-v1": "Deterministic", "full-schema-normalized-v1": "Normalized",
        "full-schema-cell-judge-v1": "Cell Judge", "full-schema-row-cell-judge-v1": "Row & Cell Judge"};
    let protocol = aoeProtocols[3], selected = null, witness = "lower";
    const source = panel("Source documents", p("The pinned AOE release supplies document references. Highlighted terms are literal occurrences in the source, without a dedicated gold evidence annotation."));
    const sources = box("stack");
    source.append(sources);
    const finite = value => value == null ? null : value;
    const docs = instance.documents.map(d => rawBlock(d.sha256, d.name));
    sources.append(...docs);
    async function findEvidence(value, container) {
        let term = display(value).trim();
        if (term.length < 3 || term === "—") {
            container.replaceChildren(p("No informative literal to search.")); return;
        }
        term = term.toLowerCase();
        const matches = [];
        for (const d of instance.documents) {
            const text = (await getBlock(d.sha256))?.value;
            if (typeof text !== "string") continue;
            const index = text.toLowerCase().indexOf(term);
            if (index >= 0) {
                const line = text.slice(0, index).split("\n").length;
                matches.push(box("source-match", p(d.name + " · line " + line),
                    el("pre", {tabindex: "0"}, text.slice(Math.max(0, index - 180), index),
                        el("mark", null, text.slice(index, index + term.length)), text.slice(index + term.length, index + term.length + 180))));
            }
        }
        container.replaceChildren(...(matches.length ? matches : [p("No literal match in the saved documents. Inspect the sources for paraphrases or distributed evidence.")]));
    }
    function inspectCell(side, row, column) {
        selected = {side, row, column};
        const result = judge?.[protocol];
        const indexKey = side === "Gold" ? "gold_row_index" : "predicted_row_index";
        const counterpart = side === "Gold" ? "Prediction" : "Gold";
        const edgeIndex = side === "Gold" ? 0 : 1;
        const aligned = (result?.groups ?? []).flatMap(g => g.bounds?.informative?.[witness]?.edges ?? [])
            .filter(edge => edge[edgeIndex] === row).map(edge => [counterpart, edge[1 - edgeIndex], column].join("/"));
        for (const node of comparisons.querySelectorAll("[data-cell]")) {
            node.classList.toggle("selected", node.getAttribute("data-cell") === [side, row, column].join("/"));
            node.classList.toggle("aligned", aligned.includes(node.getAttribute("data-cell")));
        }
        const rows = result?.cells ?? [];
        const matches = rows.filter(x => Number.isInteger(x[indexKey]) && x[indexKey] === row && x.column === column);
        const value = (side === "Gold" ? gold.answers : pred?.rows)?.[row]?.[column];
        const evidence = box("stack");
        inspector.replaceChildren(headline("h2", side + " row " + (row + 1) + " · " + column),
            p(states[protocol] + " · Bound view: " + witness),
            p("Selected value: " + display(value)),
            matches.length ? matches.map(x => box("decision",
                tag(name(x.state ?? x.classification)), p("Gold row " + ((x.gold_row_index ?? -1) + 1)
                    + " ⇄ predicted row " + ((x.predicted_row_index ?? -1) + 1)),
                box("side-by-side", panel("Gold value", pre(x.gold ?? x.gold_value)),
                    panel("Predicted value", pre(x.prediction ?? x.predicted_value))),
                p("Rule: " + name(x.rule ?? x.method) + " · Credit: "
                    + (x.units ? fmt(finite(x.units.informative == null ? null : x.units.informative / (result.credit_scale ?? 100)))
                        : fmt(x.informative_units == null ? null : x.informative_units / 2))),
                x.request_id ? rawBlock(x.request_id, "Decision and judge receipt") : null)) :
                p("No scored candidate for this row and column in the selected protocol. Review unmatched rows or pending decisions."),
            button("Find the literal in source documents", () => findEvidence(value, evidence)), evidence,
            button("Open execution trace", () => drill("replay", record.run.run_id)));
        inspector.scrollIntoView({block: "nearest"});
    }
    const compareControls = box("actions",
        select("Evaluation protocol", Object.entries(states), protocol, value => { protocol = value; renderComparison(); }),
        select("Alignment witness", [["lower", "Conservative lower bound"], ["upper", "Upper bound"]], witness,
            value => { witness = value; renderComparison(); }));
    function renderComparison() {
        const result = judge?.[protocol];
        const bound = result?.informative?.[witness];
        const groups = result?.groups ?? [];
        const edges = groups.flatMap(g => g.bounds?.informative?.[witness]?.edges ?? []);
        const unpaired = result?.unmatched;
        const rows = pred?.rows ?? [];
        comparisons.replaceChildren(
            box("status-line", tag(name(result?.status)), tag("Cell F1 " + fmt(bound?.f1)),
                tag("Row F1 " + fmt(result?.rows?.f1)), tag("Alignment width " + fmt(result?.informative?.alignment_sensitivity)),
                tag("Bound " + name(result?.informative?.status))),
            box("side-by-side", panel("Gold", cellTable(columns, gold.answers, "Gold", inspectCell)),
                panel("Prediction", rows.length ? cellTable(columns, rows, "Prediction", inspectCell) : p("The archive contains no valid predicted rows."))),
            edges.length ? panel("Aligned occurrences", box("actions", edges.map(([g, pr]) => button(
                "Gold " + (g + 1) + " ⇄ Prediction " + (pr + 1), () => inspectCell("Gold", g, columns.at(-1)), "alignment-link")))) : null,
            detail("Unmatched, duplicate, or unresolved row records", pre(unpaired ?? record.detail.groups)),
            detail("Structured prediction JSON", pre(pred)));
        if (selected) inspectCell(selected.side, selected.row, selected.column);
    }
    host.append(panel("Extraction query and schema", p(gold.query),
        table(["Key columns", "Requested columns"], [[(gold.key_columns ?? []).join(", "), columns.join(", ")]]),
        detail("Original schema", pre(gold.table_schema))),
        compareControls, comparisons, inspector, source,
        detail("Recorded errors and source references", pager(record.errors, rows => pre(rows), 15)));
    renderComparison();
}

function docredCase(block, host) {
    const {instance, case: record, vocabulary} = block;
    const gold = instance.gold, goldTriples = gold.labels, relations = record.detail.relations;
    const inspector = panel("Evidence inspector", p("Select a directed relation. The numbered sentences below retain the original indices."));
    const evidence = box("sentence-list");
    const headings = box("stack");
    function choose(row) {
        const [h, r, t] = row.triple;
        const label = id => (gold.vertexSet[id] ?? []).map(x => x.name).filter(Boolean).join(" / ");
        const gs = new Set(row.gold_evidence), ps = new Set(row.predicted_evidence);
        headings.replaceChildren(figure("Selected directed relation", "0 0 760 145",
            svg("rect", {x: 4, y: 29, width: 145, height: 85, rx: 8, class: "diagram-rect"}),
            svg("rect", {x: 605, y: 29, width: 145, height: 85, rx: 8, class: "diagram-rect"}),
            svg("path", {d: "M149 72 H596 M581 61 L596 72 L581 83", class: "diagram-line"}),
            svg("text", {x: 76, y: 75, class: "svg-label", "text-anchor": "middle"}, "Head #" + h),
            svg("text", {x: 675, y: 75, class: "svg-label", "text-anchor": "middle"}, "Tail #" + t),
            svg("text", {x: 377, y: 55, class: "svg-label", "text-anchor": "middle"}, row.relation_name ?? vocabulary[r] ?? r)),
            p("Head mentions: " + label(h)), p("Tail mentions: " + label(t)),
            box("actions", tag(name(row.classification)), tag("Gold evidence " + [...gs].join(", ")), tag("Predicted evidence " + [...ps].join(", "))),
            detail("Archived relation comparison", pre(row)));
        evidence.replaceChildren(...gold.sents.map((words, index) => {
            const s = gs.has(index) && ps.has(index) ? "gold and predicted" : gs.has(index) ? "gold" : ps.has(index) ? "predicted" : "";
            const heads = (gold.vertexSet[h] ?? []).filter(m => m.sent_id === index);
            const tails = (gold.vertexSet[t] ?? []).filter(m => m.sent_id === index);
            const text = words.map((word, i) => {
                const isHead = heads.some(m => m.pos[0] <= i && i < m.pos[1]);
                const isTail = tails.some(m => m.pos[0] <= i && i < m.pos[1]);
                return [" ", isHead || isTail ? el("mark", {class: isHead ? "head" : "tail",
                    title: isHead ? "Head mention" : "Tail mention"}, word) : word];
            });
            return box("sentence " + (s ? "evidence" : ""), tag(index), p(text), s ? tag(s) : null);
        }));
    }
    inspector.append(headings, evidence);
    const attempt = record.attempts[0];
    host.append(panel(gold.title ?? "Directed relations",
        p(goldTriples.length + " original relation annotations · " + (attempt.prediction?.relations?.length ?? 0)
            + " structured prediction triples"), box("side-by-side",
            detail("Gold triples", pre(goldTriples)), detail("Predicted triples", pre(attempt.prediction?.relations))),
        pager(relations, rows => table(["Head → tail", "Relation", "Alignment", "Gold / predicted evidence", "Inspect"],
            rows.map(r => [r.triple[0] + " → " + r.triple[2], r.relation_name ?? r.triple[1], name(r.classification),
                (r.gold_evidence ?? []).join(", ") + " / " + (r.predicted_evidence ?? []).join(", "),
                button("Highlight", () => { choose(r); inspector.scrollIntoView({block: "nearest"}); })])))), inspector,
        detail("Recorded errors", pager(record.errors, rows => pre(rows), 15)));
    if (relations.length) choose(relations.find(r => (r.gold_evidence?.length ?? 0) > 1) ?? relations[0]);
}

function instanceRuns(row) {
    const others = data.rows.filter(r => r.instance === row.instance && r.split === row.split);
    return detail("Same instance across configurations and regimes", table(["Method", "Regime", "Outcome", "Open"],
        others.map(r => [methods[r.method][0], name(r.regime), name(r.status),
            button(gallery.has(r.id) ? "Case & replay" : "Run summary", () => drill("case", r.id))])));
}

async function caseView(run, host, revision) {
    const row = rowIndex.get(run);
    if (!row) { galleryView(host); return; }
    const item = gallery.get(run);
    const block = item ? await getBlock(item.block) : null;
    if (revision !== renderId) return;
    host.replaceChildren(caseHeader(row), item ? p(item.note) : p("This catalog entry contains archived metrics and provenance. The curated gallery includes raw source, prediction, and replay for the selected cases."),
        box("actions", block ? button("Open execution replay", () => drill("replay", run), "primary") : null,
            button("Browse all replay cases", () => drill("gallery"))),
        panel("Evaluation record", table(["Protocol", "Status", "Scored metric", "Gold / predicted", "Credit", "F1"],
            Object.entries(row.scores).flatMap(([protocol, entry]) => {
                const fields = Object.entries(entry.metrics);
                return fields.length ? fields.map(([field, c]) => [protocols[protocol], name(entry.status), metricOptions[field] ?? name(field),
                    c[0] + " / " + c[1], fmt(c[2]), fmt(ratio(c))]) : [[protocols[protocol], name(entry.status), "—", "—", "—", "—"]];
            }))));
    if (block) {
        if (row.dataset === "aoe") aoeCase(block.value, host);
        else docredCase(block.value, host);
        host.append(panel("Archived attempt", rawBlock(block.value.case.attempts[0].prediction_ref, "Raw prediction envelope"),
            detail("Artifact provenance", pre({trace: block.origin, original_sha256: block.original_sha256,
                embedded_sha256: block.embedded_sha256, redacted: block.redacted}))));
    }
    host.append(instanceRuns(row), detail("Resource record and assessment identifiers",
        pre({assessment: row.assessment, campaign: row.campaign, errors: row.errors, resources: row.resources})));
}

function stopReplay() {
    clearInterval(replayTimer);
    replayTimer = null;
}

function eventPanel(event, raw, row) {
    const payload = raw?.value ?? {}, preview = event.preview ?? {};
    if (event.event_type === "memory_update") {
        return box("stack", box("actions", tag("Chunk " + payload.chunk_id), tag(name(payload.status)),
            tag(integer(payload.reference_tokens) + " / " + integer(payload.memory_capacity) + " visible memory tokens")),
            detail("Current source chunk", pre(preview.chunk_text)), box("side-by-side",
                panel("Previous memory", pre(payload.memory_before)), panel("Accepted memory", pre(payload.accepted_memory))),
            detail("Raw generated memory", pre(payload.raw_memory)), detail("Archived line diff", pre(preview.memory_diff)));
    }
    if (event.event_type === "repl_execution" || event.event_type === "repl_cell_start") {
        return box("stack", p("Root iteration " + payload.root_iteration + " · REPL cell " + payload.cell),
            pre(payload.code), box("side-by-side", panel("Standard output", pre(payload.stdout)), panel("Standard error", pre(payload.stderr))),
            payload.discarded_characters ? p(payload.discarded_characters + " characters omitted by the original REPL feedback cap.") : null,
            p("Recorded leaf indices: " + (payload.subcall_indices?.join(", ") || "none")),
            payload.final_submission ? tag("Final submission") : null);
    }
    if (event.event_type === "retrieval_request") return panel("Search or read request", pre(payload.args ?? payload));
    if (event.event_type === "retrieval_result" || event.event_type === "document_read") {
        const records = payload.result?.results ?? [];
        return box("stack", p(name(payload.tool) + " · round " + payload.round),
            table(["Rank", "Document", "Section", "Paragraphs", "Recorded score"],
                (preview.coordinates ?? []).map((r, i) => [i + 1, r.doc_id, r.node_id, r.paragraph_indexes.join(", "), fmt(r.score)])),
            records.map((r, i) => detail("Returned text " + (i + 1), pre(r.text ?? r))));
    }
    if (event.event_type === "generation_request") {
        return box("stack", p((row.method === "vcl" ? "Full-document request" : name(event.phase)) + " · " + payload.requested_model),
            p(integer(payload.request_bytes) + " UTF-8 bytes · " + integer(payload.analytical_input_estimate) + " estimated input tokens"),
            detail("Exact recorded request", pre(payload.request)));
    }
    if (event.event_type === "generation_response") {
        return box("stack", p(name(event.phase) + " · " + name(payload.status)), pre(payload.raw_response ?? payload.error),
            detail("Provider-reported usage", pre(payload.usage)));
    }
    return Object.keys(preview).length ? pre(preview) : p("The archived payload is available below.");
}

function coverageMap(events, through) {
    const kinds = new Map(), retrieved = new Set(), read = new Set();
    function addCoordinates(coords, target) {
        for (const x of coords ?? []) {
            for (const i of x.paragraph_indexes ?? []) target.add([x.doc_id, x.node_id, i].join("/"));
        }
    }
    for (const event of events.slice(0, through)) {
        const preview = event.preview;
        if (event.event_type === "document_index") {
            for (const n of preview.nodes ?? []) kinds.set([n.doc_id, n.node_id].join("/"), n);
        }
        if (event.event_type === "retrieval_result") addCoordinates(preview.coordinates, retrieved);
        if (event.event_type === "document_read") addCoordinates(preview.coordinates, read);
    }
    const coords = [...new Set([...retrieved, ...read])].sort();
    return box("stack", box("actions", tag(kinds.size + " indexed section entries"), tag(retrieved.size + " retrieved paragraphs"),
        tag(read.size + " explicitly read paragraphs")),
        detail("Observed source coordinates through this step", pager(coords, page => table(["Document / section / paragraph", "Observed access"],
            page.map(c => [c, [retrieved.has(c) ? "Retrieved" : "", read.has(c) ? "Read" : ""].filter(Boolean).join(" and ")])), 30)));
}

async function replayView(run, host, revision) {
    const item = gallery.get(run);
    if (!item) { galleryView(host); return; }
    const record = await getBlock(item.block);
    if (revision !== renderId) return;
    const {trace, case: caseInfo} = record.value;
    const row = item.row, events = trace.events;
    const eventPositions = new Map(events.map(e => [e.event_id, e.sequence_number]));
    const positions = new Map(events.map(e => [e.sequence_number, e]));
    const summary = box("stack"), content = box("stack"), timeline = box("stack");
    const prefs = filterMemory.get("replay/" + run) ?? {speed: 600, category: "all"};
    filterMemory.set("replay/" + run, prefs);
    let step = Math.min(route.event, events.length), selectedVersion = 0;
    const filtered = () => events.filter(e => prefs.category === "all" || e.event_type === prefs.category);
    const seek = el("input", {type: "range", min: 1, max: events.length, value: step,
        "aria-label": "Event step", oninput: e => jump(Number(e.target.value))});
    const stepNumber = el("input", {type: "number", min: 1, max: events.length, value: step,
        "aria-label": "Jump to event", onchange: e => jump(Number(e.target.value))});
    function stepBy(delta) {
        const scope = filtered();
        const list = delta > 0 ? scope : [...scope].reverse();
        const next = list.find(e => delta > 0 ? e.sequence_number > step : e.sequence_number < step);
        if (next) jump(next.sequence_number);
        else { stopReplay(); play.textContent = "Play"; }
    }
    const play = button("Play", () => {
        if (replayTimer != null) { stopReplay(); play.textContent = "Play"; return; }
        play.textContent = "Pause";
        replayTimer = setInterval(() => stepBy(1), prefs.speed);
    }, "primary");
    function jump(value) {
        step = Math.min(events.length, Math.max(1, Math.trunc(value) || 1));
        route.event = step;
        history.replaceState(null, "", "#" + new URLSearchParams({slide: route.slide, view: "replay", run, event: step}));
        seek.value = step;
        stepNumber.value = step;
        renderEvent();
    }
    function showTimeline() {
        const records = filtered();
        timeline.replaceChildren(pager(records, page => table(["Step", "Event", "Phase", "Status"], page.map(e => [
            button(String(e.sequence_number), () => jump(e.sequence_number)), name(e.event_type), name(e.phase), name(e.status)
        ])), 25));
    }
    async function renderEvent() {
        const version = ++selectedVersion;
        const event = positions.get(step);
        const calls = trace.calls.filter(c => eventPositions.get(c.outcome_event) <= step);
        const usage = calls.map(c => c.outcome?.usage?.input_tokens).filter(v => Number.isFinite(v));
        const known = calls.map(c => Number(c.outcome?.cost_usd)).filter(v => Number.isFinite(v));
        summary.replaceChildren(
            box("actions", tag("Event " + step + " / " + events.length), tag(fmt(event.relative_time_seconds, 2) + " s"),
                tag(integer(usage.length ? total(usage) : null) + " reported input tokens so far"),
                tag((known.length ? "$" + fmt(total(known), 6) : "—") + " known cost so far"),
                tag("Execution outcome: " + name(row.status), row.execution)));
        content.replaceChildren(headline("h2", name(event.event_type)), p("Loading the recorded event…"));
        const raw = event.payload_reference ? await getBlock(event.payload_reference) : null;
        if (version !== selectedVersion || revision !== renderId) return;
        content.replaceChildren(headline("h2", name(event.event_type)), p("Phase: " + name(event.phase) + " · Status: " + name(event.status)),
            eventPanel(event, raw, row),
            row.method.startsWith("deepread") ? panel("Observed source coverage", coverageMap(events, step)) : null,
            raw ? rawBlock(event.payload_reference, "Raw event payload and provenance") : null,
            detail("Journal event identity", pre({event: event.event_id, previous: event.previous_sha256,
                sha256: event.sha256, parent: event.parent_event_id, sources: event.source_references})));
    }
    const explorer = select("Replay case", data.gallery.map(c => [c.run,
        methods[c.row.method][0] + " · " + c.row.instance + " · " + c.row.regime]), run, value => openView("replay", value));
    const tree = row.method === "rlm" ? replayTree(events, jump) : null;
    host.replaceChildren(caseHeader(row, "Execution replay"), p(item.note), box("actions", explorer,
        button("Inspect gold and prediction", () => drill("case", run)), button("Case gallery", () => drill("gallery"))),
        panel("Replay controls", box("actions", button("← Previous event", () => stepBy(-1)), play,
            button("Next event →", () => stepBy(1)), select("Playback", [["1200", "0.5×"], ["600", "1×"], ["300", "2×"]], String(prefs.speed), v => {
                const playing = replayTimer != null; stopReplay(); prefs.speed = Number(v); if (playing) play.click();
            }), select("Event type", [["all", "All recorded events"], ...options(distinct(events.map(e => e.event_type)))], prefs.category, v => {
                prefs.category = v; showTimeline();
            }), el("label", {class: "control"}, headline("span", "Jump to event"), stepNumber)),
            seek, summary),
        box("replay-layout", panel(null, content), box("stack", tree, detail("All recorded events", timeline))),
        detail("Final prediction and observed attempt totals", pre({prediction: caseInfo.attempts[0].prediction, resources: row.resources})));
    showTimeline();
    jump(step);
}
function replayTree(events, jump) {
    const roots = events.filter(e => e.event_type === "root_iteration");
    const request = e => e.event_type === "generation_request";
    const leaf = e => request(e) && e.phase === "rlm_subcall";
    const response = e => events.find(r => r.event_type === "generation_response" && r.call_id === e.call_id);
    const linkEvent = (label, event) => event ? button(label, () => jump(event.sequence_number)) : null;
    return panel("Root · REPL · leaf", p("Parent links come from the archived journal. Expand a root and cell to inspect their requests and responses."),
        roots.map((root, index) => {
            const generation = events.slice(root.sequence_number, (roots[index + 1]?.sequence_number ?? events.length + 1) - 1)
                .find(e => request(e) && e.phase === "rlm_root");
            const cells = events.filter(e => e.event_type === "repl_cell_start" && e.parent_event_id === generation?.event_id);
            return detail("Root " + root.preview.iteration, box("tree", linkEvent("Root iteration event", root),
                linkEvent("Root request", generation), generation ? linkEvent("Root response", response(generation)) : null,
                cells.map(cell => {
                    const children = events.filter(e => e.parent_event_id === cell.event_id);
                    return detail("REPL cell " + cell.preview.cell, box("tree", linkEvent("Cell start", cell),
                        linkEvent("Cell result", children.find(e => e.event_type === "repl_execution")),
                        children.filter(leaf).map(e => box("actions", linkEvent("Leaf request · event " + e.sequence_number, e),
                            linkEvent("Leaf response", response(e))))));
                })));
        }));
}

function explore(view, run, host, revision) {
    if (["aoe", "docred", "sensitivity", "efficiency"].includes(view)) return dashboard(view, host);
    if (view === "overview") return overview(host);
    if (view === "appendix") return appendix(host);
    if (view === "gallery") return galleryView(host);
    if (view === "case") return caseView(run, host, revision);
    if (view === "replay") return replayView(run, host, revision);
    if (view === "diagram") return diagramView(host);
    host.replaceChildren(headline("h1", "Keyboard controls"),
        table(["Key", "Action"], [["Left / Right", "Previous or next slide"], ["Space", "Next slide"],
            ["Home / End", "First or last slide"], ["F", "Toggle fullscreen"], ["Escape", "Close the detail view"],
            ["Tab / Enter", "Move through interactive controls and activate"]]));
}

if (globalThis.minibenchEdition === "editorial") {
    globalThis.researchMetrics = {scoreCounts, pairedSelection, countsOf};
    globalThis.mountResearchExplorer = (view, run, host, navigate) => {
        stopReplay();
        route = {view, run, event: 1};
        openView = navigate;
        drill = navigate;
        return explore(view, run, host, ++renderId);
    };
} else {
    install();
}
