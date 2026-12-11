"use strict";

const readBlock = id => {
    const node = document.getElementById(id);
    return node ? JSON.parse(node.textContent) : null;
};
const data = readBlock("report-data");
const meta = data.meta;
const hashPattern = /^[a-f0-9]{64}$/;
const methods = {
    vcl: ["VCL FullDocument", "#64748B"], deepread_bm25: ["DeepRead-BM25", "#2563EB"],
    deepread_vector: ["DeepRead-Vector", "#0891B2"], deepread_hybrid: ["DeepRead-Hybrid", "#4F46E5"],
    memagent: ["MemAgent w/o RL", "#D97706"], rlm: ["RLM depth 1", "#9333EA"]
};
const metricNames = {
    informative_cells_lower: "Informative Cell F1 (lower)", informative_cells_upper: "Informative Cell F1 (upper)",
    fixed_slot_cells_lower: "Fixed-slot Cell F1 (lower)", fixed_slot_cells_upper: "Fixed-slot Cell F1 (upper)",
    rows: "Row F1", relations: "Relation F1", evidence_end_to_end: "Evidence F1 (end-to-end)",
    evidence_conditional: "Evidence F1 (matched relations)"
};
const tasks = {
    academic_0: "Citation Context", academic_1: "Methodology Performance",
    medical_0: "Medical structured extraction", docred: "DocRED"
};
const navGroups = {
    Experiment: ["Overview", "Leaderboard"],
    Performance: ["AOE Analysis", ...(meta.aoe_judge ? ["AOE Judge"] : []), "DocRED Analysis", "Dataset", "Efficiency", "Statistical Analysis"],
    Investigate: ["Error Explorer", "Query Explorer", "Trace Explorer"],
    System: ["Resource Ledger", "Reproducibility", "Metric Glossary"]
};
const slug = text => text.toLowerCase().replaceAll(" ", "-");
const methodName = id => methods[id]?.[0] || id;
const color = id => methods[id]?.[1] || "#64748b";
const datasetName = id => ({aoe: "AOE", docred: "DocRED"}[id] || label(id));
const label = text => (text === null || text === undefined || text === "") ? "Unavailable" : String(text).replaceAll("_", " ");
const integer = n => n == null ? "—" : Number(n).toLocaleString("en-US");
const number = (n, digits = 3) => n == null || !Number.isFinite(Number(n)) ? "—" : Number(n).toFixed(digits);
const usd = n => n == null ? "—" : "USD " + number(n, 6);
const primaryMetric = dataset => dataset === "aoe" ? "informative_cells_lower" : "relations";
const defaultMode = dataset => dataset === "aoe" ? "macro" : "micro";
const group = (rows, key) => {
    const found = new Map();
    for (const row of rows) {
        const name = key(row);
        if (!found.has(name)) found.set(name, []);
        found.get(name).push(row);
    }
    return found;
};
const unique = values => [...new Set(values)];
const sortedUnique = values => unique(values.filter(v => v !== null && v !== undefined)).sort();
const compare = (a, b) => typeof a === "number" && typeof b === "number" ? a - b :
    String(a).localeCompare(String(b), "en", {numeric: true});

function el(tag, attrs, ...items) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
        if (v !== undefined && v !== null) node.setAttribute(k, v);
    }
    for (const child of items.flat(Infinity)) {
        if (child !== null && child !== undefined) node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
}

const p = (content, kind = "") => el("p", {class: kind}, content);
const div = (...items) => el("div", {}, items);
const stack = (...items) => el("div", {class: "stack"}, items);
const grid = (...items) => el("div", {class: "grid"}, items);
const panel = (title, ...items) => el("section", {class: "panel"}, title ? el("h2", {}, title) : null, items);
const empty = text => p(text || "No observations match the selected filters.", "muted");
const badge = (text, kind = "unknown") => el("span", {class: "badge " + kind}, text);
const textBlock = value => el("pre", {class: "text", tabindex: 0}, typeof value === "string" ? value : JSON.stringify(value, null, 2));
const paper = (title, value, open = false) => {
    const block = el("details", open ? {open: ""} : {}, el("summary", {}, title));
    block.addEventListener("toggle", () => {
        if (block.open && block.childElementCount === 1) block.append(typeof value === "function" ? value() : textBlock(value));
    });
    if (open) block.append(typeof value === "function" ? value() : textBlock(value));
    return block;
};
const status = value => badge(label(value), value && /^(scored|success|correct(?:_cell|_missing)?|true_positive|exact(?:_numeric_literal)?|numeric_equal|equivalent)$/.test(value) ? "correct" :
    value && /^(failed|missing|invalid|wrong|contradictory|unrelated|interrupted|delivery_unknown|.*error)/.test(value) ? "failure" :
    value && /^(extra|false_positive)/.test(value) ? "extra" : value === "ambiguous" ? "ambiguous" :
    value && /^(partial|false_negative)/.test(value) ? "partial" : "unknown");

const fkeys = ["dataset", "split", "task", "sampling_group", "configuration_id", "provider", "model",
    "experimental_regime", "protocol", "length_stratum", "minimum_length", "maximum_length",
    "execution_state", "evaluation_status", "error_category", "repetition"];
const getState = () => Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
const stateString = state => new URLSearchParams(Object.entries(state).filter(([,v]) => v !== undefined && v !== null && v !== "")).toString();
const filters = state => Object.fromEntries(Object.entries(state).filter(([k]) => fkeys.includes(k) || ["mode", "protocol", "metric", "conditional"].includes(k)));
const homepage = data.page === "overview" ? "" : "../report.html";
const localPrefix = data.page === "overview" ? "" : "../";

function href(view, parameters = {}, preserve = true) {
    const state = {...(preserve ? filters(getState()) : {}), ...parameters, view};
    let path = homepage;
    if (data.mode === "bundle" && !meta.summary_only) {
        if (view === "query-explorer" && hashPattern.test(state.instance)) {
            path = localPrefix + "instances/" + state.instance + ".html";
        } else if (view === "trace-explorer" && hashPattern.test(state.run) && /^a[0-9]{4,}$/.test(state.attempt)) {
            path = localPrefix + "traces/" + state.run + "-" + state.attempt + ".html";
        } else if (view === "payload" && hashPattern.test(state.content)) {
            path = localPrefix + "payloads/" + state.content + ".html";
        }
    }
    return path + "#" + stateString(state);
}

const link = (text, view, parameters, preserve = true) => el("a", {href: href(view, parameters, preserve)}, text);
const tableLink = (row, text, tab = "comparison") => {
    if (meta.summary_only) return text;
    return link(text, "query-explorer", {instance: row.instance_key, tab, run: row.run_id});
};

function update(state, key, value) {
    const next = {...state, [key]: value};
    if (!value) delete next[key];
    location.hash = stateString(next);
}

function selector(title, options, value, callback, all = null) {
    const control = el("select", {}, all !== null ? el("option", {value: ""}, all) : null,
        options.map(([key, text]) => el("option", {value: key}, text)));
    control.value = value ?? "";
    control.addEventListener("change", () => callback(control.value));
    return el("label", {class: "control"}, el("span", {}, title), control);
}

function input(title, value, callback, type = "search") {
    const control = el("input", {type, value: value || "", placeholder: type === "search" ? "Search" : ""});
    control.addEventListener("change", () => callback(control.value));
    return el("label", {class: "control"}, el("span", {}, title), control);
}

function table(columns, rows, {className = "", sort = null, search = false} = {}) {
    if (!rows.length) return empty();
    const tbody = el("tbody", {});
    let current = sort, descending = sort !== null, phrase = "";
    const head = columns.map(([title], index) => {
        const button = el("button", {type: "button"}, title);
        button.addEventListener("click", () => {
            descending = current === index ? !descending : false;
            current = index;
            draw();
        });
        return el("th", {scope: "col"}, button);
    });
    function draw() {
        let view = rows;
        if (phrase) view = view.filter(row => JSON.stringify(row).toLowerCase().includes(phrase));
        if (current !== null) {
            const get = columns[current][2] || columns[current][1];
            view = [...view].sort((a, b) => {
                const x = get(a), y = get(b);
                return x == null ? (y == null ? 0 : 1) : y == null ? -1 : (descending ? -1 : 1) * compare(x, y);
            });
        }
        head.forEach((cell, index) => {
            if (index === current) cell.setAttribute("aria-sort", descending ? "descending" : "ascending");
            else cell.removeAttribute("aria-sort");
        });
        tbody.replaceChildren(...view.map(row => el("tr", {}, columns.map(([,render]) => el("td", {}, render(row))))));
    }
    draw();
    const wrapper = el("div", {class: "table-wrap"}, el("table", {class: className}, el("thead", {}, el("tr", {}, head)), tbody));
    if (!search) return wrapper;
    const field = el("input", {type:"search", placeholder:"Filter table rows", "aria-label":"Filter table rows"});
    field.addEventListener("input", () => { phrase = field.value.trim().toLowerCase(); draw(); });
    return stack(field, wrapper);
}

function scores([g, pCount, c]) {
    const total = g + pCount;
    return {f1: total ? 2 * c / total : null, precision: pCount ? c / pCount : total ? 0 : null,
        recall: g ? c / g : total ? 0 : null, g, p: pCount, c};
}

function aggregate(rows, metric) {
    const counts = rows.map(r => r.metrics?.[metric]).filter(Boolean);
    const values = counts.map(c => scores(c).f1).filter(v => v !== null);
    const total = scores(counts.reduce((sum, row) => sum.map((v, i) => v + row[i]), [0, 0, 0]));
    return {macro: values.length ? values.reduce((a,b) => a+b, 0) / values.length : null,
        micro: total.f1, precision: total.precision, recall: total.recall, g: total.g, p: total.p,
        c: total.c, n: values.length, countRows: counts.length};
}

function scoped(rows, state, defaultProtocols = true) {
    return rows.filter(r => {
        for (const key of fkeys) {
            const val = state[key];
            if (!val) continue;
            if (key === "protocol" && r.dataset === "docred") continue;
            if (key === "minimum_length" || key === "maximum_length") {
                if (r.estimated_tokens == null || (key === "minimum_length" ? r.estimated_tokens < Number(val) : r.estimated_tokens > Number(val))) return false;
            } else if (key === "error_category") {
                if (!r.error_categories.includes(val)) return false;
            } else if (String(r[key]) !== val) return false;
        }
        return !defaultProtocols || state.protocol || r.dataset === "docred" || r.protocol === meta.settings.primary_aoe_protocol;
    });
}

const scopeName = row => [datasetName(row.dataset), row.split, row.provider + " " + row.model,
    label(row.experimental_regime), "repetition " + row.repetition].join(" · ");
const displayMetric = (state, dataset) => (Object.hasOwn(metricNames,state.metric) && (dataset === "aoe" ? /cells|rows/.test(state.metric) : /relations|evidence/.test(state.metric))) ?
    state.metric : primaryMetric(dataset);
const instanceScore = (row, metric) => row.metrics?.[metric] ? scores(row.metrics[metric]).f1 : null;
const metricValue = (row, metric) => number(instanceScore(row, metric));
const samePopulation = (left, right) => {
    if (left.length !== right.length) return false;
    const expected = new Set(right);
    return left.every(value => expected.has(value));
};

function comparisonGroups(rows, useCondition = false) {
    return group(rows, r => (useCondition ? r.configuration_hash : scopeName(r)));
}

function svg(tag, attributes = {}, ...items) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k,v] of Object.entries(attributes)) node.setAttribute(k, v);
    for (const child of items) node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    return node;
}

function barChart(rows, title, maximum = 1) {
    const valid = rows.filter(r => r.value !== null && Number.isFinite(r.value));
    if (!valid.length) return empty("No comparable values in this view.");
    const height = 28 * valid.length + 36;
    const chart = svg("svg", {class:"chart", viewBox:"0 0 640 " + height, role:"img", "aria-label":title});
    for (let i=0; i<=4; i++) {
        const x=172 + i*105;
        chart.append(svg("line",{x1:x,x2:x,y1:4,y2:height-27}), svg("text",{x,y:height-8,"text-anchor":"middle"},number(maximum*i/4,2)));
    }
    valid.forEach((r, i) => {
        const y = 9+28*i;
        const mark = svg("rect",{x:172,y,width:Math.max(1,420*r.value/maximum),height:17,rx:3,fill:r.color || "#4f46e5"},
            svg("title",{},r.label + " · " + number(r.value)));
        chart.append(svg("text",{x:166,y:y+13,"text-anchor":"end"},r.label), r.href ? svg("a",{href:r.href,
            "aria-label":r.label + " " + number(r.value)},mark) : mark);
        if (r.ci) {
            const x1 = 172+420*r.ci[0]/maximum, x2 = 172+420*r.ci[1]/maximum;
            chart.append(svg("line",{x1,x2,y1:y+9,y2:y+9,class:"interval"}));
        }
    });
    return chart;
}

function scatter(rows, xLabel, yLabel) {
    const values = rows.filter(r => r.x !== null && r.y !== null && Number.isFinite(r.x) && Number.isFinite(r.y));
    if (!values.length) return empty("No observations have both quantities available.");
    const maxX = Math.max(...values.map(r => r.x)) || 1, maxY = Math.max(...values.map(r => r.y)) || 1;
    const chart = svg("svg",{class:"chart",viewBox:"0 0 620 280",role:"img","aria-label":yLabel+" versus "+xLabel});
    for(let i=0;i<=4;i++) {
        const x=72+i*126,y=232-i*51;
        chart.append(svg("line",{x1:x,x2:x,y1:28,y2:232}),svg("line",{x1:72,x2:576,y1:y,y2:y}),
            svg("text",{x,y:249,"text-anchor":"middle"},number(maxX*i/4,maxX < 1 ? 4 : 1)),
            svg("text",{x:63,y:y+4,"text-anchor":"end"},number(maxY*i/4,2)));
    }
    chart.append(svg("text",{x:324,y:270,"text-anchor":"middle"},xLabel),svg("text",{x:72,y:17},yLabel));
    for (const r of values) {
        const x = 72+504*r.x/maxX, y = 232-204*r.y/maxY;
        const title = r.label + " · " + number(r.x,4) + " / " + number(r.y);
        const point = svg("circle",{cx:x,cy:y,r:5,fill:r.color || "#4f46e5"},svg("title",{},title));
        chart.append(r.href ? svg("a",{href:r.href,"aria-label":title},point) : point);
    }
    return chart;
}

function forest(rows) {
    if (!rows.length) return empty("No paired estimates are available.");
    const bound = Math.max(0.1, ...rows.flatMap(row => [Math.abs(row.point), ...(row.interval || []).map(Math.abs)]));
    const x = v => 400 + 200 * v / bound;
    const chart = svg("svg", {class:"chart",viewBox:"0 0 640 " + (rows.length*32+44),role:"img","aria-label":"Paired differences"});
    chart.append(svg("line",{x1:400,y1:4,x2:400,y2:rows.length*32+10,class:"zero"}));
    rows.forEach((row,i) => {
        const y=19+i*32;
        chart.append(svg("text",{x:193,y:y+4,"text-anchor":"end"},row.label));
        if (row.interval) chart.append(svg("line",{x1:x(row.interval[0]),x2:x(row.interval[1]),y1:y,y2:y,class:"interval"}));
        const point=svg("circle",{cx:x(row.point),cy:y,r:5,fill:row.color},svg("title",{},number(row.point)));
        chart.append(row.href ? svg("a",{href:row.href},point) : point);
    });
    chart.append(svg("text",{x:200,y:rows.length*32+27,"text-anchor":"middle"},number(-bound,2)),
        svg("text",{x:400,y:rows.length*32+27,"text-anchor":"middle"},"0"),
        svg("text",{x:600,y:rows.length*32+27,"text-anchor":"middle"},number(bound,2)));
    return chart;
}
