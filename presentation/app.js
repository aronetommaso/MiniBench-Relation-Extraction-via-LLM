"use strict";

const data = JSON.parse(document.getElementById("presentation-data").textContent);
const app = document.getElementById("app");
const methods = {
    vcl: ["VCL", "#64748B"], deepread_bm25: ["DeepRead BM25", "#2563EB"],
    deepread_vector: ["DeepRead Vector", "#0891B2"], deepread_hybrid: ["DeepRead Hybrid", "#4F46E5"],
    memagent: ["MemAgent", "#D97706"], rlm: ["RLM", "#9333EA"]
};
const protocols = {
    "full-schema-deterministic-v1": "Deterministic",
    "full-schema-normalized-v1": "Normalized",
    "full-schema-cell-judge-v1": "Cell Judge",
    "full-schema-row-cell-judge-v1": "Row & Cell Judge",
    "docred-v1": "DocRED deterministic"
};
const aoeProtocols = Object.keys(protocols).slice(0, 4);
const taskNames = {academic_0: "Citation Context", academic_1: "Methodology Performance", medical_0: "Medical", docred: "DocRED"};
const gallery = new Map(data.gallery.map(x => [x.run, x]));
const byPrefix = prefix => data.gallery.find(x => x.run.startsWith(prefix))?.run;
const rowIndex = new Map(data.rows.map(row => [row.id, row]));
const fmt = (n, digits = 3) => n == null ? "—" : Number(n).toFixed(digits);
const integer = n => n == null ? "—" : Number(n).toLocaleString("en-US");
const name = s => String(s ?? "Unavailable").replaceAll("_", " ");
const total = a => a.reduce((n, value) => n + (value ?? 0), 0);
const mean = a => a.length ? total(a) / a.length : null;
const median = values => {
    const a = [...values].sort((x, y) => x - y), i = Math.floor(a.length / 2);
    return a.length ? (a[i] + a[Math.floor((a.length - 1) / 2)]) / 2 : null;
};
const runButton = (prefix, title = "Open case") => button(title, () => openView("case", byPrefix(prefix)), "primary");
let route, screen, notes = false, darkExplore = false, focusOnReturn, lastScroll = 0, renderId = 0, restored = null;
const filterMemory = new Map();
const blockCache = new Map();

function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs ?? {})) {
        if (v == null || v === false) continue;
        if (k === "class") node.className = v;
        else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
        else node.setAttribute(k, v === true ? "" : String(v));
    }
    for (const child of children.flat(Infinity)) {
        if (child != null && child !== false) node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
}
const p = (...children) => el("p", null, ...children);
const box = (className, ...children) => el("div", {class: className}, ...children);
const headline = (tag, text) => el(tag, null, text);
const button = (text, click, className = "", attrs = {}) =>
    el("button", {type: "button", class: className, onclick: click, ...attrs}, text);
const detail = (title, contents) => el("details", null, el("summary", null, title), contents);
const pre = value => el("pre", {tabindex: "0"}, typeof value === "string" ? value : JSON.stringify(value ?? null, null, 2));
const tag = (value, status = "") => el("span", {class: "tag " + status}, value);
const metricCard = (number, title, foot) => box("metric", headline("strong", number), headline("span", title),
    foot ? headline("small", foot) : null);
const panel = (title, ...children) => el("section", {class: "panel"}, title ? headline("h2", title) : null, ...children);

function table(headers, rows, label) {
    return box("table-wrap", el("table", {"aria-label": label ?? headers.join(", ")},
        el("thead", null, el("tr", null, headers.map(h => el("th", {scope: "col"}, h)))),
        el("tbody", null, rows.map(row => el("tr", null, row.map((v, i) => el(i === 0 ? "th" : "td",
            i === 0 ? {scope: "row"} : null, v ?? "—")))))));
}

function select(label, options, value, onChange) {
    const input = el("select", {onchange: e => onChange(e.target.value)},
        options.map(([key, title]) => el("option", {value: key, selected: key === value}, title)));
    return el("label", {class: "control"}, headline("span", label), input);
}

function svg(tag, attrs, ...children) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, val] of Object.entries(attrs ?? {})) node.setAttribute(key, val);
    for (const child of children.flat()) node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    return node;
}
const figure = (label, viewBox, ...children) => svg("svg", {viewBox, role: "img", "aria-label": label}, ...children);

async function getBlock(id) {
    if (blockCache.has(id)) return blockCache.get(id);
    const node = document.getElementById("block-" + id);
    if (!node) return null;
    const bytes = Uint8Array.from(atob(node.textContent), char => char.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    const value = JSON.parse(await new Response(stream).text());
    if (blockCache.size >= 24) blockCache.delete(blockCache.keys().next().value);
    blockCache.set(id, value);
    return value;
}

function readRoute() {
    const hash = new URLSearchParams(location.hash.slice(1));
    return {slide: Math.max(1, Math.min(data.slides.length, Math.trunc(Number(hash.get("slide"))) || 1)),
        view: hash.get("view"), run: hash.get("run"), event: Math.max(1, Math.trunc(Number(hash.get("event"))) || 1)};
}
function nav(next, replace = false) {
    const params = new URLSearchParams({slide: next.slide});
    for (const key of ["view", "run", "event"]) if (next[key]) params.set(key, next[key]);
    const url = "#" + params.toString();
    if (url !== location.hash) history[replace ? "replaceState" : "pushState"](null, "", url);
    route = readRoute();
    render();
}
function slide(n) {
    stopReplay();
    nav({slide: n});
}
function openView(view, run = null, event = null) {
    if (!route.view) {
        focusOnReturn = document.activeElement?.textContent;
        lastScroll = window.scrollY;
    }
    stopReplay();
    nav({slide: route.slide, view, run, event});
}
function returnToSlide() {
    slide(route.slide);
    window.scrollTo(0, lastScroll);
    [...screen.querySelectorAll("button")].find(node => node.textContent === focusOnReturn)?.focus();
}
function goBack() {
    stopReplay();
    if (sameSlideParent.length && route.view) {
        const previous = sameSlideParent.pop();
        restored = previous;
        nav(previous.route, true);
    } else {
        returnToSlide();
    }
}
const sameSlideParent = [];
function drill(view, run, event) {
    sameSlideParent.push({route: {...route}, offset: window.scrollY, focus: document.activeElement?.textContent});
    openView(view, run, event);
}
function printDeck() {
    const print = box("print-deck", data.slides.map(([chapter, title, lead, kind]) =>
        el("article", {class: "slide slide-" + kind}, box("slide-head", box("eyebrow", chapter),
            headline("h1", title), p(lead)), box("exhibit", slideExhibit(kind)))));
    app.append(print);
    document.body.classList.add("printing-deck");
    window.addEventListener("afterprint", () => { print.remove(); document.body.classList.remove("printing-deck"); }, {once: true});
    window.print();
}
function fullscreen() {
    const action = document.fullscreenElement ? document.exitFullscreen?.() : document.documentElement.requestFullscreen?.();
    if (!action) showStatus("Fullscreen is unavailable in this browser.");
    else action.catch(() => showStatus("Fullscreen is unavailable in this window. Use your browser’s fullscreen control."));
}
function showStatus(text) {
    document.getElementById("page-status").textContent = text;
}

const chapterTags = ["Introduction", "Architectures", "Benchmarks", "Experiment", "Results", "Interpretation"];
function render() {
    const revision = ++renderId;
    const [chapter, title, lead, kind, seconds, note] = data.slides[route.slide - 1];
    app.replaceChildren();
    app.append(el("header", {class: "topbar"},
        button("MiniBench", () => { sameSlideParent.length = 0; slide(1); }, "wordmark"),
        box("chapter-path", chapterTags.map((key, index) => {
            const parent = data.slides.findIndex(x => x[0] === key) + 1;
            return button(key, () => { sameSlideParent.length = 0; slide(parent); },
                chapter === key ? "active" : "", {title: "Chapter " + (index + 1)});
        })),
        box("chrome", button("Slides", () => openView("overview")), button("Appendix", () => openView("appendix")),
            button("Theme", () => {
                if (route.view) screen.classList.toggle("dark", darkExplore = !darkExplore);
                else document.documentElement.classList.toggle("light");
            }),
            button("Fullscreen", fullscreen))));
    screen = el("main", {id: "main", tabindex: "-1", class: route.view ? "exploration" + (darkExplore ? " dark" : "") : "stage"});
    app.append(screen);
    if (!route.view) {
        sameSlideParent.length = 0;
        const slideView = el("article", {class: "slide slide-" + kind, "aria-label": title},
            box("slide-head", box("eyebrow", chapter),
                headline("h1", kind === "cover" ? data.metadata.title : title),
                p(kind === "cover" ? data.metadata.subtitle : lead)),
            box("exhibit", slideExhibit(kind)));
        screen.append(slideView);
        if (notes) screen.append(box("notes", headline("strong", "Speaker notes · " + seconds + " s"), p(note)));
    } else {
        screen.append(box("return-line", button(sameSlideParent.length ? "← Back" : "← Back to slide " + route.slide, goBack),
            sameSlideParent.length ? button("Return to slide " + route.slide, returnToSlide) : null));
        const host = box("view", p("Loading the embedded evidence…"));
        screen.append(host);
        Promise.resolve().then(() => explore(route.view, route.run, host, revision)).then(() => {
            if (revision !== renderId || !restored) return;
            const {offset, focus} = restored;
            restored = null;
            window.scrollTo(0, offset);
            [...screen.querySelectorAll("button")].find(node => node.textContent === focus)?.focus({preventScroll: true});
        }).catch(error => {
            if (revision === renderId) host.replaceChildren(panel("Unable to open this view", p(error.message)));
        });
    }
    app.append(el("footer", {class: "footer"},
        box("slide-counter", chapter, headline("strong", String(route.slide).padStart(2, "0") + " / " + data.slides.length)),
        el("progress", {max: data.slides.length, value: route.slide, "aria-label": "Presentation progress"}),
        box("chrome", button("← Previous", () => slide(route.slide - 1), "", {disabled: route.slide === 1}),
            button(notes ? "Hide notes" : "Notes", () => { notes = !notes; route.view ? returnToSlide() : render(); }),
            button("Keys", () => openView("help")),
            button("Next →", () => slide(route.slide + 1), "primary", {disabled: route.slide === data.slides.length}))));
    app.append(el("div", {id: "page-status", role: "status", class: "visually-hidden"}));
}

const flows = {
    motivation: [["Source A", "Find the comparison"], ["Source B", "Recover the condition"], ["Source C", "Verify the value"], ["Structured output", "Rows or directed edges"]],
    pipeline: [["Sources", "Pinned datasets"], ["Extraction", "Six configurations"], ["Evaluation", "Gold + prediction"], ["Interpretation", "Counts, errors, traces"]],
    vcl: [["Full context", "All rendered documents"], ["VCL operator", "Instruction + schema"], ["One request", "Shared LLM client"], ["Output", "Structured validation"]],
    deepread: [["Document tree", "Document / section / paragraph"], ["Search", "Find ranked paragraphs"], ["Read section", "Observe a source range"], ["Submit", "Return structured output"]],
    memagent: [["Next chunk", "5,000 reference tokens"], ["Previous memory", "Accepted state"], ["Update", "Apply the visible memory guard"], ["Final call", "Extract from retained memory"]],
    rlm: [["Root", "Select an inspection"], ["Docker REPL", "Python over context"], ["Optional leaf", "Depth one, host-routed"], ["Submit", "answer.content + ready"]]
};
function diagram(key) {
    const sets = flows[key];
    return box("diagram-steps", sets.map(([label, sub], i) => button([
        headline("strong", label), headline("small", sub)], () => showDiagram(key, i), "diagram-node")));
}
function showDiagram(key, i) {
    filterMemory.set("diagram", {key, i});
    openView("diagram");
}

function snapshotMetrics(dataset) {
    return ["baseline", "relaxed"].map(regime => {
        const scope = data.rows.filter(r => r.regime === regime && r.split === "test" && r.dataset === dataset);
        return metricCard(scope.filter(x => x.execution === "success").length + " / " + scope.length,
            (regime === "baseline" ? "Baseline" : "Relaxed") + " " + dataset.toUpperCase(), "Structurally successful");
    });
}

function slideExhibit(kind) {
    const link = (label, key) => button(label, () => openView(key), "primary");
    if (kind === "cover") return box("cover-exhibit", figure("Three source documents connect to a structured table", "0 0 820 260",
        [0, 1, 2].map((x) => svg("g", {},
            svg("rect", {x: 25, y: 30 + x * 71, width: 200, height: 45, rx: 5, class: "diagram-rect"}),
            svg("path", {d: "M225," + (52 + x * 71) + " C370," + (52 + x * 71) + " 355,124 552,124", class: "diagram-line"}),
            svg("text", {x: 43, y: 58 + x * 71, class: "svg-label"}, ["Document sections", "Entity mentions", "Observed evidence"][x]))),
        svg("rect", {x: 552, y: 59, width: 235, height: 130, rx: 6, class: "diagram-rect"}),
        svg("path", {d: "M552 94 H787 M552 126 H787 M552 157 H787 M626 94 V189 M702 94 V189", class: "diagram-line"}),
        svg("text", {x: 569, y: 82, class: "svg-label"}, "Structured output")),
        box("cover-meta", data.metadata.author + " · " + data.metadata.supervisor + " · " + data.metadata.institution),
        box("metrics trio", metricCard("4", "Architectural families"), metricCard("6", "Configurations"), metricCard("2", "Benchmarks")));
    if (["motivation", "pipeline", "vcl", "deepread", "memagent", "rlm"].includes(kind)) {
        const actions = {vcl: ["f4516c28", "Inspect the full VCL request"], deepread: ["6736cde4", "Open DeepRead replay"],
            memagent: ["b91ee18c", "Inspect recurrent memory"], rlm: ["2ea28442", "Inspect the recorded leaf calls"]};
        return box("stack", diagram(kind), actions[kind] ? runButton(...actions[kind]) : link("Explore the benchmark", "appendix"));
    }
    if (kind === "questions") return box("metrics trio", metricCard("Quality", "What did the extractor recover?"),
        metricCard("Efficiency", "What did the execution require?"), metricCard("Validity", "How sensitive is the score to its rubric?"));
    if (kind === "landscape" || kind === "matrix") return table(["Family", "Context access", "State"], [
        ["VCL", "Complete rendered source", "One request"], ["DeepRead", "BM25, Vector, or Hybrid and targeted reads", "Tool history"],
        ["MemAgent", "Sequential chunks", "Bounded visible memory"], ["RLM", "Programmatic inspection", "Persistent REPL + optional leaf calls"]
    ], "Architecture comparison");
    if (kind === "retrieval") return box("metrics trio", ...[
        ["BM25", "Lexical relevance", "6736cde4"], ["Vector", "Cosine similarity", "c3640784"],
        ["Hybrid", "Equal weights over normalized scores", "2f013a06"]
    ].map(([label, mechanism, id]) => box("metric", headline("strong", label), p(mechanism), runButton(id, "Inspect TimeQuestions"))));
    if (kind === "datasets") return box("stack", box("metrics trio", metricCard("36", "AOE instances", "6 pilot · 30 test"),
        metricCard("35", "DocRED documents", "5 pilot · 30 test"), metricCard("42", "Sampling seed", "Split isolation verified")),
        link("Inspect dataset statistics", "appendix"));
    if (kind === "aoe-examples") return box("metrics trio", ...[
        ["Citation Context", "f4516c28"], ["Methodology Performance", "6736cde4"], ["Medical", "2ea28442"]
    ].map(([label, id]) => box("metric", headline("strong", label), runButton(id, "Inspect query and table"))));
    if (kind === "docred-example" || kind === "docred-score") {
        return box("stack", box("metrics trio", metricCard("11 / 13", "Gold triples recovered"), metricCard("17", "Predicted triples"),
            metricCard("13 / 22", "Gold evidence items recovered")), runButton("759594a4", "Inspect docred-dev-0572"));
    }
    if (kind === "setup") return box("stack", box("metrics trio", metricCard("gpt-6-luna", "Shared extraction model"),
        metricCard("1", "Sequential repetition"), metricCard("720", "Test extraction slots", "Two resource regimes")), link("Inspect archived configurations", "appendix"));
    if (kind === "limits") return box("stack", box("metrics four", ...snapshotMetrics("aoe"), ...snapshotMetrics("docred")),
        table(["Limit", "Baseline", "Relaxed"], [["Output tokens", "4,096", "16,384"], ["Embedding attempts", "24", "64"],
            ["Visible memory tokens", "1,024", "4,096"], ["RLM root iterations", "10", "20"]]), link("Open completion and costs", "efficiency"));
    if (kind === "judge") return box("stack", box("metrics trio", metricCard("Rows", "Deterministic keys and semantic matching"),
        metricCard("Cells", "Exact, normalized, or fractional credit"), metricCard(data.judge.model, "Exploratory judge")),
        box("actions", runButton("2ea28442", "Inspect real judge decisions"), link("Compare protocols", "sensitivity")));
    if (kind === "aoe" || kind === "sensitivity") {
        const cohort = kind === "sensitivity" ? "paired" : "available", stats = data.statistics;
        return box("stack", box("metrics four", ...aoeProtocols.map(k => {
            const s = stats[["relaxed", "test", "aoe", k, cohort, "all"].join("/")];
            return metricCard(fmt(s.summary.macro), protocols[k], s.n + (cohort === "paired" ? " identical runs" : " / 180 scored runs"));
        })), link(kind === "aoe" ? "Explore AOE results" : "Open paired evaluation analysis", kind));
    }
    if (kind === "docred") return box("stack", box("metrics trio", ...["memagent", "vcl", "rlm"].map(m => {
        const s = data.statistics["relaxed/test/docred/docred-v1/common/" + m];
        return metricCard(fmt(s.summary.micro.f1), methods[m][0], s.n + " shared documents · Relation Micro-F1");
    })), link("Explore DocRED results", "docred"));
    if (kind === "gallery" || kind === "replay") return box("stack", box("metrics trio",
        metricCard(data.gallery.length, "Archived traces"), metricCard(data.methods.length, "Configurations"),
        metricCard(integer(data.gallery_events), "Recorded events")),
        kind === "gallery" ? link("Open case gallery", "gallery") : box("actions", button("DeepRead replay",
            () => openView("replay", byPrefix("6736cde4")), "primary"), button("RLM replay",
            () => openView("replay", byPrefix("2ea28442")))));
    if (kind === "efficiency") return box("stack", box("metrics trio", ...["baseline", "relaxed"].map(k =>
        metricCard("$" + fmt(data.campaigns[k + "/test"].resources.totals.estimated_cost_usd, 2), name(k) + " test", "Known extraction estimate")),
        metricCard("$" + fmt(data.judge.usage.reconciled_estimate_usd, 2), "AOE judge", "Both regimes, pilot and test")),
        link("Explore cost, quality, and latency", "efficiency"));
    return box("stack", box("metrics trio", metricCard("Supported", "Completion differs across regimes"),
        metricCard("Exploratory", "Semantic credit rises on fixed predictions"),
        metricCard("Unresolved", "Human calibration and uncertain deliveries")), box("actions",
        link("Review the scientific evidence", "appendix"), link("Open case gallery", "gallery")));
}

function install() {
    route = readRoute();
    window.addEventListener("popstate", () => { stopReplay(); route = readRoute(); render(); });
    window.addEventListener("hashchange", () => { const next = readRoute(); if (JSON.stringify(next) !== JSON.stringify(route)) {
        stopReplay(); route = next; render();
    }});
    window.addEventListener("keydown", event => {
        if (event.key === "Escape" && route.view && !document.fullscreenElement) {
            event.preventDefault(); goBack(); return;
        }
        if (route.view || event.altKey || event.ctrlKey || event.metaKey ||
            event.target.closest?.("input,select,textarea,button,a,[contenteditable],summary,pre")) return;
        const next = {ArrowLeft: route.slide - 1, ArrowRight: route.slide + 1, " ": route.slide + 1,
            Home: 1, End: data.slides.length}[event.key];
        if (next != null) { event.preventDefault(); slide(next); }
        if (event.key.toLowerCase() === "f") fullscreen();
    });
    render();
}
