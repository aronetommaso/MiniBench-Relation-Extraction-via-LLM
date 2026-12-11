"use strict";

const research = JSON.parse(document.getElementById("presentation-data").textContent);
const root = document.getElementById("app");
const isEditorial = globalThis.minibenchEdition === "editorial";
const previewSections = [
    ["cover", "Cover", "Opening"], ["deepread", "DeepRead", "Architecture"], ["memagent", "MemAgent", "Architecture"],
    ["sensitivity", "Evaluation sensitivity", "Results"], ["docred", "DocRED results", "Results"], ["lab", "Trace Laboratory", "Execution"]
];
const sections = isEditorial ? research.slides.map(([chapter,title,,key]) =>
    [key === "replay" ? "lab" : key, title, chapter]) : previewSections;
const labIndex = sections.findIndex(([key]) => key === "lab");
const method = {
    vcl: ["VCL", "#65768c"], deepread_bm25: ["DeepRead BM25", "#2B62BC"], deepread_vector: ["DeepRead Vector", "#007D94"],
    deepread_hybrid: ["DeepRead Hybrid", "#6950B9"], memagent: ["MemAgent", "#A15B0A"], rlm: ["RLM", "#923D9B"]
};
const protocols = [
    ["full-schema-deterministic-v1", "Deterministic"], ["full-schema-normalized-v1", "Normalized"],
    ["full-schema-cell-judge-v1", "Cell Judge"], ["full-schema-row-cell-judge-v1", "Row & Cell Judge"]
];
const gallery = new Map(research.gallery.map(item => [item.run, item]));
const caseId = prefix => research.gallery.find(item => item.run.startsWith(prefix)).run;
const deepreadId = caseId("6736cde4"), memagentId = caseId("b91ee18c");
const percent = (n, digits = 1) => n == null ? "—" : (100 * n).toFixed(digits) + "%";
const number = n => n == null ? "—" : Number(n).toLocaleString("en-US");
const label = s => (s ?? "Unavailable").replaceAll("_", " ");
const sum = numbers => numbers.reduce((a, b) => a + b, 0);
const prefix = id => id.slice(0, 8);
let state = {index: 0, metric: "macro", docMetric: "relations", deepStep: 1, memoryStep: 2, run: deepreadId,
    step: 15, inspector: null, diagram: "execution"};
let rendered = 0;
const cache = new Map();

function h(tag, props, ...children) {
    const node = document.createElement(tag);
    for (const [k,v] of Object.entries(props ?? {})) {
        if (v == null || v === false) continue;
        if (k === "class") node.className = v;
        else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
        else node.setAttribute(k, v === true ? "" : v);
    }
    for (const item of children.flat(Infinity)) {
        if (item != null && item !== false) node.append(item instanceof Node ? item : document.createTextNode(String(item)));
    }
    return node;
}
function s(tag, props, ...children) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k,v] of Object.entries(props ?? {})) node.setAttribute(k, v);
    for (const item of children.flat(Infinity)) {
        if (item != null && item !== false) node.append(item instanceof Node ? item : document.createTextNode(String(item)));
    }
    return node;
}
const el = (tag, text, cls) => h(tag, {class: cls}, text);
const div = (cls, ...children) => h("div", {class: cls}, ...children);
const btn = (text, click, cls = "", attrs = {}) => h("button", {type: "button", class: cls, onclick: click, ...attrs}, text);
const txt = (x, y, string, cls, extra) => s("text", {x, y, class: cls, ...extra}, string);
const svg = (viewBox, description, ...children) => s("svg", {viewBox, role: "img", "aria-label": description, class: "figure"},
    s("title", {}, description), ...children);
const code = value => h("pre", {tabindex: "0"}, typeof value === "string" ? value : JSON.stringify(value ?? null, null, 2));
const rect = (x,y,width,height, cls, extra) => s("rect", {x,y,width,height, class: cls, ...extra});
const line = (x1,y1,x2,y2, cls, extra) => s("line", {x1,y1,x2,y2,class: cls,...extra});
const path = (d, cls, props) => s("path", {d,class: cls,...props});
const caption = (...children) => h("figcaption", null, ...children);
const paper = i => {
    const [label,,url] = research.bibliography[i];
    return h("a", {href:url, target:"_blank", rel:"noopener noreferrer"}, label + " ↗");
};
function table(headers, rows) {
    return h("table", null, h("thead", null, h("tr", null, headers.map(t => h("th", {scope:"col"}, t)))),
        h("tbody", null, rows.map(row => h("tr", null, row.map((field,i) =>
            h(i === 0 ? "th" : "td", i === 0 ? {scope:"row"} : null, field ?? "—"))))));
}
const visually = text => el("span", text, "visually-hidden");
const cut = (text, n) => typeof text === "string" && text.length > n ? text.slice(0,n).trimEnd() + "…" : text;

async function block(id) {
    if (cache.has(id)) return cache.get(id);
    const node = document.getElementById("block-" + id);
    if (!node) return null;
    const bytes = Uint8Array.from(atob(node.textContent), char => char.charCodeAt(0));
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    const value = JSON.parse(await new Response(stream).text());
    if (cache.size >= 45) cache.delete(cache.keys().next().value);
    cache.set(id,value);
    return value;
}
const value = async id => (await block(id))?.value;
const eventPayload = event => event?.payload_reference ? value(event.payload_reference) : Promise.resolve(null);
const activeClass = flag => flag ? "active" : "";

function title(kicker, title, lead) {
    return h("header", {class:"slide-title"}, div("tagline", kicker), el("h1", title), lead ? el("p", lead, "lead") : null);
}
const select = (name, choices, current, action) => h("label", {class:"select"}, visually(name),
    h("select", {onchange:event => action(event.target.value)}, choices.map(([v,t]) => h("option", {value:v, selected:String(v) === String(current)}, t))));
const segments = (name, entries, selected, action) => h("div", {class:"segmented", role:"group","aria-label":name},
    entries.map(([key,text]) => btn(text, () => action(key), activeClass(key === selected), {"aria-pressed":String(key === selected)})));
function openPanel(heading, content, trigger = document.activeElement) {
    const dialog = h("dialog", {class:"drawer","aria-label":heading},
        h("header", null, el("h2", heading), btn("Close ×", () => dialog.close(), "quiet")),
        div("drawer-body", content));
    document.body.append(dialog);
    dialog.addEventListener("close", () => {dialog.remove(); trigger?.focus({preventScroll:true});});
    dialog.showModal();
    return dialog;
}
function showJSON(heading, data) { openPanel(heading, code(data)); }
function reportFailure(error) {
    const target = document.querySelector(".live-error");
    if (target) {target.textContent = error.message; target.hidden = false;}
}

function setView(index, changes = {}, focus = true) {
    stopPlayback();
    state.index = Math.min(sections.length - 1, Math.max(0, index));
    Object.assign(state,changes);
    const [name] = sections[state.index];
    const params = new URLSearchParams({view:name});
    if (name === "lab") {params.set("run", state.run); params.set("event", state.step);}
    if (location.hash !== "#" + params) history.pushState(null, "", "#" + params);
    render(focus);
}
function getRoute() {
    const params = new URLSearchParams(location.hash.slice(1));
    const index = sections.findIndex(([key]) => key === params.get("view"));
    state.index = index >= 0 ? index : 0;
    if (gallery.has(params.get("run"))) state.run = params.get("run");
    if (params.get("event")) state.step = Math.max(1, Math.trunc(Number(params.get("event"))) || 1);
}
function fullScreen() {
    const promise = document.fullscreenElement ? document.exitFullscreen?.() : document.documentElement.requestFullscreen?.();
    if (!promise) reportFailure(new Error("Fullscreen is unavailable in this browser."));
    promise?.catch(() => reportFailure(new Error("Fullscreen is unavailable in this window. Try the browser’s fullscreen control.")));
}
const lab = (run,step) => setView(labIndex,{run,step,from:state.index === labIndex ? state.from : state.index,inspector:null});
function overview() {
    openPanel(isEditorial ? "Slide overview" : "Six-view visual prototype", div("overview-grid", sections.map(([key, name, chapter], index) =>
        btn([isEditorial ? slideThumbnail(key,index) : div("thumb thumb-" + key, String(index + 1).padStart(2,"0")), el("strong",name), el("small",chapter)], () => {
            document.querySelector(".drawer")?.close(); setView(index);
        }, "thumbnail"))));
}
function change(options, selector) {
    Object.assign(state, options);
    render(false);
    if (selector) requestAnimationFrame(() => document.querySelector(selector)?.focus({preventScroll:true}));
}

function coverDiagram() {
    const routeColors = ["#65768c","#345cc4","#a15b0a","#923d9b"];
    return svg("0 0 760 635", "Conceptual illustration: distributed evidence flows from documents through four architectures into a table or a directed graph.",
        line(1,74,758,74,"guide"), line(1,537,758,537,"guide"),
        txt(20,53,"SOURCE MATERIAL","figure-caps"), txt(289,53,"CONTEXT ACCESS","figure-caps"),
        txt(555,53,"STRUCTURED OUTPUT","figure-caps"),
        [[24,117,129,174],[39,235,174,208],[61,351,219,241]].map(([x,y,a,b],i) =>
            s("g", {}, rect(x,y,146,164,"doc-paper"), path("M"+(x+112)+" "+y+"v22h34","outline"),
                txt(x+13,y+29,["PAPER","ARTICLE","REPORT"][i],"tiny-cap"),
                [54,68,82,103,116].map((dy,j) => line(x+13,y+dy,x+(j===2?101:130),y+dy,"text-rule")),
                rect(x+11,y+39 + i*11,112,16,"mark-rule"),
                line(x+13,y+46+i*11,x+118,y+46+i*11,"evidence-stroke"),
                path("M"+(x+124)+" "+(y+48+i*11)+" C243 "+(y+48+i*11)+" 240 "+a+" 274 "+b,
                    "source-thread"))),
        [139,226,313,400].map((y,i) => s("g", {},
            path("M274 "+(174 + i*22)+" C295 "+(174+i*22)+" 274 "+(y+9)+" 303 "+(y+9),"flow-stroke",{stroke:routeColors[i]}),
            rect(302,y-13,195,47,"route-back",{stroke:routeColors[i]}),
            s("circle",{cx:322,cy:y+10,r:4,fill:routeColors[i]}),
            txt(337,y+15,["Full document","Targeted retrieval","Bounded memory","Programmatic access"][i],"route-label"),
            path("M497 "+(y+11)+" C521 "+(y+11)+" 515 "+(294+i*7)+" 540 "+(294+i*7),"flow-stroke",{stroke:routeColors[i]}))),
        path("M540 307 C565 307 553 199 581 199 M540 308 C560 308 552 399 580 399","evidence-stroke"),
        s("g",{}, rect(582,132,165,126,"doc-paper"),rect(585,137,159,29,"table-band"),
            txt(594,156,"TABLE","tiny-cap"), [184,210,234].map(y => line(584,y,744,y,"text-rule")),
            [632,698].map(x => line(x,167,x,252,"text-rule")),
            rect(633,185,63,24,"mark-rule"),rect(700,211,41,20,"mark-rule")),
        s("g", {}, txt(581,349,"DIRECTED GRAPH","tiny-cap"),
            path("M603 399 L678 378 L722 446 L603 399","graph-edge"),
            path("M659 381 L676 378 L669 392 M707 426 L718 441 L702 439","graph-arrow"),
            [ [601,399],[680,375],[722,447] ].map(([x,y])=>s("circle",{cx:x,cy:y,r:12,class:"graph-node"}))),
        txt(21,574,"Distributed evidence","figure-small"),
        txt(554,574,"Schema and relations","figure-small"));
}
function cover(host) {
    const m = research.metadata;
    host.append(div("cover-layout",
        div("cover-copy", div("tagline", "MiniBench · Research presentation"),
            h("h1", null, "Beyond the", h("br"), h("em",null,"Context"), " Window"),
            el("p", m.subtitle, "cover-subtitle"),
            div("byline", el("span",m.author),el("span",m.supervisor),el("span",m.institution))),
        h("figure", {class:"cover-figure"}, coverDiagram(),
            caption("Conceptual illustration of document evidence and the four access strategies."))));
}

function nodeDirectory(indexed) {
    const entries = indexed?.nodes ?? [];
    const directory = indexed?.directory ?? "";
    const titles = new Map(directory.split("\n").map(line => {
        const match = line.match(/\(doc_id=([^)]+)\)\s+\[([^\]]+)\]\s+([^|]+)/);
        return match ? [match[1]+"/"+match[2], match[3].trim()] : ["",""];
    }));
    return entries.map(x => ({...x, title:titles.get(x.doc_id+"/"+x.node_id) ?? ("Section " + x.node_id)}));
}
const coordinates = event => (event?.preview?.coordinates ?? []).flatMap(ref => (ref.paragraph_indexes ?? [])
    .map(index => ({doc:String(ref.doc_id), node:String(ref.node_id), index, score:ref.score})));
const coordinateLabel = pos => "D" + pos.doc + " / §" + pos.node + " / ¶" + pos.index;
const coordinateKey = pos => [pos.doc,pos.node,pos.index].join("/");
function observedCoverage(events, through) {
    const retrieved = new Set(), read = new Set();
    for (const evt of events.filter(e => e.sequence_number <= through)) {
        const set = evt.event_type === "retrieval_result" ? retrieved : evt.event_type === "document_read" ? read : null;
        if (set) for (const c of coordinates(evt)) set.add(coordinateKey(c));
    }
    return {retrieved,read};
}
function flowArrow(label, bend = false) {
    return svg("0 0 112 106",label,
        path(bend ? "M6 80 H42 Q56 80 56 65 V40 Q56 25 72 25 H104" : "M6 67 H104","flow-connector"),
        path(bend ? "M96 16 L106 25 L96 34" : "M95 57 L105 67 L95 77","flow-connector"),
        txt(55,bend?100:38,label,"flow-caption",{"text-anchor":"middle"}));
}

function visibleSections(nodes, current, doc, all) {
    const available = nodes.filter(x => x.doc_id === doc);
    if (all) return available;
    const ids = [...new Set(current.filter(c=>c.doc===doc).map(c=>c.node))];
    for (const id of ["18","19","20","11","14","17"]) if (available.some(n=>n.node_id===id) && ids.length < 5 && !ids.includes(id)) ids.push(id);
    return ids.length ? available.filter(n=>ids.includes(n.node_id)).slice(0,6) : available.slice(0,6);
}
function paraMap(n, coverage, selected, choose) {
    const current = new Set(selected.map(coordinateKey));
    return div("para-map", Array.from({length:n.paragraph_count}, (_,i) => {
        const key = [n.doc_id,n.node_id,i].join("/");
        const state = current.has(key) ? "current" : coverage.read.has(key) ? "read" : coverage.retrieved.has(key) ? "retrieved" : "indexed";
        const title = "Document " + n.doc_id + ", section " + n.node_id + ", paragraph " + i + " · " + state;
        return choose ? btn("", () => choose(n,i), "para " + state, {title, "aria-label":title}) :
            h("span",{class:"para " + state,title},visually(title));
    }));
}
function legend() {
    return div("coverage-legend", [["indexed","Indexed"],["retrieved","Retrieved"],["read","Explicitly read"],["current","This step"]]
        .map(([k,t]) => div("legend-key",el("i",null,"para " + k),el("span",t))));
}
function sourceTree(nodes, selected, coverage, doc, choose, all = false) {
    return div("source-tree", visibleSections(nodes,selected,doc,all).map(n =>
        div("source-node",div("node-title",el("span","§" + n.node_id,"coordinate"),el("strong",n.title),el("small",n.paragraph_count + " ¶")),
            paraMap(n,coverage,selected,choose))));
}
function ranking(results) {
    return div("ranking", results.map((item, i) => {
        const ref = item.ref ?? {};
        return div("rank-row",el("span",String(i+1).padStart(2,"0"),"rank-no"),
            div("rank-text",el("small", "D"+ref.doc_id+" / §"+ref.node_id+" / ¶"+(ref.paragraph_indexes ?? []).join(", ")),
                el("p",cut(item.text,175))),
            item.score == null ? null : el("strong",Number(item.score).toFixed(2),"rank-score"));
    }));
}
function stages(events) {
    const first = type => events.find(e => e.event_type === type);
    return [["Index",first("document_index")],["Search",first("retrieval_result")],
        ["Read",first("document_read")],["Submit",first("final_submission")]].filter(([,e])=>e);
}

async function architecture(host, version) {
    const doc = await value(deepreadId), events = doc.trace.events;
    const steps = stages(events);
    const step = Math.min(state.deepStep,steps.length-1);
    const [stage,event] = steps[step];
    const index = await eventPayload(steps[0][1]), raw = await eventPayload(event);
    const firstSearch = steps.find(([s])=>s==="Search")?.[1];
    const firstRequest = events.filter(e=>e.sequence_number < firstSearch.sequence_number).find(e=>e.event_type==="retrieval_request");
    const query = firstRequest?.preview.args.query;
    const prediction = doc.case.attempts[0].prediction;
    if (version !== rendered) return;
    const nodes = nodeDirectory(index);
    const active = div("flow-canvas",
        div("flow-pane flow-source", div("small-caps","Source tree"),
            el("h2","Document 1"),el("p","Complex Temporal Question Answering on Knowledge Graphs","source-title"),
            sourceTree(nodes,coordinates(event),observedCoverage(events,event.sequence_number),"1"),legend()),
        div("flow-arrow",flowArrow(stage,stage==="Read")),
        div("flow-pane flow-tool",div("small-caps","Coordinate tools"),
            el("h2",stage==="Read" ? "Read a section" : stage==="Submit" ? "Submit extraction" : stage==="Index" ? "Addressable text" : "Rank passages"),
            stage==="Index" ? el("p","The directory exposes document, section and paragraph coordinates. The agent can address those units with its tools.") :
            stage==="Search" ? div("stack",el("p",query,"query-quote"),ranking(raw?.result?.results ?? [])) :
            stage==="Read" ? div("stack",el("p", "D1 / §19 · " + coordinates(event).length + " paragraphs","query-quote"),
                el("p",cut(raw?.result?.paragraphs?.[0]?.text,225)),btn("Read the archived passage",()=>showJSON("Explicitly read paragraphs",raw?.result),"text-link")) :
                div("stack",el("p","The agent submits a table in the benchmark output schema."),btn("Inspect submitted JSON",()=>showJSON("Structured prediction",prediction),"text-link"))),
        div("flow-arrow",flowArrow("Observe")),
        state.diagram==="paper" ? div("flow-pane flow-history",div("small-caps","Paper to benchmark"),el("h2","One indexed structure"),
            el("p","The paper combines coordinate-based retrieval and explicit reading for document question answering."),
            el("p","MiniBench reuses that loop with a table or relation output contract."), paper(2)) :
        div("flow-pane flow-history",div("small-caps","Agent history"),el("h2","Evidence accumulates"),
            h("ol",{class:"event-story"}, steps.map(([name,evt],i)=>h("li",{class:i<step?"passed":i===step?"current":""},
                el("strong",name),el("small",i<=step?"Event "+evt.sequence_number:"Later in this trace")))),
            el("p",step===1 ? "A ranked result is visible to the agent. The explicit read is a separate operation."
                : step===2 ? "The read adds a contiguous passage range to the recorded context."
                : step===3 ? (prediction?.rows?.length ?? 0)+" table rows in the archived prediction." :
                    "Indexed source locations are available before any passage is retrieved.","quiet-note")));
    host.append(title("Architecture · DeepRead","Search locates. Reading expands.",
        "An addressable document tree lets the agent search, then explicitly read a source range."),
        div("slide-band",segments("DeepRead perspective",[["execution","MiniBench run"],["paper","Paper mechanism"]],state.diagram,
            k=>change({diagram:k},".slide-band button.active")),
            segments("DeepRead operation",steps.map(([name],i)=>[i,name]),step,k=>change({deepStep:k,diagram:"execution"},".slide-band .segmented:last-of-type button.active")),
            btn("Trace Laboratory →",()=>lab(deepreadId,event.sequence_number),"text-link")),
        h("figure",{class:"architecture-figure"},active,caption(
            el("span","TimeQuestions · BM25 · relaxed test · "+prefix(deepreadId)),
            el("span","Scores are archived BM25 scores. The map shows selected indexed sections."),paper(2))));
}

function cleanSnippet(text) {
    return (text ?? "").replaceAll("**","").replaceAll(String.fromCharCode(96),"").replace(/\s+/g," ").trim();
}
function memoryLines(payload, event) {
    const diff = (event.preview?.memory_diff ?? "").split("\n").filter(l=>/^[ +\-]/.test(l) && !/^(---|\+\+\+)/.test(l));
    const informative = t=>t.length>48 && !/^[+\-]\s*(?:Source:|#)/.test(t) && !t.trimEnd().endsWith(":");
    const old = diff.filter(t=>t.startsWith("-") && informative(t));
    const next = diff.filter(t=>t.startsWith("+") && informative(t));
    const identity = t=>cleanSnippet(t.slice(1)).split(/\s+[—–]/,1)[0].slice(0,40);
    const exemplify = (a,b)=>a.find(t=>!b.some(u=>identity(u)===identity(t))) ?? a[0];
    const removed = exemplify(old,next);
    const added = exemplify(next,old);
    const retained = diff.find(t=>t.startsWith(" ") && t.length>42);
    const snippet = l=>cut(cleanSnippet(l?.slice(1)).replace(/^-\s*/, ""),174) || "No line recorded in this diff.";
    return {lost:removed?snippet(removed):"No removed line in the recorded diff.",
        gained:added?snippet(added):"No added line in the recorded diff.",
        retained:retained?snippet(retained):"No retained line in the recorded diff context.",
        current:cut(cleanSnippet(event.preview?.chunk_text),190), raw:payload};
}
function memoryFigure(payload, updates) {
    const values = updates.map(e=>e.preview.reference_tokens);
    const cap = payload.memory_capacity;
    const active = payload.chunk_id;
    return svg("0 0 1330 172","Seven recorded memory updates. Bars show visible memory token counts relative to capacity.",
        line(159,112,1290,112,"guide"),
        txt(0,59,"MEMORY","figure-caps"),txt(0,88,number(cap)+" capacity","figure-small"),
        values.map((n,i)=>{
            const x=172+i*161,w=105,y=112-80*n/cap;
            return s("g",{},rect(x,26,w,86,"mem-slot"),
                rect(x,y,w,112-y,i+1===active?"mem-active":"mem-bar"),txt(x+4,142,"Chunk "+(i+1),"svg-note"),
                txt(x+w-4,63,n!=null?number(n):"—","mem-value",{"text-anchor":"end"}),
                i+1===active?line(x,153,x+w,153,"mem-underline"):null,
                i===values.length-1?null:path("M"+(x+w+7)+" 112h31m-7 -6l7 6-7 6","mem-arrow"));
        }));
}
async function memoryArchitecture(host,version) {
    const doc = await value(memagentId), events = doc.trace.events, updates = events.filter(e=>e.event_type==="memory_update");
    const index = Math.min(state.memoryStep,updates.length-1);
    const event=updates[index], payload=await eventPayload(event), sample=memoryLines(payload,event);
    if (version !== rendered) return;
    const cap=payload.memory_capacity, used=payload.reference_tokens;
    host.append(title("Architecture · MemAgent","A moving window, a bounded memory.",
        "Each new chunk and the previous memory enter the model together. The accepted update replaces the visible state."),
        div("slide-band",segments("Recorded memory update",updates.map((e,i)=>[i,"Chunk "+e.preview.chunk_id]),index,
            i=>change({memoryStep:i},".slide-band button.active")),
            btn("Trace Laboratory →",()=>lab(memagentId,event.sequence_number),"text-link")),
        h("figure",{class:"memory-figure"},memoryFigure(payload,updates),caption(
            el("span","Citation Context · relaxed test · " + prefix(memagentId)),
            el("span","Visible memory counted in cl100k_base tokens"),paper(3))),
        div("memory-recurrence",
            div("memory-part",div("small-caps","Input / chunk " + payload.chunk_id),el("h2","New source text"),
                el("p",sample.current || "No visible excerpt.")),
            div("memory-operator",el("span","+"),el("small","Prompt")),
            div("memory-part",div("small-caps","Previous state"),el("h2","Memory before"),el("p",sample.lost,"diff-minus")),
            div("memory-operator",el("span","→"),el("small","Update")),
            div("memory-part accepted",div("small-caps",label(payload.status) + " / " + number(used) + " of " + number(cap)),
                el("h2","Memory after"),el("p",sample.gained,"diff-plus"))),
        div("retained-line",el("strong","Retained"),el("span",cut(sample.retained,145))),
        div("under-note",
            el("p","MiniBench uses prompting. The paper trains the memory policy with reinforcement learning. A removed line alone cannot establish semantic forgetting."),
            btn("Inspect full memory diff",()=>showJSON("Memory update "+payload.chunk_id,{...payload,diff:event.preview.memory_diff}),"text-link")));
}

function sensitivity(host) {
    const mode=state.metric, series=protocols.map(([id,text])=>{
        const stored=research.statistics["relaxed/test/aoe/"+id+"/paired/all"];
        return {text,n:stored.n,score:mode==="macro"?stored.summary.macro:stored.summary.micro.f1};
    });
    const first=series[0].score,last=series[3].score, chartBottom=355, chartTop=42, max=.30;
    const markers=series.map((item,i)=>({...item,x:105+i*205,y:chartBottom-(chartBottom-chartTop)*item.score/max}));
    const chart = svg("0 0 850 455","Four evaluation protocols on the same 94 relaxed AOE runs. Vertical scale is zero to thirty percent.",
        [0,.10,.20,.30].map(t=>{
            const y=chartBottom-(chartBottom-chartTop)*t/max;
            return s("g",{},line(78,y,814,y,"chart-grid"),txt(65,y+6,percent(t,0),"axis-label",{"text-anchor":"end"}));
        }),
        path("M"+markers.map(r=>r.x+" "+r.y).join(" L"),"paired-line"),
        markers.map((r,i)=>s("g",{},line(r.x,r.y,r.x,chartBottom,"point-stem"),
            s("circle",{cx:r.x,cy:r.y,r:i===3?10:7,class:i===3?"final-point":"paired-point"}),
            txt(r.x,r.y-23,percent(r.score,2),"direct-label",{"text-anchor":"middle"}),
            txt(r.x,398,r.text,"axis-protocol",{"text-anchor":"middle"}))),
        txt(82,443, "Informative Cell F1 · fixed 0–30% detail scale","chart-caption"));
    host.append(title("Results · AOE","Same predictions. Different credit.",
        "Four protocols score the same completed evaluation cohort. Extraction stayed fixed."),
        div("result-grid sensitivity-grid",
            div("result-annotation",div("small-caps",series[0].n+" matched AOE runs"),
                div("headline-pair",el("strong",percent(first,2)),el("span","→"),el("strong",percent(last,2))),
                el("p",mode==="macro"?"Macro informative Cell F1":"Micro informative Cell F1","finding-label"),
                el("p","The judge gives credit for some matches the deterministic rules reject or score differently.","finding-copy"),
                segments("F1 aggregation",[["macro","Macro F1"],["micro","Micro F1"]],mode,
                    k=>change({metric:k},".segmented button.active"))),
            h("figure",{class:"sensitivity-chart"},chart)),
        div("qualification",el("strong","Exploratory evaluation"),
            el("p","GPT-5.6 Luna · 94 of 180 relaxed test runs scored under all four protocols · independent human calibration incomplete."),
            btn("View paired data",()=>openPanel("AOE paired evaluation",table(["Protocol","Matched n","Macro F1","Micro F1"],protocols.map(([id,text])=>{
                const stats=research.statistics["relaxed/test/aoe/"+id+"/paired/all"];
                return [text,stats.n,percent(stats.summary.macro,2),percent(stats.summary.micro.f1,2)];
            }))),"text-link")));
}

function docScores() {
    const planned=research.rows.filter(r=>r.regime==="relaxed" && r.split==="test" && r.dataset==="docred");
    const shared = new Map();
    for (const r of planned) {
        const c = r.scores["docred-v1"].metrics.relations;
        if (c && c[0]+c[1]>0) shared.set(r.key,(shared.get(r.key)??0)+1);
    }
    return Object.entries(method).map(([id,[text,color]])=>{
        const stats=research.statistics["relaxed/test/docred/docred-v1/common/"+id];
        const rows=planned.filter(r=>r.method===id);
        const evidence=rows.filter(r=>shared.get(r.key)===research.methods.length)
            .map(r=>r.scores["docred-v1"].metrics.evidence_end_to_end).filter(Boolean);
        const denominator=sum(evidence.map(c=>c[0]+c[1]));
        return {id,text,color,score:stats.summary.micro.f1,ci:stats.interval,n:stats.n,
            evidence:denominator?2*sum(evidence.map(c=>c[2]))/denominator:null,
            success:rows.filter(r=>r.execution==="success").length,planned:rows.length};
    });
}
function docred(host) {
    const scores=docScores(), showEvidence=state.docMetric==="evidence", max=state.docMetric==="full"?1:.50;
    const chart = svg("0 0 1290 510","DocRED micro F1 by method on 28 common relaxed test documents. Dot plot with fixed scale and completion per method.",
        txt(299,37,showEvidence?"End-to-end evidence micro-F1":"Relation micro-F1 with 95% source-cluster intervals","chart-heading"),
        txt(1218,37,"COMPLETION","figure-caps",{"text-anchor":"end"}),
        scores.map((d,i)=>i%2===0?rect(4,73+62*i,1280,52,"plot-stripe"):null),
        [0,.2,.4,.6,.8,1].map(t=>{
            const x=300+t*737;
            return s("g",{},line(x,65,x,449,"chart-grid"),
                txt(x,478,percent(t*max,0),"axis-label",{"text-anchor":"middle"}));
        }),
        scores.map((d,i)=>{
            const y=100+62*i, current=showEvidence?d.evidence:d.score, x=300+737*current/max;
            const interval=showEvidence?null:d.ci;
            return s("g",{},s("circle",{cx:28,cy:y,r:5,fill:d.color}),txt(49,y+7,d.text,"method-label"),
                interval?line(300+737*interval[0]/max,y,300+737*interval[1]/max,y,"method-ci",{stroke:d.color}):null,
                s("circle",{cx:x,cy:y,r:8,fill:d.color,class:"method-point"}),txt(x+16,y-10,percent(current,1),"method-score"),
                txt(1217,y+6,d.success+" / "+d.planned,"axis-label",{"text-anchor":"end"}));
        }));
    const activeScore = d=>showEvidence?d.evidence:d.score;
    const best = scores.reduce((a,b)=>activeScore(a)>activeScore(b)?a:b);
    host.append(title("Results · DocRED","Relation recovery on shared documents",
        "All six configurations are evaluated on a common relaxed-test cohort."),
        div("slide-band",segments("DocRED score",[["relations","Relation F1"],["evidence","Evidence F1"],["full","Relation F1 · full scale"]],
            state.docMetric,k=>change({docMetric:k},".segmented button.active")),
            el("span",best.n+" matched documents", "band-annotation")),
        div("result-grid docred-grid",h("figure",{class:"doc-chart"},chart),
            div("doc-aside",div("small-caps",showEvidence?"Evidence micro-F1":"Relation micro-F1"),
                el("strong",percent(activeScore(best),1),"doc-value"),
                el("h2",best.text),el("p","Highest observed point estimate on this matched cohort."+
                    (showEvidence?"":" The relation intervals overlap.")),
                el("p","Completion uses all 30 planned documents per method.","quiet-note"))),
        div("qualification",el("strong","Fixed scale"),
            el("p",(max===1?"0–100% full scale. ":"0–50% detail scale. ")+(showEvidence?
                "Evidence scores use the same relation-evaluable documents. This view has no archived evidence interval.":
                "Intervals are source-cluster bootstrap estimates. They describe uncertainty over the source sample.")),
            btn("View method data",()=>openPanel("DocRED shared test cohort",table(["Configuration","Relation F1","Evidence F1","95% relation interval","Completion"],
                scores.map(d=>[d.text,percent(d.score,2),percent(d.evidence,2),d.ci?.map(x=>percent(x,2)).join(" – "),d.success+"/"+d.planned]))),"text-link")));
}

function render(focus = false) {
    const version=++rendered;
    const [key,name,chapter]=sections[state.index];
    const main=h("main",{class:"frame frame-"+key,id:"main",tabindex:"-1","aria-label":name});
    const host=div("slide-content"), footer=div("slide-footer",
        div("folio",chapter,el("span",String(state.index+1).padStart(2,"0")+" / "+sections.length)),
        div("controls",isEditorial ? btn("Notes",() => speakerNotes(state.index),"quiet") : null,
            isEditorial ? btn("Explore",() => researchDrawer("menu"),"quiet") : null,
            btn("Overview",overview,"quiet"),btn("Fullscreen",fullScreen,"quiet"),
            btn("←",()=>setView(state.index-1),"arrow",{"aria-label":"Previous view",disabled:state.index===0}),
            btn("→",()=>setView(state.index+1),"arrow",{"aria-label":"Next view",disabled:state.index===sections.length-1})));
    root.replaceChildren(main);
    main.append(host, footer, h("div",{class:"live-error",role:"alert",hidden:true}));
    const shared = {cover,deepread:architecture,memagent:memoryArchitecture,sensitivity,docred,lab:laboratory};
    const exhibit = shared[key] ?? editorialViews[key];
    Promise.resolve().then(()=>exhibit(host,version)).catch(error=>{if(version===rendered) reportFailure(error);});
    if (focus) main.focus({preventScroll:true});
}
function start() {
    getRoute();
    render();
    let routeHash=location.hash;
    window.addEventListener("popstate",()=>{stopPlayback(); routeHash=location.hash; getRoute(); render(true);});
    window.addEventListener("hashchange",()=>{
        if (routeHash===location.hash) return;
        routeHash=location.hash; stopPlayback(); getRoute(); render(true);
    });
    window.addEventListener("keydown",event=>{
        if (document.querySelector("dialog[open]") || event.target.closest?.("input,button,select,textarea,pre,a,summary,[contenteditable]")) return;
        const target={ArrowRight:state.index+1,ArrowLeft:state.index-1,Home:0,End:sections.length-1," ":state.index+1}[event.key];
        if (target!=null) {event.preventDefault();setView(target);}
        if (event.key.toLowerCase()==="f") fullScreen();
        if (event.key.toLowerCase()==="o") overview();
    });
}
