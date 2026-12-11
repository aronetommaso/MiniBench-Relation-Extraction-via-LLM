/* Method-aware inspection of the original journal and payloads. */

let playback = null;
const stopPlayback = () => {clearInterval(playback); playback=null;};
const eventName = event => label(event.event_type).replace(/^\w/, l=>l.toUpperCase());
const types = {
    document_index:"Source", inference_input:"Source", memory_plan:"Source", retrieval_request:"Retrieval", retrieval_result:"Retrieval",
    document_read:"Read", memory_update:"Memory", memory_final:"Memory", repl_execution:"REPL", repl_cell_start:"REPL",
    root_iteration:"Generation", generation_request:"Generation", generation_response:"Generation",
    final_submission:"Submission", prediction_prepared:"Submission", termination:"Terminal"
};
const classFor = e => (types[e.event_type] ?? "Other").toLowerCase();
const smartStep = trace => (trace.events.find(e=>["document_read","memory_update","repl_execution"].includes(e.event_type)) ??
    trace.events.find(e=>e.event_type==="generation_request") ?? trace.events[0]).sequence_number;

async function showRecordedBlock(heading,id) {
    const drawer=openPanel(heading,el("p","Reading the embedded archive…"));
    try {
        const payload=await block(id);
        if (!drawer.open) return;
        drawer.querySelector(".drawer-body").replaceChildren(
            payload ? div("stack",code(payload.value),el("small",payload.origin+" · "+payload.original_sha256,"hash"),
                payload.redacted?el("small","Contains an archived packaging redaction."):null) :
                el("p","No payload was recorded for this entry."));
    } catch (error) {
        if (drawer.open) drawer.querySelector(".drawer-body").replaceChildren(el("p",error.message));
    }
}
function dataGrid(item, gold, prediction) {
    if (item.row.dataset==="docred") return div("gold-grid",
        div("stack",el("h3","Gold directed triples"),code(gold.labels)),div("stack",el("h3","Predicted directed triples"),code(prediction?.relations)));
    const columns=gold.table_schema.columns.map(c=>c.name);
    const view=rows=>rows?.length?table(["Row",...columns],rows.map((row,i)=>[i+1,...columns.map(c=>{
        const v=row[c]; return v==null?"—":typeof v==="object"?JSON.stringify(v):String(v);
    })])):el("p","The archive contains no valid predicted rows.");
    return div("gold-grid",div("stack",el("h3","Gold"),view(gold.answers)),div("stack",el("h3","Prediction"),view(prediction?.rows)));
}
function evaluationDrawer(item, record) {
    const input=record.instance.gold, prediction=record.case.attempts[0].prediction;
    openPanel("Gold, prediction and evaluation",div("stack",
        input.query?el("p",input.query):el("p",input.title),dataGrid(item,input,prediction),
        table(["Protocol","State","Metric","Gold / predicted","Credit"],Object.entries(item.row.scores).flatMap(([protocol,entry])=>{
            const scores=Object.entries(entry.metrics);
            return scores.length?scores.map(([key,c])=>[protocol,label(entry.status),label(key),c[0]+" / "+c[1],c[2]]):[[protocol,label(entry.status),"—","—","—"]];
        })),
        record.judge?btn("Archived row and cell decisions",()=>showJSON("Archived AOE decisions",record.judge),"text-link"):null));
}
function contentDocuments(record) {
    if (record.instance.dataset==="docred") return btn("Read numbered source sentences",()=>showJSON("Source sentences",
        record.instance.gold.sents.map((words,i)=>({sentence:i,text:words.join(" ")}))),"text-link");
    return div("source-files",record.instance.documents.map(d=>
        btn(d.name,()=>showRecordedBlock("Archived source",d.sha256),"document-link")));
}
function countsAt(trace, n) {
    const indices = new Map(trace.events.map(e=>[e.event_id,e.sequence_number]));
    const outcomes=trace.calls.filter(c=>indices.get(c.outcome_event)<=n);
    const input=outcomes.map(c=>c.outcome?.usage?.input_tokens).filter(Number.isFinite);
    const known=outcomes.map(c=>c.outcome?.cost_usd).filter(v=>v!=null).map(Number);
    return {dispatches:outcomes.length,input:input.length?sum(input):null,known:known.length?sum(known):null};
}
function timeline(events,jump) {
    const track=div("event-track",events.map(e=>{
        const cls=classFor(e), title=e.sequence_number+" · "+eventName(e);
        return btn("",()=>jump(e.sequence_number),"event-mark "+cls,{title,"aria-label":title,"data-step":e.sequence_number});
    }));
    return track;
}
function outcomeText(event) {
    const kind = classFor(event);
    return {
        source:"Source or indexing metadata became available in the execution record.",
        retrieval:"A search supplies ranked passages. Ranking is evidence of arrival in the tool result.",
        read:"The tool returned an explicit source range to the agent.",
        memory:"The record contains a chunk or memory update. A line diff describes observable text changes.",
        repl:"The record contains program output or a cell state. The browser displays the archived text.",
        generation:"The journal records the request, provider receipt, or visible response for this operation.",
        submission:"The archive records an attempted submission or a prepared prediction.",
        terminal:"The attempt reached a recorded outcome.",
        other:"This event records the provider lifecycle or runtime bookkeeping."
    }[kind];
}
function callPacket(events,event) {
    const id=event.call_id;
    if (!id) return [];
    return events.filter(e=>e.call_id===id && ["generation_request","generation_response","embedding_request","embedding_response"].includes(e.event_type));
}
function recentQuery(events, step) {
    return [...events.slice(0,step)].reverse().find(e=>e.event_type==="retrieval_request" && e.preview.args?.query)?.preview.args.query;
}
function documentEvidence(raw,event,last) {
    const rawResult=raw?.result;
    if (event.event_type==="retrieval_result") return ranking(rawResult?.results ?? []);
    if (event.event_type==="document_read") {
        const paragraphs=rawResult?.paragraphs ?? [];
        const selected=paragraphs.filter(p=>last.has(p.paragraph_index));
        const beyond=selected.length?paragraphs.find(p=>!last.has(p.paragraph_index)&&cleanSnippet(p.text).length>100):null;
        const excerpts=selected.length?[...selected.slice(0,2),beyond].filter(Boolean):paragraphs.slice(0,3);
        return div("passages", excerpts.map(p=>
            h("article",null,el("small","Paragraph "+p.paragraph_index+(p===beyond?" · outside the ranked hits":""),"coordinate"),
                el("p",cut(cleanSnippet(p.text),338)))),
            paragraphs.length>excerpts.length?el("small","Showing "+excerpts.length+" of "+paragraphs.length+" returned paragraphs. Full text in Raw event.") : null);
    }
    return raw ? code(raw.args ?? raw.answer ?? raw.raw_response ?? raw) : el("p","Select a search or read event for passage details.");
}
function methodWork(record, event, raw, current, jump) {
    const id=record.case.run.configuration_id, events=record.trace.events;
    if (id.startsWith("deepread")) {
        const query=recentQuery(events,event.sequence_number);
        const lastSearch=[...events.slice(0,event.sequence_number)].reverse().find(e=>e.event_type==="retrieval_result");
        const last=new Set(coordinates(lastSearch).filter(c=>c.node===current[0]?.node && c.doc===current[0]?.doc).map(c=>c.index));
        if (event.event_type==="retrieval_result" || event.event_type==="document_read" || event.event_type==="retrieval_request") {
            return div("stack",div("operation featured",
                el("div",label(event.preview.tool ?? event.phase),"small-caps"),
                el("h3",event.event_type==="document_read" ? "The agent reads a source range" :
                    event.event_type==="retrieval_result" ? "Ranked candidates returned" : "The agent selects an operation"),
                el("p",query?"Recent search query: "+query:"Source coordinates are taken from the archived tool call.")),
                documentEvidence(raw,event,last));
        }
    }
    if (id==="memagent") {
        if (event.event_type==="memory_update") {
            const sample=memoryLines(raw,event);
            return div("stack",div("operation featured",el("div","Chunk "+raw.chunk_id+" · "+label(raw.status),"small-caps"),
                el("h3",number(raw.reference_tokens)+" / "+number(raw.memory_capacity)+" visible tokens"),
                h("progress",{max:raw.memory_capacity,value:raw.reference_tokens,"aria-label":"Visible memory utilization"})),
                div("memory-debug",div("stack",el("h4","Previous memory excerpt"),el("p",sample.lost,"diff-minus")),
                    div("stack",el("h4","Accepted memory excerpt"),el("p",sample.gained,"diff-plus"))),
                el("p", "Retained context line: "+sample.retained, "quiet-note"),
                div("inline-actions",btn("Current source chunk",()=>showJSON("Current chunk",event.preview.chunk_text),"text-link"),
                    btn("Raw memory update",()=>showJSON("Raw update",raw.raw_memory),"text-link"),
                    btn("Full diff",()=>showJSON("Memory diff",event.preview.memory_diff),"text-link")));
        }
    }
    if (id==="rlm" && ["repl_execution","repl_cell_start"].includes(event.event_type)) {
        const start=event.event_type==="repl_cell_start"?event:events.find(e=>e.event_id===event.parent_event_id);
        const leaves=events.filter(e=>e.phase==="rlm_subcall" && e.event_type==="generation_request" && e.parent_event_id===start?.event_id);
        return div("stack",div("editor",div("editor-name","Root "+raw.root_iteration+" / cell "+raw.cell+" / Python"),code(raw.code)),
            div("memory-debug",div("stack",el("h4","Standard output"),code(raw.stdout)),div("stack",el("h4","Standard error"),code(raw.stderr))),
            div("inline-actions",leaves.map((leaf,i)=>btn("Leaf request "+(i+1),()=>jump(leaf.sequence_number),"text-link"))));
    }
    if (id==="vcl") {
        const request=events.find(e=>e.event_type==="generation_request");
        const response=events.find(e=>e.event_type==="generation_response");
        return div("stack",div("operation featured",el("div","Single full-context generation","small-caps"),
            el("h3",event.event_type==="generation_response"?"Visible provider response":"The request receives the full rendered document")),
            event.event_type==="generation_response"?code(raw?.raw_response ?? raw?.error):null,
            div("inline-actions",request?btn("Exact request",()=>showRecordedBlock("Full-context request",request.payload_reference),"text-link"):null,
                response?btn("Visible response",()=>showRecordedBlock("Visible provider response",response.payload_reference),"text-link"):null,
                btn("Structured output",()=>showJSON("Structured output",record.case.attempts[0].prediction),"text-link")));
    }
    if (event.event_type==="generation_response") return div("stack",el("h3","Visible provider response"),
        code(raw?.raw_response ?? raw?.error),el("p","The archived provider receipt contains the available usage counts."));
    return div("stack",div("operation featured",el("div",label(event.phase),"small-caps"),
        el("h3",eventName(event)),el("p",outcomeText(event))),
        el("p", "Open the raw event to inspect the provider or runtime record for this step."));
}
function methodNavigation(record,event,jump) {
    const id=record.case.run.configuration_id;
    const type=id==="memagent"?"memory_update":id==="rlm"?"root_iteration":null;
    const events=record.trace.events;
    if (!type) return contentDocuments(record);
    return div("stack",div("visual-index",events.filter(e=>e.event_type===type).map(e=>{
        if (type==="memory_update") return btn("Chunk "+e.preview.chunk_id+" · "+number(e.preview.reference_tokens)+" tokens",
            ()=>jump(e.sequence_number), "index-step " + activeClass(event===e));
        const next=events.find(k=>k.event_type==="root_iteration"&&k.sequence_number>e.sequence_number)?.sequence_number ?? events.length+1;
        const cells=events.filter(k=>k.event_type==="repl_execution" && k.sequence_number>e.sequence_number&&k.sequence_number<next);
        return h("details",{open:event.sequence_number>=e.sequence_number && event.sequence_number<next},
            h("summary",null,"Root "+e.preview.iteration+" · "+cells.length+" cells"),
            btn("Root event",()=>jump(e.sequence_number),"index-step"),cells.map(cell=>btn("Cell "+cell.preview.cell,
                ()=>jump(cell.sequence_number),"index-step "+activeClass(cell===event))));
    })),contentDocuments(record));
}

async function laboratory(host,version) {
    const item=gallery.get(state.run) ?? gallery.get(deepreadId);
    const archive=await block(item.block), record=archive.value, trace=record.trace, events=trace.events;
    const [index,input]=await Promise.all([
        eventPayload(events.find(e=>e.event_type==="document_index")),
        eventPayload(events.find(e=>e.event_type==="inference_input"))
    ]);
    if (version!==rendered) return;
    if (state.step==null) state.step=smartStep(trace);
    const nodes=nodeDirectory(index);
    const allDocs=[...new Set(nodes.map(d=>d.doc_id))];
    const deep=item.row.method.startsWith("deepread");
    let sourceDoc=allDocs[0], filtered="all", rate=650, renderEventId=0;
    const source=div("lab-scroll"), center=div("lab-scroll"), inspector=div("lab-scroll"), topStatus=div("lab-status"),
        position=el("output",""), ledger=div("live-ledger"), track=timeline(events,jump);
    const slider=h("input",{type:"range","aria-label":"Event step",min:1,max:events.length,value:state.step,oninput:e=>jump(Number(e.target.value))});
    const playBtn=btn("Play",()=>{
        if(playback){stopPlayback();playBtn.textContent="Play";return;}
        playBtn.textContent="Pause";playback=setInterval(()=>step(1),rate);
    },"play");
    const countField=h("input",{type:"number",min:1,max:events.length,value:state.step,"aria-label":"Jump to event",onchange:e=>jump(Number(e.target.value))});
    function step(direction) {
        const scan=direction>0?events:[...events].reverse();
        const next=scan.find(e=>(filtered==="all" || classFor(e)===filtered) && direction*(e.sequence_number-state.step)>0);
        if(next) jump(next.sequence_number); else {stopPlayback();playBtn.textContent="Play";}
    }
    function jump(n) {
        state.step=Math.min(events.length,Math.max(1,Math.trunc(n)||1));
        const hash=new URLSearchParams({view:"lab",run:item.run,event:state.step});
        if(location.hash!=="#"+hash) history.replaceState(null,"","#"+hash);
        draw().catch(reportFailure);
    }
    function fromSource(node,i) {
        const observed=events.find(e=>e.event_type==="document_read" && coordinates(e).some(c=>
            c.doc===node.doc_id && c.node===node.node_id && c.index===i)) ??
            events.find(e=>e.event_type==="retrieval_result" && coordinates(e).some(c=>
                c.doc===node.doc_id && c.node===node.node_id && c.index===i));
        if(observed) jump(observed.sequence_number);
        else openPanel("Indexed source coordinate",div("stack",el("p",coordinateLabel({doc:node.doc_id,node:node.node_id,index:i})),
            el("p","No matching retrieval or explicit read was recorded for this paragraph."),contentDocuments(record)));
    }
    async function draw() {
        const revision=++renderEventId, current=events[state.step-1];
        const positions=coordinates(current), coverage=observedCoverage(events,state.step);
        slider.value=state.step; countField.value=state.step;
        for(const node of track.children) node.classList.toggle("current",Number(node.dataset.step)===state.step);
        position.textContent=state.step+" / "+events.length;
        const counters=countsAt(trace,state.step);
        topStatus.replaceChildren(el("span","Event "+current.sequence_number+" · "+label(current.status)),el("span",current.relative_time_seconds.toFixed(2)+" s"));
        ledger.replaceChildren(div("ledger-entry",el("span","Reported input"),el("strong",number(counters.input)+" tokens")),
            div("ledger-entry",el("span","Known cost"),el("strong",counters.known==null?"—":"$"+counters.known.toFixed(6))),
            div("ledger-entry",el("span","Call outcomes"),el("strong",counters.dispatches)));
        if(deep && nodes.length) {
            if(positions.length) sourceDoc=positions[0].doc;
            source.replaceChildren(div("source-heading",select("Source document",allDocs.map(d=>[d,"Document "+d]),sourceDoc,d=>{
                sourceDoc=d;
                drawSource(current,coverage,positions);
            })),div("source-display"));
            drawSource(current,coverage,positions);
        } else {
            source.replaceChildren(methodNavigation(record,current,jump));
        }
        const raw=await eventPayload(current);
        if(version!==rendered || revision!==renderEventId) return;
        center.replaceChildren(methodWork(record,current,raw,positions,jump));
        const call=callPacket(events,current), phase=classFor(current);
        inspector.replaceChildren(div("operation-label "+phase,eventName(current)),
            el("p",outcomeText(current)),positions.length?div("coordinate-strip",positions.slice(0,4)
                .map(p=>el("span",coordinateLabel(p),"coordinate"))):null,
            div("operation-links",current.payload_reference?btn("Raw event ↗",()=>showRecordedBlock("Raw event "+current.sequence_number,
                current.payload_reference),"text-link"):null,
                call.filter(e=>e!==current).map(e=>btn(eventName(e),()=>jump(e.sequence_number),"text-link")),
                btn("Gold & prediction ↗",()=>isEditorial?caseSheet(item.run):evaluationDrawer(item,record),"text-link")),
            div("observation-note",el("strong","Interpretation"),el("p",deep?
                "Indexed, retrieved and read describe tool exposure. They do not establish which text determined the answer.":
                "The archive records observable operations and output. It does not expose private model reasoning.")));
    }
    function drawSource(current,coverage,positions) {
        const display=source.querySelector(".source-display");
        display.replaceChildren(
            div("coverage-totals",el("span",coverage.retrieved.size+" retrieved"),el("span",coverage.read.size+" read")),
            sourceTree(nodes,positions,coverage,sourceDoc,fromSource,true),legend(),
            h("details",null,h("summary",null,"Open source Markdown"),contentDocuments(record)));
        const tree=display.querySelector(".source-tree");
        const selected=tree.querySelector(".para.current")?.closest(".source-node");
        if(selected) tree.scrollTop=Math.max(0,selected.offsetTop-tree.clientHeight*.35);
    }
    const optionRows=[...gallery.values()].map(g=>[g.run,method[g.row.method][0]+" · "+g.row.instance+" · "+g.row.regime]);
    host.append(h("header",{class:"lab-heading"},
        div("lab-topline",div("tagline","Execution · Archived run"),
            btn("← Return to "+sections[state.from ?? sections.findIndex(([key])=>key==="deepread")][1],
                ()=>setView(state.from ?? sections.findIndex(([key])=>key==="deepread")),"quiet")),
        div("lab-title-line",el("h1","Trace Laboratory"),div("run-context",el("span",method[item.row.method][0],"method-name"),
            el("span",item.row.instance+" · "+item.row.regime+" · "+prefix(item.run)),el("span","Outcome: "+label(item.row.status),"outcome"))),
        div("lab-run",select("Archived case",optionRows,item.run,run=>setView(labIndex,{run,step:null})),
            topStatus),
        queryBanner(input?.task?.query ?? record.instance.gold.query)),
        div("lab-workspace",
            div("lab-pane lab-source",el("h2",deep?"Source coverage":"Source & stages"),source),
            div("lab-pane lab-center",el("h2","Recorded execution"),center),
            div("lab-pane lab-inspector",el("h2","Current operation"),inspector)),
        div("lab-timeline",div("timeline-controls",
            div("inline-actions",btn("←",()=>step(-1),"arrow",{"aria-label":"Previous event"}),playBtn,
                btn("→",()=>step(1),"arrow",{"aria-label":"Next event"}),
                select("Playback speed",[[1300,"0.5×"],[650,"1×"],[325,"2×"]],650,v=>{const running=!!playback;stopPlayback();rate=Number(v);
                    if(running) playBtn.click();})),
            div("inline-actions",position,countField,select("Event filter",[["all","All recorded events"],...[...new Set(events.map(classFor))]
                .map(t=>[t,label(t)])],"all",v=>{filtered=v;for(const node of track.children)
                    node.classList.toggle("dim",v!=="all"&&!node.classList.contains(v));})),ledger),
            slider,track,
            div("timeline-key",["Source","Retrieval","Read","Generation","Memory","REPL","Submission","Terminal"]
                .filter(name=>events.some(e=>classFor(e)===name.toLowerCase()))
                .map(name=>div("legend-key",el("i",null,"event-mark "+name.toLowerCase()),el("span",name))))));
    jump(state.step);
}

function queryBanner(query) {
    const shown = query || "The original task query is unavailable in this archive.";
    return h("section",{class:"lab-query","aria-label":"Original user query"},
        div("query-role","Original user query"),
        h("blockquote",{tabindex:"0"},shown),
        query ? btn("Open full query ↗",()=>showJSON("Original user query",query),"text-link") : null);
}

start();
