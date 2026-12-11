function traceCatalog(state) {
    const selected=scoped(rows,state);
    return stack(pageTitle("Trace explorer","Select a recorded attempt from an instance or the list below."),filterBar(state),
        meta.summary_only?empty("Attempt contents are omitted in summary-only mode."):panel("Primary attempts",table([
            ["Instance",r=>instanceIndex.get(r.instance_key)?.instance_id],["Method",r=>methodName(r.configuration_id)],
            ["State",r=>status(r.execution_state)],["Attempt",r=>r.attempt_id?link(r.attempt_id,"trace-explorer",
                {run:r.run_id,attempt:r.attempt_id,instance:r.instance_key}):"—"]],selected,{search:true})));
}

function tracePayload(event,trace,state) {
    const ref=event.payload_reference;
    const params={run:trace.run_id,attempt:trace.attempt_id,event:event.event_id,instance:state.instance};
    if(data.mode==="standalone"&&ref) return paper("Recorded payload",()=>div(
        payloadLink(ref,"Open searchable payload",params),textBlock(readBlock("content-"+ref)?.value??"Unavailable")));
    return ref?payloadLink(ref,"Open recorded payload",params):null;
}

function eventEntry(event,trace,state,children=[]) {
    const e=event.preview||{};
    const title=integer(event.sequence_number)+" · "+label(event.event_type)+(event.phase?" / "+label(event.phase):"");
    const complete=state.event===event.event_id;
    const next=children.length?el("div",{class:"timeline"},children):null;
    const linkTo=key=>link("Paired event","trace-explorer",{run:trace.run_id,attempt:trace.attempt_id,instance:state.instance,event:key});
    const call=trace.calls.find(c=>c.call_id===event.call_id);
    const pair=call?(call.request_event===event.event_id?call.response_event:call.request_event):null;
    const detail=el("details",{class:"event",id:"event-"+event.event_id,open:complete?"":null},
        el("summary",{},title," ",status(event.status),event.payload_redacted?badge("Redacted","partial"):null),
        p("Elapsed "+number(event.relative_time_seconds)+" s · duration "+number(event.duration_seconds)+" s","label"),
        e.args?paper("Recorded tool arguments",e.args):null,
        e.coordinates?.length?table([["Document",r=>r.doc_id],["Node",r=>r.node_id],["Paragraphs",r=>r.paragraph_indexes.join(", ")],
            ["Score",r=>number(r.score)]],e.coordinates):null,
        e.discarded_characters?badge(integer(e.discarded_characters)+" feedback characters bounded","partial"):null,
        e.reason?p("Recorded reason · "+e.reason):null,
        event.source_references?.length?paper("Recorded source references",event.source_references):null,
        div(pair?linkTo(pair):null," ",tracePayload(event,trace,state)),next);
    return detail;
}

function coverage(trace,state) {
    const index=trace.events.find(e=>e.event_type==="document_index");
    if(!index) return empty("No document index was recorded.");
    const seen=new Map();
    const ranks=["indexed","returned","read","included"];
    for(const node of index.preview.nodes || []) {
        const key=String(node.doc_id)+"|"+String(node.node_id);
        seen.set(key,Array.from({length:node.paragraph_count},()=>({rank:0,event:index.event_id})));
    }
    const marks={retrieval_result:[1,"coordinates"],document_read:[2,"coordinates"],generation_request:[3,"included_coordinates"]};
    for(const event of trace.events) {
        const match=marks[event.event_type];
        if(!match) continue;
        for(const ref of event.preview[match[1]]||[]){
            const slots=seen.get(ref.doc_id+"|"+ref.node_id);
            for(const position of ref.paragraph_indexes) if(slots?.[position]&&slots[position].rank<=match[0]){
                slots[position]={rank:match[0],event:event.event_id};
            }
        }
    }
    return div(p("Indexed · returned by search · explicitly read · verified in a recorded generation request. Colors show the strongest recorded operation.","label"),
        paper("Indexed source directory",index.preview.directory||index.preview.sources),
        [...seen].map(([key,slots])=>div(p("Document "+key.split("|")[0]+" / node "+key.split("|")[1],"label"),
            el("div",{class:"coverage"},slots.map((cell,i)=>el("span",{class:ranks[cell.rank],title:ranks[cell.rank]},
                link(String(i),"trace-explorer",{run:trace.run_id,attempt:trace.attempt_id,instance:state.instance,event:cell.event})))))));
}

function memoryView(trace,state) {
    const values=trace.events.filter(e=>e.event_type==="memory_update").map(e=>({...e.preview,event:e.event_id}));
    if(!values.length) return empty("No memory updates were recorded.");
    return div(scatter(values.map(v=>({x:v.chunk_id,y:v.reference_tokens??null,label:"Chunk "+v.chunk_id,
        color:"#D97706",href:href("trace-explorer",{run:trace.run_id,attempt:trace.attempt_id,instance:state.instance,event:v.event})})),
        "Chunk","Accepted memory tokens"),p("Configured capacity · "+integer(values[0].memory_capacity)+" reference tokens","label"),
        values.map(v=>paper("Chunk "+v.chunk_id+" · "+label(v.status),()=>div(
            p("UTF-8 byte interval ["+integer(v.chunk?.byte_start)+", "+integer(v.chunk?.byte_end)+") · processed sources "+
                (v.chunk?.source_refs||[]).join(", "),"label"),
            v.chunk_text==null?null:paper("Actual processed text",v.chunk_text),
            grid(div(el("h3",{},"Previous memory"),textBlock(v.memory_before??"Unavailable")),
                div(el("h3",{},"Accepted memory"),textBlock(v.accepted_memory??"Unavailable"))),
            v.memory_diff==null?null:paper("Deterministic line diff",v.memory_diff),
            p("Text changes can reflect reformulation. Inspect the final response for an observable outcome.","label"),
            link("Open recorded update and raw memory","trace-explorer",
                {run:trace.run_id,attempt:trace.attempt_id,instance:state.instance,event:v.event})))));
}

function ledgerView(trace,state) {
    const eventLink=(key,text)=>key?link(text,"trace-explorer",{run:trace.run_id,attempt:trace.attempt_id,instance:state.instance,event:key}):"—";
    return table([["Phase",c=>label(c.phase)],["Requested model",c=>c.requested_model],
        ["Reported model",c=>c.reported_model||c.outcome?.reported_model||"—"],["Request",c=>eventLink(c.request_event,"Open request")],
        ["Response",c=>eventLink(c.response_event||c.outcome_event,"Open response")],
        ["Delivery",c=>c.simulated?badge("Simulated"):status(c.outcome?.disposition|| (c.intended?"unresolved":c.blocked?"blocked":c.status))],
        ["Estimated input",c=>integer(c.analytical_input_estimate),c=>c.analytical_input_estimate],
        ["Provider input",c=>integer(c.outcome?.usage?.input_tokens),c=>c.outcome?.usage?.input_tokens],
        ["Provider output",c=>integer(c.outcome?.usage?.output_tokens),c=>c.outcome?.usage?.output_tokens],
        ["Cached input",c=>integer(c.outcome?.usage?.cached_tokens)],["Reasoning",c=>integer(c.outcome?.usage?.reasoning_tokens)],
        ["Observed s",c=>number(c.latency_seconds),c=>c.latency_seconds],["Known estimate",c=>usd(c.outcome?.cost_usd)],
        ["Retained reservation",c=>c.outcome?.cost_usd==null?usd(c.intended?.reservation_usd):"—"],
        ["Dispatch block",c=>c.blocked?.reason||"—"]],trace.calls,{search:true});
}

function showTrace(state) {
    const trace=data.trace||(hashPattern.test(state.run)&&/^a[0-9]{4,}$/.test(state.attempt)&&readBlock("trace-"+state.run+"-"+state.attempt));
    if(!trace) return traceCatalog(state);
    const row=data.observation||rows.find(r=>r.run_id===trace.run_id);
    const itemKey=state.instance||row?.instance_key;
    const selected={...state,instance:itemKey};
    const method=row?.configuration_id;
    const view=state.trace_view||"timeline";
    const tabs=[["timeline","Timeline"],["calls","Request ledger"]];
    if(method==="rlm")tabs.push(["tree","Execution tree"]);
    if(method?.startsWith("deepread"))tabs.push(["coverage","Observed source coverage"]);
    if(method==="memagent")tabs.push(["memory","Memory evolution"]);
    const selectedEvent=state.event?trace.events.find(e=>e.event_id===state.event):null;
    const effective=selectedEvent&&view!=="tree"?"timeline":view;
    const allowed=trace.events.filter(e=>!state.event_type||e.event_type===state.event_type||e===selectedEvent);
    const visible=new Set(allowed.map(e=>e.event_id));
    let render=null;
    if(effective==="tree"){
        const parents=group(allowed,e=>visible.has(e.parent_event_id)?e.parent_event_id:null);
        const branch=e=>eventEntry(e,trace,selected,(parents.get(e.event_id)||[]).map(branch));
        render=el("div",{class:"timeline"},(parents.get(null)||[]).map(branch));
    }else if(effective==="coverage") render=coverage(trace,selected);
    else if(effective==="memory") render=memoryView(trace,selected);
    else if(effective==="calls") render=ledgerView(trace,selected);
    else render=el("div",{class:"timeline"},allowed.map(e=>eventEntry(e,trace,selected)));
    const briefing=method==="vcl"?"Full context → recorded request → visible response → parsed prediction":
        method?.startsWith("deepread")?"Retrieval rounds, tool calls, paragraph references and final submission":
        method==="memagent"?"Sequential source chunks, memory updates and final generation":
        method==="rlm"?"Root iterations, executed REPL cells and leaf requests":"Observable execution events";
    return stack(el("div",{class:"crumb"},link("Trace explorer","trace-explorer"),"›",
        itemKey?link("Back to query","query-explorer",{instance:itemKey,run:trace.run_id,attempt:trace.attempt_id,
            tab:state.return_tab||"comparison",protocol:state.protocol}):null,"›",trace.attempt_id),
        pageTitle(methodName(method)+" trace",briefing),panel(null,p("Run "+trace.run_id,"label"),p("Attempt "+trace.attempt_id+" · "+
            (trace.attempt_id==="a0001"?"Primary":"Diagnostic")+" · "+trace.events.length+" verified events","label"),
            status(row?.execution_state||trace.state),trace.torn_tail?badge("Verified prefix","partial"):null,
            el("nav",{class:"tabs","aria-label":"Trace views"},tabs.map(([key,title])=>el("a",{
                href:href("trace-explorer",{run:trace.run_id,attempt:trace.attempt_id,instance:itemKey,trace_view:key,return_tab:state.return_tab}),class:key===effective?"active":null},title)))),
        panel(tabs.find(v=>v[0]===effective)?.[1]||"Recorded events",
            ["tree","timeline"].includes(effective)?selector("Event type",sortedUnique(trace.events.map(e=>e.event_type)).map(t=>[t,label(t)]),
                state.event_type,v=>update({...state,event:null},"event_type",v),"All events"):null,render));
}
