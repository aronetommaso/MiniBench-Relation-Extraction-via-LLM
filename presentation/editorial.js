/* Editorial slide exhibits. Scientific records remain in the shared archive. */

const REL = "docred-v1", P3 = protocols[3][0], P0 = protocols[0][0];
const TQ = deepreadId, DOC = caseId("759594a4"), RLM = caseId("2ea28442"), VCL = caseId("f4516c28");
const editorialViews = {};
const tasks = {academic_0:"Citation Context",academic_1:"Methodology Performance",medical_0:"Medical"};
const slidesData = research.slides;
const sectionAt = key => sections.findIndex(s=>s[0]===key);
const go = key => setView(sectionAt(key));
const goLab = (id, step) => btn("Follow the archived execution →",()=>lab(id,step),"text-link");
const expand = (text,view) => btn(text+" ↗",()=>researchDrawer(view),"text-link");
const tagged = (title, body, cls="") => div("exhibit-note "+cls,el("h2",title),el("p",body));
const pills = (items) => div("inline-actions",items);
const fmt = (n,k=2) => n==null ? "—" : Number(n).toFixed(k);
const median = values => {
    const a=values.filter(x=>x!=null).sort((a,b)=>a-b);
    return a.length ? (a[Math.floor(a.length/2)]+a[Math.floor((a.length-1)/2)])/2 : null;
};
function sheetTitle(host,key,headline,lead) {
    const [chapter,name,sub] = slidesData[sectionAt(key)];
    host.append(title(chapter,headline ?? name,lead ?? sub));
}
function sourceName(path) {
    return path?.split("/").at(-1)?.replace(/\.md$/,"")?.replaceAll("_"," ") ?? "Archived source";
}
function speakerNotes(index) {
    const [,heading,,,seconds,note]=slidesData[index];
    openPanel("Speaker notes",div("stack",el("h3",heading),el("p",note),el("small",seconds+" seconds")));
}
function slideThumbnail(key,index) {
    const marks = ["sensitivity","docred","aoe","efficiency","limits"].includes(key)
        ? [line(22,67,138,67,"guide"),[54,36,22].map((y,i)=>rect(32+34*i,y,19,66-y,"mini-bar"))]
        : key==="lab"||key==="rlm" ? [rect(24,25,30,42,"mini-pane"),rect(63,25,67,42,"mini-pane"),line(24,75,130,75,"guide")]
        : [rect(24,31,37,29,"mini-pane"),path("M62 45H90","flow-connector"),rect(90,31,39,29,"mini-pane")];
    return div("thumb thumb-"+key,svg("0 0 154 90",slidesData[index][1],marks),
        el("span",String(index+1).padStart(2,"0")));
}
function researchDrawer(view,run=null) {
    if (view==="replay" && gallery.has(run)) {
        document.querySelector("dialog[open]")?.close();
        lab(run,null);
        return;
    }
    const names={menu:"Research Explorer",aoe:"AOE analysis",docred:"DocRED analysis",efficiency:"Resource analysis",
        sensitivity:"Evaluation sensitivity",appendix:"Scientific appendix",case:"Query Explorer",gallery:"Case gallery"};
    const existing=document.querySelector(".research-drawer[open]");
    if (existing) {existing.researchNavigate(view,run);return;}
    const contents=div("full-explore");
    const drawer=openPanel(names[view] ?? "Research Explorer",contents);
    drawer.classList.add("research-drawer");
    const history=[];
    let active=null;
    function navigate(next,id,remember=true) {
        if (next==="replay" && gallery.has(id)) {drawer.close();lab(id,null);return;}
        if (remember && active) history.push({...active,scroll:drawer.scrollTop});
        active={view:next,run:id};
        const host=div("stack");
        contents.replaceChildren(div("slide-band",
            history.length?btn("← Back",()=>{
                const previous=history.pop();
                navigate(previous.view,previous.run,false);
                requestAnimationFrame(()=>drawer.scrollTop=previous.scroll);
            },"text-link"):null,
            next!=="menu"?btn("Research Explorer",()=>navigate("menu"),"text-link"):null),host);
        drawer.scrollTop=0;
        drawer.querySelector("header h2").textContent=names[next] ?? "Research Explorer";
        if (next==="menu") {
            host.append(div("explorer-menu",["aoe","docred","sensitivity","efficiency","gallery","appendix"].map(k=>
                btn(names[k],()=>navigate(k),"explore-choice"))));
        } else {
            Promise.resolve().then(()=>mountResearchExplorer(next,id,host,navigate)).catch(e=>
                host.replaceChildren(el("p",e.message)));
        }
    }
    drawer.researchNavigate=navigate;
    navigate(view,run,false);
}
function exhibitFigure(g, foot) {return h("figure",{class:"editor-figure"},g,foot?caption(foot):null);}
function panelDO(id, heading, body, links=[]) {
    return div("editor-panel",div("small-caps",id),el("h2",heading),body,links.length?pills(links):null);
}
function flowDiagram(stops, accent=0) {
    const step=1270/stops.length;
    return svg("0 0 1270 170","Process: "+stops.map(d=>d[0]).join(", "),
        stops.map(([head,sub],i)=>{
            const x=step*i;
            return s("g",{},line(x+18,75,x+step-13,75,"guide"),
                i===stops.length-1?null:path("M"+(x+step-26)+" 68l13 7-13 7","flow-connector"),
                s("circle",{cx:x+30,cy:75,r:10,class:i===accent?"final-point":"paired-point"}),
                txt(x+18,48,head,"chart-heading"),
                txt(x+18,112,sub,"axis-label"));
        }));
}
const uniqueInstances = [...new Map(research.rows.map(r=>[r.dataset+"/"+r.instance,r])).values()];
function slotCount(split){return research.rows.filter(r=>r.split===split).length;}
function rangeTitle(row,span="") {
    return row.instance+" · "+method[row.method][0]+" · "+label(row.regime)+(span?" · "+span:"");
}

editorialViews.motivation = host => {
    sheetTitle(host,"motivation","The answer spans the source","A method name, test setting and metric may appear in different paragraphs.");
    host.append(div("editorial-two motivation-layout",
        panelDO("Source fragments · conceptual","Distributed evidence",
            div("evidence-fragments",[
                ["Methods","Which model is being compared?"],["Experimental setup","Which dataset and split define the measurement?"],
                ["Results","Which value belongs to that setting?"]
            ].map(([head,text])=>div("fragment",el("strong",head),el("p",text))))),
        panelDO("Output contracts","Recover the structure",
            div("concept-output",exhibitFigure(svg("0 0 520 230","A conceptual result table and directed relation",
                rect(5,20,302,143,"doc-paper"),line(5,65,307,65,"guide"),line(5,111,307,111,"guide"),line(145,20,145,163,"guide"),
                txt(22,51,"Method","chart-heading"),txt(161,51,"Test metric","chart-heading"),rect(155,76,138,24,"mark-rule"),
                line(355,98,473,98,"flow-connector"),path("M456 86l17 12-17 12","flow-connector"),
                s("circle",{cx:350,cy:98,r:20,class:"graph-node"}),s("circle",{cx:487,cy:98,r:20,class:"graph-node"}),
                txt(25,208,"AOE structured rows","axis-label"),txt(345,208,"DocRED relation","axis-label")))))));
};
editorialViews.questions = host => {
    sheetTitle(host,"questions","How does access to context affect extraction?","MiniBench compares methods, operating limits, and evaluation protocols.");
    host.append(div("question-layout",
        el("div", "Quality, reliability and cost","large-claim"),
        div("question-list",
            tagged("What does each method recover?","Compare tables, relations and supporting evidence."),
            tagged("What changes with more resources?","Compare completion, known cost and latency across both regimes."),
            tagged("What changes with the scoring rubric?","Hold predictions fixed and compare archived protocol scores."))));
};
editorialViews.pipeline = host => {
    sheetTitle(host,"pipeline");
    host.append(exhibitFigure(flowDiagram([["Source","Pinned releases"],["Sample","Split and strata"],["Extract","Six configurations"],
        ["Evaluate","Gold and prediction"],["Inspect","Metrics and traces"]],3)),
        div("editorial-two",tagged("Inference inputs","Task query, source material and output contract."),
            tagged("Evaluation only","Gold annotations and alignment guide scoring. Run IDs connect scores to the original journal.")),
        pills([btn("Inspect the archive →",()=>researchDrawer("appendix"),"text-link")]));
};
const family = [["vcl","Full rendered input","One request","Structured output"],
    ["deepread_bm25","Document tree","Search and read","Structured output"],
    ["memagent","Ordered chunks","Recurrent memory","Final extraction"],
    ["rlm","Context variable","Python REPL","Optional leaf calls"]];
function familyMatrix() {
    return div("family-matrix",family.map(([id,a,b,c])=>div("family-lane",
        el("strong",id==="deepread_bm25"?"DeepRead":method[id][0],"family-name "+id),
        el("span",a),el("span","→","family-arrow"),el("span",b),el("span","→","family-arrow"),el("span",c))));
}
editorialViews.landscape = host => {
    sheetTitle(host,"landscape");
    host.append(familyMatrix(),div("under-note",el("p","DeepRead contributes separate BM25, Vector and Hybrid configurations."),
        btn("Inspect the retrieval evidence",()=>go("retrieval"),"text-link")));
};
editorialViews.matrix = host => {
    sheetTitle(host,"matrix","Where does each method hold context?");
    host.append(div("matrix-grid",
        panelDO("VCL","In the request",el("p","The complete rendered context and output schema reach one generation."),[btn("View VCL",()=>go("vcl"),"text-link")]),
        panelDO("DeepRead","In the tool history",el("p","Ranked results and explicit reads accumulate. Vector and Hybrid build an embedding index."),[btn("View DeepRead",()=>go("deepread"),"text-link")]),
        panelDO("MemAgent","In visible memory",el("p","Each update rewrites the memory that the next chunk receives."),[btn("View MemAgent",()=>go("memagent"),"text-link")]),
        panelDO("RLM","In the environment",el("p","The root reads a context variable through code and can invoke a depth-one leaf."),[btn("View RLM",()=>go("rlm"),"text-link")])));
};
editorialViews.vcl = async (host, version) => {
    const record=await value(VCL), gold=record.instance.gold;
    const generation=record.trace.events.find(e=>e.event_type==="generation_request");
    const sources=await Promise.all(record.instance.documents.slice(0,5).map(async d=>{
        const markdown=await value(d.sha256);
        const title=markdown?.match(/^#\s+([^\n]+)/m)?.[1];
        return {...d,title:cut(title ?? sourceName(d.name),76)};
    }));
    if(version!==rendered)return;
    sheetTitle(host,"vcl","One request contains the full context");
    host.append(div("vcl-layout",
        panelDO("Archived input","Ordered source",div("source-stack",sources.map((d,i)=>
            btn([el("small","Document "+(i+1)),el("span",d.title)],()=>showRecordedBlock("Archived source",d.sha256),"source-slip")))),
        div("flow-arrow",flowArrow("Pack")),
        panelDO("MiniBench adaptation","Pinned VCL operator",
            div("stack",el("p",cut(gold.query,245),"query-quote"),el("p","Extraction instructions and table schema accompany the sources.")),
            [btn("Exact request",()=>showRecordedBlock("Recorded VCL request",generation.payload_reference),"text-link")]),
        div("flow-arrow",flowArrow("Extract")),
        panelDO("Recorded output","Structured rows",
            div("stack",el("strong",number(record.case.attempts[0].prediction?.rows.length),"doc-value"),
                el("p","Rows in the archived prediction.")),[goLab(VCL,generation.sequence_number)])),
        div("under-note",el("p",rangeTitle(gallery.get(VCL).row)),paper(5)));
};
function vectorConcept() {
    return h("figure",{class:"vector-concept"},
        svg("0 0 480 61","Conceptual cosine comparison with a nearby passage direction and a farther direction.",
            path("M28 52L195 15 M28 52L179 31 M28 52L84 6","flow-connector"),
            s("circle",{cx:195,cy:15,r:4,fill:"#345cc4"}),s("circle",{cx:179,cy:31,r:4,fill:"#087f75"}),
            txt(204,18,"Query","svg-note"),txt(188,37,"Closer direction","svg-note"),
            txt(101,12,"Farther","chart-caption"),txt(343,50,"Conceptual","chart-caption")),
        caption("Illustration · no archived coordinates"));
}
editorialViews.retrieval = async (host, version) => {
    const ids=[TQ,caseId("c3640784"),caseId("2f013a06")];
    const records=await Promise.all(ids.map(async id=>{
        const archived=await value(id);
        const event=archived.trace.events.find(e=>e.event_type==="retrieval_result");
        const raw=await eventPayload(event);
        return {id,event,results:raw?.result?.results ?? [],row:gallery.get(id).row};
    }));
    if(version!==rendered)return;
    sheetTitle(host,"retrieval","One question, three ranking mechanisms","First archived search results on the TimeQuestions instance.");
    const mechanism=["BM25 ranks lexical matches.","Vector ranks cosine similarity to the query embedding.",
        "Hybrid equally weights max-normalized BM25 and min–max-normalized vector scores."];
    host.append(div("retrieval-grid",records.map(({id,event,results,row},i)=>div("retrieval-column",
        panelDO(" " + row.instance,method[row.method][0],div("stack",
            el("p",mechanism[i]),i===1?vectorConcept():null,ranking(results.slice(0,2)),
            el("p","Final semantic Cell F1 · "+percent(researchMetrics.scoreCounts([row.scores[P3].metrics.informative_cells_lower],"","micro").value),"quiet-note")),
        [goLab(id,event?.sequence_number)])))),
        div("under-note",el("p","Scores belong to their own ranking scale. Search text can differ across the three executions."),paper(2)));
};
editorialViews.rlm = async (host,version) => {
    const data=await value(RLM);
    const leaf=data.trace.events.find(e=>e.event_type==="generation_request"&&e.phase==="rlm_subcall");
    const cell=data.trace.events.find(e=>e.event_id===leaf.parent_event_id);
    const payload=await eventPayload(cell);
    if(version!==rendered)return;
    sheetTitle(host,"rlm","The root writes code over external context");
    const diagram=svg("0 0 760 366","Root requests enter an isolated Python environment. Feedback returns to the root and a cell can issue optional depth-one leaf requests.",
        rect(15,35,195,90,"doc-paper"),txt(37,76,"Root model","chart-heading"),txt(37,103,"Produces Python","axis-label"),
        rect(274,16,463,277,"rlm-boundary"),txt(290,50,"ISOLATED DOCKER WORKER","figure-caps"),
        rect(311,75,177,71,"doc-paper"),txt(327,118,"Python REPL","chart-heading"),
        rect(514,75,192,71,"doc-paper"),txt(533,118,"Context variable","chart-heading"),
        path("M210 78H310 M296 70l14 8-14 8 M311 132H229Q211 132 211 115","flow-connector"),
        txt(138,162,"Execution feedback","axis-label"),line(488,111,514,111,"flow-connector"),
        path("M399 146v50h127","optional-link"),rect(526,175,180,51,"doc-paper"),txt(542,207,"Optional leaf","chart-heading"),
        path("M399 146v186h134","flow-connector"),txt(544,338,"Final submission","chart-heading"),
        txt(294,260,"Network disabled in the worker","axis-label"));
    host.append(div("editorial-two rlm-layout",exhibitFigure(diagram,"The host routes root and leaf requests. Archive shows depth one."),
        panelDO("Recorded REPL cell","Code submitted by the root",div("code-editor",code(cut(payload.code,950))),[goLab(RLM,cell.sequence_number)])),
        div("under-note",el("p","This run includes "+data.trace.calls.filter(c=>c.phase==="rlm_subcall").length+" leaf calls. The code is displayed as archived text."),paper(4)));
};

editorialViews.datasets = host => {
    sheetTitle(host,"datasets","From source releases to a compact benchmark");
    const groups=["aoe","docred"].map(key=>{
        const subset=uniqueInstances.filter(r=>r.dataset===key);
        return [key.toUpperCase(),subset.filter(r=>r.split==="pilot").length,subset.filter(r=>r.split==="test").length,subset.length];
    });
    const aoe=uniqueInstances.filter(r=>r.dataset==="aoe"&&r.split==="test");
    const distribution=Object.entries(tasks).map(([id,title])=>{
        const items=aoe.filter(r=>r.task===id);
        return [title,...["short","medium","long"].map(bin=>items.filter(r=>r.stratum===bin).length)];
    });
    host.append(exhibitFigure(flowDiagram([["Releases","DocRED and AOE"],["Eligible","Language and sources"],["Group","Source isolation"],
        ["Sample","Seeded strata"],["Split","Pilot and test"]],2)),
        div("editorial-two",panelDO("Unique instances",number(uniqueInstances.length)+" benchmark inputs",
            table(["Dataset","Pilot","Test","Total"],groups)),
        panelDO("AOE test distribution","Length strata within task",table(["Task","Short","Medium","Long"],distribution))),
        div("qualification",el("strong","Extraction slots"),el("p",slotCount("pilot")+" pilot and "+slotCount("test")+" test across both regimes."),
            expand("Sampling details","appendix")));
};

function compactRows(gold,rows,limit=3) {
    const columns=gold.table_schema.columns.map(c=>c.name);
    const chosen=columns.length>5?columns.filter((_,i)=>i<4||i===columns.length-1):columns;
    return div("compact-table",table(chosen,rows.slice(0,limit).map(r=>chosen.map(c=>displayCell(r[c])))),
        rows.length>limit||columns.length>chosen.length?el("small","Excerpt · "+Math.min(rows.length,limit)+" of "+rows.length+" rows · "+chosen.length+" of "+columns.length+" columns"):null);
}
const displayCell = v => v==null?"—":typeof v==="object"?JSON.stringify(v):String(v);
const exampleCases=[["Citation Context",VCL],["Methodology Performance",TQ],["Medical",RLM]];
editorialViews["aoe-examples"]=async (host,version)=>{
    const choice=state.example ?? 1, [task,id]=exampleCases[choice];
    const archived=await value(id), gold=archived.instance.gold, first=archived.instance.documents[0];
    const query=gold.query;
    const md=first ? await value(first.sha256) : "";
    const snippets=(md??"").split("\n").filter(x=>x.trim().length>95 && !x.startsWith("#"));
    if(version!==rendered)return;
    sheetTitle(host,"aoe-examples","From an archive query to a structured table");
    host.append(segments("AOE example",exampleCases.map(([name],i)=>[i,name]),choice,i=>change({example:i},".segmented button.active")),
        div("editorial-two example-layout",
            panelDO(task,"Source and query",div("stack",el("p",cut(query,260),"query-quote"),
                el("strong",sourceName(first?.name)),el("p",cut(cleanSnippet(snippets[0]),260),"quiet-note")),
                first?[btn("Open archived source",()=>showRecordedBlock("Source document",first.sha256),"text-link")]:[]),
            panelDO("Original gold", "Target table",div("stack",el("p","Key columns · "+(gold.key_columns??[]).join(", ")),
                compactRows(gold,gold.answers)),[btn("Compare gold and output",()=>caseSheet(id),"text-link")])),
        div("under-note",el("p",rangeTitle(gallery.get(id).row)),paper(0)));
};
function sentenceView(gold, item, sentence) {
    const [hId,,tId]=item.triple;
    const marks=[...[[hId,"head"],[tId,"tail"]].flatMap(([id,part])=>
        (gold.vertexSet[id]??[]).filter(m=>m.sent_id===sentence).map(m=>({...m,part})))];
    return el("div",gold.sents[sentence].flatMap((word,i)=>{
        const m=marks.find(m=>m.pos[0]<=i && i<m.pos[1]);
        return [" ",m?h("mark",{class:m.part,title:m.part+" entity"},word):word];
    }),"source-sentence");
}
editorialViews["docred-example"]=async (host,version)=>{
    const archive=await value(DOC),gold=archive.instance.gold, relations=archive.case.detail.relations;
    const subset=relations.filter(r=>r.gold_evidence?.length);
    const chosen=Math.min(state.relationExample??0,subset.length-1);
    const item=subset[chosen];
    if(version!==rendered)return;
    sheetTitle(host,"docred-example","A directed triple points back to its evidence");
    const [head,id,tail]=item.triple;
    const entityName=i=>gold.vertexSet[i][0].name;
    host.append(div("slide-band",select("Gold relation",subset.map((r,i)=>[i,r.relation_name+" · "+r.triple[0]+" → "+r.triple[2]]),chosen,
        n=>change({relationExample:Number(n)},".slide-band select")),el("span",gold.title+" · "+archive.instance.instance_id,"band-annotation")),
        div("editorial-two doc-example",
            panelDO("Source document","Annotated evidence",div("stack",item.gold_evidence.map(i=>div("section-sentence",
                el("span","Sentence "+i,"small-caps"),sentenceView(gold,item,i))))),
            panelDO("Gold annotation","Directed relation",div("relation-flow",
                svg("0 0 580 112","Directed relation from entity "+head+" to entity "+tail,
                    line(77,59,500,59,"flow-connector"),path("M474 46l26 13-26 13","flow-connector"),
                    s("circle",{cx:55,cy:59,r:24,class:"graph-node"}),s("circle",{cx:526,cy:59,r:24,class:"graph-node"}),
                    txt(55,66,"#"+head,"chart-heading",{"text-anchor":"middle"}),
                    txt(526,66,"#"+tail,"chart-heading",{"text-anchor":"middle"}),
                    txt(290,35,item.relation_name+" ("+id+")","axis-label",{"text-anchor":"middle"})),
                el("div","#"+head+" · "+entityName(head),"entity-node"),
                el("div","#"+tail+" · "+entityName(tail),"entity-node")),
            [btn("Inspect the predicted triples",()=>caseSheet(DOC),"text-link")])),
        div("under-note",el("p","The graph uses original entity IDs. Highlighted spans are mentions from the archived annotation."),paper(1)));
};

editorialViews.setup=host=>{
    sheetTitle(host,"setup","Shared model, separate experimental conditions");
    host.append(div("setup-figure",
        div("setup-backbone",el("span","Extraction backbone","small-caps"),el("strong","GPT-6 Luna"),
            el("p","One repetition · sequential execution")),
        div("setup-arms",["baseline","relaxed"].map(regime=>div("setup-arm",
            el("h2",label(regime)),div("setup-count",el("strong",slotCount("pilot")/2),el("span","pilot slots")),
            div("setup-count",el("strong",slotCount("test")/2),el("span","test slots")))))),
        div("qualification",el("strong","Controlled resources"),
            el("p","Vector and Hybrid use text-embedding-3-small with cold caches per attempt. Gold remains in the evaluation stage."),
            expand("Configuration and provenance","appendix")));
};

editorialViews.limits=host=>{
    sheetTitle(host,"limits","Several limits changed in the follow-up");
    const views=["baseline","relaxed"].map(k=>research.campaigns[k+"/test"].conditions);
    const dimensions=[
        ["Generation output",c=>c.vcl.limits.max_output_tokens," tokens"],
        ["Embedding requests",c=>c.deepread_vector.limits.embeddings.max_api_attempts,""],
        ["Embedding budget",c=>c.deepread_vector.limits.embeddings.max_input_tokens," tokens"],
        ["MemAgent memory",c=>c.memagent.limits.memory_size," tokens"],
        ["RLM iterations",c=>c.rlm.limits.rlm.max_iterations,""],
        ["RLM cumulative input",c=>c.rlm.limits.max_total_input_tokens," tokens"]
    ];
    const completion=["aoe","docred"].map(key=>["baseline","relaxed"].map(regime=>{
        const entries=research.rows.filter(r=>r.dataset===key&&r.regime===regime&&r.split==="test");
        return [entries.filter(r=>r.execution==="success").length,entries.length];
    }));
    host.append(div("editorial-two limits-layout",div("limit-list",dimensions.map(([name,get,unit])=>
        div("limit-row",el("strong",name),el("span",number(get(views[0]))),el("i","→"),el("span",number(get(views[1]))+unit)))),
        panelDO("Structural completion","Baseline to relaxed",
            div("completion-list",completion.map((values,i)=>div("completion-row",
                el("span",["AOE","DocRED"][i]),el("strong",values.map(([a,b])=>percent(a/b)).join(" → ")),
                el("small",values.map(([a,b])=>a+" / "+b).join(" → "))))))),
        div("qualification",el("strong","Post-hoc intervention"),
            el("p","The follow-up combined changes. Its completion difference cannot be attributed to an individual limit."),expand("Resource analysis","efficiency")));
};

editorialViews.judge=async (host,version)=>{
    const archived=await value(TQ);
    const result=archived.judge[P3], normalized=archived.judge[protocols[1][0]];
    const cell=result.cells.find(x=>x.state==="equivalent"&&x.request_id&&x.gold!==x.prediction);
    const receipt=cell?await value(cell.request_id):null;
    const previous=cell?normalized.cells.find(r=>r.column===cell.column&&r.predicted_row_index===cell.predicted_row_index&&r.gold_row_index===cell.gold_row_index):null;
    if(version!==rendered)return;
    sheetTitle(host,"judge","Row identity and cell credit are separate decisions");
    host.append(exhibitFigure(flowDiagram([["Gold + prediction","Same saved table"],["Align rows","Compare identity"],["Compare cells","Exact or semantic"],
        ["Assign credit","Allow fractions"],["Aggregate","Micro and macro F1"]],3)),
        cell?div("three-exhibits",
            panelDO("Gold · "+cell.column,"Reference value",el("p",displayCell(cell.gold))),
            panelDO("Prediction · same cell","Extracted representation",el("p",cut(displayCell(cell.prediction),280))),
            panelDO("Exploratory judgment",label(cell.state),div("stack",
                el("p",previous ? "Normalized credit "+fmt(previous.units.informative/normalized.credit_scale)+" → Judge credit "+fmt(cell.units.informative/result.credit_scale)
                    : "Judge credit "+fmt(cell.units.informative/result.credit_scale)),
                el("p",cut(receipt?.decision?.explanation,155),"quiet-note")),
                [btn("Recorded judge receipt",()=>showRecordedBlock("Judge decision",cell.request_id),"text-link")])):el("p","Open the archived scoring detail for the case."),
        div("qualification",el("strong","Exploratory"),
            el("p","GPT-5.6 Luna compares with the gold. Coverage is incomplete and independent human calibration was not completed."),
            btn("Inspect aligned cells",()=>caseSheet(TQ),"text-link")));
};
editorialViews["docred-score"]=async (host,version)=>{
    const a=await value(DOC), entries=a.case.detail.relations;
    if(version!==rendered)return;
    sheetTitle(host,"docred-score","Relation identity and evidence have distinct scores");
    const c=a.case.score.relations, evidence=a.case.score.evidence_end_to_end;
    const triad=[["True positives",c.credit,"Predicted directed triple matches gold."],
        ["False positives",c.predicted-c.credit,"Predicted triple is absent from gold."],
        ["False negatives",c.gold-c.credit,"Gold triple is absent from the prediction."]];
    host.append(div("three-exhibits",triad.map(([name,n,note])=>panelDO("Solar Jetman",name,
        div("stack",el("strong",n,"exhibit-number"),el("p",note))))),
        div("evaluation-strip",tagged("Relation micro-F1",percent(c.f1,1)),
            tagged("Evidence micro-F1",percent(evidence.f1,1)),
            tagged("Evidence matches",evidence.credit+" / "+evidence.gold+" gold relation–sentence pairs")),
        div("qualification",el("strong","Single archived document"),el("p",entries.length+" distinct directed triples across gold and prediction."),
            btn("View the full comparison",()=>caseSheet(DOC),"text-link")));
};

function aoeChart(rows,key,mode) {
    const field=key==="rows"?"rows":"informative_cells_lower";
    const type=["precision","recall"].includes(mode)?mode:mode==="micro"?"micro":"macro";
    return Object.entries(method).map(([id,[text,color]])=>{
        const raw=rows.filter(r=>r.method===id);
        const values=raw.map(r=>r.scores[key==="det" ? P0:P3].metrics[field]);
        const out=researchMetrics.scoreCounts(values,field,type);
        return {id,text,color,score:out.value,n:out.n,planned:raw.length,success:raw.filter(r=>r.execution==="success").length};
    });
}
editorialViews.aoe=host=>{
    const mode=state.aoeMode??"macro", task=state.aoeTask??"all", variant=state.aoeVariant??"semantic";
    const pool=research.rows.filter(r=>r.dataset==="aoe"&&r.regime==="relaxed"&&r.split==="test"&&(task==="all"||r.task===task));
    const key=mode==="row"?"rows":variant, plot=aoeChart(pool,key,mode==="row"?"macro":mode);
    const displayMetric={macro:"Macro informative Cell F1",micro:"Micro informative Cell F1",precision:"Informative cell precision",
        recall:"Informative cell recall",row:"Macro Row F1"}[mode];
    sheetTitle(host,"aoe","Table extraction quality and coverage",
        variant==="det"&&mode!=="row"?"Relaxed test · deterministic Full-Schema protocol.":"Relaxed test · exploratory Row & Cell Judge.");
    const y0=95, step=62;
    const figure=svg("0 0 1570 505",displayMetric+" on a fixed zero to one hundred percent scale",
        txt(360,35,displayMetric,"chart-heading"),
        txt(1340,35,"SCORED","figure-caps",{"text-anchor":"end"}),
        txt(1515,35,"COMPLETED","figure-caps",{"text-anchor":"end"}),
        [0,.25,.5,.75,1].map(t=>s("g",{},line(360+820*t,63,360+820*t,438,"chart-grid"),
            txt(360+820*t,469,percent(t,0),"axis-label",{"text-anchor":"middle"}))),
        plot.map((r,i)=>{
            const y=y0+i*step, x=360+820*(r.score??0);
            return s("g",{},s("circle",{cx:26,cy:y,r:6,fill:r.color}),txt(48,y+7,r.text,"method-label"),
                r.score==null?null:rect(360,y-12,Math.max(1,x-360),23,"", {fill:r.color}),
                txt(x+13,y+7,percent(r.score),"method-score"),
                txt(1340,y+7,r.n+" / "+r.planned,"axis-label",{"text-anchor":"end"}),
                txt(1515,y+7,r.success+" / "+r.planned,"axis-label",{"text-anchor":"end"}));
        }));
    host.append(div("slide-band",
        segments("AOE metric",[["macro","Macro F1"],["micro","Micro F1"],["precision","Precision"],["recall","Recall"],["row","Row F1"]],mode,
            m=>change({aoeMode:m},".slide-band .segmented .active")),
        select("AOE task",[["all","All tasks"],...Object.entries(tasks)],task,v=>change({aoeTask:v},".slide-band select")),
        mode==="row"?el("span","Semantic row matching","quiet-note"):
            select("Evaluation protocol",[["semantic","Row & Cell Judge"],["det","Deterministic"]],variant,v=>change({aoeVariant:v}))),
        exhibitFigure(figure),
        div("qualification",el("strong",sum(plot.map(r=>r.n))+" / "+pool.length+" scored"),
            el("p","Coverage varies by method. Paired comparisons keep the analysis cohort fixed."),expand("Open AOE analysis","aoe"),
            btn("Protocol sensitivity →",()=>go("sensitivity"),"text-link")));
};

const caseLessons = {
    "759594a4":["Correct triples with missing relations","DocRED · completed prediction"],
    "2ea28442":["A completed table with incorrect cells","Medical · completed prediction"],
    "ee3f960f":["Search stops at the round limit","Citation Context · operational stop"],
    "f49898ec":["Valid output, pending semantic score","Methodology Performance · evaluation state"],
    "b91ee18c":["A bounded memory is rewritten","Citation Context · completed prediction"]
};
function caseClasses(state) {
    if(["equivalent","exact","correct_cell","numeric_equal"].includes(state))return "cell-correct";
    if(state==="partial")return "cell-partial";
    if(["contradictory","unrelated","wrong_textual_value"].includes(state))return "cell-wrong";
    return "cell-unresolved";
}
function scorePairs(result) {
    return (result?.groups??[]).flatMap(g=>g.bounds?.informative?.lower?.edges??[]);
}
async function cellDrawer(record, row, edge, field, cell) {
    const gold=record.instance.gold, prediction=record.case.attempts[0].prediction;
    const left=gold.answers[edge[0]]?.[field], right=prediction?.rows?.[edge[1]]?.[field];
    const request=cell?.request_id;
    const receipt=request?await value(request):null;
    const credit=cell?.units?.informative;
    const candidate=typeof left==="string"&&left.length>3 ? left : right;
    const source=div("stack");
    const dialog=openPanel(field,div("stack",el("p",row.instance),
        div("gold-grid",panelDO("Gold","Expected value",code(left)),panelDO("Prediction","Actual value",code(right))),
        el("p","Archived comparison · "+label(cell?.state ?? cell?.classification)+
            (credit==null?"":" · Informative credit "+fmt(credit/(record.judge[P3].credit_scale??100)))),
        receipt?.decision?.explanation?el("p",receipt.decision.explanation):null,
        request?btn("View archived judgment and assigned credit",()=>showRecordedBlock("Judge receipt",request),"text-link"):null,
        btn("Find source occurrences",async ()=>{
            const match=[];
            if(typeof candidate==="string")for(const d of record.instance.documents){
                const text=await value(d.sha256);
                const i=text?.toLowerCase().indexOf(candidate.toLowerCase())??-1;
                if(i>=0)match.push(btn(sourceName(d.name)+" · "+cleanSnippet(text.slice(Math.max(0,i-50),i+95)),
                    ()=>showRecordedBlock("Source document",d.sha256),"document-link"));
            }
            source.replaceChildren(...(match.length?match:[el("p","No literal occurrence was found in the embedded sources. This check is lexical.")]));
        },"text-link"),source));
    return dialog;
}
async function caseSheet(id) {
    const entry=gallery.get(id);
    if(!entry)return;
    const record=await value(id),row=entry.row,gold=record.instance.gold,pred=record.case.attempts[0].prediction;
    if(row.dataset==="docred"){
        researchDrawer("case",id);
        return;
    }
    const p3=record.judge?.[P3];
    const matches=scorePairs(p3);
    const goldSeen=new Set(matches.map(pair=>pair[0])), predSeen=new Set(matches.map(pair=>pair[1]));
    const cells=new Map((p3?.cells??[]).map(c=>[[c.gold_row_index,c.predicted_row_index,c.column].join("/"),c]));
    const columns=gold.table_schema.columns.map(c=>c.name);
    const data=div("alignment-scroll");
    const chooser=select("Compared column",columns.map(c=>[c,c]),columns.at(-1),renderRows);
    function renderRows(field) {
        const rows=matches.map(([g,p])=>{
            const cell=cells.get([g,p,field].join("/"));
            return ["Gold "+(g+1)+" ↔ Pred. "+(p+1),displayCell(gold.answers[g]?.[field]),displayCell(pred?.rows[p]?.[field]),
                btn(label(cell?.state??cell?.classification??"unresolved"),()=>cellDrawer(record,row,[g,p],field,cell),caseClasses(cell?.state))];
        });
        if(matches.length){
            gold.answers.forEach((g,i)=>{if(!goldSeen.has(i))rows.push(["Gold "+(i+1),displayCell(g[field]),"—",el("span","Missing row","cell-wrong")]);});
            (pred?.rows??[]).forEach((p,i)=>{if(!predSeen.has(i))rows.push(["Pred. "+(i+1),"—",displayCell(p[field]),el("span","Extra row","cell-wrong")]);});
        }
        data.replaceChildren(...(rows.length?[table(["Aligned rows","Gold · "+field,"Prediction · "+field,"Cell state"],rows)]:
            [el("p","No resolved row-alignment witness is archived for this protocol and run."),dataGrid(entry,gold,pred)]));
    }
    renderRows(columns.at(-1));
    openPanel("AOE gold and prediction",div("stack",el("p",rangeTitle(row)),el("p",gold.query,"query-quote"),
        el("p","Row & Cell Judge · "+label(p3?.status)+" · lower-bound witness"),chooser,data,
        pills([btn("Open sources",()=>openPanel("Source documents",contentDocuments(record)),"text-link"),
            btn("Full evaluation record",()=>{document.querySelector("dialog[open]")?.close();researchDrawer("case",id);},"text-link"),
            btn("Trace Laboratory →",()=>{document.querySelector("dialog[open]")?.close();lab(id,null);},"text-link")])));
}

editorialViews.gallery=async (host,version)=>{
    const ids=[RLM,DOC,caseId("ee3f960f")];
    const clips=await Promise.all(ids.map(async id=>[id,await value(id)]));
    if(version!==rendered)return;
    sheetTitle(host,"gallery","Where extraction errors occur","Archived cases show informational errors and operational stops.");
    host.append(div("curated-gallery",clips.map(([id,record])=>{
        const item=gallery.get(id),row=item.row,[headline,tag]=caseLessons[prefix(id)];
        const errorText=Object.entries(row.errors).sort((a,b)=>b[1]-a[1]).slice(0,3).map(([k,n])=>n+" "+label(k)).join(" · ");
        const evidence=row.dataset==="docred"?record.case.score.relations.credit+" / "+record.case.score.relations.gold+" gold relations recovered":
            row.valid?(record.case.attempts[0].prediction?.rows?.length ?? 0)+" predicted rows":label(row.status);
        const sample = row.dataset==="docred" ? record.case.detail.relations.find(r=>r.classification==="true_positive") : null;
        const preview = sample ? "Example · "+sample.head_mentions[0]+" → "+sample.relation_name+" → "+sample.tail_mentions[0] :
            row.valid ? "First predicted diagnosis · "+displayCell(record.case.attempts[0].prediction?.rows?.[0]?.Diagnosis) : null;
        return div("case-feature",el("div",tag,"small-caps"),el("h2",headline),el("p",method[row.method][0]+" · "+row.instance,"quiet-note"),
            el("strong",evidence,"case-result"),preview?el("p",cut(preview,134),"case-preview"):null,
            el("p",errorText||item.note),pills([
                btn("Gold & prediction ↗",()=>caseSheet(id),"text-link"),goLab(id,null)]));
    })),div("under-note",el("p",research.gallery.length+" archived runs · "+research.gallery_events+" events"),
        btn("Browse all cases",()=>openPanel("Curated case index",div("gallery-index",research.gallery.map(item=>{
            const row=item.row, headline=caseLessons[prefix(item.run)]?.[0]??item.note;
            return div("index-record",el("h3",headline),el("p",rangeTitle(row)+" · "+label(row.status)),
                pills([btn("Compare ↗",()=>{document.querySelector("dialog[open]")?.close();caseSheet(item.run);},"text-link"),
                    btn("Replay →",()=>{document.querySelector("dialog[open]")?.close();lab(item.run,null);},"text-link")]));
        }))),"text-link")));
};
function spendRows(dataset) {
    const pool=research.rows.filter(r=>r.dataset===dataset&&r.regime==="relaxed"&&r.split==="test");
    const protocol=dataset==="aoe"?P3:REL, metric=dataset==="aoe"?"informative_cells_lower":"relations";
    const q={dataset,regime:"relaxed",split:"test",protocol,metric,cohort:"common"};
    const matched=researchMetrics.pairedSelection(q,pool);
    return Object.entries(method).map(([id,[text,color]])=>{
        const a=pool.filter(x=>x.method===id), b=matched.filter(x=>x.method===id);
        const get=k=>sum(a.map(x=>x.resources[k]??0));
        const values=b.map(x=>x.resources.known).filter(x=>x!=null);
        const cost=values.length===b.length&&values.length?sum(values)/values.length:null;
        return {id,text,color,n:b.length,cost,latency:median(b.map(x=>x.resources.seconds)),
            quality:researchMetrics.scoreCounts(b.map(x=>x.scores[protocol].metrics[metric]),metric,dataset==="aoe"?"macro":"micro").value,
            known:get("known"),generation:get("generation"),index:get("index"),query:get("query"),retained:get("retained"),
            completion:a.length?a.filter(x=>x.execution==="success").length/a.length:null};
    });
}
function resourceScatter(rows, axis, title, xLabel, yKey="quality") {
    const plot=rows.filter(r=>r[axis]!=null&&r[yKey]!=null), xMax=Math.max(...plot.map(r=>r[axis]),0.00001);
    const yMax=yKey==="completion"?1:.50;
    return svg("0 0 710 385",title,[0,.25,.50,.75,1].map(t=>{
        const y=320-t*270;
        return s("g",{},line(84,y,674,y,"chart-grid"),txt(70,y+6,percent(t*yMax,0),"axis-label",{"text-anchor":"end"}),
            txt(84+t*560,345,axis==="latency"?fmt(t*xMax,0):"$"+fmt(t*xMax,3),"axis-label",{"text-anchor":"middle"}));
    }),plot.map(r=>{
        const x=84+r[axis]/xMax*560,y=320-r[yKey]/yMax*270;
        return s("circle",{cx:x,cy:y,r:9,fill:r.color,class:"method-point"},
            s("title",{},r.text+" · "+xLabel+" "+fmt(r[axis],4)+" · "+percent(r[yKey])));
    }),txt(84,25,title,"chart-heading"),txt(674,378,xLabel,"chart-caption",{"text-anchor":"end"}));
}
editorialViews.efficiency=host=>{
    const dataset=state.costDataset??"docred", mode=state.costPlot??"cost", rows=spendRows(dataset);
    const max=Math.max(...rows.map(r=>r.known));
    const axis=mode==="latency"?"latency":mode==="completion"?"known":"cost";
    const chart=svg("0 0 770 420","Known extraction cost per method by generation and embeddings",
        txt(213,32,"Known spend · all relaxed test runs","chart-heading"),
        rows.map((r,i)=>{
            let x=213;const y=65+i*52;
            const seg=[["generation",r.color],["index","#7bc4bb"],["query","#277a71"]].map(([key,color])=>{
                const w=r[key]/max*405, d=rect(x,y,w,20,"",{fill:color});x+=w;return d;
            });
            return s("g",{},txt(5,y+16,r.text,"method-label"),seg,txt(634,y+16,"$"+fmt(r.known,3),"method-score"));
        }),txt(213,403,"Generation in method color · indexing and queries in teal","chart-caption"));
    sheetTitle(host,"efficiency","The cost of recovering structured information",
        "Historical estimates for the relaxed test. Quality points use a common evaluable cohort.");
    host.append(div("slide-band",
        segments("Resource dataset",[["docred","DocRED"],["aoe","AOE"]],dataset,d=>change({costDataset:d},".slide-band .active")),
        segments("Resource comparison",[["cost","Quality vs cost"],["latency","Quality vs latency"],["completion","Completion vs cost"]],
            mode,m=>change({costPlot:m}))),
        div("editorial-two efficiency-charts",exhibitFigure(chart),
            exhibitFigure(resourceScatter(rows,axis,mode==="completion"?"Structural completion":
                dataset==="aoe"?"Informative Cell F1 · macro":"Relation F1 · micro",
                mode==="latency"?"Median attempt seconds":mode==="completion"?"Known spend · USD":"Mean known cost / matched run · USD",
                mode==="completion"?"completion":"quality"))),
        div("method-key",rows.map(r=>el("span",method[r.id][0],"family-name "+r.id))),
        div("qualification",el("strong",rows[0].n+" common cases per method"),
            el("p","Retained exposure in scope $"+fmt(sum(rows.map(r=>r.retained)),3)+" · separate AOE judge ledger $"+
                fmt(research.judge.usage.reconciled_estimate_usd,3)+" across both regimes and splits."),expand("Accounting details","efficiency")));
};
editorialViews.limitations=host=>{
    sheetTitle(host,"limitations","What the results can support");
    host.append(div("claim-rows",
        div("claim-row",el("strong","Observed"),el("p","Structural completion increased in the relaxed follow-up."),btn("Resource comparison",()=>go("limits"),"text-link")),
        div("claim-row",el("strong","Exploratory"),el("p","AOE score changes on the same saved predictions. Coverage and evaluator calibration limit interpretation."),btn("Paired scores",()=>go("sensitivity"),"text-link")),
        div("claim-row",el("strong","Unresolved"),el("p","One backbone and one repetition limit generalization. Seven relaxed test request deliveries remain unknown."),btn("Access the archive",()=>researchDrawer("appendix"),"text-link"))));
};
editorialViews.conclusion=host=>{
    sheetTitle(host,"conclusion","Follow the evidence from score to source",
        "The benchmark makes a method comparison inspectable at the level of the prediction, the source and the execution.");
    host.append(div("closing-grid",
        panelDO("1","Compare quality",el("p","Use a named protocol and a shared set of instances."),[btn("DocRED results",()=>go("docred"),"text-link")]),
        panelDO("2","Separate evaluation",el("p","Hold the predictions fixed to see what the rubric changes."),[btn("AOE sensitivity",()=>go("sensitivity"),"text-link")]),
        panelDO("3","Inspect execution",el("p","Read the original task and follow the trace to its recorded outcome."),[goLab(TQ,15)])),
        div("under-note",el("p","MiniBench · archived results and reproducible analysis"),expand("Scientific appendix","appendix")));
};
