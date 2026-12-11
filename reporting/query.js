const displayValue = (value,present=true)=>!present?"—":value===null?"null":value===""?'""':typeof value==="object"?JSON.stringify(value):String(value);

function payloadLink(sha,text,parameters={}) {
    return sha ? link(text,"payload",{content:sha,...parameters}) : badge("Unavailable");
}

function attemptLink(item,attempt,text,params={}) {
    return link(text,"trace-explorer",{run:attempt.run_id,attempt:attempt.attempt_id,instance:item.key,...params});
}

function showPayload(state) {
    const artifact=data.content||(hashPattern.test(state.content)&&readBlock("content-"+state.content));
    if(!artifact) return stack(pageTitle("Recorded payload"),empty("This content is unavailable in the report."));
    const text=typeof artifact.value==="string"?artifact.value:JSON.stringify(artifact.value,null,2);
    const field=el("input",{type:"search","aria-label":"Search this payload",placeholder:"Search this payload",value:state.find||""});
    const result=el("span",{class:"muted",role:"status"}), body=el("pre",{class:"text",tabindex:0});
    function highlight(){
        const phrase=field.value.trim(),start=phrase?text.toLowerCase().indexOf(phrase.toLowerCase()):-1;
        if(start<0){
            body.textContent=text;
            result.textContent=phrase?"No exact text match":"";
        }else{
            const marker=el("mark",{},text.slice(start,start+phrase.length));
            body.replaceChildren(document.createTextNode(text.slice(0,start)),marker,document.createTextNode(text.slice(start+phrase.length)));
            result.textContent="First match at character "+integer(start);
            if(document.body.contains(marker)) marker.scrollIntoView({block:"center"});
        }
    }
    field.addEventListener("input",highlight);
    highlight();
    return stack(pageTitle(artifact.kind==="source"?"Original source":"Recorded payload"),
        el("div",{class:"crumb"},state.run&&state.attempt?link("Back to trace","trace-explorer",
            {run:state.run,attempt:state.attempt,event:state.event,instance:state.instance}):null,
            state.instance?link("Back to instance","query-explorer",{instance:state.instance,tab:"sources"}):null),
        panel(null,p("SHA-256 · "+artifact.sha256,"label"),
            p("Recorded data is rendered as text. Recognizable credentials are redacted in the report view.","label"),
            el("div",{class:"controls"},field,result),body));
}

function instanceList(state) {
    const selected=scoped(rows,state);
    return stack(pageTitle("Query explorer","Select an instance to compare the extraction methods."),filterBar(state),
        meta.summary_only?empty("Instance detail is omitted in summary-only mode."):panel("Instances",
            table([["Instance",i=>link(i.instance_id,"query-explorer",{instance:i.key})],["Dataset",i=>datasetName(i.dataset)],
                ["Task",i=>tasks[i.task]||i.task],["Estimated source tokens",i=>integer(i.estimated_tokens),i=>i.estimated_tokens],
                ["Sources",i=>i.document_count]],unique(selected.map(r=>r.instance_key)).map(k=>instanceIndex.get(k)),{search:true})));
}

function caseRows(detail,state) {
    const proposed=state.protocol||meta.settings.primary_aoe_protocol;
    const available=unique(detail.cases.map(v=>v.protocol));
    const protocol=detail.instance.dataset==="docred"?"docred-v1":available.includes(proposed)?proposed:available[0];
    const compatible=detail.cases.filter(c=>c.protocol===protocol && (!state.model||c.run.model===state.model) &&
        (!state.provider||c.run.provider===state.provider) && (!state.repetition||String(c.run.repetition)===state.repetition) &&
        (!state.experimental_regime||c.run.experimental_regime===state.experimental_regime));
    const first=compatible.find(c=>c.run.run_id===state.run)||compatible[0];
    return {protocol,cases:first?compatible.filter(c=>c.run.repetition===first.run.repetition&&c.run.model===first.run.model&&
        c.run.provider===first.run.provider&&c.run.experimental_regime===first.run.experimental_regime):[]};
}

function showQuery(state) {
    const detail=data.instance||(hashPattern.test(state.instance)&&readBlock("instance-"+state.instance));
    if(!detail) return instanceList(state);
    const item=detail.instance,key=item.key;
    const {protocol,cases}=caseRows(detail,state);
    const sem=detail.judge_cases && [judgeNormalized,judgeCell,judgeFull].includes(state.protocol);
    const tab=state.tab||(sem?"judge":"comparison");
    const tabs=["Overview","Sources","Gold","Predictions","Comparison",
        ...(detail.judge_cases?["Judge"]:[]),"Evaluation","Errors","Usage","Traces"];
    const list=unique((data.navigation||scoped(rows,state).map(r=>r.instance_key)));
    const index=list.indexOf(key), prev=index>0?list[index-1]:null, next=index>=0&&index+1<list.length?list[index+1]:null;
    const params={instance:key,protocol:item.dataset==="aoe"?(sem?state.protocol:protocol):null,model:state.model,
        provider:state.provider,repetition:state.repetition,run:state.run,attempt:state.attempt};
    const selected=cases.find(c=>c.run.run_id===state.run)||cases[0];
    const navigation=el("div",{class:"crumb"},link("Overview","overview"),"›",link(datasetName(item.dataset),"query-explorer",{dataset:item.dataset}),
        "›",item.instance_id,el("span",{class:"spacer"}),prev?link("Previous","query-explorer",{...params,instance:prev,run:null,tab}):null,
        next?link("Next","query-explorer",{...params,instance:next,run:null,tab}):null);
    const metric=displayMetric(state,item.dataset);
    const handlers={
        overview:()=>panel("Instance summary",barChart(cases.map(c=>({label:methodName(c.run.configuration_id),
            color:color(c.run.configuration_id),value:instanceScore(c.observation,metric),href:href("query-explorer",{...params,run:c.run.run_id,tab:"comparison"})})),metricNames[metric])),
        sources:()=>sourceView(item,detail,state),gold:()=>goldView(item,detail.vocabulary),
        predictions:()=>panel("Structured predictions and visible output",cases.map(c=>predictionView(item,c,state))),
        comparison:()=>comparisonView(item,cases,detail,state),evaluation:()=>panel("Evaluator records",
            cases.map(c=>paper(methodName(c.run.configuration_id),c.score||"Evaluation unavailable"))),
        errors:()=>errorView(item,cases,detail,state),usage:()=>usageView(item,cases,state),
        traces:()=>panel("Attempts and execution traces",cases.map(c=>attemptList(item,c,state))),
        judge:()=>judgeCaseView(item,detail,selected,state.protocol,state)
    };
    return stack(navigation,pageTitle(item.instance_id,(tasks[item.task]||item.task)+" · "+item.split),
        panel(null,p(item.gold.query||item.gold.title),p(integer(item.document_count)+" source documents · "+integer(item.estimated_tokens)+" estimated tokens · "+
            (item.dataset==="aoe"?integer(item.gold_rows)+" gold rows / "+integer(item.schema_width)+" columns":
                integer(item.entities)+" entities / "+integer(item.gold_relations)+" annotated relations"),"label"),
            item.dataset==="aoe"?badge(protocol):null,
            selected?p(selected.run.provider+" / "+selected.run.model+" · "+label(selected.run.experimental_regime)+" · repetition "+selected.run.repetition,"label"):null,
            el("nav",{class:"tabs","aria-label":"Instance views"},tabs.map(title=>el("a",{
                href:href("query-explorer",{...params,tab:slug(title)}),class:slug(title)===tab?"active":null},title)))),
        (handlers[tab]||handlers.comparison)());
}

function sourceView(item,detail,state) {
    if(item.dataset==="aoe") return panel("Original source documents",
        p("The release provides source references. Lexical highlights are post-hoc candidates.","label"),
        item.documents.map(doc=>div(p(doc.name),p(doc.sha256+" · "+integer(doc.estimated_tokens)+" estimated tokens","label"),
            payloadLink(doc.sha256,"Open and search source",{instance:item.key,find:state.find}))));
    const relation=detail.cases.flatMap(c=>c.detail.relations).find(r=>r.relation_id===state.relation);
    const official=new Set(relation?.gold_evidence||[]), predicted=new Set(relation?.predicted_evidence||[]);
    const query=(state.find||"").toLowerCase();
    return panel("Original source sentences",input("Search source sentences",state.find,v=>update(state,"find",v)),
        relation?div(badge("Official gold evidence","correct"),badge("Predicted evidence","extra")):null,
        el("ol",{class:"sentences",start:0},item.gold.sents.map((words,i)=>{
            const text=words.join(" ");
            if(query&&!text.toLowerCase().includes(query)&&!official.has(i)&&!predicted.has(i))return null;
            return el("li",{value:i,id:"sentence-"+i,class:(official.has(i)?"official ":"")+(predicted.has(i)?"predicted":"")},
                text,official.has(i)?badge("Gold","correct"):null,predicted.has(i)?badge("Predicted","extra"):null);
        })));
}

function displayTable(columns,records) {
    return table(columns.map(name=>[name,r=>displayValue(r[name],Object.hasOwn(r,name)),r=>r[name]]),records,{search:true});
}

function goldView(item,vocab) {
    const record=item.gold;
    const content=item.dataset==="aoe"?displayTable(record.table_schema.columns.map(c=>c.name),record.answers):
        table([["Head",r=>record.vertexSet[r.h][0].name+" ["+r.h+"]"],["Relation",r=>(vocab?.[r.r]||r.r)+" · "+r.r],
            ["Tail",r=>record.vertexSet[r.t][0].name+" ["+r.t+"]"],["Official sentence indices",r=>r.evidence.join(", ")]],record.labels,{search:true});
    return panel("Original gold",content,paper("Raw gold annotations",item.dataset==="aoe"?record.answers:record.labels),
        item.dataset==="aoe"?paper("Source references and schema",{schema:record.table_schema,key_columns:record.key_columns,
            ref_doc:record.ref_doc,evidence:record.evidence,evidence_annotations:record.evidence_annotations}):null);
}

function chosenAttempt(c,state) {
    return c.attempts.find(a=>a.attempt_id===state.attempt && (!state.run||state.run===c.run.run_id))||c.attempts[0];
}

function predictionView(item,c,state) {
    const a=chosenAttempt(c,state), prediction=a?.prediction;
    return paper(methodName(c.run.configuration_id)+" · "+label(a?.native_status||c.observation.execution_state),()=>div(
        a?attemptSelector(item,c,a,state):null,
        prediction?item.dataset==="aoe"?displayTable(item.gold.table_schema.columns.map(col=>col.name),prediction.rows):
            table([["Head",r=>r.h],["Relation",r=>r.r],["Tail",r=>r.t],["Sentence indices",r=>r.evidence.join(", ")]],prediction.relations):empty("No valid structured prediction."),
        prediction?paper("Structured prediction JSON",prediction):null,a?.error?paper("Recorded failure",a.error):null,
        a?payloadLink(a.prediction_ref,"Open raw prediction envelope and visible response",{instance:item.key}):null));
}

function attemptSelector(item,c,a,state) {
    if(c.attempts.length<2)return p("Attempt "+a.attempt_id+" · primary","label");
    return selector("Attempt (later attempts are diagnostic)",c.attempts.map(x=>[x.attempt_id,x.attempt_id+" · "+label(x.execution_state)]),
        a.attempt_id,v=>{location.hash=stateString({...state,view:"query-explorer",instance:item.key,run:c.run.run_id,attempt:v});});
}

function attemptList(item,c,state) {
    return div(el("h3",{},methodName(c.run.configuration_id)),status(c.observation.execution_state),...c.attempts.map(a=>p(
        attemptLink(item,a,a.attempt_id+(a.number===1?" · primary":" · diagnostic")+" · "+a.event_count+" events",{return_tab:"traces"}))));
}

function usageView(item,cases,state) {
    return panel("Attempt usage",cases.map(c=>{
        const a=chosenAttempt(c,state);
        return paper(methodName(c.run.configuration_id),()=>div(a?attemptSelector(item,c,a,state):null,
            a?div(p("Recorded instance wall time · "+number(a.latency_seconds)+" s"),
                attemptLink(item,a,"Open request ledger",{trace_view:"calls"}),paper("Known subtotals and coverage",a.resources)):empty("This run has no recorded attempt.")));
    }));
}

function comparisonView(item,cases,detail,state) {
    const c=cases.find(r=>r.run.run_id===state.run)||cases[0];
    const error=c?.errors.find(e=>e.error_id===state.error);
    const selected=state.cell||state.relation||(typeof error?.reference==="string"?error.reference:error?.relation_id);
    const view=item.dataset==="aoe"?aoeMatrix(item,cases,state):relationMatrix(item,cases,detail,state);
    const inspector=c?inspect(item,c,detail,state,selected,error):null;
    return stack(view,inspector);
}

function aoeMatrix(item,cases,state) {
    const witness=state.witness||"informative_lower";
    const options=[["informative_lower","Informative · conservative"],["informative_upper","Informative · optimistic"],
        ["fixed_lower","Fixed slot · conservative"],["fixed_upper","Fixed slot · optimistic"]];
    const columns=item.gold.table_schema.columns.map(c=>c.name).filter(k=>!item.gold.key_columns.includes(k));
    const dataByCase=new Map();
    for(const c of cases){
        const selected=new Set(c.detail.witnesses?.[witness]?.cells||[]);
        dataByCase.set(c,new Map(c.detail.cells.filter(r=>selected.has(r.cell_id)&&r.gold_row_index!==null)
            .map(r=>[r.gold_row_index+"|"+r.column,r])));
    }
    const records=item.gold.answers.flatMap((row,index)=>columns.map(column=>({
        index,column,identity:item.gold.key_columns.map(k=>displayValue(row[k])).join(" / "),value:row[column]})));
    const only=state.only==="errors";
    const visible=only?records.filter(r=>cases.some(c=>{
        const cell=dataByCase.get(c).get(r.index+"|"+r.column);
        return cell && !["correct_cell","equivalent","numeric_equal","exact_numeric_literal","correct_missing"].includes(cell.classification);
    })):records;
    const summary=table([["Method",c=>methodName(c.run.configuration_id)],["Row F1",c=>metricValue(c.observation,"rows")],
        ["Informative lower",c=>metricValue(c.observation,"informative_cells_lower")],["Informative upper",c=>metricValue(c.observation,"informative_cells_upper")],
        ["Alignment gap",c=>number(c.observation.alignment_sensitivity)],["Groups",c=>c.score?.ambiguous_groups??"—"]],
        cases);
    const matrix=[["Gold occurrence",r=>r.identity+" [row "+r.index+"]"],["Column",r=>r.column],
        ["Gold value",r=>displayValue(r.value)],...cases.map(c=>[methodName(c.run.configuration_id),r=>{
            const x=dataByCase.get(c).get(r.index+"|"+r.column), available=c.detail.witnesses?.[witness];
            if(!x){
                const unmatched=available?.unmatched.find(g=>g.gold.includes(r.index));
                if(!unmatched)return status(available?.status==="exact"?"unavailable":available?.status);
                const e=c.errors.find(e=>e.unit==="row"&&e.reference[0]===unmatched.group_id&&e.reference[2]===r.index);
                return e?link(badge("Unassigned occurrence","ambiguous"),"query-explorer",
                    {instance:item.key,tab:"comparison",witness,run:c.run.run_id,error:e.error_id}):badge("Unassigned occurrence","ambiguous");
            }
            return link([displayValue(x.predicted_value,x.prediction_present),status(x.classification)],"query-explorer",
                {instance:item.key,tab:"comparison",witness,run:c.run.run_id,cell:x.cell_id,only:state.only});
        },r=>dataByCase.get(c).get(r.index+"|"+r.column)?.classification])];
    return panel("Gold versus prediction",el("div",{class:"controls"},selector("Alignment witness",options,witness,v=>update(state,"witness",v)),
        selector("Rows displayed",[["all","All comparisons"],["errors","Errors only"]],state.only||"all",v=>update(state,"only",v))),
        summary,table(matrix,visible,{className:"matrix",search:true}),paper("Alignment groups, alternatives and unassigned rows",()=>div(cases.map(c=>{
            const unmatched=c.detail.witnesses?.[witness]?.unmatched||[];
            const groups=c.detail.groups.filter(g=>g.status==="ambiguous");
            return div(el("h3",{},methodName(c.run.configuration_id)),unmatched.length?table([
                ["Disposition",r=>status(r.status)],["Gold rows",r=>r.gold.join(", ")],["Predicted rows",r=>r.predicted.join(", ")]],unmatched):null,
                groups.length?groups.map(g=>paper("Ambiguous group · "+g.cardinality+" matched occurrences",()=>div(
                    p("Each edge is an admissible alternative. Error totals use the selected witness.","label"),
                    paper("Raw keys and objective witnesses",g),table([["Gold row",e=>e.gold_row_index],["Predicted row",e=>e.predicted_row_index],
                        ["Informative units",e=>e.informative_units],["Fixed units",e=>e.fixed_units],
                        ["Cell details",e=>e.cell_ids.map(id=>link("Inspect "+(c.detail.cells.find(x=>x.cell_id===id)?.column||"cell"),"query-explorer",
                            {instance:item.key,tab:"comparison",run:c.run.run_id,cell:id,witness}))]],g.edges)))):null);
        }))));
}

function relationMatrix(item,cases,detail,state) {
    const byCase=cases.map(c=>new Map(c.detail.relations.map(r=>[r.triple.join("|"),r])));
    const keys=unique(byCase.flatMap(map=>[...map.keys()]));
    const all=keys.map(k=>({key:k,row:byCase.map(map=>map.get(k)).find(Boolean)}));
    const visible=state.only==="errors"?all.filter(x=>byCase.some(m=>{
        const r=m.get(x.key);
        return r && (r.classification!=="true_positive"||r.evidence.f1!==null&&r.evidence.f1!==1);
    })):all;
    return panel("Directed relation comparison",selector("Relations displayed",[["all","All relations"],["errors","Errors only"]],
        state.only||"all",v=>update(state,"only",v)),table([
        ["Head",x=>x.row.head_mentions[0]+" ["+x.row.triple[0]+"]"],["Relation",x=>x.row.relation_name+" · "+x.row.triple[1]],
        ["Tail",x=>x.row.tail_mentions[0]+" ["+x.row.triple[2]+"]"],["Gold evidence",x=>x.row.gold_evidence.join(", ")],
        ...cases.map((c,i)=>[methodName(c.run.configuration_id),x=>{
            const r=byCase[i].get(x.key);
            return r?link([status(r.classification), el("span",{},"Evidence "+number(r.evidence.f1))],"query-explorer",
                {instance:item.key,tab:"comparison",run:c.run.run_id,relation:r.relation_id,only:state.only}):badge(c.score?"Not predicted":"Not evaluated");
        }])],visible,{className:"matrix",search:true}));
}

function inspect(item,c,detail,state,selected,error) {
    const cell=c.detail.cells.find(x=>x.cell_id===selected), relation=c.detail.relations.find(x=>x.relation_id===selected);
    if(!cell&&!relation&&!error)return null;
    const a=c.attempts[0];
    const observations=detail.diagnostics.filter(o=>o.run_id===c.run.run_id&&o.protocol===c.protocol&&o.items.includes(selected));
    const sources=observations.filter(o=>o.kind==="candidate_source"), events=observations.filter(o=>o.kind==="observable_text");
    let primary=null;
    if(cell){
        const g=c.detail.groups.find(row=>row.group_id===cell.group_id);
        const unit=state.witness?.startsWith("fixed")?"fixed_units":"informative_units";
        primary=div(status(cell.classification),g?.status==="ambiguous"?badge("Ambiguous identity","ambiguous"):null,
            p(cell.column+" · comparison rule "+label(cell.method)+" · credit "+number(cell[unit]==null?null:cell[unit]/2)),
            grid(div(el("h3",{},"Gold"),textBlock(displayValue(cell.gold_value,cell.gold_present))),
                 div(el("h3",{},"Prediction"),textBlock(displayValue(cell.predicted_value,cell.prediction_present)))),
            p(cell.explanation),paper("Normalized values and missing categories",{gold:cell.normalized_gold,
                predicted:cell.normalized_prediction,gold_missing_kind:cell.gold_missing_kind,predicted_missing_kind:cell.predicted_missing_kind}),
            cell.judge_id?paper("Recorded judge verdict",c.detail.judges[cell.judge_id]||"Unavailable"):null);
    }else if(relation){
        primary=div(status(relation.classification),p(relation.head_mentions.join(" / ")+" ["+relation.triple[0]+"] → "+
            relation.relation_name+" → "+relation.tail_mentions.join(" / ")+" ["+relation.triple[2]+"]"),
            p("Evidence F1 · "+number(relation.evidence.f1)),paper("Gold and predicted occurrences",{
                gold:relation.gold_occurrences,predicted:relation.predicted_occurrences,duplicates:relation.duplicate_predictions}),
            link("Inspect official and predicted evidence","query-explorer",{instance:item.key,tab:"sources",relation:relation.relation_id}));
    }else{
        const row=error.unit==="row"?error.reference:null;
        const values=row&&row[1]==="gold"?item.gold.answers[row[2]]:row?a?.prediction?.rows?.[row[2]]:null;
        primary=div(status(error.category),values?paper(row[1]==="gold"?"Unassigned gold row":"Unassigned prediction row",values,true):null,
            paper("Error reference",error));
    }
    const rawTerm=cell&&cell.gold_present?displayValue(cell.gold_value):null;
    return el("section",{class:"panel inspector",id:"inspector"},el("h2",{},cell?"Cell inspector":relation?"Relation inspector":"Error inspector"),
        p(methodName(c.run.configuration_id),"label"),primary,
        item.dataset==="aoe"?p(link("Search source documents","query-explorer",{instance:item.key,tab:"sources",find:rawTerm})):null,
        sources.length?paper("Candidate source matches",()=>div(sources.map(o=>div(
            payloadLink(o.reference,o.field+" · "+o.confidence,{instance:item.key,find:rawTerm}),p(o.excerpt,"label"))))):null,
        a?div(p(attemptLink(item,a,"Open recorded execution trace")),
            events.length?paper("Lexical matches in observable operations",()=>div(events.map(o=>div(
                attemptLink(item,a,o.field+" · "+o.confidence,{event:o.reference}),p(o.excerpt,"label"))))):null):null,
        p("Lexical matches suggest places to inspect. Candidate process explanations require human verification.","label"));
}

function errorView(item,cases,detail,state) {
    const errors=cases.flatMap(c=>c.errors.map(e=>({c,e})));
    const chosen=cases.find(c=>c.errors.some(e=>e.error_id===state.error));
    return stack(panel("Observed errors",table([["Method",r=>methodName(r.c.run.configuration_id)],["Error",r=>link(label(r.e.category),
        "query-explorer",{instance:item.key,tab:"comparison",run:r.c.run.run_id,error:r.e.error_id})],
        ["Unit",r=>label(r.e.unit)],["Column or type",r=>r.e.column||r.e.relation_type||"—"]],errors,{search:true})),
        chosen?inspect(item,chosen,detail,state,null,chosen.errors.find(e=>e.error_id===state.error)):null);
}
