const headings={dataset:"Dataset",split:"Split",task:"Task",sampling_group:"DocRED sampling group",configuration_id:"Method",
    provider:"Provider",model:"Backbone",experimental_regime:"Regime",protocol:"AOE protocol",length_stratum:"Length stratum",
    execution_state:"Execution status",evaluation_status:"Evaluation status",error_category:"Error category",repetition:"Repetition"};
const rows=data.observations||[];
const datasetItems=data.dataset?.instances||[];
const instanceIndex=new Map(datasetItems.map(item=>[item.key,item]));
const metricFor=(r,state)=>displayMetric(state,r.dataset);
const asCount=(n,d)=>integer(n)+" / "+integer(d);
const pageTitle=(text,subtitle)=>div(el("h1",{class:"title"},text),subtitle?p(subtitle,"lede"):null);
const metricLink=(r,text)=>link(text,"query-explorer",{dataset:r.dataset,model:r.model,provider:r.provider,
    experimental_regime:r.experimental_regime,repetition:r.repetition,configuration_id:r.configuration_id});

function filterBar(state) {
    const chosen=scoped(rows,state);
    const primary=["Dataset","Method","Backbone","Task","AOE protocol"];
    const widgets=Object.entries(headings).flatMap(([key,title])=>{
        const values=sortedUnique(key==="error_category"?rows.flatMap(r=>r.error_categories):
            rows.filter(r=>key!=="protocol"||r.dataset==="aoe").map(r=>r[key]));
        return values.length?[selector(title,values.map(v=>[v,key==="configuration_id"?methodName(v):
            key==="dataset"?datasetName(v):tasks[v]||label(v)]),state[key],v=>update(state,key,v),key==="protocol"?"Primary protocol":"All")]:[];
    });
    const main=widgets.filter(n=>primary.includes(n.firstChild.textContent));
    const other=widgets.filter(n=>!primary.includes(n.firstChild.textContent));
    return panel(null,el("div",{class:"controls"},main,link("Reset filters",state.view||"overview",{},false)),
        el("details",{},el("summary",{},"More filters"),el("div",{class:"controls"},other,
            input("Minimum source tokens",state.minimum_length,v=>update(state,"minimum_length",v),"number"),
            input("Maximum source tokens",state.maximum_length,v=>update(state,"maximum_length",v),"number"))),
        p(integer(new Set(chosen.map(r=>r.instance_key)).size)+" selected instances · "+integer(chosen.length)+" selected observations","label"));
}

function controls(state,dataset) {
    const keys=Object.keys(metricNames).filter(k=>dataset==="aoe"?/cells|rows/.test(k):/relations|evidence/.test(k));
    return el("div",{class:"controls"},selector("Metric",keys.map(k=>[k,metricNames[k]]),displayMetric(state,dataset),v=>update(state,"metric",v)),
        selector("Aggregation",[["macro","Macro F1"],["micro","Micro F1"]],state.mode||defaultMode(dataset),v=>update(state,"mode",v)),
        selector("Population",[["end","End-to-end"],["valid","Conditional valid"]],state.conditional||"end",v=>update(state,"conditional",v)),
        selector("Comparison",[["matched","Common scorable instances"],["available","Method-specific availability"]],state.population||"matched",v=>update(state,"population",v)));
}

function conditionScores(pop,state) {
    const metric=metricFor(pop[0],state), mode=state.mode||defaultMode(pop[0].dataset);
    const conditions=comparisonGroups(pop,true);
    const eligible=new Map([...conditions].map(([key,items])=>[key,items.filter(r=>instanceScore(r,metric)!==null&&
        (state.conditional!=="valid"||r.prediction_valid===true))]));
    const all=[...eligible.values()];
    const shared=new Set((all[0]||[]).map(r=>r.instance_key).filter(k=>all.every(set=>set.some(r=>r.instance_key===k))));
    return [...conditions].map(([key,items])=>{
        const subset=eligible.get(key).filter(r=>state.population==="available"||shared.has(r.instance_key));
        const score=aggregate(subset,metric), first=items[0];
        const interval=(data.statistics||[]).find(s=>s.metric===metric&&s.mode===mode&&!s.reference&&s.condition===key&&
            samePopulation(s.cohorts[0],subset.map(r=>r.run_id)));
        const times=items.map(r=>r.latency_seconds).filter(v=>v!=null);
        const costs=items.filter(r=>r.cost_complete&&r.cost_usd!=null&&!meta.synthetic).map(r=>Number(r.cost_usd));
        const average=ls=>ls.length?ls.reduce((a,b)=>a+b,0)/ls.length:null;
        return {first,subset,planned:items.length,available:eligible.get(key).length,score,value:score[mode],interval,
            secondary:aggregate(subset,first.dataset==="aoe"?"rows":"evidence_end_to_end")[mode],
            valid:items.filter(r=>r.prediction_valid===true).length,scored:items.filter(r=>r.evaluation_status==="scored").length,
            latency:average(times),cost:average(costs),latencyN:times.length,costN:costs.length};
    });
}

const qualityBars=(conditions,title)=>barChart(conditions.map(r=>({value:r.value,color:color(r.first.configuration_id),
    label:methodName(r.first.configuration_id),ci:r.interval?.interval,
    href:href("query-explorer",{dataset:r.first.dataset,configuration_id:r.first.configuration_id,model:r.first.model,
        provider:r.first.provider,experimental_regime:r.first.experimental_regime,repetition:r.first.repetition})})),title);

function showLeaderboard(state) {
    const selected=scoped(rows,state);
    return stack(pageTitle("Leaderboard","Matched quality comparisons within each experimental condition."),filterBar(state),
        [...comparisonGroups(selected)].map(([scope,pop])=>{
            const conditions=conditionScores(pop,state), metric=metricFor(pop[0],state);
            return panel(scope,controls(state,pop[0].dataset),table([
                ["Method",r=>metricLink(r.first,methodName(r.first.configuration_id)),r=>methodName(r.first.configuration_id)],
                [metricNames[metric],r=>number(r.value),r=>r.value],
                [pop[0].dataset==="aoe"?"Row F1":"Evidence F1",r=>number(r.secondary),r=>r.secondary],
                ["Micro precision",r=>number(r.score.precision),r=>r.score.precision],["Micro recall",r=>number(r.score.recall),r=>r.score.recall],
                ["Counts g / p / c",r=>[r.score.g,r.score.p,r.score.c].map(integer).join(" / ")],
                ["Comparable / available",r=>asCount(r.subset.length,r.available),r=>r.subset.length],
                ["Structural completion",r=>asCount(r.valid,r.planned),r=>r.valid],
                ["Evaluation coverage",r=>asCount(r.scored,r.planned),r=>r.scored],
                ["Mean cost (n)",r=>r.cost==null?"—":usd(r.cost)+" ("+r.costN+")",r=>r.cost],
                ["Mean wall s (n)",r=>r.latency==null?"—":number(r.latency)+" ("+r.latencyN+")",r=>r.latency]
            ],conditions,{sort:1}),qualityBars(conditions,metricNames[metric]));
        }),selected.length?null:empty());
}

function heatmap(population,state) {
    return [...comparisonGroups(population)].map(([scope,items])=>{
        const list=Object.keys(methods).filter(id=>items.some(r=>r.configuration_id===id));
        const metric=metricFor(items[0],state), choice=state.heat_sort||"avg";
        const samples=[...group(items,r=>r.instance_key)].map(([key,records])=>{
            const values=records.map(r=>instanceScore(r,metric)).filter(v=>v!==null);
            const avg=values.length?values.reduce((a,b)=>a+b,0)/values.length:null;
            const base=records.find(r=>r.configuration_id===meta.settings.baseline);
            const baseScore=base?instanceScore(base,metric):null;
            const instance=instanceIndex.get(key);
            return {key,instance,records,avg,variance:avg===null?null:values.reduce((s,v)=>s+(v-avg)**2,0)/values.length,
                paired:baseScore===null?null:Math.max(...values.map(v=>Math.abs(v-baseScore))),length:instance.estimated_tokens,
                complexity:instance.informative_cells??instance.gold_relations};
        });
        samples.sort((a,b)=>choice==="avg"?(a.avg??Infinity)-(b.avg??Infinity):(b[choice]??-1)-(a[choice]??-1));
        const columns=[["Instance",r=>meta.summary_only?r.instance.instance_id:link(r.instance.instance_id,"query-explorer",
            {instance:r.key}),r=>r.instance.instance_id],...list.map(id=>[methodName(id),r=>{
            const record=r.records.find(o=>o.configuration_id===id);
            if(!record) return badge("Outside plan");
            const v=instanceScore(record,metric);
            return div(el("div",{class:"heat heat-"+(v===null?0:Math.min(4,Math.floor(v*4+0.001)))},
                tableLink(record,v===null?label(record.evaluation_status==="scored"?"unavailable":record.evaluation_status):number(v))),
                status(record.execution_state),v===null?null:status(record.evaluation_status));
        },r=>{const found=r.records.find(x=>x.configuration_id===id);return found?instanceScore(found,metric):null;}])];
        return panel("Performance heatmap · "+scope,selector("Sort instances",[["avg","Lowest mean score first"],
            ["variance","Cross-method variance"],["paired","Largest VCL difference"],["length","Longest sources"],["complexity","Gold output complexity"]],
            choice,v=>update(state,"heat_sort",v)),table(columns,samples,{className:"matrix heatmap",search:true}));
    });
}

function plotByScope(records,state,get,caption,yGet=null,yCaption=null) {
    if(!records.length) return empty("No comparable observations with recorded values.");
    return [...comparisonGroups(records)].map(([scope,items])=>{
        const values=items.map(r=>({label:instanceIndex.get(r.instance_key)?.instance_id+" · "+methodName(r.configuration_id),
            color:color(r.configuration_id),x:get(r,instanceIndex.get(r.instance_key)),y:yGet?yGet(r):instanceScore(r,metricFor(r,state)),
            href:meta.summary_only?null:href("query-explorer",{instance:r.instance_key,run:r.run_id,tab:"comparison"})}));
        return div(p(scope,"label"),scatter(values,caption,yCaption||metricNames[metricFor(items[0],state)]));
    });
}

function showOverview(state) {
    const selected=scoped(rows,state), n=selected.length;
    const valid=selected.filter(r=>r.prediction_valid===true).length, scored=selected.filter(r=>r.evaluation_status==="scored").length;
    const total=(kind,field)=>selected.reduce((sum,r)=>sum+Number(r.resources?.[kind][field]||0),0);
    const cards=[["Planned runs",integer(n)],["Terminal runs",integer(selected.filter(r=>["success","failed"].includes(r.execution_state)).length)],
        ["Valid predictions",asCount(valid,n)],["Fully evaluated",asCount(scored,n)],
        ["Generation attempts",integer(total("generation","observed_attempts"))],["Embedding attempts",integer(total("embedding","observed_attempts"))],
        ["Unresolved intentions",integer(total("total","unresolved"))],["Retained reservations",usd(total("total","retained_usd"))]];
    const bars=["aoe","docred"].map(key=>panel(datasetName(key)+" performance",
        [...comparisonGroups(selected.filter(r=>r.dataset===key))].map(([scope,rs])=>div(p(scope,"label"),
            qualityBars(conditionScores(rs,state),metricNames[metricFor(rs[0],state)]))),selected.some(r=>r.dataset===key)?null:empty()));
    const reliability=[...group(selected,r=>r.execution_state)].map(([key,rs])=>({label:label(key),value:rs.length/n,
        href:href("query-explorer",{execution_state:key})}));
    return stack(pageTitle("Experiment overview","Comparative analysis of LLM-based document processing architectures."),
        filterBar(state),el("div",{class:"kpis"},cards.map(([name,value])=>el("div",{class:"panel kpi"},el("span",{class:"label"},name),el("strong",{},value)))),
        grid(bars),grid(panel("Execution states",barChart(reliability,"Execution state share")),
            panel("Quality versus estimated cost",plotByScope(selected.filter(r=>r.cost_complete&&r.cost_usd!=null&&!meta.synthetic),state,
                r=>Number(r.cost_usd),"Estimated extraction cost (USD)"),link("Inspect resource coverage","efficiency"))),...heatmap(selected,state));
}

function errorRows(state,selected) {
    const keys=new Set(selected.map(r=>r.run_id+"|"+r.protocol));
    return (data.errors||[]).filter(r=>keys.has(r.run_id+"|"+r.protocol)&&(!state.error_category||r.category===state.error_category));
}

function breakdownTables(selected,dataset) {
    const fields=dataset==="aoe"?[["columns","Scores by column"]]:[["relation_types","Scores by relation type"],["evidence_groups","Evidence by official support"]];
    const pieces=fields.map(([field,title])=>{
        const values=new Map();
        for(const row of selected) for(const [key,counts] of Object.entries(row.breakdowns?.[field]||{})){
            const id=[scopeName(row),row.configuration_hash,key].join("|");
            if(!values.has(id))values.set(id,{row,key,counts:[0,0,0]});
            const entry=values.get(id);
            entry.counts=entry.counts.map((v,i)=>v+counts[i]);
        }
        const entries=[...values.values()].map(v=>({...v,name:v.row.breakdowns?.relation_names?.[v.key]||label(v.key),score:scores(v.counts)}));
        return panel(title,table([["Scope",r=>scopeName(r.row)],["Method",r=>metricLink(r.row,methodName(r.row.configuration_id))],
            ["Group",r=>r.name],["Micro F1",r=>number(r.score.f1),r=>r.score.f1],["Precision",r=>number(r.score.precision)],
            ["Recall",r=>number(r.score.recall)],["Counts g / p / c",r=>r.counts.join(" / ")]],entries,{search:true}));
    });
    if(dataset==="aoe"){
        const sums=new Map();
        for(const row of selected) for(const [side,counts] of (row.breakdowns?.missing_categories||[]).entries())
            for(const [kind,count] of Object.entries(counts)){
                const key=[scopeName(row),row.configuration_hash,side,kind].join("|");
                if(!sums.has(key))sums.set(key,{row,side,kind,n:0});
                sums.get(key).n+=count;
            }
        pieces.push(panel("Missing-value categories",table([["Method",r=>metricLink(r.row,methodName(r.row.configuration_id))],
            ["Scope",r=>scopeName(r.row)],["Side",r=>r.side?"Prediction":"Gold"],["Category",r=>label(r.kind)],["Cells",r=>r.n]],
            [...sums.values()],{search:true})));
    }
    return pieces;
}

function showDataAnalysis(state,dataset) {
    const local={...state,dataset}, selected=scoped(rows,local).filter(r=>state.conditional!=="valid"||r.prediction_valid===true), metric=displayMetric(state,dataset);
    const key=dataset==="aoe"?"task":"sampling_group";
    const strata=[...group(selected,r=>[scopeName(r),r[key],r.configuration_hash].join("|"))].map(([,rs])=>({
        first:rs[0],scope:scopeName(rs[0]),category:rs[0][key],scores:aggregate(rs,metric),
        secondary:aggregate(rs,dataset==="aoe"?"rows":"evidence_end_to_end")}));
    const dims=dataset==="aoe"?[["estimated_tokens","Estimated source tokens"],["document_count","Source documents"],["gold_rows","Gold rows"],
        ["schema_width","Schema width"],["informative_cells","Informative gold cells"]]:[["estimated_tokens","Estimated source tokens"],
        ["sentences","Sentences"],["entities","Entity clusters"],["gold_relations","Annotated relation occurrences"]];
    const dimension=dims.find(v=>v[0]===state.dimension)||dims[0];
    const slices=[...group(errorRows(state,selected).filter(e=>e.column||e.relation_type),e=>[e.column||e.relation_type,e.category].join("|"))]
        .map(([,items])=>({key:items[0].column||items[0].relation_type,category:items[0].category,n:items.length}));
    return stack(pageTitle(datasetName(dataset)+" analysis"),filterBar(local),controls(state,dataset),
        panel("Task and sampling breakdown",table([["Scope",r=>r.scope],["Group",r=>tasks[r.category]||label(r.category)],
            ["Method",r=>metricLink(r.first,methodName(r.first.configuration_id))],["Macro F1",r=>number(r.scores.macro),r=>r.scores.macro],
            ["Micro F1",r=>number(r.scores.micro),r=>r.scores.micro],["Scored instances",r=>r.scores.n],
            [dataset==="aoe"?"Row F1":"Evidence F1",r=>number(r.secondary[defaultMode(dataset)])]],strata,{search:true})),
        panel("Quality and source complexity",selector("Horizontal axis",dims,dimension[0],v=>update(state,"dimension",v)),
            plotByScope(selected,state,(r,i)=>i?.[dimension[0]]??null,dimension[1])),
        panel("Precision versus recall",plotByScope(selected,state,r=>r.metrics[metric]?scores(r.metrics[metric]).recall:null,"Recall",
            r=>r.metrics[metric]?scores(r.metrics[metric]).precision:null,"Precision")),
        dataset==="aoe"?grid(panel("Row F1 versus cell F1",plotByScope(selected,state,r=>instanceScore(r,"rows"),"Row F1")),
            panel("Alignment sensitivity",plotByScope(selected,state,r=>r.alignment_sensitivity,"Upper minus lower F1"))):
            panel("Relation versus end-to-end evidence",plotByScope(selected,state,r=>instanceScore(r,"evidence_end_to_end"),"Evidence F1")),
        panel(dataset==="aoe"?"Observed errors by column":"Observed errors by relation type",table([["Column or relation type",r=>r.key],
            ["Error",r=>link(label(r.category),"error-explorer",{dataset,error_category:r.category})],["Count",r=>r.n]],slices,{sort:2,search:true})),
        ...breakdownTables(selected,dataset),...heatmap(selected,state));
}

function showDataset(state) {
    const selected=datasetItems.filter(r=>["dataset","split","task","length_stratum","sampling_group"].every(k=>!state[k]||r[k]===state[k]));
    const stats=[...group(selected,r=>[r.dataset,r.split].join("|"))].map(([,items])=>({
        dataset:items[0].dataset,split:items[0].split,n:items.length,groups:new Set(items.map(i=>i.source_component)).size,
        contents:items[0].dataset==="aoe"?new Set(items.flatMap(i=>i.source_hashes)).size:items.length}));
    return stack(pageTitle("Dataset","Pinned benchmark composition and source complexity."),filterBar(state),
        panel("Dataset coverage",table([["Dataset",r=>datasetName(r.dataset)],["Split",r=>r.split],["Instances",r=>r.n],
            ["Source components",r=>r.groups],["Distinct source contents",r=>r.contents]],stats),
            p("Length strata are relative to each AOE task. Absolute source tokens use the local dataset estimator.","label")),
        panel("Instances",table([["Instance",r=>r.instance_id],["Dataset",r=>datasetName(r.dataset)],["Task",r=>tasks[r.task]||r.task],
            ["Split",r=>r.split],["Source tokens",r=>integer(r.estimated_tokens),r=>r.estimated_tokens],
            ["Documents",r=>r.document_count],["Source group",r=>label(r.source_group)],["Length stratum",r=>label(r.length_stratum)],
            ["Rows",r=>r.gold_rows],["Columns",r=>r.schema_width],["Entities",r=>r.entities],["Relations",r=>r.gold_relations],
            ["Evidence counts",r=>r.evidence_counts?JSON.stringify(r.evidence_counts):"—"]],selected,{search:true})),
        panel("Sampling and revisions",paper("Dataset manifests and distributions",data.dataset?.metadata||{})));
}
