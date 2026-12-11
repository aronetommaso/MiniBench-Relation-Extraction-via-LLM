function efficiencyValue(row,field) {
    const ledger=row.resources?.total;
    if(field==="input_tokens"||field==="output_tokens") return ledger?.usage[field]?.complete?ledger.usage[field].subtotal:null;
    if(field==="embedding_tokens") return row.resources?.embedding.usage.input_tokens.complete?row.resources.embedding.usage.input_tokens.subtotal:null;
    if(field==="generation_calls") return row.resources?.generation.logical_calls??null;
    if(field==="cost") return !meta.synthetic&&row.cost_complete&&row.cost_usd!=null?Number(row.cost_usd):null;
    return row.latency_seconds;
}

function frontiers(selected,state,field) {
    return [...comparisonGroups(selected)].map(([scope,records])=>{
        const byCondition=[...comparisonGroups(records,true).values()];
        const available=byCondition.map(rs=>rs.filter(r=>efficiencyValue(r,field)!==null&&instanceScore(r,metricFor(r,state))!==null));
        const common=new Set((available[0]||[]).map(r=>r.instance_key).filter(key=>available.every(rs=>rs.some(r=>r.instance_key===key))));
        const points=common.size?available.map(rs=>{
            const sample=rs.filter(r=>common.has(r.instance_key)), first=sample[0];
            return {row:first,cost:sample.reduce((s,r)=>s+efficiencyValue(r,field),0)/sample.length,
                quality:aggregate(sample,metricFor(first,state))[state.mode||defaultMode(first.dataset)],n:sample.length};
        }):[];
        for(const a of points) a.frontier=!points.some(b=>b.cost<=a.cost&&b.quality>=a.quality&&(b.cost<a.cost||b.quality>a.quality));
        return panel("Pareto frontier · "+scope,points.length>1?div(scatter(points.map(r=>({x:r.cost,y:r.quality,
            label:methodName(r.row.configuration_id)+(r.frontier?" (frontier)":" (dominated)"),color:color(r.row.configuration_id),
            href:href("query-explorer",{dataset:r.row.dataset,configuration_id:r.row.configuration_id,model:r.row.model})})),
            "Mean resource","Quality"),p("Quality and resource means use the same common instances with both values.","label"),table([
            ["Method",r=>metricLink(r.row,methodName(r.row.configuration_id))],["Mean resource",r=>number(r.cost,5),r=>r.cost],
            ["Quality",r=>number(r.quality),r=>r.quality],["Matched instances",r=>r.n],
            ["Pareto status",r=>r.frontier?badge("Frontier","correct"):badge("Dominated")]],points)):
            empty("A common cohort with complete resource values for at least two conditions is required."));
    });
}

function showEfficiency(state) {
    const selected=scoped(rows,state);
    const fields=[["cost","Estimated extraction cost (USD)"],["latency","Observed instance wall time (s)"],
        ["input_tokens","Reported generation and embedding input tokens"],["output_tokens","Reported output tokens"],
        ["embedding_tokens","Reported embedding input tokens"],["generation_calls","Logical generation calls"]];
    const field=fields.find(r=>r[0]===state.resource)||fields[1];
    const distributions=[...group(selected,r=>[scopeName(r),r.configuration_hash].join("|"))].map(([,ls])=>{
        const values=ls.map(r=>efficiencyValue(r,field[0])).filter(v=>v!==null).sort((a,b)=>a-b);
        const point=q=>{
            if(!values.length)return null;
            const i=q*(values.length-1),lo=Math.floor(i),hi=Math.ceil(i);
            return values[lo]+(values[hi]-values[lo])*(i-lo);
        };
        return {first:ls[0],n:values.length,planned:ls.length,low:point(.25),median:point(.5),high:point(.75),p90:point(.9)};
    });
    return stack(pageTitle("Efficiency","Quality and resource use on identified observation cohorts."),filterBar(state),
        panel("Quality and resources",selector("Resource",fields,field[0],v=>update(state,"resource",v)),
            meta.synthetic?p("Simulation latencies and logical calls describe the harness. Provider cost comparisons are unavailable.","warning"):null,
            plotByScope(selected,state,r=>efficiencyValue(r,field[0]),field[1])),
        ...frontiers(selected,state,field[0]),panel("Resource distributions",table([
            ["Condition",r=>scopeName(r.first)],["Method",r=>metricLink(r.first,methodName(r.first.configuration_id))],
            ["Recorded / planned",r=>asCount(r.n,r.planned),r=>r.n],["Q1",r=>number(r.low,5),r=>r.low],
            ["Median",r=>number(r.median,5),r=>r.median],["Q3",r=>number(r.high,5),r=>r.high],
            ["P90",r=>number(r.p90,5),r=>r.p90]],distributions)),
        meta.aoe_judge?judgeLedger():null,
        panel("Resource observations",table([
            ["Instance",r=>tableLink(r,instanceIndex.get(r.instance_key).instance_id,"usage")],["Method",r=>methodName(r.configuration_id)],
            ["Generation calls",r=>r.resources?.generation.logical_calls],["Embedding calls",r=>r.resources?.embedding.logical_calls],
            ["Input known / eligible",r=>{const u=r.resources?.total.usage.input_tokens;return u?asCount(u.recorded,u.eligible):"—";}],
            ["Observed latency (s)",r=>number(r.latency_seconds),r=>r.latency_seconds],["Known cost subtotal",r=>usd(r.cost_usd),r=>r.cost_usd==null?null:Number(r.cost_usd)],
            ["Complete cost",r=>r.resources?(r.cost_complete?"Complete":"Incomplete"):"Unavailable"]],selected,{search:true})));
}

function showStatistics(state) {
    const selected=scoped(rows,state), baseline=state.reference||meta.settings.baseline, comparisons=[];
    for(const [scope,population] of comparisonGroups(selected)){
        const metric=metricFor(population[0],state), mode=state.mode||defaultMode(population[0].dataset);
        const conditions=comparisonGroups(population,true);
        const ref=[...conditions.values()].find(rs=>rs[0].configuration_id===baseline);
        if(!ref) continue;
        const eligible=r=>instanceScore(r,metric)!==null&&(state.conditional!=="valid"||r.prediction_valid===true);
        const base=new Map(ref.filter(eligible).map(r=>[r.instance_key,r]));
        for(const [condition,rs] of conditions){
            if(rs===ref) continue;
            const left=rs.filter(r=>base.has(r.instance_key)&&eligible(r)),right=left.map(r=>base.get(r.instance_key));
            if(!left.length) continue;
            const pre=(data.statistics||[]).find(s=>s.condition===condition&&s.reference===ref[0].configuration_hash&&s.metric===metric&&
                s.mode===mode&&samePopulation(s.cohorts[0],left.map(r=>r.run_id))&&samePopulation(s.cohorts[1],right.map(r=>r.run_id)));
            const diffs=left.map((r,i)=>instanceScore(r,metric)-instanceScore(right[i],metric));
            const wins=diffs.filter(d=>d>1e-12).length,losses=diffs.filter(d=>d< -1e-12).length;
            comparisons.push({scope,label:methodName(rs[0].configuration_id),color:color(rs[0].configuration_id),
                href:href("query-explorer",{dataset:rs[0].dataset,configuration_id:rs[0].configuration_id,model:rs[0].model}),
                point:aggregate(left,metric)[mode]-aggregate(right,metric)[mode],matched:left.length,excluded:[rs.length-left.length,ref.length-left.length],
                independent:pre?.groups,interval:pre?.interval,intervalStatus:pre?.interval_status||"custom cohort",
                wtl:[wins,diffs.length-wins-losses,losses]});
        }
    }
    const notes="Cluster bootstrap · "+integer(meta.settings.bootstrap_repetitions)+" replicates · seed "+meta.settings.bootstrap_seed+
        " · "+number(meta.settings.confidence_level*100,0)+"% interval · at least "+meta.settings.minimum_independent_groups+" independent groups.";
    const charts=[...group(comparisons,r=>r.scope)].map(([scope,rs])=>panel(scope,forest(rs),table([
        ["Method",r=>r.label],["Difference",r=>number(r.point),r=>r.point],["Interval",r=>r.interval?r.interval.map(v=>number(v)).join(" to "):"—"],
        ["Interval status",r=>label(r.intervalStatus)],["Matched",r=>r.matched],["Excluded (method / reference)",r=>r.excluded.join(" / ")],
        ["Groups",r=>r.independent??"—"],["Wins / ties / losses",r=>r.wtl.join(" / ")]],rs)));
    const descriptive=[...group(selected,r=>[scopeName(r),r.configuration_hash].join("|"))].map(([,rs])=>{
        const first=rs[0],metric=metricFor(first,state);
        const vals=rs.map(r=>instanceScore(r,metric)).filter(v=>v!==null).sort((a,b)=>a-b);
        const mean=vals.length?vals.reduce((a,b)=>a+b,0)/vals.length:null;
        const quantile=q=>{
            if(!vals.length)return null;
            const index=q*(vals.length-1),lo=Math.floor(index),hi=Math.ceil(index);
            return vals[lo]+(index-lo)*(vals[hi]-vals[lo]);
        };
        return {first,mean,median:quantile(.5),sd:vals.length>1?Math.sqrt(vals.reduce((s,v)=>s+(v-mean)**2,0)/(vals.length-1)):null,
            iqr:vals.length?quantile(.75)-quantile(.25):null,n:vals.length};
    });
    return stack(pageTitle("Statistical analysis","Paired method differences, source dependence, and descriptive distributions."),
        filterBar(state),panel("Reference and inference",selector("Reference method",Object.keys(methods).map(k=>[k,methodName(k)]),baseline,
            v=>update(state,"reference",v)),p(notes),p("Arbitrary filtered cohorts require a matching Python precomputation for intervals.","label")),
        charts.length?charts:empty("No paired comparison matches the filters."),panel("Filtered distributions",
            table([["Scope",r=>scopeName(r.first)],["Method",r=>methodName(r.first.configuration_id)],["Mean",r=>number(r.mean)],
                ["Median",r=>number(r.median)],["Sample SD",r=>number(r.sd)],["IQR",r=>number(r.iqr)],["Scorable",r=>r.n]],descriptive,{search:true})));
}

function showErrors(state) {
    const selected=scoped(rows,state), errors=errorRows(state,selected);
    const records=new Map(selected.map(r=>[r.run_id+"|"+r.protocol,r]));
    const counts=[...group(errors,e=>e.unit+"|"+e.category)].map(([,rs])=>({unit:rs[0].unit,category:rs[0].category,n:rs.length}));
    return stack(pageTitle("Error explorer","Observed errors and operational outcomes, with separate units."),
        filterBar(state),panel("Observed distributions",table([["Unit",r=>label(r.unit)],["Category",r=>link(label(r.category),"error-explorer",{error_category:r.category})],
            ["Count",r=>r.n]],counts,{sort:2})),
        panel("Case collections",(data.collections||[]).map(c=>{
            const runs=c.runs.map(id=>selected.find(r=>r.run_id===id)).filter(Boolean);
            return runs.length?paper(c.title+" · "+c.scope.map(label).join(" / ")+" · "+runs.length,()=>div(runs.map(r=>p(
                tableLink(r,instanceIndex.get(r.instance_key).instance_id+" · "+methodName(r.configuration_id),"errors"))))):null;
        })),panel("Error records",table([["Instance",e=>{const r=records.get(e.run_id+"|"+e.protocol);const text=instanceIndex.get(e.instance_key)?.instance_id;
            return meta.summary_only?text:link(text,"query-explorer",{instance:e.instance_key,tab:"comparison",run:r.run_id,error:e.error_id});}],
            ["Method",e=>methodName(records.get(e.run_id+"|"+e.protocol).configuration_id)],["Category",e=>label(e.category)],
            ["Unit",e=>label(e.unit)],["Column / relation",e=>e.column||e.relation_type||"—"],
            ["Ambiguity",e=>e.ambiguous?badge("Ambiguous","ambiguous"):"—"]],errors,{search:true})));
}

function showLedger(state) {
    const accounting=data.ledger?.accounting;
    if(!accounting) return stack(pageTitle("Resource ledger"),empty());
    const selected=scoped(rows,state),known=accounting.totals.estimated_cost_usd, retained=accounting.totals.retained_reservations_usd;
    return stack(pageTitle("Resource ledger","Local monetary exposure and recorded provider dispatches."),filterBar(state),
        panel("Campaign accounting",el("div",{class:"kpis"},[
            ["Authorized budget",usd(data.ledger.limits.max_cost_usd)],["Known estimated cost",usd(known)],
            ["Retained reservations",usd(retained)],["Estimated exposure",usd(Number(known)+Number(retained))],
            ["Estimated remaining",usd(accounting.remaining_budget_usd)],["Generation attempts",integer(accounting.generation.observed_attempts)],
            ["Embedding attempts",integer(accounting.embedding.observed_attempts)],["Unresolved intentions",integer(accounting.totals.unresolved_intentions)],
            ["Unknown deliveries",integer(accounting.totals.delivery_unknown)],["Elapsed wall time (s)",number(data.ledger.campaign_elapsed_seconds)]
        ].map(([k,v])=>el("div",{class:"panel kpi"},el("span",{class:"label"},k),el("strong",{},v)))),
        p("Campaign figures include all recorded attempts. Monetary exposure is a local estimate. Active and paused durations are unavailable.","label"),
        accounting.unsafe_exposure?badge("Out-of-envelope exposure","failure"):null,data.ledger.pause_reason?p("Recorded pause · "+data.ledger.pause_reason):null),
        panel("Campaign phases",table([["Method",r=>methodName(r.configuration_id)],["Phase",r=>label(r.phase)],["Model",r=>r.model],
            ["Logical calls",r=>r.logical_calls],["Provider attempts",r=>r.observed_attempts],["Known cost",r=>usd(r.estimated_cost_usd)],
            ["Retained",r=>usd(r.retained_reservations_usd)],["Usage complete",r=>r.usage.input_tokens.complete?"Complete":"Unavailable or incomplete"]],
            accounting.by_phase,{search:true})),
        panel("Filtered primary attempts",table([["Instance",r=>tableLink(r,instanceIndex.get(r.instance_key)?.instance_id,"usage")],
            ["Method",r=>methodName(r.configuration_id)],["Attempts",r=>r.resources?.total.observed_attempts],["Dispatch blocks",r=>r.resources?.total.blocked],
            ["Unknown deliveries",r=>r.resources?.total.unknown_delivery],["Request records",r=>r.attempt_id&&!meta.summary_only?
                link("Open request ledger","trace-explorer",{run:r.run_id,attempt:r.attempt_id,trace_view:"calls",instance:r.instance_key}):"—"]],selected,{search:true})),
        panel("Pricing and cache policy",p("Embedding cache · "+label(meta.cache_policy)),paper("Recorded pricing assumptions",data.ledger.pricing)));
}

function showReproducibility() {
    return stack(pageTitle("Reproducibility","Recorded data and implementation provenance."),
        panel("Artifact identity",table([["Field",r=>r[0]],["Value",r=>r[1]]],[
            ["Experiment",meta.experiment_id],["Plan SHA-256",meta.plan_sha256],["Experiment manifest SHA-256",meta.experiment_manifest_sha256],
            ["Analysis ID",meta.analysis_id],["Analysis configuration SHA-256",meta.settings_sha256],
            ["Report format",data.mode],["Embedding cache policy",meta.cache_policy]
        ]),paper("Benchmark and dependencies",meta.provenance),paper("Dataset snapshots",meta.dataset_snapshots),
        paper("Sandbox settings",meta.sandbox),paper("Evaluation provenance",meta.evaluations),paper("Analysis configuration",meta.settings),
        paper("Analysis implementation",meta.implementation),p("Evaluation and rendering can be reproduced from the recorded inputs. Live provider outputs may vary.","label")));
}

function showGlossary() {
    const definitions=[
        ["Precision, recall, and F1","For gold g, prediction p, and credit c, precision is c/p, recall c/g, and F1 is 2c/(g+p). Two empty sides are unavailable. A one-sided comparison scores zero."],
        ["Macro and micro","Macro averages non-null instance scores. Micro pools counts first. With one correct match on a one-item instance and no matches on a nine-item instance, macro F1 is 0.50 and micro F1 is 0.10."],
        ["AOE row and cell metrics","Row F1 counts key recovery under the duplicate policy. The informative cell metric excludes configured missing categories from informative denominators. Fixed-slot scoring includes target slots. Raw missing categories are preserved."],
        ["Alignment gap","The lower and upper scores use exact minimum and maximum credit assignments when available. With witnesses scoring 0.50 and 1.00, the gap is 0.50. It is separate from bootstrap uncertainty."],
        ["DocRED","Relation scores compare directed (head, relation, tail) triples. Evidence uses supporting sentence indices across all relations, or only matched relations when the conditional evidence metric is selected."],
        ["Completion and evaluation","Structural completion counts valid predictions over planned runs. Evaluation coverage counts fully scored runs over planned runs. End-to-end scores include terminal extraction failures scored as empty predictions."],
        ["Usage and exposure","Logical calls are method operations. Provider attempts are observed dispatch outcomes. Cached and reasoning tokens are subsets of provider totals. Retained reservations represent uncertain exposure. Known estimates and invoice totals can differ."],
        ["Bootstrap and Pareto","Bootstrap intervals resample independent source components. A frontier point has no comparable competitor with both equal or better quality and equal or lower resource use, with a strict advantage in at least one."],
        ["Diagnostic candidates","Lexical overlap suggests where to inspect. Official DocRED evidence and observed retrieval events are directly recorded. Process hypotheses need manual verification."]
    ];
    return stack(pageTitle("Metric glossary"),panel(null,definitions.map(([name,definition])=>paper(name,()=>p(definition),true))));
}
