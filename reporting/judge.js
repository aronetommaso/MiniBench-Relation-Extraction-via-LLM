const judgePrimary = "full-schema-deterministic-v1";
const judgeProtocols = {
    [judgePrimary]: "Original deterministic",
    "full-schema-normalized-v1": "Normalized deterministic",
    "full-schema-cell-judge-v1": "Luna on cells",
    "full-schema-row-cell-judge-v1": "Luna on rows and cells"
};
const [,judgeNormalized,judgeCell,judgeFull] = Object.keys(judgeProtocols);
const protocolLabel = key => judgeProtocols[key] || label(key);
const judgeScore = (result,key) => {
    if (key === "rows") return result?.rows?.f1;
    const field = key.startsWith("fixed") ? "fixed" : "informative";
    return result?.[field]?.[key.endsWith("upper") ? "upper" : "lower"]?.f1;
};
const judgeQueryLink = (text,r) => link(text,"query-explorer",{
    instance:r.instance,run:r.run,protocol:r.protocol,tab:"judge",judge_request:r.request_id
},false);

function judgeLedger() {
    const {scoped_ledger:s,campaign_ledger:c,model}=meta.aoe_judge;
    return panel("Judge resource ledger",
        p(model+" · "+integer(s.requests)+" distinct requests associated with this experiment."),
        p("Known estimated cost "+usd(s.estimated_usd)+" · retained reservations "+usd(s.reserved_usd)+". Shared requests are counted once. This subtotal can overlap other report scopes.","label"),
        table([["Request state",r=>label(r[0])],["Distinct requests",r=>r[1]]],Object.entries(s.states)),
        c?paper("Whole Luna campaign · both regimes and pilot + test",c):null);
}

function showJudge(state) {
    if(!meta.aoe_judge)return stack(pageTitle("AOE Judge"),empty());
    const metric=displayMetric(state,"aoe");
    const selected=scoped(rows,{...state,dataset:"aoe",protocol:judgePrimary})
        .filter(row=>state.conditional!=="valid"||row.prediction_valid===true);
    const ids=new Set(selected.map(r=>r.run_id));
    const byRun=group(rows.filter(r=>ids.has(r.run_id)),r=>r.run_id);
    const scorable=(r,protocol)=>instanceScore(byRun.get(r.run_id)?.find(q=>q.protocol===protocol)||{},metric);
    const pairs=[[judgeNormalized,judgeCell],[judgeCell,judgeFull],[judgePrimary,judgeFull]];
    const selectedPairs=pairs.filter(p=>!state.protocol||p.includes(state.protocol));
    const groups=[["All selected",selected],...group(selected,r=>r.configuration_id)];
    const average=ls=>ls.length?ls.reduce((a,b)=>a+b)/ls.length:null;
    const comparisons=groups.flatMap(([method,pop])=>selectedPairs.map(([left,right])=>{
        const values=pop.map(r=>[scorable(r,left),scorable(r,right)]).filter(x=>x.every(v=>v!==null));
        return {method,left,right,before:average(values.map(v=>v[0])),after:average(values.map(v=>v[1])),
            delta:average(values.map(([a,b])=>b-a)),n:values.length,planned:pop.length};
    }));
    const issues=(data.judge_issues||[]).map(issue=>({...issue,links:issue.links.filter(r=>ids.has(r.run)
        &&(!state.protocol||r.protocol===state.protocol))})).filter(issue=>issue.links.length);
    const reasons=[...group(issues,x=>x.reason)].map(([reason,items])=>({reason,count:items.length}));
    return stack(pageTitle("AOE Judge","Exploratory GPT judgments over the same archived predictions."),
        p("The original deterministic protocol remains the primary result. Judge results have no independent human calibration.","warning"),
        filterBar({...state,dataset:"aoe"}),controls(state,"aoe"),
        panel("Informative Cell F1 coverage · complete test scope",
            table([["Protocol",r=>protocolLabel(r[0])],["Scored / planned",r=>asCount(r[1].scored,r[1].planned)]],
                Object.entries(meta.aoe_judge.coverage))),
        panel("Paired evaluation changes · "+metricNames[metric],
            p("Before and after are means over exactly the same runs with both scores. Pending scores are excluded from the paired means.","label"),
            table([["Method",r=>r.method==="All selected"?r.method:methodName(r.method)],
                ["Before protocol",r=>protocolLabel(r.left)],["After protocol",r=>protocolLabel(r.right)],
                ["Before",r=>number(r.before),r=>r.before],["After",r=>number(r.after),r=>r.after],
                ["Mean delta",r=>number(r.delta),r=>r.delta],["Paired / planned",r=>asCount(r.n,r.planned)]],
                comparisons,{search:true})),
        panel("Judge coverage and issue reasons",
            table([["Reason",r=>r.reason],["Distinct requests",r=>r.count]],reasons,{sort:1}),
            paper("Affected cases by request",()=>table([
                ["Request",r=>r.request_id],["Reason",r=>r.reason],["Affected cases",r=>r.links.length],
                ["Inspect",r=>r.links.map(entry=>div(judgeQueryLink(
                    (instanceIndex.get(entry.instance)?.instance_id||entry.instance)+" · "+protocolLabel(entry.protocol),
                    {...entry,request_id:r.request_id})))],
            ],issues,{search:true}))),
        judgeLedger());
}

function judgeCaseView(item,detail,native,protocol,state) {
    const all=detail.judge_cases||[];
    const selected=all.find(c=>c.run_id===(state.run||native?.run.run_id))||all[0];
    const chosen=selected && detail.cases.find(c=>c.run.run_id===selected.run_id && c.protocol===judgePrimary);
    if(!chosen)return panel("Judge results",empty("No archived AOE judgments for this query."));
    const pkey=selected.scores[protocol]?protocol:judgeFull;
    const result=selected.scores[pkey], a=chosenAttempt(chosen,state);
    const args={instance:item.key,run:selected.run_id,attempt:a?.attempt_id,tab:"judge",protocol:pkey};
    const requestLink=id=>id?
        Object.hasOwn(detail.judge_receipts||{},id)?
            payloadLink(id,label(detail.judge_receipts[id]),{instance:item.key,judge_run:selected.run_id,judge_protocol:pkey}):
            badge("Pending","partial"):null;
    const matches=c=>!state.judge_request||state.judge_request===c.request_id;
    const cells=(result.cells||[]).filter(matches), candidates=(result.row_decisions||[]).filter(matches);
    const scoreRows=Object.entries(selected.scores);
    const links=(result.groups||[]).map(group=>({strategy:group.strategy,cardinality:group.cardinality,
        goldIndices:[...new Set(group.edges.map(e=>e.gold_row_index))],predIndices:[...new Set(group.edges.map(e=>e.predicted_row_index))],
        ambiguous:group.ambiguous,bounds:group.bounds}));
    return stack(panel("Exploratory judge · "+meta.aoe_judge.model,
        p("The original deterministic protocol remains the primary result.","label"),
        el("div",{class:"controls"},
            selector("Method",all.map(c=>[c.run_id,methodName(detail.cases.find(native=>native.run.run_id===c.run_id).run.configuration_id)]),
                selected.run_id,v=>update({...state,attempt:null,judge_request:null},"run",v)),
            selector("Protocol",Object.keys(selected.scores).map(k=>[k,protocolLabel(k)]),pkey,
                v=>update({...state,judge_request:null},"protocol",v))),
        a?attemptLink(item,a,"Open extraction trace",{return_tab:"judge",protocol:pkey}):null,
        link("Gold table","query-explorer",{...args,tab:"gold"}),
        link("Prediction","query-explorer",{...args,tab:"predictions"}),
        link("Source documents","query-explorer",{...args,tab:"sources"}),
        table([["Protocol",r=>protocolLabel(r[0])],["Status",r=>status(r[1].status)],
            ["Row F1",r=>number(judgeScore(r[1],"rows"))],["Informative Cell F1",r=>number(judgeScore(r[1],"informative_cells_lower"))],
            ["Fixed-slot Cell F1",r=>number(judgeScore(r[1],"fixed_slot_cells_lower"))]],scoreRows)),
        panel("Cell comparisons · "+protocolLabel(pkey),
            state.judge_request?link("Show all comparisons","query-explorer",args):null,
            p("Row indices are zero-based. Each link opens the saved verdict, rationale, credit, or validation error.","label"),
            table([["Gold row",c=>c.gold_row_index],["Predicted row",c=>c.predicted_row_index],
                ["Column",c=>c.column],["Gold",c=>displayValue(c.gold)],["Prediction",c=>displayValue(c.prediction)],
                ["Comparison",c=>status(c.state)],["Credit / 100",c=>c.units.informative??"—"],
                ["Judge receipt",c=>requestLink(c.request_id)]],cells,{search:true})),
        panel("Row alignment",table([["Strategy",r=>label(r.strategy)],["Cardinality",r=>r.cardinality],
            ["Gold rows",r=>r.goldIndices.join(", ")],["Predicted rows",r=>r.predIndices.join(", ")],
            ["Ambiguity",r=>r.ambiguous?badge("Ambiguous"):badge("Unambiguous")]],links,{search:true}),
            paper("Alignment bounds and unmatched rows",{witnesses:links,unmatched:result.unmatched}),
            table([["Gold row",r=>r.gold_row_index],["Predicted row",r=>r.predicted_row_index],
                ["Verdict",r=>status(r.state)],["Judge receipt",r=>requestLink(r.request_id)]],candidates,{search:true})));
}
