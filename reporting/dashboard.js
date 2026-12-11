function build() {
    const state = getState();
    const defaultPage = {overview:"overview", instance:"query-explorer", trace:"trace-explorer", payload:"payload"}[data.page];
    const view = state.view || defaultPage;
    const sidebar = el("aside",{class:"sidebar"}, el("a",{href:href("overview",{},false),class:"brand"},"MiniBench"),
        p("Structured Information Extraction Observatory"),
        el("nav",{"aria-label":"Report sections"},Object.entries(navGroups).map(([groupName,items]) =>
            div(el("h2",{},groupName),items.map(title => el("a",{href:href(slug(title)),class:"nav" + (slug(title) === view ? " active" : ""),
                "aria-current":slug(title) === view ? "page" : null},title))))));
    const top = el("header",{class:"topbar"},el("strong",{},meta.experiment_id),
        div(meta.synthetic ? badge("SYNTHETIC DEMONSTRATION — NOT EXPERIMENTAL RESULTS","synthetic") : badge("Live experiment","correct"),
            meta.partial_notices.length ? badge("Partial report","partial") : null,
            meta.summary_only ? badge("Summary only","ambiguous") : null,
            badge(state.protocol || meta.settings.primary_aoe_protocol)));
    const main = el("main",{class:"main",id:"main",tabindex:-1});
    for (const message of meta.partial_notices) main.append(el("div",{class:"warning",role:"status"},message));
    if (meta.summary_only) main.append(el("div",{class:"warning"},"Source documents, instance text, predictions and execution payloads are omitted from this summary export."));
    const handler = {
        overview: showOverview, leaderboard: showLeaderboard, "aoe-judge": showJudge, "aoe-analysis": s=>showDataAnalysis(s,"aoe"),
        "docred-analysis": s=>showDataAnalysis(s,"docred"), dataset: showDataset, efficiency: showEfficiency,
        "statistical-analysis": showStatistics, "error-explorer": showErrors, "query-explorer": showQuery,
        "trace-explorer": showTrace, payload: showPayload, "resource-ledger": showLedger,
        reproducibility: showReproducibility, "metric-glossary": showGlossary
    }[view] || showOverview;
    if (meta.aoe_judge && view === "overview") main.append(el("div",{class:"warning",role:"status"},
        "Extended-resource test results ? Primary: deterministic evaluation ? ",link("Explore Luna judgments","aoe-judge",{},false)));
    main.append(handler(state));
    document.getElementById("app").replaceChildren(el("div",{class:"layout"},sidebar,el("div",{class:"work"},top,main)));
    if (["cell", "relation", "error"].some(key => state[key]) && view === "query-explorer" && state.tab === "comparison") {
        document.getElementById("inspector")?.scrollIntoView({block:"start"});
    }
    if (state.event) {
        const event = document.getElementById("event-" + state.event);
        if (event) {
            for(let parent=event; parent; parent=parent.parentElement) if (parent.tagName === "DETAILS") parent.open=true;
            event.scrollIntoView({block:"start"});
        }
    }
}

window.addEventListener("hashchange", build);
build();
