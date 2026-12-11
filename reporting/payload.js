"use strict";
const payload = JSON.parse(document.getElementById("report-data").textContent);
const parameters = new URLSearchParams(location.hash.slice(1));
const validId = value => /^[a-f0-9]{64}$/.test(value || "");
function element(tag, value, attrs={}) {
    const node = document.createElement(tag);
    node.textContent = value;
    for (const [key, val] of Object.entries(attrs)) node.setAttribute(key,val);
    return node;
}
const main = element("main","",{class:"main",id:"main"});
const content = payload.content;
const banner = element("div","",{class:"topbar"});
banner.append(element("strong",payload.meta.experiment_id));
if (payload.meta.synthetic) banner.append(element("span","SYNTHETIC DEMONSTRATION — NOT EXPERIMENTAL RESULTS",{class:"badge synthetic"}));
if (payload.meta.partial_notices.length) banner.append(element("span","Partial report",{class:"badge partial"}));
for (const notice of payload.meta.partial_notices) main.append(element("p",notice,{class:"warning"}));
const links = element("div","",{class:"crumb"});
links.append(element("a","Overview",{href:"../report.html"}));
const run = parameters.get("run"), attempt = parameters.get("attempt"), instance = parameters.get("instance"), event = parameters.get("event");
if (validId(run) && /^a[0-9]{4,}$/.test(attempt || "")) {
    const target = new URLSearchParams({view:"trace-explorer",run,attempt});
    if (validId(instance)) target.set("instance",instance);
    if (validId(event)) target.set("event",event);
    links.append(element("a","Back to trace",{href:"../traces/"+run+"-"+attempt+".html#"+target}));
}
if(validId(instance)){
    const target = new URLSearchParams({view:"query-explorer",instance,tab:content.kind==="judge"?"judge":"sources"});
    if (content.kind==="judge") {
        const judgeRun=parameters.get("judge_run"), protocol=parameters.get("judge_protocol");
        if(validId(judgeRun))target.set("run",judgeRun);
        if(protocol)target.set("protocol",protocol);
        target.set("judge_request",content.sha256);
    }
    links.append(element("a","Back to instance",{href:"../instances/"+instance+".html#"+target}));
}
const search = element("input","",{type:"search","aria-label":"Search this payload",placeholder:"Search this payload"});
search.value = parameters.get("find") || "";
const result = element("p","",{role:"status",class:"label"});
const body = element("pre","",{class:"text",tabindex:0});
const text = typeof content.value==="string"?content.value:JSON.stringify(content.value,null,2);
function draw(){
    const term = search.value.trim(), at = term?text.toLowerCase().indexOf(term.toLowerCase()):-1;
    if(at<0){
        body.textContent=text;
        result.textContent=term?"No exact text match":"";
        return;
    }
    const match = element("mark",text.slice(at,at+term.length));
    body.replaceChildren(document.createTextNode(text.slice(0,at)),match,document.createTextNode(text.slice(at+term.length)));
    result.textContent="First match at character "+at.toLocaleString("en-US");
    match.scrollIntoView({block:"center"});
}
search.addEventListener("input",draw);
const panel = element("section","",{class:"panel"});
panel.append(element("p",(content.kind==="judge"?"Request identity · ":"SHA-256 · ")+content.sha256,{class:"label"}), element("p","Recorded data is rendered as text. Recognizable credentials are redacted in the report view.",{class:"label"}),search,result,body);
main.append(links,element("h1",content.kind==="judge"?"Judge receipt":content.kind==="source"?"Original source":"Recorded payload",{class:"title"}),panel);
document.getElementById("app").replaceChildren(banner,main);
draw();
