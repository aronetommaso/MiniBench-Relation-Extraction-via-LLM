"""Build static, content-addressed HTML pages suitable for file:// navigation."""

from base64 import b64encode
from hashlib import sha256
from pathlib import Path
import json
import re

from evaluation.common import digest_bytes, fingerprint, strict_json
from analysis.storage import ATTEMPT, check_output, checked, file_hash, inside, publish, write_json

ROOT = Path(__file__).resolve().parent
LIMIT = 32 * 1024 * 1024
SECRET_KEYS = {"authorization", "proxy-authorization", "api_key", "apikey", "x-api-key", "x-goog-api-key",
               "access_token", "refresh_token", "client_secret", "openai_api_key", "open_ai_key", "gemini_key"}
SECRET_PATTERNS = (
    re.compile(r"(?<![\w-])sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{35}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._=-]{12,}"),
    re.compile(r"(?i)\b(?:API[_-]?KEY|OPENAI_API_KEY|GEMINI_KEY)\s*[:=]\s*[A-Za-z0-9._=-]{12,}"),
)
SHELL = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MiniBench — Structured Information Extraction Observatory</title>
<meta http-equiv="Content-Security-Policy" content="CSP">
<style>STYLE</style></head>
<body><a class="skip" href="#main">Skip to content</a><div id="app"></div>
<noscript>This offline report requires JavaScript to display its locally embedded records.</noscript>
DATA
<script>SCRIPT</script></body></html>
"""


def redact(value):
    if isinstance(value, dict):
        return {redact(key): redact(val) for key, val in value.items() if key.lower() not in SECRET_KEYS}
    if isinstance(value, list):
        return [redact(val) for val in value]
    if isinstance(value, str):
        for pattern in SECRET_PATTERNS:
            value = pattern.sub("[redacted credential]", value)
    return value


def embedded(value):
    return json.dumps(redact(value), ensure_ascii=False, separators=(",", ":"), allow_nan=False).translate(
        str.maketrans({"<": "\\u003c", ">": "\\u003e", "&": "\\u0026", "\u2028": "\\u2028", "\u2029": "\\u2029"}))


def asset_hash(text):
    return b64encode(sha256(text.encode("utf-8")).digest()).decode("ascii")


class Pages:
    def __init__(self, *, payload_only=False):
        names = ("payload.js",) if payload_only else ("ui.js", "views.js", "resources.js", "query.js", "traces.js", "judge.js", "dashboard.js")
        script = "\n".join((ROOT / name).read_text(encoding="utf-8") for name in names)
        style = (ROOT / "dashboard.css").read_text(encoding="utf-8")
        if "</script" in script.lower() or "</style" in style.lower():
            raise ValueError("invalid application asset")
        csp = ("default-src 'none'; base-uri 'none'; connect-src 'none'; img-src 'none'; "
               "object-src 'none'; form-action 'none'; "
               f"script-src 'sha256-{asset_hash(script)}'; style-src 'sha256-{asset_hash(style)}'")
        self.head, self.tail = (SHELL.replace("CSP", csp).replace("STYLE", style)
                                .replace("SCRIPT", script).split("\nDATA\n", 1))

    def page(self, target, header, blocks=()):
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(self.head + "\n")
            self.block(stream, "report-data", header)
            for identifier, value in blocks:
                self.block(stream, identifier, value)
            stream.write(self.tail)

    @staticmethod
    def block(stream, identifier, value):
        if not re.fullmatch(r"[a-z0-9-]+", identifier):
            raise ValueError("invalid embedded data identifier")
        stream.write(f'<script type="application/json" id="{identifier}">')
        stream.write(embedded(value))
        stream.write("</script>\n")


def validate(analysis):
    meta = strict_json((analysis / "analysis_manifest.json").read_bytes())
    identity = {k: v for k, v in meta.items() if k not in {"analysis_id", "input_roots"}}
    if (meta["schema_version"] != "analysis-v1" or fingerprint(identity) != meta["analysis_id"]
            or fingerprint(meta["settings"]) != meta["settings_sha256"]):
        raise ValueError("analysis manifest identity mismatch")
    for path, digest in meta["derived_artifacts"].items():
        if file_hash(inside(analysis, path)) != checked(digest):
            raise ValueError(f"analysis artifact digest mismatch: {path}")
    return meta


def render(analysis, output, kind, summary_only, overrides, *, judge_report=None):
    analysis = analysis.resolve()
    output = output.resolve()
    meta = validate(analysis)
    roots = {k: Path(p).resolve() for k, p in meta["input_roots"].items()}
    if not overrides.keys() <= roots.keys():
        raise ValueError("unknown input root override")
    roots.update(overrides)
    protected = {"analysis": analysis, **roots}
    if judge_report is not None:
        protected["AOE judge report"] = judge_report.resolve()
    check_output(output, protected)

    def read(name, lines=False):
        if name not in meta["derived_artifacts"]:
            raise ValueError(f"unindexed analysis artifact: {name}")
        data = inside(analysis, name).read_bytes()
        if digest_bytes(data) != meta["derived_artifacts"][name]:
            raise ValueError(f"analysis artifact changed: {name}")
        return [strict_json(line) for line in data.splitlines()] if lines else strict_json(data)

    def content(sha, ref):
        path = inside(roots[ref["root"]], ref["path"])
        data = path.read_bytes()
        if digest_bytes(data) != sha:
            raise ValueError(f"report input digest mismatch: {ref['path']}")
        value = data.decode("utf-8") if ref["content"] != "payload" else strict_json(data)
        return {"sha256": sha, "kind": ref["content"], "value": value}

    catalog = {checked(k): ref for k, ref in meta["inputs"].items() if "content" in ref}
    observation = read("instance_metrics.jsonl", True)
    source = read("dataset.json")
    trace_index = read("trajectory_index.json")
    instance_keys = {checked(row["instance_key"]) for row in observation}
    trace_keys = [(checked(a["run_id"]), checked(a["attempt_id"], ATTEMPT)) for r in trace_index for a in r["attempts"]]
    header = {k: v for k, v in meta.items() if k not in {"input_roots", "inputs", "derived_artifacts"}}
    header |= {"report_schema": "report-v1", "summary_only": summary_only, "threshold_bytes": LIMIT}
    common = {"meta": header, "observations": observation, "dataset": source,
              "statistics": read("statistical_results.json"), "aggregates": read("aggregate_metrics.json"),
              "collections": read("case_collections.json"), "ledger": read("resources.json"),
              "errors": read("errors.jsonl", True)}

    def original_instance(key):
        data = read(f"instances/{key}.json")
        if data["instance"]["key"] != key:
            raise ValueError("invalid instance page identity")
        return data

    native_runs = {row["run_id"]: row for row in observation}
    judge_payloads = {}
    judge_queries = {}
    if judge_report is not None:
        from .aoe_judge import join, request_ids
        judge = join(judge_report.resolve(), meta, observation, original_instance)
        header["aoe_judge"] = judge["info"]
        common["judge_issues"] = judge["issues"]
        common["observations"] = [*observation, *judge["observations"]]
        judge_queries = judge["per_query"]
        judge_payloads = judge["receipts"]
        if judge_payloads.keys() & catalog.keys():
            raise ValueError("AOE judge requests collide with native payload identifiers")

    def instance(key):
        value = original_instance(key)
        if key in judge_queries:
            value["judge_cases"] = judge_queries[key]
            value["judge_receipts"] = {request: judge_payloads[request]["state"]
                                       for case in judge_queries[key] for score in case["scores"].values()
                                       for request in request_ids(score) if request in judge_payloads}
        return value

    def trace(run, attempt):
        data = read(f"traces/{run}-{attempt}.json")
        if (data["run_id"], data["attempt_id"]) != (run, attempt):
            raise ValueError("invalid trace page identity")
        return data

    def judge_content(key, value):
        return {"sha256": key, "kind": "judge", "value": value}

    def blocks():
        if summary_only:
            return
        for key in sorted(instance_keys):
            yield f"instance-{key}", instance(key)
        for run, attempt in trace_keys:
            yield f"trace-{run}-{attempt}", trace(run, attempt)
        for sha, ref in sorted(catalog.items()):
            yield f"content-{sha}", content(sha, ref)
        for key, value in sorted(judge_payloads.items()):
            yield f"content-{key}", judge_content(key, value)

    pages = Pages()
    with publish(output) as stage:
        entry = stage / "report.html"
        estimated = sum(ref["bytes"] for ref in catalog.values()) if not summary_only else 0
        if kind == "auto" and estimated >= LIMIT:
            kind = "bundle"
        if kind in {"auto", "standalone"}:
            pages.page(entry, {**common, "mode": "standalone", "page": "overview"}, blocks())
            if kind == "auto":
                kind = "bundle" if entry.stat().st_size > LIMIT else "standalone"
        if kind == "bundle":
            pages.page(entry, {**common, "mode": "bundle", "page": "overview"})
            if not summary_only:
                for key in sorted(instance_keys):
                    detail = instance(key)
                    pages.page(stage / f"instances/{key}.html", {"meta": header, "mode": "bundle", "page": "instance",
                               "instance": detail, "navigation": sorted({r["instance_key"] for r in observation
                                                                             if r["dataset"] == detail["instance"]["dataset"]})})
                for run, attempt in trace_keys:
                    pages.page(stage / f"traces/{run}-{attempt}.html",
                               {"meta": header, "mode": "bundle", "page": "trace",
                                "trace": trace(run, attempt), "observation": native_runs[run]})
                payload_pages = Pages(payload_only=True)
                for sha, ref in sorted(catalog.items()):
                    payload_pages.page(stage / f"payloads/{sha}.html",
                               {"meta": {k: header[k] for k in ("experiment_id", "synthetic", "partial_notices")},
                                "content": content(sha, ref)})
                for key, value in sorted(judge_payloads.items()):
                    payload_pages.page(stage / f"payloads/{key}.html",
                               {"meta": {k: header[k] for k in ("experiment_id", "synthetic", "partial_notices")},
                                "content": judge_content(key, value)})
        size = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())
        files = {p.relative_to(stage).as_posix(): file_hash(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        write_json(stage / "report_manifest.json", {"schema_version": "report-v1", "analysis_id": meta["analysis_id"],
                   "format": kind, "report_bytes": size, "threshold_bytes": LIMIT, "files": files,
                   **({"aoe_judge": header["aoe_judge"]} if judge_report else {})})
    return kind, size
