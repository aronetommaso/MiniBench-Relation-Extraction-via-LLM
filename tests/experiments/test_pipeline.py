"""Check orchestration, recovery, and freeze authorization without provider access."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest

import analyze_results
import benchmark
import evaluate
import main
from evaluation.common import fingerprint
from experiments.accounting import Ledger
from experiments.freeze import build_freeze
from experiments.persistence import Journal, save
from experiments.pipeline import AwaitingApproval, Pipeline, load_master, read
from experiments.planning import build_plan
from experiments.runner import authorize, initial_files, projections, seal, wrapped
from test_runner import LIMITS, pilot_config, price_config, profile

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def master(tmp_path):
    where = tmp_path / "pipeline.json"
    default = read(ROOT / "configs" / "pipeline_v1.json")
    for field in ("pilot", "benchmark", "evaluation", "analysis"):
        default[field] = str(ROOT / "configs" / default[field])
    save(where, default)
    return where


def test_master_uses_same_configuration_in_isolated_simulation(master, tmp_path):
    manifest, paths, configs, prices = load_master(master)
    assert prices is None
    assert configs["simulation"] == configs["pilot"] | {"experiment_id": "pilot_simulation_v1"}
    assert configs["test"]["split"] == "test"
    assert manifest["referenced_files"]["evaluation"]["path"] == str(paths["evaluation"])
    config = read(master)
    override = read(paths["benchmark"])
    override["backbones"] = [{"provider": "gemini", "model": "gemini-3.1-flash-lite"}]
    changed = tmp_path / "different.json"
    save(changed, override)
    save(master, config | {"benchmark": str(changed)})
    with pytest.raises(ValueError, match="same backbones"):
        load_master(master)


@pytest.mark.parametrize("argv", [
    ["--test", "--approve-plan", "a" * 64],
    ["--pilot", "--approve-plan", "a" * 64, "--allow-test"],
    ["--dry-run", "--pilot"],
    ["--check", "--status"],
    ["--plan", "--approve-plan", "a" * 64, "--target", "pilot"],
    ["--report", "--allow-test"],
])
def test_invalid_cli_combinations(argv):
    with pytest.raises(SystemExit) as error:
        main.parse(argv)
    assert error.value.code == 2


def test_dependency_order_and_explicit_regeneration():
    options = main.parse(["--dry-run", "--report", "--evaluate", "--analyze"])
    assert main.requested(options, []) == [
        "simulation_plan", "simulation_extract", "simulation_evaluate", "simulation_analyze", "simulation_report"
    ]
    assert main.requested(main.parse(["--test"]), [])[-3:] == ["test_evaluate", "test_analyze", "test_report"]
    assert main.requested(main.parse(["--resume"]), ["pilot_extract"]) == ["pilot_extract"]
    assert main.parse(["--regenerate", "--report"]).regenerate


def test_pipeline_stage_interruption_receipts_and_regeneration(tmp_path):
    state = Pipeline(tmp_path, {"schema_version": "pipeline-v1", "referenced_files": {}})
    state.begin(["simulation_report"])
    with pytest.raises(KeyboardInterrupt):
        state.run("simulation_report", "input", lambda _: (_ for _ in ()).throw(KeyboardInterrupt()), lambda _: None)
    state = Pipeline(tmp_path, state.snapshot)
    assert state.state["stages"]["simulation_report"]["state"] == "interrupted"
    state.begin()

    def create(log):
        result = log / "derived"
        result.write_bytes(b"fixture")
        return result, [result]

    assert state.run("simulation_report", "input", create, lambda _: None)
    assert state.run("simulation_report", "input", lambda _: pytest.fail("repeated completed work"), lambda _: None)
    state.output("simulation_report").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest mismatch"):
        state.run("simulation_report", "input", create, lambda _: None)
    assert state.run("simulation_report", "input", create, lambda _: None, regenerate=True)

    def await_approval(_):
        raise AwaitingApproval("Awaiting explicit pilot approval")

    assert not state.run("pilot_extract", "pilot", await_approval, lambda _: None)
    assert read(state.state_path)["stages"]["pilot_extract"]["state"] == "awaiting_approval"


def test_pilot_stop_uses_unified_cli_and_never_touches_runner_dispatch(master, tmp_path, monkeypatch, capsys):
    import experiments.pipeline as pipeline

    monkeypatch.setattr(benchmark, "RESULTS", tmp_path / "results")
    calls = []

    def plan_only(log, args, **_):
        assert "--plan" in args and "--live" not in args and "--resume" not in args
        config = read(args[args.index("--config") + 1])
        plan, _ = build_plan(config, benchmark.DATA)
        out = log / "plan.json"
        save(out, {"plan": plan, "preflight": {"runs": {r["run_id"]: {} for r in plan["planned_runs"]}}})
        calls.append(plan["execution_plan_hash"])
        return 0, out

    monkeypatch.setattr(pipeline, "command", plan_only)
    assert main.main(["--config", str(master), "--pilot"]) == 0
    assert f"--approve-plan {calls[0]}" in capsys.readouterr().out
    assert main.main(["--config", str(master), "--resume", "--target", "pilot", "--approve-plan", "0" * 64]) == 1
    assert main.main(["--config", str(master), "--resume"]) == 0
    assert len(calls) == 1
    assert not (benchmark.RESULTS / "pilot_v1" / "campaign.json").exists()


def live_review_fixture(tmp_path, monkeypatch):
    """Create isolated live-shaped artifacts without invoking extraction or credentials."""
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path)
    monkeypatch.setattr("experiments.planning.provenance", lambda: {
        "benchmark_git_revision": "a" * 40, "benchmark_dirty_state": False, "source_sha256": "b" * 64,
        "submodule_revisions": {}, "dirty_submodule_sha256": {}, "dependencies": {}, "python_version": "3.11.9"
    })
    config = pilot_config() | {"experiment_id": "review_fixture", "datasets": ["docred"],
                               "methods": [{"method": "vcl"}], "limits": LIMITS}
    pricing = price_config(profile(), mode="verified")
    plan, _ = build_plan(config, benchmark.DATA, pricing=pricing)
    root = tmp_path / config["experiment_id"]
    root.mkdir()
    (root / ".writer.lock").touch()
    checks = {"runs": {r["run_id"]: {"status": "compatible_with_known_static_limits"} for r in plan["planned_runs"]}}
    campaign = initial_files(root, plan, checks, live=True)
    attempts = {}
    ledger = Ledger(plan["resource_limits"], {})
    for index, run in enumerate(plan["planned_runs"]):
        attempt = {"run_id": run["run_id"], "attempt": 1, "attempt_id": "a0001", "previous_attempt_id": None}
        journal = Journal(root, run["run_id"], "a0001")
        save(journal.directory / "attempt.json", attempt)
        journal.emit("run_started", {"mode": "live"})
        failed = index == 0
        state = "failed" if failed else "success"
        native = "invalid_json" if failed else "success"
        raw = {k: run.get(k) for k in evaluate.IDENTITY_FIELDS} | {
            "status": native, "prediction": None if failed else {"relations": []}}
        journal.emit("termination", {"extraction_status": native}, status=state)
        wrapper = wrapped(run, attempt, "live", state, raw)
        seal(root, run, journal, wrapper)
        attempts[run["run_id"]] = [{"attempt": attempt, "state": state, "wrapper": wrapper, "events": journal.read()}]
    projections(root, plan, campaign, attempts, ledger)
    evaluation = root / "evaluations" / "test-proof"
    analysis = root / "analysis" / "test-proof"
    analysis_config = ROOT / "configs" / "analysis_v1.json"
    evaluation_config = ROOT / "configs" / "evaluation_v1.json"
    args = ["--experiment", str(root), "--dataset-root", str(benchmark.DATA)]
    assert evaluate.main([*args, "--output", str(evaluation)]) == 0
    assert analyze_results.main([*args, "--evaluation", str(evaluation), "--output", str(analysis)]) == 0
    test = config | {"experiment_id": "test_fixture", "split": "test"}
    test_plan, _ = build_plan(test, benchmark.DATA, pricing=pricing)
    review = {"evaluation": evaluation / "evaluation_manifest.json", "analysis": analysis / "analysis_manifest.json"}
    return root, test_plan, review, evaluation_config, analysis_config


def approved(plan, freeze):
    result = {k: v for k, v in plan.items() if k != "execution_plan_hash"} | {"pilot_freeze": freeze}
    return result | {"execution_plan_hash": fingerprint(result)}


def test_runner_requires_distinct_test_approval_and_bound_pilot_artifacts(tmp_path, monkeypatch):
    root, candidate, review, eval_config, analysis_config = live_review_fixture(tmp_path, monkeypatch)
    freeze = build_freeze(root, candidate, review, eval_config, analysis_config)
    plan = approved(candidate, freeze)
    with pytest.raises(ValueError, match="exact plan hash"):
        authorize(plan, live=True, approved_hash=read(root / "execution_plan.json")["execution_plan_hash"], allow_test=True)
    with pytest.raises(ValueError, match="allow-test"):
        authorize(plan, live=True, approved_hash=plan["execution_plan_hash"])
    assert authorize(plan, live=True, approved_hash=plan["execution_plan_hash"], allow_test=True)
    unbound = {k: v for k, v in freeze.items() if k != "provenance_binding"}
    legacy = approved(candidate, unbound)
    with pytest.raises(ValueError, match="provenance-bound"):
        authorize(legacy, live=True, approved_hash=legacy["execution_plan_hash"], allow_test=True)
    altered = deepcopy(freeze)
    altered["provenance_binding"]["provenance_sha256"] = "0" * 64
    stale = approved(candidate, altered)
    with pytest.raises(ValueError, match="provenance"):
        authorize(stale, live=True, approved_hash=stale["execution_plan_hash"], allow_test=True)
    report = review["evaluation"]
    original = report.read_bytes()
    report.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="manifest digest mismatch"):
        authorize(plan, live=True, approved_hash=plan["execution_plan_hash"], allow_test=True)
    report.write_bytes(original)
    path = root / freeze["provenance_binding"]["configuration_files"]["analysis"]["path"]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="analysis configuration digest mismatch"):
        authorize(plan, live=True, approved_hash=plan["execution_plan_hash"], allow_test=True)


def test_child_command_uses_current_interpreter_and_detects_cancellation(tmp_path):
    from experiments.pipeline import command

    code, out = command(tmp_path, ["-c", "import sys; print(sys.executable)"])
    assert code == 0 and Path(out.read_text().strip()) == Path(sys.executable)
    with pytest.raises(KeyboardInterrupt):
        command(tmp_path, ["-c", "raise SystemExit(130)"], label="cancelled")


def test_simulation_resume_delegates_once_and_verifies_completed_campaign(master, tmp_path, monkeypatch):
    import experiments.pipeline as pipeline

    root = tmp_path / "results"
    monkeypatch.setattr(benchmark, "RESULTS", root)
    observed = []
    campaign_state = [None]
    proof = tmp_path / "proof"
    proof.write_bytes(b"fixture")

    def read_campaign(*_):
        return campaign_state[0]

    def child(log, argv, **_):
        out = log / "child.json"
        if "--plan" in argv:
            config = read(argv[argv.index("--config") + 1])
            plan, _ = build_plan(config, benchmark.DATA)
            save(out, {"plan": plan, "preflight": {"runs": {r["run_id"]: {} for r in plan["planned_runs"]}}})
            return 0, out
        if "--dry-run" in argv:
            campaign_state[0] = {"complete": False, "mode": "dry-run"}
            observed.append("dry-run")
            raise KeyboardInterrupt
        assert "--resume" in argv and "--live" not in argv
        campaign_state[0] = {"complete": True, "mode": "dry-run", "files": {str(proof): None}}
        observed.append("runner resume")
        return 0, out

    monkeypatch.setattr(pipeline, "verify_campaign", read_campaign)
    monkeypatch.setattr(pipeline, "command", child)
    config = ["--config", str(master)]
    assert main.main([*config, "--dry-run"]) == 130
    assert main.main([*config, "--resume"]) == 0
    assert main.main([*config, "--resume"]) == 0
    assert observed == ["dry-run", "runner resume"]
