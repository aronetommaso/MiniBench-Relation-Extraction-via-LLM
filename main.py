"""Orchestrate the MiniBench pipeline using the existing command-line interfaces."""

import argparse
from importlib.metadata import PackageNotFoundError
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs" / "pipeline_v1.json"
STAGES_CHECK = ("environment", "dataset", "regressions")
DERIVED = ("evaluate", "analyze", "report")
ALL_STAGES = (*STAGES_CHECK, "simulation_plan", "pilot_plan", "simulation_extract", "simulation_evaluate",
              "pilot_extract", "pilot_evaluate", "pilot_analyze", "calibration", "freeze", "test_plan",
              "test_extract", "test_evaluate", "test_analyze", "test_report")


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    for name in ("check", "plan", "dry-run", "pilot", "test", "freeze", "evaluate", "analyze", "report",
                 "all", "status", "resume", "regenerate"):
        parser.add_argument(f"--{name}", action="store_true")
    parser.add_argument("--target", choices=("simulation", "pilot", "test"))
    parser.add_argument("--approve-plan", metavar="SHA256")
    parser.add_argument("--allow-test", action="store_true")
    args = parser.parse_args(argv)
    explicit = [lane for lane, enabled in (("simulation", args.dry_run), ("pilot", args.pilot), ("test", args.test)) if enabled]
    actions = [args.check, args.plan, args.freeze, *[getattr(args, name) for name in DERIVED], bool(explicit)]
    if len(explicit) > 1 or explicit and args.target and args.target != explicit[0]:
        parser.error("select one extraction lane per invocation")
    if explicit:
        args.target = explicit[0]
    if args.status and any([*actions, args.all, args.resume, args.regenerate, args.approve_plan, args.allow_test, args.target]):
        parser.error("--status is read-only and cannot be combined with stage or authorization options")
    if args.all and any(actions) or args.resume and any(actions):
        parser.error("--all and --resume use the complete or saved sequence; select individual stages separately")
    if args.regenerate and (not any(getattr(args, stage) for stage in DERIVED) or args.all or args.resume):
        parser.error("--regenerate requires an explicitly selected derived stage")
    if args.approve_plan:
        if not re.fullmatch(r"[a-f0-9]{64}", args.approve_plan) or args.target not in {"pilot", "test"}:
            parser.error("--approve-plan requires the exact SHA-256 and a live target")
        if not (args.pilot or args.test or args.all or args.resume):
            parser.error("approval applies only to a selected live execution or resume")
    if args.allow_test != bool(args.approve_plan and args.target == "test"):
        parser.error("test approval requires both --approve-plan and --allow-test")
    if not any([*actions, args.all, args.status, args.resume]):
        parser.error("select a pipeline stage")
    if not args.all and not args.resume and args.target is None:
        args.target = "pilot" if args.plan else "simulation"
    return args


def requested(args, saved):
    if args.all:
        return list(ALL_STAGES)
    if args.resume:
        if not saved:
            raise ValueError("no saved sequence to resume")
        return saved
    stages = list(STAGES_CHECK) if args.check else []
    lane = args.target
    if args.freeze:
        stages.append("freeze")
    if args.plan or args.dry_run or args.pilot or args.test:
        stages.append(f"{lane}_plan")
    if args.dry_run or args.pilot or args.test:
        stages.append(f"{lane}_extract")
    stages.extend(f"{lane}_{name}" for name in DERIVED if args.test or getattr(args, name))
    return stages


def execute(args):
    import benchmark
    from analysis.storage import file_hash, inside
    from evaluation.aoe import DETERMINISTIC
    from evaluation.common import dataset_artifact_hashes, fingerprint
    from experiments.freeze import build_freeze, validate_bound_freeze
    from experiments.persistence import save, writer_lock
    from experiments.pipeline import (AwaitingApproval, Pipeline, command, load_master, read,
                                      verify_analysis, verify_campaign, verify_evaluation, verify_report)
    from experiments.planning import provenance
    from experiments.runner import experiment_root, load_frozen

    snapshot, paths, configs, prices = load_master(args.config.resolve())
    saved_root = (benchmark.RESULTS.resolve() / "pipelines")
    pipeline_root = inside(saved_root, snapshot["configuration"]["pipeline_id"])
    if not pipeline_root.resolve().is_relative_to(benchmark.RESULTS.resolve()):
        raise ValueError("pipeline directory escapes results")
    if args.status:
        pipeline = Pipeline(pipeline_root, snapshot)
        print(f"Pipeline: {snapshot['configuration']['pipeline_id']}")
        for stage in dict.fromkeys([*pipeline.state["queue"], *pipeline.state["stages"]]):
            row = pipeline.state["stages"].get(stage, {})
            print(f"{stage}: {row.get('state', 'pending')}" + (f" | {row['message']}" if "message" in row else ""))
        if not pipeline.state["queue"] and not pipeline.state["stages"]:
            print("No stages have started.")
        return 0

    with writer_lock(pipeline_root):
        pipeline = Pipeline(pipeline_root, snapshot)
        queue = requested(args, pipeline.state["queue"])
        if args.approve_plan and f"{args.target}_extract" not in queue:
            raise ValueError("approval does not match an extraction stage in the requested sequence")
        if any(stage not in {*ALL_STAGES, "simulation_analyze", "simulation_report", "pilot_report"} for stage in queue):
            raise ValueError("pipeline progress contains an unknown stage")
        pipeline.begin(queue)

        def runner_config(lane):
            if lane != "simulation":
                return paths["pilot" if lane == "pilot" else "benchmark"]
            path = pipeline_root / "simulation_config.json"
            save(path, configs[lane], immutable=True)
            return path

        def pricing_args(lane):
            return ["--pricing", paths["pricing"]] if lane != "simulation" and prices is not None else []

        def plan_args(lane, *, freeze=None):
            return [ROOT / "run_experiments.py", "--config", runner_config(lane), *pricing_args(lane),
                    *(["--pilot-freeze", freeze] if freeze else [])]

        def plan_output(lane, log, freeze=None, label="command"):
            code, out = command(log, [*plan_args(lane, freeze=freeze), "--plan", "--json"], label=label)
            if code:
                raise ValueError(f"{lane} planner failed; see {log}")
            checked_plan(out, lane, freeze)
            return out

        def checked_plan(path, lane, freeze):
            value = read(path)
            plan = value["plan"]
            identity = {k: v for k, v in plan.items() if k != "execution_plan_hash"}
            if (plan["schema_version"] != "execution-plan-v1" or fingerprint(identity) != plan["execution_plan_hash"]
                    or plan["configuration"] != configs[lane] or plan["pricing"] != (None if lane == "simulation" else prices)
                    or plan["pilot_freeze"] != (read(freeze) if freeze else None)
                    or set(value["preflight"]["runs"]) != {run["run_id"] for run in plan["planned_runs"]}):
                raise ValueError(f"saved {lane} plan or preflight is inconsistent")
            return plan

        def plan_for(lane):
            freeze = pipeline.output("freeze") if lane == "test" else None
            return checked_plan(pipeline.output(f"{lane}_plan"), lane, freeze)

        def verify_bound_configs(freeze):
            binding = freeze["provenance_binding"]["configuration_files"]
            if (freeze["evaluation_protocol"] != DETERMINISTIC
                    or binding["analysis"]["sha256"] != file_hash(paths["analysis"])
                    or binding["evaluation"]["sha256"] != file_hash(paths["evaluation"])
                    or freeze["evaluation_config_sha256"] != file_hash(paths["evaluation"])
                    or freeze["analysis_config_sha256"] != fingerprint(read(paths["analysis"]))):
                raise ValueError("test evaluation or analysis configuration differs from the pilot freeze")

        def campaign(lane, planned=None):
            config = configs[lane]
            root = experiment_root(config["experiment_id"])
            received = verify_campaign(root, config, None if lane == "simulation" else prices, planned)
            if received and received["mode"] != ("dry-run" if lane == "simulation" else "live"):
                raise ValueError(f"saved campaign mode is invalid for the {lane} lane")
            return root, received

        def terminal(lane, planned=None):
            root, result = campaign(lane, planned)
            if not result or not result["complete"]:
                raise ValueError(f"{lane} requires a verified terminal primary matrix")
            if lane == "test":
                plan, _ = load_frozen(root)
                verify_bound_configs(plan["pilot_freeze"])
                validate_bound_freeze(plan)
            return root, result

        def command_result(log, argv):
            code, out = command(log, argv)
            if code:
                raise ValueError(f"stage command exited with code {code}; see {log}")
            return out

        def validated_run(name, input_id, action, confirm, *, regenerate=False):
            return pipeline.run(name, fingerprint([snapshot["configuration_sha256"], input_id]), action, confirm,
                                regenerate=regenerate)

        def simple(stage, opts, key):
            def action(log):
                out = command_result(log, opts)
                return out, [out]

            return validated_run(stage, key, action, lambda path: path.stat())

        def planning(stage, lane):
            freeze = pipeline.output("freeze") if lane == "test" else None
            if freeze:
                verify_bound_configs(read(freeze))
            from experiments.planning import dataset_info
            snapshots, _, _ = dataset_info(configs[lane], benchmark.DATA)
            key = [provenance(), snapshots, file_hash(freeze) if freeze else None]

            def action(log):
                out = plan_output(lane, log, freeze=freeze)
                return out, [out]

            return validated_run(stage, key, action, lambda path: checked_plan(path, lane, freeze))

        def extract(stage, lane):
            planned = plan_for(lane)
            plan_hash = planned["execution_plan_hash"]

            def confirm(_):
                terminal(lane, planned)

            def action(log):
                root, saved = campaign(lane, planned)
                if saved and saved["complete"]:
                    return root, list(map(Path, saved["files"]))
                if lane != "simulation":
                    if args.target != lane or not args.approve_plan:
                        extra = " --allow-test" if lane == "test" else ""
                        raise AwaitingApproval(f"Awaiting explicit {lane} approval. Resume with --target {lane} "
                                               f"--approve-plan {plan_hash}{extra}")
                    if args.approve_plan != plan_hash:
                        raise ValueError(f"approved hash differs from the saved {lane} plan")
                freeze = pipeline.output("freeze") if lane == "test" else None
                if saved is not None:
                    if not args.resume:
                        raise ValueError(f"{lane} has an unfinished campaign; use --resume")
                    argv = [ROOT / "run_experiments.py", "--resume", root]
                else:
                    argv = [*plan_args(lane, freeze=freeze), "--dry-run" if lane == "simulation" else "--live"]
                if lane != "simulation":
                    argv += ["--approve-plan", args.approve_plan]
                    if lane == "test":
                        argv.append("--allow-test")
                code, _ = command(log, argv)
                try:
                    root, result = terminal(lane, planned)
                except (OSError, ValueError) as error:
                    raise ValueError(f"{lane} did not complete (runner exit {code}); see {log}: {error}") from error
                return root, list(map(Path, result["files"]))

            return validated_run(stage, plan_hash, action, confirm)

        def derived(stage, lane, verb):
            root, reference = terminal(lane)
            synthetic = lane == "simulation"
            config_hash = file_hash(paths["evaluation"])
            settings_hash = fingerprint(read(paths["analysis"]))
            evaluation = None
            analysis = None
            if verb in {"analyze", "report"}:
                evaluation = verify_evaluation(pipeline.output(f"{lane}_evaluate"), reference, synthetic=synthetic,
                                               config_sha256=config_hash)
            if verb == "report":
                analysis = verify_analysis(pipeline.output(f"{lane}_analyze"), reference, evaluation, settings_hash, synthetic)
            key = [reference["manifest_sha256"], config_hash, settings_hash, file_hash(evaluation) if evaluation else None,
                   file_hash(analysis) if analysis else None, provenance()["source_sha256"]]

            def confirm(out):
                if verb == "evaluate":
                    return verify_evaluation(out, reference, synthetic=synthetic, config_sha256=config_hash)
                if verb == "analyze":
                    return verify_analysis(out, reference, evaluation, settings_hash, synthetic)
                return verify_report(out, analysis)

            def action(log):
                subtree = {"evaluate": "evaluations", "analyze": "analysis", "report": "reports"}[verb]
                out = root / subtree / pipeline_root.name / log.name
                if verb == "evaluate":
                    argv = [ROOT / "evaluate.py", "--experiment", root, "--dataset-root", benchmark.DATA,
                            "--config", paths["evaluation"], "--protocol", DETERMINISTIC, "--output", out]
                    if synthetic:
                        argv.append("--synthetic")
                elif verb == "analyze":
                    argv = [ROOT / "analyze_results.py", "--experiment", root, "--dataset-root", benchmark.DATA,
                            "--evaluation", evaluation.parent, "--config", paths["analysis"], "--output", out]
                else:
                    argv = [ROOT / "generate_report.py", "--analysis", analysis.parent,
                            "--output", out, "--format", "auto"]
                command_result(log, argv)
                return out, [confirm(out)]

            ok = validated_run(stage, key, action, confirm, regenerate=args.regenerate)
            if verb == "report":
                print(f"HTML report: {pipeline.output(stage) / 'report.html'}")
            return ok

        def review_freeze():
            root, live = terminal("pilot")
            eval_manifest = verify_evaluation(pipeline.output("pilot_evaluate"), live, synthetic=False,
                                              config_sha256=file_hash(paths["evaluation"]))
            analysis = verify_analysis(pipeline.output("pilot_analyze"), live, eval_manifest,
                                       fingerprint(read(paths["analysis"])), False)
            review = {"evaluation": eval_manifest, "analysis": analysis}
            key = [live["manifest_sha256"], provenance(), *(file_hash(path) for path in review.values())]

            def action(log):
                candidate = plan_output("test", log, label="test-proposal")
                plan = checked_plan(candidate, "test", None)
                freeze = build_freeze(root, plan, review, paths["evaluation"], paths["analysis"])
                output = log / "pilot-freeze.json"
                save(output, freeze, immutable=True)
                return output, [output, candidate]

            def confirm(path):
                freeze = read(path)
                verify_bound_configs(freeze)
                candidate = path.parent / "test-proposal.stdout.log"
                validate_bound_freeze({**checked_plan(candidate, "test", None), "pilot_freeze": freeze})

            return validated_run("freeze", key, action, confirm)

        for stage in queue:
            if stage == "environment":
                if sys.version_info < (3, 11):
                    raise ValueError("Python 3.11 or later is required")
                from importlib.metadata import version
                requirements = ROOT / "requirements.txt"
                names = [line.split("==")[0] for line in requirements.read_text().splitlines() if "==" in line]
                completed = simple(stage, ["-m", "pip", "check"], [sys.version, file_hash(requirements),
                                                                 {name: version(name) for name in names}])
            elif stage == "dataset":
                hashes = dataset_artifact_hashes(benchmark.DATA)
                completed = simple(stage, [ROOT / "build_dataset.py", "--dataset", "all", "--validate-only"],
                                   [hashes, file_hash(ROOT / "build_dataset.py")])
            elif stage == "regressions":
                completed = simple(stage, ["-m", "pytest", "-q", ROOT / "tests"], provenance())
            elif stage == "calibration":
                def calibration(log):
                    note = log / "calibration.json"
                    save(note, {"disposition": "unavailable", "reason": "Live calibration is not implemented",
                                "primary_protocol": DETERMINISTIC}, immutable=True)
                    print("Live semantic calibration is unavailable. Deterministic evaluation remains primary.")
                    return note, [note]
                completed = validated_run(stage, DETERMINISTIC, calibration, lambda p: read(p))
            elif stage == "freeze":
                completed = review_freeze()
            else:
                lane, verb = stage.split("_", 1)
                if verb == "plan":
                    completed = planning(stage, lane)
                elif verb == "extract":
                    completed = extract(stage, lane)
                else:
                    completed = derived(stage, lane, verb)
            if not completed:
                return 0
    return 0


def main(argv=None):
    args = parse(argv)
    try:
        return execute(args)
    except KeyboardInterrupt:
        print("Pipeline interrupted. Resume will verify saved outputs and use runner recovery.", file=sys.stderr)
        return 130
    except (OSError, ValueError, TypeError, KeyError, PackageNotFoundError, ModuleNotFoundError,
            subprocess.SubprocessError) as error:
        print(f"pipeline: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
