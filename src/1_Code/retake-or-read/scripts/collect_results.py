import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
DEPLOYED = ROOT / "artifacts" / "bundles" / "deployed"
STEPS = {
    "holdout": (["evaluate"], "reports/holdout/metrics.json"),
    "conditions_fit": (["conditions", "fit", "--manifest-photos", "2000"], "reports/conditions/fit/metrics.json"),
    "external": (["external"], "reports/external/metrics.json"),
    "jpeg": (["jpeg"], "reports/jpeg/metrics.json"),
    "native": (["native"], "reports/native/metrics.json"),
    "cv": (["cv", "--augment", "--captions"], "reports/cv/metrics.json"),
    "stress": (["stress"], "reports/stress/metrics.json"),
    "explain": (["explain", "--grounding", "200"], "reports/explain/metrics.json"),
    "api-baseline": (["api-baseline", "--provider", "local"], "reports/api_baseline/local/metrics__holdout.json"),
    "benchmark": (["benchmark", "--bundle", str(DEPLOYED), "--n", "110"], "reports/benchmark/benchmark.json"),
}


def run_command(args, env):
    print(f"\n=== rr {' '.join(args)} ===", flush=True)
    return subprocess.run(
        [sys.executable, "-m", "retake_or_read.cli", *args], cwd=ROOT, env=env
    ).returncode


def run_steps(names, config, outcomes, resume=False, condition_labels=None, condition_images=None):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    if resume:
        freeze = WORK / "freeze" / "freeze_record.json"
        if freeze.is_file():
            check = subprocess.run(
                [sys.executable, "-c", "from retake_or_read.research.config import load_config; "
                 "from retake_or_read.research.freeze import require_freeze; "
                 "require_freeze(load_config('config/experiment.yaml'))"], cwd=ROOT, env=env
            )
            if check.returncode:
                raise RuntimeError("Existing freeze is invalid. See the validation error above.")
        elif run_command(["run-all"], env):
            raise RuntimeError("Main training failed; available results will be collected.")
    if run_command(["verify-bundle", str(DEPLOYED)], env):
        raise RuntimeError("Bundle verification failed.")
    if condition_labels and condition_images:
        names = [*names, "conditions_evaluate"]
    for name in names:
        if name == "conditions_evaluate":
            command = ["conditions", "evaluate", "--labels", condition_labels, "--images", condition_images,
                       "--model", str(WORK / "conditions" / "conditions_model.json")]
            artifact = "reports/conditions/evaluate/metrics.json"
        else:
            command, artifact = STEPS[name]
        result_path = WORK / artifact
        model_exists = (WORK / "conditions" / "conditions_model.json").is_file()
        if resume and result_path.is_file() and (name != "conditions_fit" or model_exists):
            print(f"Resuming: {name} already has results.", flush=True)
            outcomes[name] = {"exit_code": 0, "artifact_updated": False, "reused": True}
            continue
        before = result_path.stat().st_mtime_ns if result_path.is_file() else None
        args = [*command, "--images", config["paths"]["images"]["val"]] if name == "benchmark" else command
        code = run_command(args, env)
        attempts = [code]
        if code and name in {"native", "cv"}:
            print(f"Retrying {name} with fewer workers and torch threads.", flush=True)
            code = run_command([*args, "--workers", "2", "--torch-threads", "2"], env)
            attempts.append(code)
        updated = result_path.is_file() and result_path.stat().st_mtime_ns != before
        outcomes[name] = {"exit_code": code, "artifact_updated": updated, "command": args, "attempts": attempts}


def summarize_blur(snapshot):
    folder = snapshot / "work" / "reports" / "holdout"
    for source in sorted(folder.glob("predictions__*.csv")):
        counts = Counter()
        with source.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                key = (row["blur"], row["unrecognizable"], row["blur_flag"], row["decision"])
                counts[key] += 1
        destination = folder / source.name.replace("predictions__", "blur_decisions__", 1)
        with destination.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["blur_label", "unrecognizable_label", "blur_flag", "decision", "photos"])
            for group, count in sorted(counts.items()):
                writer.writerow([*group, count])


def collect(outcomes):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    snapshot = ROOT / "results" / stamp
    snapshot.mkdir(parents=True)
    sources = [
        ROOT / "config" / "experiment.yaml",
        *(WORK / name for name in ("eda", "manifest", "freeze", "models", "selection", "thresholds", "reports", "conditions")),
        ROOT / "artifacts" / "bundles",
    ]
    eda = ROOT.parent.parent / "2_EDA"
    for source in (
        eda / "Retake_or_Read_EDA_four_datasets_v2.html",
        eda / "Retake_or_Read_EDA_four_datasets_v2.ipynb",
    ):
        destination = snapshot / "four_dataset_eda" / source.name
        copy_result(source, destination)
    for source in sources:
        copy_result(source, snapshot / source.relative_to(ROOT))
    for source in (WORK / "audits").glob("*/analysis.json"):
        copy_result(source, snapshot / source.relative_to(ROOT))
    summarize_blur(snapshot)

    checks = {
        "project_eda": "work/eda/eda_report.html",
        "four_dataset_eda": "four_dataset_eda/Retake_or_Read_EDA_four_datasets_v2.html",
        "holdout": "work/reports/holdout/metrics.json",
        "conditions_model": "work/conditions/conditions_model.json",
        "conditions_fit": "work/reports/conditions/fit/metrics.json",
        "conditions_evaluate": "work/reports/conditions/evaluate/metrics.json",
        **{
            f"audit_{name}": f"work/audits/{name}/analysis.json"
            for name in ("compression", "lighting", "skin_tone")
        },
        **{name: f"work/{artifact}" for name, (_, artifact) in STEPS.items()},
    }
    coverage = {name: {"path": path, "present": (snapshot / path).is_file()} for name, path in checks.items()}
    for name, outcome in outcomes.items():
        coverage.setdefault(name, {}).update(outcome)
    files = [
        {"path": path.relative_to(snapshot).as_posix(), "bytes": path.stat().st_size}
        for path in sorted(snapshot.rglob("*")) if path.is_file()
    ]
    (snapshot / "inventory.json").write_text(
        json.dumps({"coverage": coverage, "files": files}, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Results saved to {snapshot}")
    for name, record in coverage.items():
        if not record["present"] or (name in outcomes and (record["exit_code"] or not (record["artifact_updated"] or record.get("reused")))):
            print(f"Missing or incomplete: {name}")


def copy_result(source, destination):
    if source.is_dir():
        shutil.copytree(source, destination)
    elif source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def main():
    parser = argparse.ArgumentParser(description="Collect paper results and optionally run local experiments.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-all", action="store_true")
    mode.add_argument("--run", nargs="+", choices=STEPS)
    mode.add_argument("--resume-all", action="store_true", help="train if needed and resume missing experiments")
    parser.add_argument("--condition-labels")
    parser.add_argument("--condition-images")
    args = parser.parse_args()
    if bool(args.condition_labels) != bool(args.condition_images):
        parser.error("provide both --condition-labels and --condition-images")
    names = list(STEPS) if args.run_all or args.resume_all else args.run or []
    outcomes = {}
    failed = False
    try:
        if names or args.condition_labels:
            import yaml

            config = yaml.safe_load((ROOT / "config" / "experiment.yaml").read_text(encoding="utf-8"))
            run_steps(dict.fromkeys(names), config, outcomes, args.resume_all,
                      args.condition_labels, args.condition_images)
    except (Exception, KeyboardInterrupt) as exc:
        print(f"Experiment interrupted: {exc}", file=sys.stderr)
        failed = True
    finally:
        collect(outcomes)
    return int(failed or any(run["exit_code"] or not (run["artifact_updated"] or run.get("reused"))
                             for run in outcomes.values()))


if __name__ == "__main__":
    sys.exit(main())
