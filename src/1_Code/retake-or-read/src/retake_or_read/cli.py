"""The ``rr`` command: research workflow, audits, benchmark and the web service.

Order of the research workflow (run from the project root):

    rr manifest      dataset manifest, split and audits           (SRS DR-01 to DR-06)
    rr eda           exploratory data analysis                    (DR-07)
                     (`rr eda --labels-only` needs no photos and no manifest)
    rr extract       features of every candidate, fit and tune    (MR-01, MR-02, MR-04)
    rr train         scaler and one classifier per target         (MR-03)
    rr select        long-edge size and pipeline, on tuning data  (MR-04, SDD 3.5)
    rr thresholds    TL, TU and the six flaw thresholds on tuning (THR-01 to THR-03)
    rr freeze        bundles and freeze record                    (THR-03)
    rr evaluate      holdout evaluation, read once                (MR-05, MR-06, THR-04)
    rr jpeg          JPEG compression experiment                  (plan 7.1, 7.2)
    rr native        native-resolution patch experiment           (plan 7.3)
    rr audit ...     human-review samples and their analysis      (plan 7.4, 8.1, 8.2)
    rr external      frozen model on unseen Grounding and
                     Classification photos, PSI/JSD, proxy labels (DR-08, MR-07; plan 11)
    rr api-baseline  existing image-quality APIs as baselines     (EXT-08; plan 12)
    rr cv            stratified group 5-fold CV, model sweep,
                     hybrid, ensemble, synthetic augmentation     (plan 14)
    rr stress        dose-response to synthetic flaws             (DR-09; plan 13)
    rr explain       Grad-CAM and saliency maps, IoU with answer
                     regions                                      (MR-08; plan 15)
    rr conditions    rain, dust, water, old, blurry and degraded:
                     analyze photos, fit the model, evaluate it   (EXT-09)

Modules are imported inside each command so that ``rr serve`` works with the runtime
dependencies alone.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

DEFAULT_CONFIG = "config/experiment.yaml"


def _config(args: argparse.Namespace):
    from .research.config import load_config

    path = args.config
    if path == DEFAULT_CONFIG and not os.path.isfile(path):
        raise SystemExit(f"{path} not found. Run `rr` from the project root or pass --config.")
    return load_config(path)


def _manifest(cfg):
    from .research.manifest import load_manifest

    return load_manifest(cfg)


def _print(payload: Any) -> None:
    from .research.envinfo import _clean

    print(json.dumps(_clean(payload), indent=2, default=str))


# Research commands
def cmd_manifest(args: argparse.Namespace) -> int:
    from .research.manifest import build_manifest

    result = build_manifest(_config(args), workers=args.workers, progress=not args.no_progress)
    _print({"manifest": result["path"], **result["meta"]})
    for name, check in result["audit"]["checks"].items():
        print(f"  {'PASS' if check['passed'] else 'FAIL'}  {name}")
    if not result["audit"]["all_passed"]:
        print("At least one audit check failed. See manifest/audit.json before continuing.", file=sys.stderr)
        return 2
    return 0


def cmd_eda(args: argparse.Namespace) -> int:
    from .research.eda import run_eda, summary_text
    from .research.manifest import manifest_path

    cfg = _config(args)
    manifest = None
    if not args.labels_only:
        if manifest_path(cfg).is_file():
            manifest = _manifest(cfg)
        else:
            print(
                "No manifest yet, so this run reads the label files only. "
                "Run `rr manifest` first to include the photos.",
                file=sys.stderr,
            )
    try:
        summary = run_eda(
            cfg,
            manifest,
            workers=args.workers,
            progress=not args.no_progress,
            with_image_stats=not args.skip_image_stats,
            sample=args.sample,
            also=args.also,
            refresh=args.refresh,
            examples=not args.no_examples,
        )
    except (FileNotFoundError, ValueError) as exc:  # a missing label file or folder, a bad --also
        print(f"rr eda: {exc}", file=sys.stderr)
        return 1
    print(summary_text(summary))
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    from .research.extract import extract_for_candidates

    cfg = _config(args)
    candidates = cfg.candidates if not args.candidates else tuple(cfg.candidate(n) for n in args.candidates)
    extract_for_candidates(
        cfg,
        _manifest(cfg),
        candidates,
        ("fit", "tune"),
        workers=args.workers,
        progress=not args.no_progress,
        torch_threads=args.torch_threads,
        force=args.force,
    )
    print(f"Features cached under {cfg.work_dir / 'features'} for: {', '.join(c.name for c in candidates)}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .research.train import train_all

    cfg = _config(args)
    records = train_all(cfg, _manifest(cfg))
    for record in records:
        flags = ", ".join(
            f"{t}: {v['iterations']} iterations{'' if v['converged'] else ' (NOT CONVERGED)'}"
            for t, v in record["targets"].items()
        )
        print(f"{record['candidate']}: fitted on {record['n_fit']} photos; {flags}")
    return 0 if all(v["converged"] for r in records for v in r["targets"].values()) else 2


def cmd_select(args: argparse.Namespace) -> int:
    from .research.selection import run_selection

    cfg = _config(args)
    result = run_selection(
        cfg, _manifest(cfg), skip_latency=args.skip_latency, torch_threads=args.torch_threads
    )
    print((cfg.work_dir / "selection" / "selection.md").read_text(encoding="utf-8"))
    if not result["latency_measured"]:
        print(
            "Latency was not measured: the speed tie-break of SDD 3.5 could not be applied.", file=sys.stderr
        )
    return 0


def cmd_thresholds(args: argparse.Namespace) -> int:
    from .research.freeze import run_thresholds

    cfg = _config(args)
    results = run_thresholds(cfg, _manifest(cfg))
    for name, payload in results.items():
        summary = payload["summary"]
        print(f"{name}: {payload['thresholds']}")
        print(
            f"  tuning retake recall {summary['TU']['retake_recall']['numerator']}/{summary['TU']['retake_recall']['denominator']}, "
            f"unnecessary retakes {summary['TU']['unnecessary_retake_rate']['numerator']}/{summary['TU']['unnecessary_retake_rate']['denominator']}, "
            f"Unsure share {summary['tuning_decisions']['unsure_share']['numerator']}/{summary['tuning_decisions']['unsure_share']['denominator']}"
        )
    return 0


def cmd_freeze(args: argparse.Namespace) -> int:
    from .research.freeze import run_freeze

    cfg = _config(args)
    record = run_freeze(cfg, _manifest(cfg))
    print(
        f"Frozen {record['frozen_utc']}. Selected: {record['selected']}. Deployed bundle: {record['deployed_bundle']}"
    )
    print(f"Pin this in deployment: RR_BUNDLE_MANIFEST_SHA256={record['deployed_manifest_sha256']}")
    return 0


def cmd_new_experiment(args: argparse.Namespace) -> int:
    from .research.freeze import start_new_experiment

    target = start_new_experiment(_config(args), args.reason)
    print(f"Archived the previous freeze, thresholds and reports to {target}. Re-run from `rr train`.")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from .research.evaluate import run_holdout_evaluation

    cfg = _config(args)
    run_holdout_evaluation(
        cfg,
        _manifest(cfg),
        workers=args.workers,
        progress=not args.no_progress,
        torch_threads=args.torch_threads,
    )
    print((cfg.work_dir / "reports" / "holdout" / "summary.md").read_text(encoding="utf-8"))
    return 0


def cmd_jpeg(args: argparse.Namespace) -> int:
    from .research.jpeg_experiment import run_jpeg_experiment

    cfg = _config(args)
    run_jpeg_experiment(
        cfg,
        _manifest(cfg),
        names=args.bundles or None,
        workers=args.workers,
        progress=not args.no_progress,
        torch_threads=args.torch_threads,
    )
    print((cfg.work_dir / "reports" / "jpeg" / "summary.md").read_text(encoding="utf-8"))
    return 0


def cmd_native(args: argparse.Namespace) -> int:
    from .research.native_patch import run_native_experiment

    cfg = _config(args)
    run_native_experiment(cfg, _manifest(cfg), workers=args.workers, progress=not args.no_progress)
    print((cfg.work_dir / "reports" / "native" / "summary.md").read_text(encoding="utf-8"))
    return 0


def cmd_external(args: argparse.Namespace) -> int:
    from .research.external import run_external_evaluation

    cfg = _config(args)
    run_external_evaluation(
        cfg,
        _manifest(cfg),
        names=args.datasets,
        sample=args.sample,
        progress=not args.no_progress,
        torch_threads=args.torch_threads,
    )
    print((cfg.work_dir / "reports" / "external" / "summary.md").read_text(encoding="utf-8"))
    return 0


def cmd_api_baseline(args: argparse.Namespace) -> int:
    from .research.api_baseline import run_api_baseline

    cfg = _config(args)
    run_api_baseline(
        cfg,
        _manifest(cfg),
        args.provider,
        split=args.split,
        sample=None if args.sample == 0 else args.sample,
        allow_upload=args.allow_upload,
        progress=not args.no_progress,
    )
    path = cfg.work_dir / "reports" / "api_baseline" / args.provider / f"summary__{args.split}.md"
    print(path.read_text(encoding="utf-8"))
    return 0


def _caption_files(cfg, wanted: bool) -> list[str] | None:
    if not wanted:
        return None
    files = cfg.raw["paths"].get("captions") or []
    files = [files] if isinstance(files, str) else list(files)
    if not files:
        raise SystemExit(
            "--captions needs paths.captions: the VizWiz-Captions annotation file(s) of the training photos"
        )
    return files


def cmd_cv(args: argparse.Namespace) -> int:
    from .research.cv import run_cross_validation

    cfg = _config(args)
    run_cross_validation(
        cfg,
        _manifest(cfg),
        folds=args.folds,
        candidates=args.candidates,
        models=args.models,
        augment=args.augment,
        augment_max=args.augment_max,
        captions=_caption_files(cfg, args.captions),
        progress=not args.no_progress,
    )
    print((cfg.work_dir / "reports" / "cv" / "summary.md").read_text(encoding="utf-8"))
    return 0


def cmd_stress(args: argparse.Namespace) -> int:
    from .research.stress import run_stress_test

    cfg = _config(args)
    run_stress_test(
        cfg, _manifest(cfg), photos=args.photos, bundle=args.bundle, progress=not args.no_progress
    )
    print((cfg.work_dir / "reports" / "stress" / "summary.md").read_text(encoding="utf-8"))
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    from .research.explain import run_explain

    cfg = _config(args)
    run_explain(
        cfg,
        _manifest(cfg),
        bundle=args.bundle,
        per_target=args.per_target,
        grounding=args.grounding,
        progress=not args.no_progress,
    )
    print((cfg.work_dir / "reports" / "explain" / "summary.md").read_text(encoding="utf-8"))
    return 0


def cmd_conditions(args: argparse.Namespace) -> int:
    from .conditions import CONDITION_LABELS, CONDITIONS, ConditionAnalyzer, ConditionModel, condition_cues

    action = args.conditions_command
    if action == "analyze":
        from pathlib import Path

        from .imaging import decode_rgb

        analyzer = ConditionAnalyzer.from_path(args.model)
        results = []
        for name in args.photos:
            cues = condition_cues(decode_rgb(Path(name).read_bytes()))
            report = analyzer.analyze_cues(cues)
            entry: dict[str, Any] = {"photo": name, **report.to_response()}
            if args.explain:
                parts = analyzer.model.contributions(cues)
                entry["evidence"] = {c: [[cue, round(v, 3)] for cue, v in parts[c][:3]] for c in CONDITIONS}
            results.append(entry)
        if args.json:
            _print(results if len(results) > 1 else results[0])
            return 0
        for entry in results:
            print(entry["photo"])
            for condition in CONDITIONS:
                item = entry["conditions"][condition]
                mark = "DETECTED" if item["detected"] else ""
                line = f"  {CONDITION_LABELS[condition]:<50} {item['confidence']:6.1%}  {mark}"
                print(line.rstrip())
                if args.explain:
                    evidence = ", ".join(f"{cue} {value:+.2f}" for cue, value in entry["evidence"][condition])
                    print(f"      {evidence}")
            detected = entry["detected_conditions"]
            print("  detected: " + (", ".join(detected) if detected else "none"))
        return 0

    from .research.conditions_fit import (
        evaluate_on_labels,
        fit_condition_model,
        folder_photos,
        manifest_photos,
        read_labels,
        sample_photos,
        synthetic_table,
        write_report,
    )

    if action == "fit":
        from pathlib import Path

        if args.manifest_photos:
            cfg = _config(args)
            photos, _ = manifest_photos(cfg, _manifest(cfg), args.manifest_photos, args.seed)
            source = f"{len(photos)} clear fitting photos of the manifest"
        elif args.images:
            photos, _ = folder_photos(args.images)
            source = f"{len(photos)} photos from {', '.join(args.images)}"
        else:
            photos, _ = sample_photos()
            source = (
                "the six natural colour sample photos of scikit-image (a stand-in for clear dataset photos)"
            )
        table = synthetic_table(
            photos, bases=args.bases, seed=args.seed, workers=args.workers, progress=not args.no_progress
        )
        provenance = {
            "fitted_on": "synthetic conditions added to clear photos (research/condition_synth.py)",
            "clear_photos": source,
            "bases": args.bases,
            "seed": args.seed,
            "note": "Confidences assume each condition is as likely as not. Validate on labelled real photos "
            "with `rr conditions evaluate` before quoting accuracy.",
        }
        model, report = fit_condition_model(table, c=args.C, provenance=provenance)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        model.save(out)
        report_dir = Path(args.report)
        report_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(report_dir / "synthetic_samples.csv", index=False)
        summary = write_report(
            {**report, "clear_photos": source}, report_dir, "Condition model fitted on synthetic conditions"
        )
        print(summary.read_text(encoding="utf-8"))
        print(f"model written to {out}")
        return 0

    if action == "evaluate":
        from pathlib import Path

        import pandas as pd

        model = ConditionModel.load(args.model)
        report = evaluate_on_labels(model, read_labels(args.labels), args.images)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(report.pop("per_photo")).to_csv(out / "per_photo.csv", index=False)
        summary = write_report(report, out, f"Condition model on {report['photos']} labelled photos")
        print(summary.read_text(encoding="utf-8"))
        return 0
    raise SystemExit(f"unknown conditions command {action}")


def cmd_audit(args: argparse.Namespace) -> int:
    from .research import audits

    cfg = _config(args)
    action = args.audit_command
    if action == "sample-compression":
        _print(
            audits.sample_compression(
                cfg,
                _manifest(cfg),
                n=args.n,
                seed=args.seed,
                quality=args.quality,
                unrecognizable_share=args.unrecognizable_share,
            )
        )
    elif action == "analyze-compression":
        _print(audits.analyze_compression(cfg, args.ratings))
    elif action == "sample-lighting":
        _print(
            audits.sample_lighting(cfg, _manifest(cfg), n=args.n, seed=args.seed, stratified=args.stratified)
        )
    elif action == "analyze-lighting":
        _print(audits.analyze_lighting(cfg, args.ratings))
    elif action == "sample-skin":
        _print(audits.sample_skin(cfg, _manifest(cfg), n=args.n, seed=args.seed))
    elif action == "analyze-skin":
        _print(audits.analyze_skin(cfg, args.ratings, model=args.model))
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from .research.benchmark import run_benchmark

    result = run_benchmark(
        args.bundle,
        args.images,
        n_images=args.n,
        warmup=args.warmup,
        out_dir=args.out,
        url=args.url,
        torch_threads=args.torch_threads,
    )
    _print(
        {
            k: result[k]
            for k in (
                "processing",
                "throughput_images_per_second",
                "error_rate",
                "stages",
                "nfr_04",
                "ext_02",
            )
            if k in result
        }
        | ({"http_end_to_end": result["http_end_to_end"]} if "http_end_to_end" in result else {})
    )
    return 0


def cmd_verify_bundle(args: argparse.Namespace) -> int:
    from .bundle import load_bundle
    from .errors import BundleError

    try:
        bundle = load_bundle(args.bundle, args.manifest_sha256)
    except BundleError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2
    _print(bundle.public_info())
    return 0


def cmd_demo_bundle(args: argparse.Namespace) -> int:
    from .research.synthetic import make_demo_bundle

    _print(make_demo_bundle(args.out, seed=args.seed, progress=not args.no_progress))
    print(
        "This model was trained on synthetic images. It only lets the application run; it is not a research result."
    )
    return 0


def cmd_synth_data(args: argparse.Namespace) -> int:
    from pathlib import Path

    from .research.synthetic import generate_dataset, generate_external

    result = {
        k: v
        for k, v in generate_dataset(args.out, n_train=args.n_train, n_val=args.n_val, seed=args.seed).items()
        if k != "planted"
    }
    if args.n_external:
        result["external"] = generate_external(
            Path(args.out) / "external",
            n_grounding=args.n_external,
            n_classification=args.n_external,
            seed=args.seed + 1,
            overlap_from=args.out,
        )
    _print(result)
    return 0


def cmd_run_all(args: argparse.Namespace) -> int:
    for step in (
        cmd_manifest,
        cmd_eda,
        cmd_extract,
        cmd_train,
        cmd_select,
        cmd_thresholds,
        cmd_freeze,
        cmd_evaluate,
    ):
        print(f"\n=== rr {step.__name__[4:].replace('_', '-')} ===", flush=True)
        code = step(args)
        if code != 0:
            print(f"Stopped: `{step.__name__[4:]}` reported a problem.", file=sys.stderr)
            return code
    return 0


# Service
def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    if args.bundle:
        os.environ["RR_BUNDLE_DIR"] = args.bundle
    # Each process would create its own queue and inference worker (SDD 7.1).
    uvicorn.run(
        "retake_or_read.service.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        workers=1,
        proxy_headers=args.behind_proxy,
        forwarded_allow_ips=args.forwarded_allow_ips if args.behind_proxy else None,
        log_level=os.environ.get("RR_LOG_LEVEL", "info").lower(),
        access_log=False,  # the application writes its own request log, without client addresses
        server_header=False,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
    )
    return 0


# Argument parsing
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rr", description="Retake or Read: research workflow and web service."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def research(name: str, handler, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument(
            "--config", default=DEFAULT_CONFIG, help=f"experiment configuration (default: {DEFAULT_CONFIG})"
        )
        p.add_argument(
            "--workers",
            type=int,
            default=min(8, os.cpu_count() or 2),
            help="threads for reading and decoding images",
        )
        p.add_argument(
            "--torch-threads", type=int, default=None, help="CPU threads for the CNN (default: all)"
        )
        p.add_argument("--no-progress", action="store_true", help="do not show progress bars")
        p.set_defaults(
            handler=handler,
            skip_image_stats=False,
            candidates=None,
            force=False,
            skip_latency=False,
            labels_only=False,
            sample=None,
            also=None,
            refresh=False,
            no_examples=False,
        )
        return p

    research("manifest", cmd_manifest, "build the dataset manifest, the fixed split and the audits")
    p = research("eda", cmd_eda, "exploratory data analysis: figures, tables, findings and a report")
    p.add_argument(
        "--labels-only",
        action="store_true",
        help="read the two label files only; needs no photos and no manifest",
    )
    p.add_argument(
        "--sample",
        type=int,
        metavar="N",
        help="measure a random sample of N photos instead of all (a quick first pass)",
    )
    p.add_argument(
        "--also",
        action="append",
        metavar="NAME=FOLDER",
        help="describe another folder of images beside the dataset; may be repeated",
    )
    p.add_argument(
        "--skip-image-stats", action="store_true", help="skip the per-photo brightness and sharpness pass"
    )
    p.add_argument("--no-examples", action="store_true", help="do not write the sheets of example photos")
    p.add_argument(
        "--refresh", action="store_true", help="measure every photo again instead of using the cache"
    )
    p = research("extract", cmd_extract, "extract and cache features for the fitting and tuning partitions")
    p.add_argument("--candidates", nargs="+", help="only these candidates")
    p.add_argument("--force", action="store_true", help="recompute even if cached")
    research("train", cmd_train, "fit the scaler and one classifier per target for every candidate")
    p = research("select", cmd_select, "choose the long-edge size and the pipeline on tuning data")
    p.add_argument(
        "--skip-latency",
        action="store_true",
        help="do not measure latency (the speed tie-break then cannot be applied)",
    )
    research("thresholds", cmd_thresholds, "select TL, TU and the flaw thresholds on tuning data")
    research("freeze", cmd_freeze, "write the model bundles and the freeze record")
    research("evaluate", cmd_evaluate, "evaluate the frozen models on the holdout")
    p = research("jpeg", cmd_jpeg, "JPEG compression experiment on the holdout")
    p.add_argument("--bundles", nargs="+", help="frozen bundles to test (default: the selected one)")
    research("native", cmd_native, "native-resolution patch experiment with the block-boundary ablation")
    p = research(
        "external", cmd_external, "evaluate the frozen model on unseen Grounding/Classification photos"
    )
    p.add_argument(
        "--datasets", nargs="+", choices=["grounding", "classification"], help="default: every configured one"
    )
    p.add_argument("--sample", type=int, metavar="N", help="score a seeded sample of N photos per dataset")
    p = research("cv", cmd_cv, "k-fold cross-validation and model comparison on fitting + tuning photos")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--candidates", nargs="+", help="only these candidates (default: all)")
    p.add_argument(
        "--models",
        nargs="+",
        choices=["logreg_C0.1", "logreg_C1", "logreg_C10", "random_forest", "hist_gb"],
        help="default: all five",
    )
    p.add_argument("--augment", action="store_true", help="also train logreg_C1 with synthetic-flaw copies")
    p.add_argument("--augment-max", type=int, default=1500, help="clear photos copied (default: 1500)")
    p.add_argument(
        "--captions", action="store_true", help="also train with the caption weak label (paths.captions)"
    )
    p = research("stress", cmd_stress, "dose-response of the frozen model to synthetic flaws (tuning photos)")
    p.add_argument("--photos", type=int, default=200, help="clear tuning photos (default: 200)")
    p.add_argument("--bundle", help="bundle folder (default: the selected frozen bundle)")
    p = research("explain", cmd_explain, "Grad-CAM and saliency maps for a CNN bundle")
    p.add_argument("--bundle", help="bundle folder (default: a frozen CNN bundle)")
    p.add_argument("--per-target", type=int, default=4, help="photos per target sheet (default: 4)")
    p.add_argument(
        "--grounding",
        type=int,
        default=0,
        metavar="N",
        help="IoU with answer regions on N unseen Grounding photos",
    )
    p = research("api-baseline", cmd_api_baseline, "score labelled photos with an existing image-quality API")
    p.add_argument("--provider", required=True, choices=["local", "rekognition", "google", "sightengine"])
    p.add_argument("--split", default="holdout", choices=["tune", "holdout"], help="default: holdout")
    p.add_argument("--sample", type=int, default=300, help="photos to score; 0 means all (default: 300)")
    p.add_argument(
        "--allow-upload",
        action="store_true",
        help="confirm that dataset photos may be sent to the provider (needed for cloud providers)",
    )
    p = research(
        "run-all",
        cmd_run_all,
        "manifest, eda, extract, train, select, thresholds, freeze and evaluate in order",
    )
    p.add_argument("--skip-latency", action="store_true")
    p.add_argument("--skip-image-stats", action="store_true")
    p = research(
        "new-experiment",
        cmd_new_experiment,
        "archive the current freeze so that tuning can be redone (recorded, with a reason)",
    )
    p.add_argument("--reason", required=True, help="why a new experiment is started; stored with the archive")

    p = research("audit", cmd_audit, "human-review audits")
    audit_commands = p.add_subparsers(dest="audit_command", required=True)

    def audit_command(name: str, help_text: str) -> argparse.ArgumentParser:
        """One audit step. `--config` is accepted before or after its name."""
        parser = audit_commands.add_parser(name, help=help_text)
        parser.add_argument("--config", default=argparse.SUPPRESS, help="experiment configuration")
        return parser

    a = audit_command("sample-compression", "draw the compression review sample and write blinded sheets")
    a.add_argument("--n", type=int, default=100, help="photos in the sample (default: 100)")
    a.add_argument(
        "--seed", type=int, default=None, help="sampling seed (default: derived from the project seed)"
    )
    a.add_argument(
        "--quality", type=int, default=25, help="JPEG quality of the compressed version (default: 25)"
    )
    a.add_argument(
        "--unrecognizable-share",
        type=float,
        default=None,
        help="stratify: share of the sample drawn from unrecognizable photos",
    )
    a = audit_command("analyze-compression", "analyse completed compression review sheets")
    a.add_argument("--ratings", nargs="+", required=True, help="one CSV per reviewer")
    a = audit_command("sample-lighting", "draw the lighting audit sample")
    a.add_argument("--n", type=int, default=200, help="photos in the sample (default: 200)")
    a.add_argument(
        "--seed", type=int, default=None, help="sampling seed (default: derived from the project seed)"
    )
    a.add_argument(
        "--stratified", action="store_true", help="half with a darkness label, half without (recommended)"
    )
    a = audit_command("analyze-lighting", "analyse completed lighting sheets")
    a.add_argument("--ratings", nargs="+", required=True, help="one CSV per reviewer")
    a = audit_command("sample-skin", "draw the perceived skin tone screening sample")
    a.add_argument("--n", type=int, default=500, help="photos in the sample (default: 500)")
    a.add_argument(
        "--seed", type=int, default=None, help="sampling seed (default: derived from the project seed)"
    )
    a = audit_command("analyze-skin", "analyse the three reviewers' skin tone sheets")
    a.add_argument("--ratings", nargs="+", required=True, help="one CSV per reviewer")
    a.add_argument(
        "--model", default=None, help="frozen bundle whose decisions are audited (default: the selected one)"
    )

    p = sub.add_parser(
        "conditions",
        help="rain, dust, water, old, blurry and degraded: analyze photos, fit or evaluate the model",
    )
    condition_commands = p.add_subparsers(dest="conditions_command", required=True)
    c = condition_commands.add_parser("analyze", help="predicted conditions with confidence for each photo")
    c.add_argument("photos", nargs="+", help="JPEG or PNG files")
    c.add_argument("--model", default=None, help="condition model JSON (default: the packaged model)")
    c.add_argument("--json", action="store_true", help="print JSON instead of a table")
    c.add_argument(
        "--explain", action="store_true", help="also show the three cues that weigh most per condition"
    )
    c.set_defaults(handler=cmd_conditions)
    c = condition_commands.add_parser(
        "fit", help="fit the condition model on synthetic conditions over clear photos"
    )
    c.add_argument(
        "--images", nargs="+", default=None, help="folders of clear JPEG or PNG photos to start from"
    )
    c.add_argument(
        "--manifest-photos",
        type=int,
        default=0,
        help="use this many clear fitting photos of the manifest (needs the dataset and --config)",
    )
    c.add_argument(
        "--config", default=DEFAULT_CONFIG, help="experiment configuration (with --manifest-photos)"
    )
    c.add_argument("--bases", type=int, default=600, help="random crops of the clear photos (7 samples each)")
    c.add_argument("--seed", type=int, default=713)
    c.add_argument("--C", type=float, default=1.0, help="inverse regularization strength of the regressions")
    c.add_argument("--workers", type=int, default=None, help="processes for the synthetic samples")
    c.add_argument(
        "--out", default="work/conditions/conditions_model.json", help="where the model is written"
    )
    c.add_argument("--report", default="work/reports/conditions/fit", help="folder for the fit report")
    c.add_argument("--no-progress", action="store_true")
    c.set_defaults(handler=cmd_conditions)
    c = condition_commands.add_parser(
        "evaluate", help="AUROC, AP and detection rates on photos with human labels"
    )
    c.add_argument(
        "--labels", required=True, help="CSV: image, then 0/1 per condition (optionally annotator)"
    )
    c.add_argument("--images", required=True, help="folder holding the labelled photos")
    c.add_argument("--model", default=None, help="condition model JSON (default: the packaged model)")
    c.add_argument("--out", default="work/reports/conditions/evaluate", help="folder for the report")
    c.set_defaults(handler=cmd_conditions)

    p = sub.add_parser("benchmark", help="CPU latency, memory and size of a bundle on this machine")
    p.add_argument("--bundle", required=True)
    p.add_argument("--images", required=True, help="folder with JPEG or PNG photos")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--out", default="work/reports/benchmark")
    p.add_argument(
        "--url", default=None, help="also time full HTTP requests, e.g. http://127.0.0.1:8000/api/v1/assess"
    )
    p.add_argument("--torch-threads", type=int, default=None)
    p.set_defaults(handler=cmd_benchmark)

    p = sub.add_parser("verify-bundle", help="check a model bundle against its checksum manifest")
    p.add_argument("bundle")
    p.add_argument("--manifest-sha256", default=None, help="expected SHA-256 of MANIFEST.json")
    p.set_defaults(handler=cmd_verify_bundle)

    p = sub.add_parser(
        "demo-bundle", help="write a model trained on synthetic images so the application can run"
    )
    p.add_argument("--out", default="artifacts/bundles/demo")
    p.add_argument("--seed", type=int, default=713)
    p.add_argument("--no-progress", action="store_true")
    p.set_defaults(handler=cmd_demo_bundle)

    p = sub.add_parser("synth-data", help="write a small synthetic dataset in the official layout")
    p.add_argument("out")
    p.add_argument("--n-train", type=int, default=400)
    p.add_argument("--n-val", type=int, default=160)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--n-external",
        type=int,
        default=0,
        help="also write stand-ins for the Grounding and Classification sets, N photos each",
    )
    p.set_defaults(handler=cmd_synth_data)

    p = sub.add_parser("serve", help="run the web application and API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument(
        "--bundle",
        default=None,
        help="model bundle directory (default: RR_BUNDLE_DIR or artifacts/bundles/deployed)",
    )
    p.add_argument(
        "--behind-proxy", action="store_true", help="trust X-Forwarded-* headers from the reverse proxy"
    )
    p.add_argument(
        "--forwarded-allow-ips",
        default="127.0.0.1",
        help="proxy addresses whose forwarded headers are trusted",
    )
    p.add_argument(
        "--ssl-certfile",
        default=None,
        help="serve HTTPS directly with this certificate (for a phone demo on the local network)",
    )
    p.add_argument("--ssl-keyfile", default=None, help="private key for --ssl-certfile")
    p.set_defaults(handler=cmd_serve)
    return parser


# Packages that only some commands need, and the extra that installs each.
OPTIONAL_PACKAGES = {
    "pandas": "research",
    "sklearn": "research",
    "scipy": "research",
    "matplotlib": "research",
    "yaml": "research",
    "tqdm": "research",
    "psutil": "research",
    "torch": "deep",
    "torchvision": "deep",
}


def main(argv: list[str] | None = None) -> int:
    from .errors import BundleError

    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args) or 0)
    except KeyboardInterrupt:
        return 130
    except ModuleNotFoundError as exc:
        extra = OPTIONAL_PACKAGES.get(exc.name or "")
        if extra is None:
            raise  # not an optional dependency: a real defect, show where
        print(
            f"Error: this command needs the '{exc.name}' package. Install it with: pip install -e \".[{extra}]\"",
            file=sys.stderr,
        )
        return 1
    except (BundleError, FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
