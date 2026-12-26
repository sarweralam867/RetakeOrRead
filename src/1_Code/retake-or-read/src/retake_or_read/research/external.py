"""`rr external`: the frozen model on unseen VizWiz-VQA-Grounding and VizWiz-Classification photos.

SRS 1.6 DR-08 and MR-07; evaluation plan 1.2 section 11. Nothing here is tuned. For each
configured dataset the command:

1. reads the annotations, drops every photo that is in the training manifest (fitting,
   tuning or holdout), and optionally draws a seeded sample;
2. scores each remaining photo through the runtime path of the selected frozen bundle
   (decode, orientation, resize, features, scores, decision, issues);
3. reports the decision mix and the share of photos with each issue;
4. compares the score and decision distributions with the stored holdout predictions
   (PSI and Jensen-Shannon distance), when ``rr evaluate`` has written them;
5. scores the proxy labels the dataset supports (``external_data.PROXY_RULES``): AP of the
   matching score, and precision, recall and F1 at the frozen threshold; for the
   unrecognizability proxy, the decision rates of ``metrics.decision_metrics``.

Proxy labels are not human quality labels, so these numbers describe transfer, not accuracy.
Reading the stored holdout predictions is logged in the holdout access log.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..constants import DECISIONS, FLAWS, RETAKE, TARGETS, THRESHOLD_KEYS, UNRECOGNIZABILITY
from ..pipeline import AssessmentPipeline
from .config import ExperimentConfig
from .drift import compare_categories, compare_continuous
from .envinfo import environment_record, write_json
from .external_data import DATASETS, PROXY_RULES, index_images, load_external, proxy_columns, unseen_only
from .freeze import log_holdout_access, require_freeze
from .metrics import average_precision, binary_metrics, decision_metrics
from .stats import wilson_interval

SCORE_COLUMNS = {target: f"score_{target}" for target in TARGETS}


def _progress(items: list[Any], description: str, enabled: bool):
    if not enabled:
        return items
    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover - tqdm is a research dependency
        return items
    return tqdm(items, desc=description, unit="photo")


def score_photos(
    pipeline: AssessmentPipeline, paths: dict[str, Path], names: list[str], *, progress: bool
) -> pd.DataFrame:
    """Scores, decision and issues per photo, through ``assess_bytes`` (no upload limits)."""
    rows = []
    for name in _progress(names, "scoring", progress):
        path = paths.get(name)
        if path is None:
            rows.append({"image": name, "status": "missing"})
            continue
        try:
            result = pipeline.assess_bytes(path.read_bytes(), validate=False)
        except Exception as exc:  # unreadable or corrupt files are counted, not fatal
            rows.append({"image": name, "status": f"unreadable: {type(exc).__name__}"})
            continue
        row: dict[str, Any] = {"image": name, "status": "scored", "decision": result.decision}
        row.update({SCORE_COLUMNS[t]: result.scores[t] for t in TARGETS})
        row["issues"] = " ".join(result.issues)
        rows.append(row)
    return pd.DataFrame(rows)


def proxy_metrics(scored: pd.DataFrame, thresholds: dict[str, float], confidence: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for column in proxy_columns(scored):
        target = column.removeprefix("proxy_")
        frame = scored[scored[column].notna()]
        y = frame[column].to_numpy().astype(int)
        score = frame[SCORE_COLUMNS[target]].to_numpy()
        entry: dict[str, Any] = {"n": len(y), "positives": int(y.sum())}
        entry["average_precision"] = average_precision(y, score) if 0 < y.sum() < len(y) else None
        entry["prevalence"] = wilson_interval(int(y.sum()), len(y), confidence)
        if target == UNRECOGNIZABILITY:
            entry["decisions"] = decision_metrics(y, frame["decision"].to_numpy())
            entry["at_threshold"] = binary_metrics(y, frame["decision"].to_numpy() == RETAKE)
            entry["threshold"] = {"TU": thresholds["TU"]}
        else:
            key = THRESHOLD_KEYS[target]
            entry["at_threshold"] = binary_metrics(y, score >= thresholds[key])
            entry["threshold"] = {key: thresholds[key]}
        out[target] = entry
    return out


def drift_against(reference: pd.DataFrame | None, scored: pd.DataFrame) -> dict[str, Any] | None:
    if reference is None or reference.empty or scored.empty:
        return None
    return {
        "scores": {
            t: compare_continuous(reference[SCORE_COLUMNS[t]].to_numpy(), scored[SCORE_COLUMNS[t]].to_numpy())
            for t in TARGETS
            if SCORE_COLUMNS[t] in reference
        },
        "decisions": compare_categories(
            reference["decision"].tolist(), scored["decision"].tolist(), DECISIONS
        ),
    }


def issue_shares(scored: pd.DataFrame, confidence: float) -> dict[str, Any]:
    n = len(scored)
    issues = scored["issues"].fillna("").str.split()
    return {
        flaw: wilson_interval(int(issues.map(lambda xs, f=flaw: f in xs).sum()), n, confidence)
        for flaw in FLAWS
    }


def _holdout_reference(cfg: ExperimentConfig, record: dict[str, Any]) -> tuple[pd.DataFrame | None, str]:
    path = cfg.work_dir / "reports" / "holdout" / f"predictions__{record['selected']}.csv"
    if not path.is_file():
        return None, "no stored holdout predictions: run `rr evaluate` first to add the drift comparison"
    log_holdout_access(cfg, "external", record, {"reads": "stored holdout predictions", "file": str(path)})
    reference = pd.read_csv(path)
    return reference, str(path)


def run_external_evaluation(
    cfg: ExperimentConfig,
    manifest: pd.DataFrame,
    *,
    names: list[str] | None = None,
    sample: int | None = None,
    progress: bool = True,
    torch_threads: int | None = None,
) -> dict[str, Any]:
    specs = cfg.external_datasets()
    chosen = names or [n for n in DATASETS if n in specs]
    if not chosen:
        raise SystemExit(
            "no external datasets configured: set paths.external.grounding and/or "
            "paths.external.classification in the experiment configuration"
        )
    unknown = [n for n in chosen if n not in specs]
    if unknown:
        raise SystemExit(f"not configured under paths.external: {', '.join(unknown)}")

    record = require_freeze(cfg)
    selected = record["selected"]
    entry = record["bundles"][selected]
    thresholds = entry["thresholds"]
    pipeline = AssessmentPipeline.from_dir(
        entry["path"], expected_manifest_sha256=entry["manifest_sha256"], torch_threads=torch_threads
    )
    reference, reference_source = _holdout_reference(cfg, record)
    confidence = float(cfg.section("evaluation")["confidence"])
    training_names = set(manifest["image_id"].astype(str))
    min_votes = cfg.labels.flaw_min_votes

    results: dict[str, Any] = {}
    for name in chosen:
        spec = specs[name]
        out_dir = cfg.dir("reports", "external", name)
        frame = load_external(name, spec, min_votes=min_votes)
        records_read = len(frame)
        frame, overlap = unseen_only(frame, training_names)
        photos = sorted(frame["image"].unique())
        if sample is not None and sample < len(photos):
            rng = np.random.default_rng(cfg.seed)
            photos = sorted(rng.choice(photos, size=sample, replace=False).tolist())
        paths = index_images(
            spec.get("images") if isinstance(spec.get("images"), list) else [spec.get("images")]
        )
        scored_photos = score_photos(pipeline, paths, photos, progress=progress)
        merged = frame.merge(scored_photos, on="image", how="inner")
        scored = merged[merged["status"] == "scored"].reset_index(drop=True)
        keep = ["image", *[c for c in merged.columns if c.startswith("proxy_")], "status", "decision"]
        keep += [*SCORE_COLUMNS.values(), "issues"]
        merged[[c for c in keep if c in merged]].to_csv(
            out_dir / "predictions.csv", index=False, lineterminator="\n"
        )
        status = scored_photos["status"].value_counts().to_dict() if not scored_photos.empty else {}
        results[name] = {
            "records_read": records_read,
            "photos_in_training_manifest_removed": overlap,
            "photos_selected": len(photos),
            "sampled": sample is not None and sample < len(frame["image"].unique()),
            "photo_status": {str(k): int(v) for k, v in status.items()},
            "photos_scored": int((scored_photos.get("status") == "scored").sum())
            if not scored_photos.empty
            else 0,
            "decisions": (
                compare_categories(scored["decision"].tolist(), scored["decision"].tolist(), DECISIONS)[
                    "new_shares"
                ]
                if not scored.empty
                else {}
            ),
            "issue_shares": issue_shares(scored, confidence) if not scored.empty else {},
            "proxy_rules": PROXY_RULES[name],
            "proxy_metrics": proxy_metrics(scored, thresholds, confidence) if not scored.empty else {},
            "drift_vs_holdout": drift_against(reference, scored),
        }
        (out_dir / "summary.md").write_text(
            cfg.with_data_notice(dataset_markdown(name, results[name], selected)), encoding="utf-8"
        )

    report = {
        "synthetic_data": cfg.synthetic_data,
        "selected": selected,
        "thresholds": thresholds,
        "holdout_reference": reference_source,
        "datasets": results,
        "environment": environment_record(),
    }
    out_root = cfg.dir("reports", "external")
    write_json(out_root / "metrics.json", report)
    text = "\n\n".join(dataset_markdown(n, results[n], selected) for n in chosen)
    (out_root / "summary.md").write_text(
        cfg.with_data_notice(f"# Unseen-dataset evaluation\n\nReference: {reference_source}\n\n{text}"),
        encoding="utf-8",
    )
    return report


# Report text
def _pct(value: float | None) -> str:
    return "n/a" if value is None or value != value else f"{100 * value:.1f}%"


def _num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None or value != value else f"{value:.{digits}f}"


def dataset_markdown(name: str, result: dict[str, Any], selected: str) -> str:
    title = {"grounding": "VizWiz-VQA-Grounding", "classification": "VizWiz-Classification"}.get(name, name)
    lines = [
        f"## {title} (unseen photos, pipeline {selected})",
        "",
        f"Records read: {result['records_read']:,}. Photos also in the training manifest, removed: "
        f"{result['photos_in_training_manifest_removed']:,}. Photos scored: {result['photos_scored']:,}"
        f" of {result['photos_selected']:,} selected{' (seeded sample)' if result['sampled'] else ''}.",
        "",
        "| Decision | Share |",
        "|---|---|",
        *[f"| {d} | {_pct(v)} |" for d, v in result["decisions"].items()],
        "",
        "| Issue | Photos flagged | Share |",
        "|---|---|---|",
        *[
            f"| {flaw} | {v['numerator']:,} | {_pct(v['value'])} |"
            for flaw, v in result["issue_shares"].items()
        ],
    ]
    drift = result["drift_vs_holdout"]
    if drift:
        lines += [
            "",
            "Distribution shift against the holdout predictions (deciles of the holdout scores):",
            "",
            "| Score | PSI | Reading | JSD | Holdout median | This set median |",
            "|---|---|---|---|---|---|",
            *[
                f"| {t} | {_num(v['psi'])} | {v['psi_reading']} | {_num(v['jsd'])} | "
                f"{_num(v['reference_median'])} | {_num(v['new_median'])} |"
                for t, v in drift["scores"].items()
            ],
            f"| decision | {_num(drift['decisions']['psi'])} | {drift['decisions']['psi_reading']} | "
            f"{_num(drift['decisions']['jsd'])} | | |",
        ]
    else:
        lines += ["", "No drift comparison: the holdout predictions are not stored yet (`rr evaluate`)."]
    if result["proxy_metrics"]:
        lines += [
            "",
            "Proxy labels (not human quality labels):",
            "",
            "| Proxy | n | Positives | AP | Precision | Recall | F1 at frozen threshold |",
            "|---|---|---|---|---|---|---|",
        ]
        for target, m in result["proxy_metrics"].items():
            at = m["at_threshold"]
            lines.append(
                f"| {target} | {m['n']:,} | {m['positives']:,} | {_num(m['average_precision'])} | "
                f"{_pct(at['precision'])} | {_pct(at['recall'])} | {_num(at['f1'])} |"
            )
        if UNRECOGNIZABILITY in result["proxy_metrics"]:
            d = result["proxy_metrics"][UNRECOGNIZABILITY]["decisions"]["unnecessary_retake_rate"]
            lines += [
                "",
                f"Retake on photos the proxy marks recognizable (proxy unnecessary-retake rate): "
                f"{d['numerator']:,} of {d['denominator']:,} ({_pct(d['value'])}).",
            ]
    lines += ["", *[f"* Proxy rule, {k}: {v}" for k, v in result["proxy_rules"].items()]]
    return "\n".join(lines)
