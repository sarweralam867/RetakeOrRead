"""Final holdout evaluation with frozen models and thresholds (SRS MR-05, MR-06, THR-04; plan 6, 8.1, 9, 10).

Reads the official validation images exactly once per frozen bundle, never tunes
anything, and reports:

* per target: AP, precision, recall and F1 at the frozen cutoffs, with counts;
* the three-state decision: retake recall, unnecessary-retake rate (met or unmet against
  the 10% target), Unsure share, Retake precision, each with numerator and denominator;
* the seeded random baseline built from fitting-set prevalence;
* subgroup recall for dark-and-unrecognizable photos, with Wilson intervals;
* the label-based lighting comparison with Fisher's exact test;
* paired bootstrap intervals and McNemar's test between the two pipelines;
* AP against the dataset authors' 2-vote unrecognizable label, as a sensitivity check.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..constants import (
    CONTINUE,
    LABEL_COLUMN,
    RETAKE,
    TARGETS,
    THRESHOLD_KEYS,
    UNRECOGNIZABILITY,
    UNSURE,
)
from ..pipeline import AssessmentPipeline
from .config import ExperimentConfig
from .envinfo import environment_record, write_json
from .extract import ComputerPool, base_specs, extract_split, load_matrix
from .freeze import frozen_bundle_dirs, log_holdout_access, require_freeze
from .manifest import FIT, HOLDOUT, split_frame
from .metrics import average_precision, binary_metrics, decision_metrics, f1_score, roc_auc
from .stats import fisher_exact, level_text, mcnemar_exact, paired_bootstrap, wilson_interval

SCORE_COLUMNS = {target: f"score_{target}" for target in TARGETS}
LABEL_COLUMNS = {target: LABEL_COLUMN[target] for target in TARGETS}


def reports_dir(cfg: ExperimentConfig, *parts: str) -> Path:
    return cfg.dir("reports", *parts)


def predict_frame(pipeline: AssessmentPipeline, rows: pd.DataFrame, features: np.ndarray) -> pd.DataFrame:
    """Scores, decision and flags for every row, through the runtime scoring and decision code."""
    scores = pipeline.scores_from_features(features)
    assessed = [pipeline.assess_scores(scores[i]) for i in range(scores.shape[0])]
    frame = (
        rows[["image_id", *LABEL_COLUMNS.values(), "unrecognizable_2votes", "votes_unrecognizable"]]
        .reset_index(drop=True)
        .copy()
    )
    for index, target in enumerate(TARGETS):
        frame[SCORE_COLUMNS[target]] = scores[:, index]
    frame["decision"] = [a.decision for a in assessed]
    frame["blur_flag"] = [a.blur_flag for a in assessed]
    frame["darkness_flag"] = [a.darkness_flag for a in assessed]
    frame["issues"] = [" ".join(a.issues) for a in assessed]
    return frame


def with_wilson(metric: dict[str, Any], confidence: float) -> dict[str, Any]:
    """A share with its counts, plus the Wilson score interval at the given confidence level."""
    interval = wilson_interval(metric["numerator"], metric["denominator"], confidence)
    return {
        **metric,
        "ci_low": interval["low"],
        "ci_high": interval["high"],
        "ci_method": "Wilson",
        "confidence": confidence,
    }


def target_metrics(
    pred: pd.DataFrame, thresholds: dict[str, float], analysis_cutoffs: dict[str, float]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    cutoffs = {
        target: [(THRESHOLD_KEYS[target], thresholds[THRESHOLD_KEYS[target]])]
        for target in TARGETS
        if target != UNRECOGNIZABILITY
    }
    cutoffs[UNRECOGNIZABILITY] = [
        ("TU", thresholds["TU"]),
        ("TF_unrecognizability", analysis_cutoffs["TF_unrecognizability"]),
    ]
    for target in TARGETS:
        y = pred[LABEL_COLUMNS[target]].to_numpy()
        s = pred[SCORE_COLUMNS[target]].to_numpy()
        entry: dict[str, Any] = {
            "n": len(y),
            "positives": int(y.sum()),
            "average_precision": average_precision(y, s),
            "roc_auc": roc_auc(y, s),
            "at_cutoff": {},
        }
        for name, value in cutoffs[target]:
            entry["at_cutoff"][name] = {"cutoff": value, **binary_metrics(y, s >= value)}
        out[target] = entry
    return out


def advice_breakdown(pred: pd.DataFrame) -> dict[str, Any]:
    """What advice the Retake results carry, and how the advice flags agree with the labels there."""
    retake = pred[pred["decision"] == RETAKE]
    blur, dark = retake["blur_flag"].to_numpy(dtype=bool), retake["darkness_flag"].to_numpy(dtype=bool)
    return {
        "retake_results": len(retake),
        "blur_advice_only": int(np.count_nonzero(blur & ~dark)),
        "darkness_advice_only": int(np.count_nonzero(~blur & dark)),
        "both_advice": int(np.count_nonzero(blur & dark)),
        "general_advice": int(np.count_nonzero(~blur & ~dark)),
        "blur_flag_vs_label_within_retake": binary_metrics(retake["blur"].to_numpy(), blur),
        "darkness_flag_vs_label_within_retake": binary_metrics(retake["darkness"].to_numpy(), dark),
    }


def subgroup_recall(pred: pd.DataFrame, confidence: float) -> dict[str, Any]:
    """Plan section 9: recall for dark unrecognizable photos, with and without a blur label."""
    unrec = pred["unrecognizable"] == 1
    groups = {
        "dark_and_unrecognizable": unrec & (pred["darkness"] == 1),
        "dark_and_unrecognizable_without_blur": unrec & (pred["darkness"] == 1) & (pred["blur"] == 0),
        "all_unrecognizable": unrec,
    }
    out: dict[str, Any] = {}
    for name, mask in groups.items():
        subset = pred[mask]
        total = len(subset)
        correct = int((subset["decision"] == RETAKE).sum())
        interval = wilson_interval(correct, total, confidence)
        out[name] = {
            "total_positive_photos": total,
            "correct_retake": correct,
            "missed": total - correct,
            "missed_as_unsure": int((subset["decision"] == UNSURE).sum()),
            "missed_as_continue": int((subset["decision"] == CONTINUE).sum()),
            "retake_recall": interval["value"],
            "ci_low": interval["low"],
            "ci_high": interval["high"],
            "ci_method": "Wilson",
            "confidence": confidence,
        }
    return out


def lighting_comparison(pred: pd.DataFrame, confidence: float) -> dict[str, Any]:
    """Plan section 8.1: unnecessary retakes among recognizable photos, dim against adequately lit.

    A darkness label means "dim". No darkness label is treated as adequately lit for this
    analysis; it is not proof of ideal lighting.
    """
    recognizable = pred[pred["unrecognizable"] == 0]
    out: dict[str, Any] = {}
    counts: dict[str, tuple[int, int]] = {}
    for name, flag in (("adequately_lit", 0), ("dim", 1)):
        subset = recognizable[recognizable["darkness"] == flag]
        events = int((subset["decision"] == RETAKE).sum())
        counts[name] = (events, len(subset))
        interval = wilson_interval(events, len(subset), confidence)
        out[name] = {
            "recognizable_photos": len(subset),
            "unnecessary_retakes": events,
            "unnecessary_retake_rate": interval["value"],
            "ci_low": interval["low"],
            "ci_high": interval["high"],
        }
    out["fisher_exact"] = fisher_exact(
        counts["dim"][0], counts["dim"][1], counts["adequately_lit"][0], counts["adequately_lit"][1]
    )
    out["note"] = "Groups come from the darkness label; absence of the label is not proof of ideal lighting."
    return out


def evaluate_predictions(
    pred: pd.DataFrame,
    thresholds: dict[str, float],
    analysis_cutoffs: dict[str, float],
    cfg: ExperimentConfig,
) -> dict[str, Any]:
    confidence = float(cfg.section("evaluation")["confidence"])
    limit = float(cfg.section("thresholds")["max_unnecessary_retake_rate"])
    decisions = decision_metrics(pred["unrecognizable"].to_numpy(), pred["decision"].to_numpy())
    for key in (
        "retake_recall",
        "unnecessary_retake_rate",
        "unsure_share",
        "retake_precision",
        "unrecognizable_to_continue_rate",
    ):
        decisions[key] = with_wilson(decisions[key], confidence)
    rate = decisions["unnecessary_retake_rate"]["value"]
    decisions["unnecessary_retake_target"] = {
        "limit": limit,
        "status": "met" if rate <= limit else "unmet",
        "note": "Reported as measured. Thresholds are not changed on the holdout (SRS THR-04).",
    }
    return {
        "n": len(pred),
        "thresholds": thresholds,
        "analysis_cutoffs": analysis_cutoffs,
        "targets": target_metrics(pred, thresholds, analysis_cutoffs),
        "decisions": decisions,
        "advice_within_retake": advice_breakdown(pred),
        "subgroup_recall": subgroup_recall(pred, confidence),
        "lighting": lighting_comparison(pred, confidence),
        "sensitivity": {
            "average_precision_against_2_vote_unrecognizable_label": average_precision(
                pred["unrecognizable_2votes"].to_numpy(), pred[SCORE_COLUMNS[UNRECOGNIZABILITY]].to_numpy()
            ),
            "positives_under_2_vote_rule": int(pred["unrecognizable_2votes"].sum()),
            "note": "The dataset authors label a photo unrecognizable from 2 of 5 votes; this project uses 3.",
        },
    }


def random_baseline(
    rows: pd.DataFrame, fit_rows: pd.DataFrame, seed: int, cfg: ExperimentConfig
) -> dict[str, Any]:
    """SRS MR-05: predict each target positive with the fitting-set prevalence, from a fixed seed.

    The baseline has no Unsure state: a positive unrecognizability prediction is Retake and a
    negative one is Continue (docs/DECISIONS.md, D-13).
    """
    rng = np.random.default_rng(seed)
    confidence = float(cfg.section("evaluation")["confidence"])
    out: dict[str, Any] = {"seed": seed, "prevalence_source": FIT, "targets": {}}
    decisions = None
    for target in TARGETS:
        prevalence = float(fit_rows[LABEL_COLUMNS[target]].mean())
        draws = rng.random(len(rows))
        predicted = draws < prevalence
        scores = 1.0 - draws  # higher score = predicted positive, so AP uses the same randomness
        y = rows[LABEL_COLUMNS[target]].to_numpy()
        out["targets"][target] = {
            "prevalence_used": prevalence,
            "average_precision": average_precision(y, scores),
            **binary_metrics(y, predicted),
        }
        if target == UNRECOGNIZABILITY:
            decisions = np.where(predicted, RETAKE, CONTINUE).astype(object)
    metrics = decision_metrics(rows["unrecognizable"].to_numpy(), decisions)
    for key in ("retake_recall", "unnecessary_retake_rate", "unsure_share", "retake_precision"):
        metrics[key] = with_wilson(metrics[key], confidence)
    out["decisions"] = metrics
    return out


def compare_predictions(
    name_a: str,
    pred_a: pd.DataFrame,
    cut_a: dict[str, float],
    name_b: str,
    pred_b: pd.DataFrame,
    cut_b: dict[str, float],
    cfg: ExperimentConfig,
) -> dict[str, Any]:
    """Paired comparison of two frozen pipelines on the same holdout photos (plan 10.1, 10.2)."""
    if pred_a["image_id"].tolist() != pred_b["image_id"].tolist():
        raise RuntimeError("paired comparison needs the same photos in the same order")
    settings = cfg.section("evaluation")
    resamples, confidence = int(settings["bootstrap_resamples"]), float(settings["confidence"])
    cutoff_key = THRESHOLD_KEYS
    out: dict[str, Any] = {"a": name_a, "b": name_b, "difference": "a minus b", "targets": {}}
    for offset, target in enumerate(TARGETS):
        y = pred_a[LABEL_COLUMNS[target]].to_numpy()
        sa, sb = pred_a[SCORE_COLUMNS[target]].to_numpy(), pred_b[SCORE_COLUMNS[target]].to_numpy()
        pa, pb = sa >= cut_a[cutoff_key[target]], sb >= cut_b[cutoff_key[target]]
        out["targets"][target] = {
            "average_precision_difference": paired_bootstrap(
                len(y),
                lambda idx, y=y, sa=sa, sb=sb: (
                    average_precision(y[idx], sa[idx]) - average_precision(y[idx], sb[idx])
                ),
                n_resamples=resamples,
                seed=cfg.seed + 101 + offset,
                confidence=confidence,
            ),
            "f1_difference": paired_bootstrap(
                len(y),
                lambda idx, y=y, pa=pa, pb=pb: f1_score(y[idx], pa[idx]) - f1_score(y[idx], pb[idx]),
                n_resamples=resamples,
                seed=cfg.seed + 201 + offset,
                confidence=confidence,
            ),
            "f1_cutoff": cutoff_key[target],
            "mcnemar_on_correctness": mcnemar_exact(pa == y.astype(bool), pb == y.astype(bool)),
        }
    return out


def run_holdout_evaluation(
    cfg: ExperimentConfig,
    manifest: pd.DataFrame,
    *,
    workers: int = 4,
    progress: bool = True,
    torch_threads: int | None = None,
) -> dict[str, Any]:
    record = require_freeze(cfg)
    log_holdout_access(cfg, "evaluate", record)
    rows = split_frame(manifest, HOLDOUT)
    fit_rows = split_frame(manifest, FIT)
    all_holdout = manifest[manifest["split"] == HOLDOUT]
    ids = rows["image_id"].tolist()
    out_dir = reports_dir(cfg, "holdout")

    pool = ComputerPool(torch_threads)
    predictions: dict[str, pd.DataFrame] = {}
    results: dict[str, Any] = {}
    for name, bundle_dir in frozen_bundle_dirs(record).items():
        entry = record["bundles"][name]
        pipeline = AssessmentPipeline.from_dir(bundle_dir, expected_manifest_sha256=entry["manifest_sha256"])
        extract_split(
            cfg,
            manifest,
            HOLDOUT,
            base_specs([pipeline.bundle.spec]),
            pool=pool,
            workers=workers,
            progress=progress,
            allow_holdout=True,
        )
        features = load_matrix(cfg, pipeline.bundle.spec, HOLDOUT, ids)
        pred = predict_frame(pipeline, rows, features)
        pred.to_csv(out_dir / f"predictions__{name}.csv", index=False, lineterminator="\n")
        predictions[name] = pred
        results[name] = {
            "role": pipeline.bundle.config.get("role"),
            "extractor": pipeline.bundle.spec.to_dict(),
            "bundle_manifest_sha256": entry["manifest_sha256"],
            **evaluate_predictions(pred, entry["thresholds"], entry["analysis_cutoffs"], cfg),
        }

    selected = record["selected"]
    comparisons = []
    for name in predictions:
        if name != selected:
            comparisons.append(
                compare_predictions(
                    selected,
                    predictions[selected],
                    record["bundles"][selected]["thresholds"],
                    name,
                    predictions[name],
                    record["bundles"][name]["thresholds"],
                    cfg,
                )
            )

    report = {
        "synthetic_data": cfg.synthetic_data,
        "confidence": float(cfg.section("evaluation")["confidence"]),
        "freeze_record": {
            "frozen_utc": record["frozen_utc"],
            "selected": selected,
            "manifest_sha256": record["manifest_sha256"],
        },
        "holdout": {
            "images_in_manifest": len(all_holdout),
            "images_evaluated": len(rows),
            "unreadable_images_excluded": len(all_holdout) - len(rows),
            "positives": {target: int(rows[LABEL_COLUMNS[target]].sum()) for target in TARGETS},
        },
        "models": results,
        "random_baseline": random_baseline(rows, fit_rows, cfg.seed, cfg),
        "paired_comparisons": comparisons,
        "environment": environment_record(),
    }
    write_json(out_dir / "metrics.json", report)
    (out_dir / "summary.md").write_text(cfg.with_data_notice(summary_markdown(report)), encoding="utf-8")
    return report


# Report text
def pct(metric: dict[str, Any] | None) -> str:
    if (
        not metric
        or metric.get("value") is None
        or (isinstance(metric["value"], float) and np.isnan(metric["value"]))
    ):
        counts = (
            f" ({metric['numerator']}/{metric['denominator']})" if metric and "numerator" in metric else ""
        )
        return f"n/a{counts}"
    text = f"{100 * metric['value']:.1f}% ({metric['numerator']}/{metric['denominator']})"
    if metric.get("ci_low") is not None:
        level = f"{level_text(metric['confidence'])} " if metric.get("confidence") else ""
        text += f", {level}CI {100 * metric['ci_low']:.1f} to {100 * metric['ci_high']:.1f}"
    return text


def _num(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def summary_markdown(report: dict[str, Any]) -> str:
    holdout = report["holdout"]
    level = level_text(report["confidence"])
    selected = report["freeze_record"]["selected"]
    lines = [
        "# Holdout evaluation",
        "",
        f"Frozen {report['freeze_record']['frozen_utc']}. Selected pipeline: **{selected}**. "
        f"{holdout['images_evaluated']} of {holdout['images_in_manifest']} holdout photos evaluated"
        + (
            f" ({holdout['unreadable_images_excluded']} unreadable, excluded)."
            if holdout["unreadable_images_excluded"]
            else "."
        ),
        "",
        "## Per-target performance",
        "",
        "| Model | Target | Positives / n | AP | ROC-AUC | Cutoff | Precision | Recall | F1 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, model in report["models"].items():
        for target, entry in model["targets"].items():
            for cutoff_name, at in entry["at_cutoff"].items():
                lines.append(
                    f"| {name} | {target} | {entry['positives']} / {entry['n']} | {_num(entry['average_precision'])} | "
                    f"{_num(entry['roc_auc'])} | {cutoff_name} = {at['cutoff']:.4f} | {_num(at['precision'])} | {_num(at['recall'])} | {_num(at['f1'])} |"
                )
    for target, entry in report["random_baseline"]["targets"].items():
        lines.append(
            f"| random baseline | {target} | {entry['positives']} / {entry['n']} | {_num(entry['average_precision'])} | "
            f"0.500 | p = {entry['prevalence_used']:.4f} | {_num(entry['precision'])} | {_num(entry['recall'])} | {_num(entry['f1'])} |"
        )
    lines += [
        "",
        "## Decisions",
        "",
        "| Model | Retake recall | Unnecessary-retake rate | 10% target | Unsure share | Retake precision | Unrecognizable sent to Continue |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, model in report["models"].items():
        d = model["decisions"]
        lines.append(
            f"| {name} | {pct(d['retake_recall'])} | {pct(d['unnecessary_retake_rate'])} | {d['unnecessary_retake_target']['status']} | "
            f"{pct(d['unsure_share'])} | {pct(d['retake_precision'])} | {pct(d['unrecognizable_to_continue_rate'])} |"
        )
    d = report["random_baseline"]["decisions"]
    lines.append(
        f"| random baseline | {pct(d['retake_recall'])} | {pct(d['unnecessary_retake_rate'])} | n/a | {pct(d['unsure_share'])} | {pct(d['retake_precision'])} | n/a |"
    )

    lines += [
        "",
        "## Subgroup recall (dark and unrecognizable)",
        "",
        f"| Model | Group | Total | Correct Retake | Missed | Retake recall ({level} Wilson CI) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, model in report["models"].items():
        for group, g in model["subgroup_recall"].items():
            recall = (
                "n/a"
                if g["total_positive_photos"] == 0
                else f"{100 * g['retake_recall']:.1f}% ({100 * g['ci_low']:.1f} to {100 * g['ci_high']:.1f})"
            )
            lines.append(
                f"| {name} | {group.replace('_', ' ')} | {g['total_positive_photos']} | {g['correct_retake']} | {g['missed']} | {recall} |"
            )

    lines += [
        "",
        "## Lighting (recognizable photos only)",
        "",
        "| Model | Group | Recognizable photos | Unnecessary retakes | Rate | Fisher exact p |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, model in report["models"].items():
        light = model["lighting"]
        for group in ("adequately_lit", "dim"):
            g = light[group]
            rate = "n/a" if g["recognizable_photos"] == 0 else f"{100 * g['unnecessary_retake_rate']:.1f}%"
            lines.append(
                f"| {name} | {group.replace('_', ' ')} | {g['recognizable_photos']} | {g['unnecessary_retakes']} | {rate} | {_num(light['fisher_exact']['p_value'], 4)} |"
            )

    if report["paired_comparisons"]:
        lines += [
            "",
            "## Paired comparisons (difference = first minus second)",
            "",
            f"| Models | Target | AP difference ({level} bootstrap CI) | F1 difference ({level} bootstrap CI) | McNemar p |",
            "| --- | --- | --- | --- | --- |",
        ]
        for comparison in report["paired_comparisons"]:
            for target, entry in comparison["targets"].items():
                ap, f1 = entry["average_precision_difference"], entry["f1_difference"]
                lines.append(
                    f"| {comparison['a']} vs {comparison['b']} | {target} | {_num(ap['value'])} ({_num(ap['low'])} to {_num(ap['high'])}) | "
                    f"{_num(f1['value'])} ({_num(f1['low'])} to {_num(f1['high'])}) | {_num(entry['mcnemar_on_correctness']['p_value'], 4)} |"
                )
    lines += [
        "",
        "Scores come from class-weighted classifiers and are not calibrated probabilities. "
        "An interval that includes zero, or a large p-value, is inconclusive; it is not evidence of equal performance.",
        "",
    ]
    return "\n".join(lines)
