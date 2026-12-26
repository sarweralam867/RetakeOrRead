"""JPEG compression experiment on the holdout (research question 2, evaluation plan 7.1 and 7.2).

Every holdout photo is re-encoded independently at each quality level. Image dimensions
stay the same, the chroma subsampling and the metadata (including the EXIF orientation)
are copied from the released file, and the variant then goes through exactly the same
decode, orientation, resize and feature code as the released photo. Models and frozen
thresholds are untouched.

Encoder: Pillow's JPEG writer (libjpeg), ``quality`` on the libjpeg 1-100 scale, baseline
(not progressive), standard Huffman tables. Quality numbers are specific to this
encoder; the library versions are stored with the results.

Reported per quality level: AP and F1 with paired-bootstrap intervals for their change,
retake recall, unnecessary-retake rate, Unsure share, how many decisions changed, and the
three-by-three transition table (both directions).
"""

from __future__ import annotations

import io
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, JpegImagePlugin

from ..constants import DECISIONS, RETAKE, TARGETS, THRESHOLD_KEYS, UNRECOGNIZABILITY
from ..imaging import to_rgb
from ..pipeline import AssessmentPipeline
from . import plots
from .config import ExperimentConfig
from .envinfo import environment_record, write_json
from .evaluate import LABEL_COLUMNS, SCORE_COLUMNS, pct, predict_frame, reports_dir, with_wilson
from .extract import ORIGINAL, ComputerPool, base_specs, extract_split, load_matrix
from .freeze import frozen_bundle_dirs, log_holdout_access, require_freeze
from .manifest import HOLDOUT, split_frame
from .metrics import (
    average_precision,
    binary_metrics,
    changed_share,
    decision_metrics,
    f1_score,
    transition_table,
)
from .stats import level_text, mcnemar_exact, paired_bootstrap

DEFAULT_SUBSAMPLING = 2  # 4:2:0, used only when the source is not a JPEG with standard sampling


def source_subsampling(img: Image.Image) -> int | None:
    """0 = 4:4:4, 1 = 4:2:2, 2 = 4:2:0; None when the source has no standard chroma sampling."""
    if img.format not in ("JPEG", "MPO") or img.mode not in ("RGB", "YCbCr"):
        return None
    try:
        sampling = JpegImagePlugin.get_sampling(img)
    except Exception:
        return None
    return sampling if sampling in (0, 1, 2) else None


def reencode_jpeg(data: bytes, quality: int) -> bytes:
    """Re-encode one image as JPEG at ``quality`` without changing size, subsampling or metadata."""
    img = Image.open(io.BytesIO(data))
    subsampling = source_subsampling(img)
    exif = img.info.get("exif")
    icc = img.info.get("icc_profile")
    img.load()
    if img.mode not in ("RGB", "L"):
        img = to_rgb(img)
    options: dict[str, Any] = {
        "format": "JPEG",
        "quality": int(quality),
        "optimize": False,
        "progressive": False,
    }
    if img.mode == "RGB":
        options["subsampling"] = DEFAULT_SUBSAMPLING if subsampling is None else subsampling
    if exif:
        options["exif"] = exif
    if icc:
        options["icc_profile"] = icc
    out = io.BytesIO()
    img.save(out, **options)
    return out.getvalue()


def variant_name(quality: int) -> str:
    return f"q{int(quality)}"


def _condition_metrics(pred: pd.DataFrame, thresholds: dict[str, float]) -> dict[str, Any]:
    cutoff = {target: thresholds[THRESHOLD_KEYS[target]] for target in TARGETS}
    targets = {}
    for target in TARGETS:
        y = pred[LABEL_COLUMNS[target]].to_numpy()
        s = pred[SCORE_COLUMNS[target]].to_numpy()
        targets[target] = {
            "average_precision": average_precision(y, s),
            **binary_metrics(y, s >= cutoff[target]),
        }
    return {
        "targets": targets,
        "decisions": decision_metrics(pred["unrecognizable"].to_numpy(), pred["decision"].to_numpy()),
    }


def _changes(
    original: pd.DataFrame,
    variant: pd.DataFrame,
    thresholds: dict[str, float],
    cfg: ExperimentConfig,
    seed_offset: int,
) -> dict[str, Any]:
    settings = cfg.section("evaluation")
    resamples, confidence = int(settings["bootstrap_resamples"]), float(settings["confidence"])
    cutoff = {target: thresholds[THRESHOLD_KEYS[target]] for target in TARGETS}
    out: dict[str, Any] = {"difference": "variant minus released photo", "targets": {}}
    for index, target in enumerate(TARGETS):
        y = original[LABEL_COLUMNS[target]].to_numpy()
        so, sv = original[SCORE_COLUMNS[target]].to_numpy(), variant[SCORE_COLUMNS[target]].to_numpy()
        po, pv = so >= cutoff[target], sv >= cutoff[target]
        out["targets"][target] = {
            "average_precision_change": paired_bootstrap(
                len(y),
                lambda idx, y=y, so=so, sv=sv: (
                    average_precision(y[idx], sv[idx]) - average_precision(y[idx], so[idx])
                ),
                n_resamples=resamples,
                seed=cfg.seed + seed_offset + index,
                confidence=confidence,
            ),
            "f1_change": paired_bootstrap(
                len(y),
                lambda idx, y=y, po=po, pv=pv: f1_score(y[idx], pv[idx]) - f1_score(y[idx], po[idx]),
                n_resamples=resamples,
                seed=cfg.seed + seed_offset + 50 + index,
                confidence=confidence,
            ),
        }
    y_unrec = original["unrecognizable"].to_numpy().astype(bool)
    do, dv = original["decision"].to_numpy(), variant["decision"].to_numpy()
    # The primary result for RQ2 (evaluation plan 10.5): the share of changed decisions with its interval.
    out["decisions_changed"] = with_wilson(changed_share(do, dv), confidence)
    out["transitions_released_to_variant"] = transition_table(do, dv)
    out["new_unnecessary_retakes"] = int(np.count_nonzero(~y_unrec & (do != RETAKE) & (dv == RETAKE)))
    out["lost_correct_retakes"] = int(np.count_nonzero(y_unrec & (do == RETAKE) & (dv != RETAKE)))
    out["mcnemar_on_retake_correctness"] = mcnemar_exact((dv == RETAKE) == y_unrec, (do == RETAKE) == y_unrec)
    return out


def run_jpeg_experiment(
    cfg: ExperimentConfig,
    manifest: pd.DataFrame,
    *,
    names: list[str] | None = None,
    workers: int = 4,
    progress: bool = True,
    torch_threads: int | None = None,
) -> dict[str, Any]:
    record = require_freeze(cfg)
    qualities = [int(q) for q in cfg.section("jpeg")["qualities"]]
    names = names or [record["selected"]]
    unknown = [n for n in names if n not in record["bundles"]]
    if unknown:
        raise ValueError(f"not a frozen bundle: {unknown}")
    log_holdout_access(cfg, "jpeg", record, {"bundles": names, "qualities": qualities})

    rows = split_frame(manifest, HOLDOUT)
    ids = rows["image_id"].tolist()
    bundle_dirs = frozen_bundle_dirs(record)
    pipelines = {
        n: AssessmentPipeline.from_dir(
            bundle_dirs[n], expected_manifest_sha256=record["bundles"][n]["manifest_sha256"]
        )
        for n in names
    }
    specs = base_specs([p.bundle.spec for p in pipelines.values()])
    pool = ComputerPool(torch_threads)
    extract_split(
        cfg, manifest, HOLDOUT, specs, pool=pool, workers=workers, progress=progress, allow_holdout=True
    )
    for quality in qualities:
        extract_split(
            cfg,
            manifest,
            HOLDOUT,
            specs,
            pool=pool,
            source=variant_name(quality),
            transform=partial(reencode_jpeg, quality=quality),
            workers=workers,
            progress=progress,
            allow_holdout=True,
        )

    out_dir = reports_dir(cfg, "jpeg")
    results: dict[str, Any] = {}
    for name, pipeline in pipelines.items():
        thresholds = record["bundles"][name]["thresholds"]
        original = predict_frame(pipeline, rows, load_matrix(cfg, pipeline.bundle.spec, HOLDOUT, ids))
        decisions = original[["image_id", "blur", "darkness", "unrecognizable"]].copy()
        decisions["decision_released"] = original["decision"]
        entry: dict[str, Any] = {
            "thresholds": thresholds,
            "conditions": {"released": _condition_metrics(original, thresholds)},
            "changes": {},
        }
        for index, quality in enumerate(qualities):
            source = variant_name(quality)
            variant = predict_frame(
                pipeline, rows, load_matrix(cfg, pipeline.bundle.spec, HOLDOUT, ids, source)
            )
            decisions[f"decision_{source}"] = variant["decision"]
            decisions[f"score_unrecognizability_{source}"] = variant[SCORE_COLUMNS[UNRECOGNIZABILITY]]
            entry["conditions"][source] = _condition_metrics(variant, thresholds)
            entry["changes"][source] = _changes(original, variant, thresholds, cfg, 1000 + 100 * index)
        decisions.to_csv(out_dir / f"decisions__{name}.csv", index=False, lineterminator="\n")
        results[name] = entry
        _figure(name, entry, qualities, out_dir / f"decisions_by_quality__{name}.png")

    image_quality = ssim_by_quality(cfg, rows, qualities)

    report = {
        "image_quality": image_quality,
        "freeze_record": {"frozen_utc": record["frozen_utc"], "selected": record["selected"]},
        "confidence": float(cfg.section("evaluation")["confidence"]),
        "holdout_images": len(ids),
        "qualities": qualities,
        "encoder": {
            "library": "Pillow (libjpeg)",
            "progressive": False,
            "optimize": False,
            "subsampling": "copied from the released JPEG; 4:2:0 if the source has none",
            "metadata": "EXIF and ICC profile copied",
        },
        "reference": "the released photo through the same preprocessing, without re-encoding",
        "models": results,
        "environment": environment_record(),
    }
    write_json(out_dir / "metrics.json", report)
    (out_dir / "summary.md").write_text(cfg.with_data_notice(summary_markdown(report)), encoding="utf-8")
    return report


def _figure(name: str, entry: dict[str, Any], qualities: list[int], path) -> None:
    conditions = ["released", *[variant_name(q) for q in qualities]]
    labels = ["Released", *[f"Q{q}" for q in qualities]]
    x = list(range(len(conditions)))
    panels = [
        (
            "Retake recall",
            [entry["conditions"][c]["decisions"]["retake_recall"]["value"] for c in conditions],
        ),
        (
            "Unnecessary-retake rate",
            [entry["conditions"][c]["decisions"]["unnecessary_retake_rate"]["value"] for c in conditions],
        ),
        ("Unsure share", [entry["conditions"][c]["decisions"]["unsure_share"]["value"] for c in conditions]),
        (
            "Decisions changed vs released",
            [0.0, *[entry["changes"][variant_name(q)]["decisions_changed"]["value"] for q in qualities]],
        ),
    ]
    fig, axes = plots.new_figure(len(panels), columns=2, panel_size=(4.4, 2.9))
    for ax, (panel_title, values) in zip(axes, panels, strict=True):
        percentages = [100 * v if v is not None and np.isfinite(v) else np.nan for v in values]
        plots.draw_line(ax, x, percentages)
        finite = [p for p in percentages if np.isfinite(p)]
        top = max(finite) if finite else 1.0
        ax.set_ylim(0, max(top * 1.3, 1.0))
        ax.set_xlim(-0.4, len(x) - 0.6)
        ax.set_xticks(x, labels)
        ax.set_ylabel("%")
        for position in (0, len(x) - 1):  # label the two ends only
            if np.isfinite(percentages[position]):
                ax.annotate(
                    f"{percentages[position]:.1f}",
                    (x[position], percentages[position]),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color=plots.INK,
                )
        plots.title(ax, panel_title)
    fig.suptitle(
        f"{name}: decisions under additional JPEG compression",
        x=0.01,
        ha="left",
        fontsize=10.5,
        fontweight="bold",
        color=plots.INK,
    )
    plots.save(fig, path)


def ssim_by_quality(
    cfg: ExperimentConfig,
    rows: pd.DataFrame,
    qualities: list[int],
    *,
    sample: int = 300,
    long_edge: int = 480,
) -> dict[str, Any]:
    """SSIM and file size of each re-encoded photo against the released one, on a seeded sample.

    Both versions are decoded, oriented, resized to ``long_edge`` and turned to greyscale,
    as the models see them, before the structural similarity index is computed.
    """
    from ..imaging import decode_rgb, resize_long_edge
    from .metrics import ssim

    chosen = rows.sample(n=min(sample, len(rows)), random_state=cfg.seed) if len(rows) else rows
    values: dict[int, list[float]] = {q: [] for q in qualities}
    sizes: dict[int, list[float]] = {q: [] for q in qualities}
    for row in chosen.itertuples():
        data = cfg.image_path(row.official_split, row.image_id).read_bytes()
        reference = resize_long_edge(decode_rgb(data), long_edge)
        grey = reference @ np.array([0.299, 0.587, 0.114])
        for quality in qualities:
            variant = reencode_jpeg(data, quality)
            other = resize_long_edge(decode_rgb(variant), long_edge) @ np.array([0.299, 0.587, 0.114])
            values[quality].append(ssim(grey, other))
            sizes[quality].append(len(variant) / len(data))
    return {
        "photos": len(chosen),
        "long_edge": long_edge,
        "by_quality": {
            str(q): {
                "ssim_mean": float(np.mean(values[q])) if values[q] else float("nan"),
                "ssim_p05": float(np.percentile(values[q], 5)) if values[q] else float("nan"),
                "size_ratio_median": float(np.median(sizes[q])) if sizes[q] else float("nan"),
            }
            for q in qualities
        },
    }


def summary_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# JPEG compression experiment",
        "",
        f"{report['holdout_images']} holdout photos, each re-encoded at quality {', '.join(str(q) for q in report['qualities'])}. "
        "Reference: the released photo through the same preprocessing. Frozen models and thresholds.",
        "",
        f"Image similarity on {report['image_quality']['photos']} of these photos "
        f"(greyscale at long edge {report['image_quality']['long_edge']}):",
        "",
        "| Quality | Mean SSIM | 5th percentile SSIM | Median file size vs released |",
        "| --- | --- | --- | --- |",
        *[
            f"| {q} | {v['ssim_mean']:.4f} | {v['ssim_p05']:.4f} | {100 * v['size_ratio_median']:.0f}% |"
            for q, v in report["image_quality"]["by_quality"].items()
        ],
        "",
    ]
    for name, entry in report["models"].items():
        lines += [
            f"## {name}",
            "",
            "| Condition | AP unrecognizability | F1 at TU | Retake recall | Unnecessary-retake rate | Unsure share | Decisions changed |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for condition, metrics in entry["conditions"].items():
            unrec = metrics["targets"][UNRECOGNIZABILITY]
            d = metrics["decisions"]
            changed = (
                "reference"
                if condition == "released"
                else pct(entry["changes"][condition]["decisions_changed"])
            )
            lines.append(
                f"| {condition} | {unrec['average_precision']:.3f} | {unrec['f1']:.3f} | {pct(d['retake_recall'])} | {pct(d['unnecessary_retake_rate'])} | {pct(d['unsure_share'])} | {changed} |"
            )
        lines += [
            "",
            f"Change against the released photo (variant minus released, {level_text(report['confidence'])} paired-bootstrap interval):",
            "",
            "| Condition | Target | AP change | F1 change |",
            "| --- | --- | --- | --- |",
        ]
        for condition, change in entry["changes"].items():
            for target, values in change["targets"].items():
                ap, f1 = values["average_precision_change"], values["f1_change"]
                lines.append(
                    f"| {condition} | {target} | {ap['value']:+.4f} ({ap['low']:+.4f} to {ap['high']:+.4f}) | {f1['value']:+.4f} ({f1['low']:+.4f} to {f1['high']:+.4f}) |"
                )
        lines += [""]
        for condition, change in entry["changes"].items():
            table = change["transitions_released_to_variant"]
            lines += [
                f"Transitions, released (rows) to {condition} (columns): "
                f"{change['new_unnecessary_retakes']} new unnecessary retakes, {change['lost_correct_retakes']} correct retakes lost, "
                f"McNemar p = {change['mcnemar_on_retake_correctness']['p_value']:.4f}.",
                "",
                "| Released | " + " | ".join(DECISIONS) + " |",
                "| --- | " + " | ".join("---" for _ in DECISIONS) + " |",
                *[
                    f"| {row} | " + " | ".join(str(table[row][col]) for col in DECISIONS) + " |"
                    for row in DECISIONS
                ],
                "",
            ]
        lines += [f"![Decisions by quality](decisions_by_quality__{name}.png)", ""]
    return "\n".join(lines)


__all__ = ["ORIGINAL", "reencode_jpeg", "run_jpeg_experiment", "source_subsampling", "variant_name"]
