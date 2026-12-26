"""Native-resolution patch experiment with a block-boundary feature (evaluation plan 7.3).

A separate handcrafted model, kept apart from the main 320/480 comparison. Photos are
not resized. The plan leaves several details open; they are fixed here
(docs/DECISIONS.md, D-15):

* Patches are the complete, non-overlapping 64 x 64 tiles of the stored pixel array,
  starting at the top-left corner, so the grid is the same for a released photo and its
  compressed variants and lines up with JPEG's 8 x 8 blocks. Partial tiles at the right
  and bottom edges are dropped. The EXIF rotation is not applied, because rotating would
  move the block grid; the five features do not depend on a 90-degree rotation.
* The Laplacian and Sobel filters run on the whole photo and are then pooled per tile.
* Each of the five features is summarised over the tiles by its median and its
  interquartile range: 10 values.
* Block-boundary feature, per tile: mean absolute luminance step across the 8 x 8 block
  boundaries minus the mean step across the two neighbouring pixel boundaries, averaged
  over the horizontal and vertical directions. Summarised by median and interquartile
  range: 2 more values. The ablation compares the 12-value model with the 10-value model.
* Both models are fitted on the fitting partition, their thresholds are tuned on the
  tuning partition with the same rules as the main model and frozen before the holdout
  and its compressed variants are scored.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..constants import DARK_PIXEL_CUTOFF, HANDCRAFTED_FEATURES, TARGETS, UNRECOGNIZABILITY
from ..decision import Thresholds
from ..features.handcrafted import gradient_magnitude, laplacian, luma
from ..imaging import decode_rgb
from .config import ExperimentConfig
from .envinfo import environment_record, utc_now, write_json
from .evaluate import pct, reports_dir, with_wilson
from .freeze import log_holdout_access, require_freeze
from .jpeg_experiment import reencode_jpeg, variant_name
from .manifest import FIT, HOLDOUT, TUNE, split_frame
from .metrics import (
    average_precision,
    changed_share,
    decision_metrics,
    decisions_from_scores,
    transition_table,
)
from .stats import level_text, paired_bootstrap
from .thresholds import tune_thresholds
from .train import fit_scorer, labels_of

PATCH_FEATURES: tuple[str, ...] = tuple(
    f"{name}_{stat}" for name in HANDCRAFTED_FEATURES for stat in ("median", "iqr")
)
BLOCK_FEATURES: tuple[str, ...] = ("block_boundary_excess_median", "block_boundary_excess_iqr")
NATIVE_FEATURES: tuple[str, ...] = (*PATCH_FEATURES, *BLOCK_FEATURES)
MODELS: dict[str, slice] = {
    "native_with_block_feature": slice(0, len(NATIVE_FEATURES)),
    "native_without_block_feature": slice(0, len(PATCH_FEATURES)),
}


def _median_iqr(values: np.ndarray) -> tuple[float, float]:
    q25, q50, q75 = np.percentile(values, [25, 50, 75])
    return float(q50), float(q75 - q25)


def _boundary_excess(gray: np.ndarray, tiles_y: int, tiles_x: int, patch: int, block: int) -> np.ndarray:
    """Per-tile excess luminance step at 8 x 8 block boundaries, shape (tiles_y, tiles_x)."""
    height, width = tiles_y * patch, tiles_x * patch
    blocks = patch // block
    step_x = np.full((height, width), np.nan)
    step_x[:, 1:] = np.abs(np.diff(gray[:height, :width], axis=1))
    by_offset_x = np.nanmean(
        step_x.reshape(tiles_y, patch, tiles_x, blocks, block), axis=(1, 3)
    )  # (ty, tx, block)
    step_y = np.full((height, width), np.nan)
    step_y[1:, :] = np.abs(np.diff(gray[:height, :width], axis=0))
    by_offset_y = np.nanmean(
        step_y.reshape(tiles_y, blocks, block, tiles_x, patch), axis=(1, 4)
    )  # (ty, block, tx)
    by_offset_y = np.moveaxis(by_offset_y, 1, 2)
    excess_x = by_offset_x[..., 0] - (by_offset_x[..., 1] + by_offset_x[..., block - 1]) / 2.0
    excess_y = by_offset_y[..., 0] - (by_offset_y[..., 1] + by_offset_y[..., block - 1]) / 2.0
    return (excess_x + excess_y) / 2.0


def native_features(rgb: np.ndarray, *, patch: int = 64, block: int = 8) -> np.ndarray:
    """The 12 native-resolution values for one stored (unrotated, unresized) RGB image."""
    if patch % block != 0:
        raise ValueError("the patch size must be a multiple of the block size")
    gray32 = luma(rgb)
    height, width = gray32.shape
    if (
        height < patch or width < patch
    ):  # smaller than one tile: use the largest block-aligned area as one tile
        side = (min(height, width) // block) * block
        if side < 2 * block:
            raise ValueError("image is too small for the native-resolution features")
        return native_features(rgb[:side, :side], patch=side, block=block)
    tiles_y, tiles_x = height // patch, width // patch
    h, w = tiles_y * patch, tiles_x * patch

    def pooled(values: np.ndarray) -> np.ndarray:
        return values[:h, :w].reshape(tiles_y, patch, tiles_x, patch).mean(axis=(1, 3))

    gray = gray32.astype(np.float64)
    mean = pooled(gray)
    variance = np.maximum(pooled(gray * gray) - mean * mean, 0.0)
    lap = laplacian(gray32).astype(np.float64)
    lap_mean = pooled(lap)
    per_tile = [
        mean / 255.0,  # luminance
        pooled((gray < DARK_PIXEL_CUTOFF).astype(np.float64)),  # dark-pixel fraction
        np.sqrt(variance) / 255.0,  # contrast
        np.maximum(pooled(lap * lap) - lap_mean * lap_mean, 0.0),  # Laplacian variance
        pooled(gradient_magnitude(gray32).astype(np.float64)),  # gradient strength
        _boundary_excess(gray, tiles_y, tiles_x, patch, block),
    ]
    out: list[float] = []
    for values in per_tile:
        out.extend(_median_iqr(values.reshape(-1)))
    return np.asarray(out, dtype=np.float64)


def _native_file(cfg: ExperimentConfig, split: str, source: str) -> Path:
    name = split if source == "released" else f"{split}__{source}"
    return cfg.dir("features", "native") / f"{name}.npz"


def _extract(
    cfg: ExperimentConfig,
    rows: pd.DataFrame,
    split: str,
    source: str,
    quality: int | None,
    workers: int,
    progress: bool,
) -> np.ndarray:
    ids = rows["image_id"].tolist()
    path = _native_file(cfg, split, source)
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            if data["image_ids"].astype(str).tolist() == ids:
                return data["X"].astype(np.float64)
    native = cfg.section("native")
    compute = partial(native_features, patch=int(native["patch"]), block=int(native["block"]))
    paths = [cfg.image_path(s, i) for s, i in zip(rows["official_split"], rows["image_id"], strict=True)]

    def one(file: Path) -> np.ndarray:
        data = file.read_bytes()
        if quality is not None:
            data = reencode_jpeg(data, quality)
        return compute(decode_rgb(data, apply_exif_orientation=False))

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        iterator: Any = pool.map(one, paths)
        if progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(
                    iterator, total=len(paths), desc=f"native features {split}/{source}", unit="img"
                )
            except ImportError:
                pass
        matrix = np.vstack(list(iterator)) if paths else np.empty((0, len(NATIVE_FEATURES)))
    np.savez(path, image_ids=np.array(ids), X=matrix)
    return matrix


def run_native_experiment(
    cfg: ExperimentConfig, manifest: pd.DataFrame, *, workers: int = 4, progress: bool = True
) -> dict[str, Any]:
    record = require_freeze(cfg)
    qualities = [int(q) for q in cfg.section("jpeg")["qualities"]]
    fit_rows, tune_rows, holdout_rows = (
        split_frame(manifest, FIT),
        split_frame(manifest, TUNE),
        split_frame(manifest, HOLDOUT),
    )
    minimum_side = 2 * int(cfg.section("native")["block"])
    excluded = {}
    eligible = []
    for split, rows in ((FIT, fit_rows), (TUNE, tune_rows), (HOLDOUT, holdout_rows)):
        valid = (rows["width"] >= minimum_side) & (rows["height"] >= minimum_side)
        excluded[split] = int((~valid).sum())
        eligible.append(rows.loc[valid])
    fit_rows, tune_rows, holdout_rows = eligible
    out_dir = reports_dir(cfg, "native")

    x_fit = _extract(cfg, fit_rows, FIT, "released", None, workers, progress)
    x_tune = _extract(cfg, tune_rows, TUNE, "released", None, workers, progress)
    policy = dict(cfg.section("thresholds"))
    policy["confidence"] = float(cfg.section("evaluation")["confidence"])
    scorers, frozen = {}, {}
    for name, columns in MODELS.items():
        scorer, training = fit_scorer(
            x_fit[:, columns], labels_of(fit_rows), cfg.section("classifier"), cfg.seed
        )
        tuned = tune_thresholds(scorer.scores(x_tune[:, columns]), labels_of(tune_rows), policy)
        scorers[name] = scorer
        scorer.save(out_dir / f"{name}__classifiers.npz")
        frozen[name] = {
            "features": list(NATIVE_FEATURES[columns]),
            "thresholds": tuned["thresholds"].to_dict(),
            "training": training,
            "tuning_summary": tuned["summary"],
        }
    # Frozen before the holdout or any of its variants is scored.
    write_json(
        out_dir / "native_freeze.json",
        {
            "frozen_utc": utc_now(),
            "seed": cfg.seed,
            "models": frozen,
            "main_freeze_utc": record["frozen_utc"],
        },
    )
    log_holdout_access(cfg, "native", record, {"qualities": qualities})

    conditions: dict[str, np.ndarray] = {
        "released": _extract(cfg, holdout_rows, HOLDOUT, "released", None, workers, progress)
    }
    for quality in qualities:
        conditions[variant_name(quality)] = _extract(
            cfg, holdout_rows, HOLDOUT, variant_name(quality), quality, workers, progress
        )

    labels = labels_of(holdout_rows)
    y_unrec = labels[UNRECOGNIZABILITY].astype(bool)
    unrec_index = TARGETS.index(UNRECOGNIZABILITY)
    settings = cfg.section("evaluation")
    results: dict[str, Any] = {}
    scores: dict[str, dict[str, np.ndarray]] = {}
    for name, columns in MODELS.items():
        thresholds = Thresholds.from_dict(frozen[name]["thresholds"])
        scores[name] = {
            condition: scorers[name].scores(matrix[:, columns]) for condition, matrix in conditions.items()
        }
        reference = decisions_from_scores(
            scores[name]["released"][:, unrec_index], thresholds.tl, thresholds.tu
        )
        per_condition: dict[str, Any] = {}
        for condition, values in scores[name].items():
            decisions = decisions_from_scores(values[:, unrec_index], thresholds.tl, thresholds.tu)
            entry: dict[str, Any] = {
                "average_precision": {
                    target: average_precision(labels[target], values[:, i])
                    for i, target in enumerate(TARGETS)
                },
                "decisions": decision_metrics(y_unrec, decisions),
            }
            if condition != "released":
                entry["decisions_changed"] = with_wilson(
                    changed_share(reference, decisions), float(cfg.section("evaluation")["confidence"])
                )
                entry["transitions_released_to_variant"] = transition_table(reference, decisions)
            per_condition[condition] = entry
        results[name] = {"thresholds": thresholds.to_dict(), "conditions": per_condition}

    with_name, without_name = list(MODELS)
    ablation: dict[str, Any] = {}
    for offset, condition in enumerate(conditions):
        ablation[condition] = {}
        for index, target in enumerate(TARGETS):
            y = labels[target]
            a, b = scores[with_name][condition][:, index], scores[without_name][condition][:, index]
            ablation[condition][target] = paired_bootstrap(
                len(y),
                lambda idx, y=y, a=a, b=b: (
                    average_precision(y[idx], a[idx]) - average_precision(y[idx], b[idx])
                ),
                n_resamples=int(settings["bootstrap_resamples"]),
                seed=cfg.seed + 3000 + 10 * offset + index,
                confidence=float(settings["confidence"]),
            )

    report = {
        "confidence": float(cfg.section("evaluation")["confidence"]),
        "holdout_images": len(holdout_rows),
        "excluded_too_small": excluded,
        "minimum_side_pixels": minimum_side,
        "qualities": qualities,
        "features": list(NATIVE_FEATURES),
        "patch": int(cfg.section("native")["patch"]),
        "block": int(cfg.section("native")["block"]),
        "models": results,
        "ablation_ap_difference_with_minus_without": ablation,
        "environment": environment_record(),
    }
    write_json(out_dir / "metrics.json", report)
    (out_dir / "summary.md").write_text(cfg.with_data_notice(_markdown(report)), encoding="utf-8")
    return report


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Native-resolution patch experiment",
        "",
        f"{report['holdout_images']} holdout photos, unresized, {report['patch']} x {report['patch']} tiles. Separate from the main model comparison.",
        "",
        f"Excluded photos smaller than {report['minimum_side_pixels']} pixels on either side: "
        + ", ".join(f"{split}: {count}" for split, count in report["excluded_too_small"].items()) + ".",
        "",
        "| Model | Condition | AP unrecognizability | AP blur | AP darkness | Retake recall | Unnecessary-retake rate | Unsure share | Decisions changed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, model in report["models"].items():
        for condition, entry in model["conditions"].items():
            ap, d = entry["average_precision"], entry["decisions"]
            changed = "reference" if condition == "released" else pct(entry["decisions_changed"])
            lines.append(
                f"| {name} | {condition} | {ap['unrecognizability']:.3f} | {ap['blur']:.3f} | {ap['darkness']:.3f} | {pct(d['retake_recall'])} | {pct(d['unnecessary_retake_rate'])} | {pct(d['unsure_share'])} | {changed} |"
            )
    lines += [
        "",
        "## Ablation: contribution of the block-boundary feature",
        "",
        f"AP with the feature minus AP without it, {level_text(report['confidence'])} paired-bootstrap interval.",
        "",
        "| Condition | Target | AP difference |",
        "| --- | --- | --- |",
    ]
    for condition, targets in report["ablation_ap_difference_with_minus_without"].items():
        for target, value in targets.items():
            lines.append(
                f"| {condition} | {target} | {value['value']:+.4f} ({value['low']:+.4f} to {value['high']:+.4f}) |"
            )
    lines.append("")
    return "\n".join(lines)
