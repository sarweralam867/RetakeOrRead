"""Fit and evaluate the image-condition model (SRS 1.7 EXT-09; ``rr conditions fit|evaluate``).

Fitting uses controlled synthetic conditions only (``condition_synth.py``), so every label
is known exactly:

* **bases**: random crops of clear photos (some close-ups of plain areas), with ordinary exposure,
  colour, light and texture changes (``clean_variant``). Clear photos are, in order of preference, the clear fitting photos of
  the manifest (no flaw label, not unrecognizable), a folder of photos the user names, or the
  six natural colour photos that ship with scikit-image (a stand-in, recorded as such);
* **samples**: each base once as it is (all labels 0), and once per condition at a severity
  drawn from [0.3, 1], sometimes with a second condition on top (multi-label). A share of the
  clean samples carries a trace of a condition (severity under 0.12) and stays negative;
* **cues**: ``conditions.condition_cues`` for every sample;
* **model**: standardization, then one class-balanced logistic regression per condition;
* **check**: leave-one-source-photo-out cross-validation gives AUROC and average precision
  on photos the model did not see, and sets each detection threshold so that at most 5% of
  the clean samples of the held-out photos are flagged (never below 0.5).

These figures describe synthetic conditions. ``evaluate_on_labels`` measures the model on
real photos with human labels, which is what the report should quote.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..conditions import CONDITIONS, CUE_NAMES, ConditionModel, condition_cues
from .condition_synth import GENERATORS, clean_variant

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png"}
SEVERITY_RANGE = (0.3, 1.0)
TRACE_RANGE = (0.03, 0.12)
SECOND_CONDITION_SHARE = 0.25
TRACE_SHARE = 0.3
MAX_CLEAN_FLAG_RATE = 0.05
_SOURCES: list[np.ndarray] = []


# Clear photos
def sample_photos() -> tuple[list[np.ndarray], list[str]]:
    """The natural colour photos bundled with scikit-image (no download)."""
    try:
        import skimage.data as data
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit(
            "scikit-image is needed for the stand-in photos: pip install scikit-image, "
            "or pass --images DIR or --manifest-photos N"
        ) from exc
    names = ["astronaut", "chelsea", "coffee", "rocket"]
    photos = [np.ascontiguousarray(getattr(data, name)()[..., :3]) for name in names]
    left, right, _ = data.stereo_motorcycle()
    photos += [np.ascontiguousarray(left), np.ascontiguousarray(right)]
    return photos, [*names, "stereo_motorcycle_left", "stereo_motorcycle_right"]


def folder_photos(folders: Sequence[str | Path]) -> tuple[list[np.ndarray], list[str]]:
    from ..imaging import decode_rgb

    photos, names = [], []
    for folder in folders:
        for path in sorted(Path(folder).rglob("*")):
            if path.suffix.lower() in PHOTO_SUFFIXES and path.is_file():
                photos.append(decode_rgb(path.read_bytes()))
                names.append(str(path))
    if not photos:
        raise SystemExit("no JPEG or PNG photos found in " + ", ".join(map(str, folders)))
    return photos, names


def manifest_photos(
    cfg: Any, manifest: pd.DataFrame, count: int, seed: int
) -> tuple[list[np.ndarray], list[str]]:
    """Clear photos of the fitting split: no flaw, not unrecognizable. Never tuning or holdout photos."""
    from ..constants import LABEL_COLUMN, TARGETS
    from ..imaging import decode_rgb, resize_long_edge
    from .manifest import FIT, split_frame

    rows = split_frame(manifest, FIT)
    clear = rows[(rows[[LABEL_COLUMN[t] for t in TARGETS]] == 0).all(axis=1)]
    if len(clear) > count:
        clear = clear.sample(n=count, random_state=seed)
    photos, names = [], []
    for row in clear.itertuples():
        rgb = decode_rgb(cfg.image_path(row.official_split, row.image_id).read_bytes())
        photos.append(resize_long_edge(rgb, 1024) if max(rgb.shape[:2]) > 1024 else rgb)
        names.append(str(row.image_id))
    if not photos:
        raise SystemExit("the manifest has no clear fitting photos")
    return photos, names


# Synthetic samples
def _init(sources: list[np.ndarray]) -> None:
    global _SOURCES
    _SOURCES = sources


def _base(source: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    import cv2

    h, w = source.shape[:2]
    low = 0.2 if rng.random() < 0.3 else 0.45  # some close-ups of plain areas
    ch, cw = max(16, int(h * rng.uniform(low, 1.0))), max(16, int(w * rng.uniform(low, 1.0)))
    y0, x0 = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    crop = source[y0 : y0 + ch, x0 : x0 + cw]
    if rng.random() < 0.5:
        crop = crop[:, ::-1]
    long_edge = rng.uniform(384, 1024)
    scale = min(long_edge / max(ch, cw), 1.5)
    size = (max(64, int(cw * scale)), max(64, int(ch * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return np.ascontiguousarray(cv2.resize(np.ascontiguousarray(crop), size, interpolation=interpolation))


def _samples_for_base(task: tuple[int, int]) -> list[tuple[int, list[float], list[int], list[float]]]:
    """(source index, cues, labels, severities) for one base: one clean sample and one per condition."""
    source_index, seed = task
    rng = np.random.default_rng(seed)
    base = _base(_SOURCES[source_index], rng)
    order = list(CONDITIONS)
    out = []
    plans: list[dict[str, float]] = [{}]
    if rng.random() < TRACE_SHARE:
        plans[0] = {str(rng.choice(order)): float(rng.uniform(*TRACE_RANGE))}
    for condition in order:
        plan = {condition: float(rng.uniform(*SEVERITY_RANGE))}
        if rng.random() < SECOND_CONDITION_SHARE:
            other = str(rng.choice([c for c in order if c != condition]))
            plan[other] = float(rng.uniform(*SEVERITY_RANGE))
        plans.append(plan)
    for plan in plans:
        image = clean_variant(base, rng)
        for condition in order:  # scene first (rain, dust), then lens, print, focus and file
            if condition in plan:
                image = GENERATORS[condition](image, plan[condition], rng)
        labels = [int(plan.get(c, 0.0) >= SEVERITY_RANGE[0]) for c in order]
        severities = [plan.get(c, 0.0) for c in order]
        out.append((source_index, condition_cues(image).tolist(), labels, severities))
    return out


def synthetic_table(
    sources: list[np.ndarray], *, bases: int, seed: int, workers: int | None = None, progress: bool = True
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tasks = [(i % len(sources), int(rng.integers(0, 2**31))) for i in range(bases)]
    workers = workers or max(1, min(4, (os.cpu_count() or 1)))
    rows: list[tuple[int, list[float], list[int], list[float]]] = []
    if workers == 1:
        _init(sources)
        iterator = map(_samples_for_base, tasks)
        if progress:
            from tqdm import tqdm

            iterator = tqdm(iterator, total=len(tasks), desc="synthetic conditions", unit="base")
        for result in iterator:
            rows.extend(result)
    else:
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(sources,)) as pool:
            iterator = pool.map(_samples_for_base, tasks, chunksize=4)
            if progress:
                from tqdm import tqdm

                iterator = tqdm(iterator, total=len(tasks), desc="synthetic conditions", unit="base")
            for result in iterator:
                rows.extend(result)
    table = pd.DataFrame([r[1] for r in rows], columns=list(CUE_NAMES))
    table.insert(0, "source", [r[0] for r in rows])
    for i, condition in enumerate(CONDITIONS):
        table[f"y_{condition}"] = [r[2][i] for r in rows]
        table[f"severity_{condition}"] = [r[3][i] for r in rows]
    return table


# Fitting
CLIP = 3.0  # standardized cues are limited to +-CLIP in fitting and at runtime alike


def _fit_arrays(
    x: np.ndarray, y: np.ndarray, c: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.linear_model import LogisticRegression

    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-9] = 1.0
    z = np.clip((x - mean) / scale, -CLIP, CLIP)
    coef, intercept = [], []
    for j in range(y.shape[1]):
        model = LogisticRegression(C=c, class_weight="balanced", max_iter=5000)
        model.fit(z, y[:, j])
        coef.append(model.coef_[0])
        intercept.append(model.intercept_[0])
    return mean, scale, np.asarray(coef), np.asarray(intercept)


def _confidences(x: np.ndarray, mean: np.ndarray, scale: np.ndarray, coef: np.ndarray, intercept: np.ndarray):
    logits = np.clip(np.clip((x - mean) / scale, -CLIP, CLIP) @ coef.T + intercept, -40, 40)
    return 1.0 / (1.0 + np.exp(-logits))


def fit_condition_model(
    table: pd.DataFrame, *, c: float = 1.0, provenance: dict[str, Any] | None = None
) -> tuple[ConditionModel, dict[str, Any]]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    x = table[list(CUE_NAMES)].to_numpy(np.float64)
    y = table[[f"y_{c_}" for c_ in CONDITIONS]].to_numpy(int)
    groups = table["source"].to_numpy()
    clean = y.sum(axis=1) == 0
    held_out = np.zeros(y.shape, np.float64)
    unique = np.unique(groups)
    if len(unique) >= 2:  # leave one source photo out
        for group in unique:
            test = groups == group
            params = _fit_arrays(x[~test], y[~test], c)
            held_out[test] = _confidences(x[test], *params)
    mean, scale, coef, intercept = _fit_arrays(x, y, c)

    per_condition: dict[str, Any] = {}
    thresholds = []
    for j, condition in enumerate(CONDITIONS):
        scores = held_out[:, j] if len(unique) >= 2 else _confidences(x, mean, scale, coef, intercept)[:, j]
        threshold = float(max(0.5, np.quantile(scores[clean], 1.0 - MAX_CLEAN_FLAG_RATE)))
        threshold = min(threshold, 0.99)
        thresholds.append(threshold)
        positive = y[:, j] == 1
        per_condition[condition] = {
            "positives": int(positive.sum()),
            "negatives": int((~positive).sum()),
            "auroc": float(roc_auc_score(y[:, j], scores)),
            "average_precision": float(average_precision_score(y[:, j], scores)),
            "threshold": threshold,
            "detected_when_present": float((scores[positive] >= threshold).mean()),
            "flagged_on_clean": float((scores[clean] >= threshold).mean()),
            "flagged_when_other_condition": float(
                (scores[(~positive) & (~clean)] >= threshold).mean()
                if np.any((~positive) & (~clean))
                else 0.0
            ),
        }
    report = {
        "samples": len(table),
        "clean_samples": int(clean.sum()),
        "source_photos": len(unique),
        "validation": "leave one source photo out"
        if len(unique) >= 2
        else "none (one source photo): training fit",
        "C": c,
        "conditions": per_condition,
    }
    model_data = {
        "cues": list(CUE_NAMES),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "clip": CLIP,
        "conditions": {
            condition: {
                "coef": coef[j].tolist(),
                "intercept": float(intercept[j]),
                "threshold": thresholds[j],
            }
            for j, condition in enumerate(CONDITIONS)
        },
        "provenance": {
            **(provenance or {}),
            "samples": len(table),
            "synthetic_validation": per_condition,
        },
    }
    return ConditionModel.from_dict(model_data), report


# Real photos with labels
def read_labels(path: str | Path) -> pd.DataFrame:
    """One row per photo with 0/1 per condition found. Several annotators: a condition counts
    when at least half of them mark it (as for the primary dataset)."""
    table = pd.read_csv(path)
    if "image" not in table:
        raise SystemExit(f"{path}: needs an `image` column")
    present = [c for c in CONDITIONS if c in table]
    if not present:
        raise SystemExit(f"{path}: needs at least one of the columns {', '.join(CONDITIONS)}")
    table = table.dropna(subset=present, how="all")
    table["image"] = table["image"].map(lambda s: Path(str(s)).name)
    if "annotator" in table:
        votes = table.groupby("image")[present].mean()
        return (votes >= 0.5).astype(int).reset_index()
    return table[["image", *present]].groupby("image").max().astype(int).reset_index()


def evaluate_on_labels(model: ConditionModel, labels: pd.DataFrame, images: str | Path) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    from ..imaging import decode_rgb

    folder = Path(images)
    by_name = {p.name: p for p in folder.rglob("*") if p.is_file()}
    rows = []
    for record in labels.itertuples(index=False):
        path = by_name.get(record.image)
        if path is None:
            continue
        try:
            rgb = decode_rgb(path.read_bytes())
        except Exception:  # a format the service would also refuse (for example HEIC)
            continue
        rows.append((record.image, model.confidences(condition_cues(rgb))))
    if not rows:
        raise SystemExit("none of the labelled photos could be read from " + str(folder))
    confidence = pd.DataFrame([r[1] for r in rows], columns=list(CONDITIONS))
    confidence.insert(0, "image", [r[0] for r in rows])
    merged = labels.merge(confidence, on="image", suffixes=("", "_confidence"))
    out: dict[str, Any] = {"photos": len(merged), "conditions": {}}
    for j, condition in enumerate(CONDITIONS):
        if condition not in labels:
            continue
        truth = merged[condition].to_numpy(int)
        score = merged[f"{condition}_confidence"].to_numpy(float)
        detected = score >= model.thresholds[j]
        entry: dict[str, Any] = {"positives": int(truth.sum()), "negatives": int((1 - truth).sum())}
        if 0 < truth.sum() < len(truth):
            entry["auroc"] = float(roc_auc_score(truth, score))
            entry["average_precision"] = float(average_precision_score(truth, score))
        entry["detected_when_present"] = float(detected[truth == 1].mean()) if truth.sum() else None
        entry["flagged_when_absent"] = float(detected[truth == 0].mean()) if (1 - truth).sum() else None
        out["conditions"][condition] = entry
    out["per_photo"] = merged.to_dict(orient="records")
    return out


def write_report(report: dict[str, Any], folder: str | Path, title: str) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(report, indent=1, default=float) + "\n", encoding="utf-8")
    lines = [f"# {title}", ""]
    for key in ("samples", "clean_samples", "source_photos", "validation", "photos"):
        if key in report:
            lines.append(f"- {key.replace('_', ' ')}: {report[key]}")
    lines += [
        "",
        "| Condition | Positives | AUROC | Average precision | Threshold | Detected when present | Flagged when absent |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]

    def fmt(value: Any) -> str:
        return "" if value is None else (f"{value:.3f}" if isinstance(value, float) else str(value))

    for condition, entry in report["conditions"].items():
        absent = entry.get("flagged_on_clean", entry.get("flagged_when_absent"))
        lines.append(
            f"| {condition} | {entry['positives']} | {fmt(entry.get('auroc'))} | {fmt(entry.get('average_precision'))} "
            f"| {fmt(entry.get('threshold'))} | {fmt(entry.get('detected_when_present'))} | {fmt(absent)} |"
        )
    path = folder / "summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
