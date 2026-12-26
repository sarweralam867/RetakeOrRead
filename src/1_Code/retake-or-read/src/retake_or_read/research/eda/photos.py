"""Photo tables: what the EDA can say once the image files are on disk.

File facts (size, shape, format) come from the manifest, which already opened every
photo once. One more pass per photo adds:

* the five handcrafted measures at a 480-pixel long edge, computed by the same code the
  models use, so the EDA sees exactly what a classifier will see;
* how the file was compressed: an estimated JPEG quality, the chroma subsampling and
  whether it is progressive (the starting point of the compression experiment, RQ2).

Measurements are cached in ``photo_measurements.csv`` and only missing photos are
measured, so an interrupted run resumes and a sample can later be topped up to all photos.
"""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, JpegImagePlugin

from ...constants import ALLOWED_LONG_EDGES, HANDCRAFTED_FEATURES
from ...features.handcrafted import handcrafted_features
from ...imaging import Limits, decode_rgb, resize_long_edge
from ..config import ExperimentConfig
from ..manifest import manifest_dir
from .data import LABELS, EdaData

MEASURE_LONG_EDGE = 480
JPEG_COLUMNS: tuple[str, ...] = ("jpeg_quality", "jpeg_standard_tables", "chroma_subsampling", "progressive")
MEASUREMENT_COLUMNS: tuple[str, ...] = ("image_id", *HANDCRAFTED_FEATURES, *JPEG_COLUMNS)
SUBSAMPLING_NAMES = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
# Standard deviation of a photo's 16 x 16 grey thumbnail (0-255 scale). Below this a photo
# is close to one flat tone, and two different photos can look alike to the duplicate rule.
LOW_TEXTURE = 8.0
SIZE_MEASURES = {
    "width_px": "Width (pixels)",
    "height_px": "Height (pixels)",
    "long_edge_px": "Long edge (pixels)",
    "megapixels": "Megapixels",
    "aspect_ratio_w_over_h": "Width / height",
    "file_megabytes": "File size (MB)",
}


# JPEG compression
@lru_cache(maxsize=1)
def _reference_tables() -> np.ndarray:
    """The luminance quantization table Pillow writes at each quality from 1 to 100.

    Taken from Pillow itself, so the estimate is on the same scale as the qualities of the
    compression experiment (evaluation plan 7.1) whatever order Pillow stores tables in.
    """
    tables = []
    blank = Image.new("L", (8, 8), 128)
    for quality in range(1, 101):
        buffer = io.BytesIO()
        blank.save(buffer, format="JPEG", quality=quality)
        tables.append(list(Image.open(io.BytesIO(buffer.getvalue())).quantization[0]))
    return np.asarray(tables, dtype=np.int64)


def estimate_jpeg_quality(luminance_table: Any) -> tuple[float, bool]:
    """Nearest Pillow quality for a luminance quantization table, and whether it matches exactly.

    Cameras often use their own tables, so the value is an estimate: the quality whose
    standard table is closest (smallest sum of absolute differences).
    """
    table = np.asarray(list(luminance_table), dtype=np.int64)
    if table.shape != (64,):
        return float("nan"), False
    distance = np.abs(_reference_tables() - table[None, :]).sum(axis=1)
    best = int(np.argmin(distance))
    return float(best + 1), bool(distance[best] == 0)


def jpeg_facts(data: bytes) -> dict[str, Any]:
    """Compression facts from the file header. Not a JPEG: empty values."""
    facts: dict[str, Any] = {
        "jpeg_quality": float("nan"),
        "jpeg_standard_tables": False,
        "chroma_subsampling": "",
        "progressive": False,
    }
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in ("JPEG", "MPO"):
            return facts
        tables = getattr(img, "quantization", None) or {}
        if 0 in tables:
            facts["jpeg_quality"], facts["jpeg_standard_tables"] = estimate_jpeg_quality(tables[0])
        if img.mode == "L":
            facts["chroma_subsampling"] = "grayscale"
        else:
            facts["chroma_subsampling"] = SUBSAMPLING_NAMES.get(JpegImagePlugin.get_sampling(img), "other")
        facts["progressive"] = bool(img.info.get("progressive") or img.info.get("progression"))
    except MemoryError:
        raise
    except Exception:
        return facts
    return facts


# One pass over the photos
def measure_bytes(data: bytes) -> dict[str, Any]:
    """The five measures and the compression facts of one photo. Raises if it cannot be decoded."""
    small = resize_long_edge(decode_rgb(data), MEASURE_LONG_EDGE)
    values = handcrafted_features(small)
    return {**dict(zip(HANDCRAFTED_FEATURES, (float(v) for v in values), strict=True)), **jpeg_facts(data)}


def measure_file(path: str | Path) -> dict[str, Any] | None:
    """``measure_bytes`` for a file; ``None`` when the file is missing or not a readable image."""
    try:
        return measure_bytes(Path(path).read_bytes())
    except MemoryError:
        raise
    except Exception:
        return None


def measure_paths(
    ids: list[str],
    paths: list[Path],
    *,
    workers: int = 4,
    progress: bool = True,
    label: str = "measuring photos",
) -> pd.DataFrame:
    """One row per photo that could be measured, in the order given."""
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        iterator: Any = pool.map(measure_file, paths)
        if progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(iterator, total=len(paths), desc=label, unit="img")
            except ImportError:
                pass
        rows = [
            {"image_id": image_id, **measured}
            for image_id, measured in zip(ids, iterator, strict=True)
            if measured is not None
        ]
    return pd.DataFrame(rows, columns=list(MEASUREMENT_COLUMNS))


def choose_sample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """About ``n`` photos, drawn proportionally from every partition and label combination.

    Proportional quotas (largest remainder) keep every distribution as it is in the full
    data, so tables from a sample estimate the same quantities.
    """
    frame = frame.sort_values("image_id", kind="stable")
    if n >= len(frame):
        return frame
    strata = (
        frame["split"].astype(str)
        + "|"
        + frame["blur"].astype(str)
        + frame["darkness"].astype(str)
        + frame["unrecognizable"].astype(str)
    )
    sizes = strata.value_counts().sort_index()
    exact = sizes * n / len(frame)
    quota = np.floor(exact).astype(int)
    remainder = n - int(quota.sum())
    for name in (exact - quota).sort_values(ascending=False, kind="stable").index[:remainder]:
        quota[name] += 1
    rng = np.random.default_rng(seed)
    chosen = []
    for name in sizes.index:
        members = frame.index[(strata == name).to_numpy()].to_numpy()
        chosen.extend(rng.choice(members, size=int(quota[name]), replace=False).tolist())
    return frame.loc[sorted(chosen)].sort_values("image_id", kind="stable")


def _read_cache(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=list(MEASUREMENT_COLUMNS))
    try:
        cached = pd.read_csv(path, dtype={"image_id": "string", "chroma_subsampling": "string"})
    except (OSError, ValueError):
        return pd.DataFrame(columns=list(MEASUREMENT_COLUMNS))
    if list(cached.columns) != list(MEASUREMENT_COLUMNS):
        return pd.DataFrame(columns=list(MEASUREMENT_COLUMNS))
    cached["image_id"] = cached["image_id"].astype(object)
    cached["chroma_subsampling"] = (
        cached["chroma_subsampling"].astype(object).where(cached["chroma_subsampling"].notna(), "")
    )
    for column in ("jpeg_standard_tables", "progressive"):
        cached[column] = cached[column].astype(str).str.lower().isin(["true", "1"])
    return cached.drop_duplicates("image_id")


def measure_photos(
    cfg: ExperimentConfig,
    data: EdaData,
    out_dir: Path,
    *,
    workers: int = 4,
    progress: bool = True,
    sample: int | None = None,
    refresh: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Measurements for the readable photos (or a seeded sample of them), using the cache."""
    wanted = data.frame[data.frame["readable"]].sort_values("image_id", kind="stable")
    eligible = len(wanted)
    if sample is not None:
        wanted = choose_sample(wanted, sample, cfg.seed)
    cache_path = out_dir / "photo_measurements.csv"
    cached = pd.DataFrame(columns=list(MEASUREMENT_COLUMNS)) if refresh else _read_cache(cache_path)
    known = set(cached["image_id"])
    todo = wanted[~wanted["image_id"].isin(known)]
    if len(todo):
        paths = [
            cfg.image_path(split, image_id)
            for split, image_id in zip(todo["official_split"], todo["image_id"], strict=True)
        ]
        fresh = measure_paths(todo["image_id"].tolist(), paths, workers=workers, progress=progress)
        frames = [frame for frame in (cached, fresh) if len(frame)]
        cached = pd.concat(frames, ignore_index=True) if frames else cached
        cached = cached.sort_values("image_id", kind="stable").reset_index(drop=True)
        cached.to_csv(cache_path, index=False, lineterminator="\n")
    measured = cached[cached["image_id"].isin(set(wanted["image_id"]))].reset_index(drop=True)
    info = {
        "readable_photos": eligible,
        "requested": len(wanted),
        "measured": len(measured),
        "newly_measured": len(todo),
        "sampled": sample is not None and len(wanted) < eligible,
        "long_edge": MEASURE_LONG_EDGE,
        "cache": str(cache_path),
    }
    return measured, info


# Tables from the manifest alone
def integrity(cfg: ExperimentConfig, data: EdaData) -> pd.DataFrame:
    """Do the files on disk match the label files?"""
    frame = data.frame
    readable = frame["readable"].astype(bool)
    error = frame["error"].astype(str)
    not_found = (~readable) & error.str.contains("FileNotFoundError|No such file", regex=True)
    rows: list[dict[str, Any]] = [
        {"item": "Labelled photos", "count": len(frame)},
        {"item": "Labelled photos with a readable file", "count": int(readable.sum())},
        {"item": "Labelled photos whose file is missing", "count": int(not_found.sum())},
        {
            "item": "Labelled photos whose file cannot be decoded",
            "count": int(((~readable) & ~not_found).sum()),
        },
    ]
    labelled = set(frame["image_id"])
    for split in ("train", "val"):
        folder = cfg.image_dir(split)
        if folder.is_dir():
            on_disk = [p.name for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
            extra = sum(1 for name in on_disk if name not in labelled)
            rows.append({"item": f"Image files in {folder.name}/ without a label", "count": extra})
        else:
            rows.append({"item": f"Image folder {folder} not found", "count": 1})
    for column, title in (("format", "File format"), ("mode", "Colour mode")):
        for value, count in frame.loc[readable, column].astype(str).value_counts().items():
            rows.append({"item": f"{title}: {value}", "count": int(count)})
    rotated = int((frame.loc[readable, "exif_orientation"] != 1).sum())
    rows.append({"item": "Photos stored rotated (EXIF orientation other than 1)", "count": rotated})
    return pd.DataFrame(rows)


def dimension_summary(data: EdaData) -> pd.DataFrame:
    readable = data.development[data.development["readable"]]
    aspect = readable["oriented_width"] / readable["oriented_height"].clip(lower=1)
    series = {
        "width_px": readable["oriented_width"],
        "height_px": readable["oriented_height"],
        "long_edge_px": np.maximum(readable["oriented_width"], readable["oriented_height"]),
        "megapixels": readable["megapixels"],
        "aspect_ratio_w_over_h": aspect,
        "file_megabytes": readable["file_bytes"] / 1e6,
    }
    rows = []
    for name, values in series.items():
        v = np.asarray(values, dtype=np.float64)
        if v.size == 0:
            continue
        rows.append(
            {
                "measure": name,
                "photos": int(v.size),
                "min": v.min(),
                "p05": np.percentile(v, 5),
                "median": np.median(v),
                "p95": np.percentile(v, 95),
                "max": v.max(),
            }
        )
    return pd.DataFrame(rows)


def orientation_counts(data: EdaData) -> pd.DataFrame:
    readable = data.development[data.development["readable"]]
    w, h = readable["oriented_width"].to_numpy(), readable["oriented_height"].to_numpy()
    kinds = np.where(w > h, "landscape", np.where(w < h, "portrait", "square"))
    out = pd.Series(kinds).value_counts().rename_axis("orientation").reset_index(name="photos")
    out["share"] = out["photos"] / max(len(readable), 1)
    out["exif_rotated"] = [
        int(((kinds == k) & (readable["exif_orientation"].to_numpy() != 1)).sum()) for k in out["orientation"]
    ]
    return out


def common_sizes(data: EdaData, top: int = 8) -> pd.DataFrame:
    """The most frequent pixel sizes, as a viewer shows the photo (after EXIF rotation)."""
    readable = data.development[data.development["readable"]]
    sizes = (
        readable["oriented_width"].astype(int).astype(str)
        + " x "
        + readable["oriented_height"].astype(int).astype(str)
    )
    counts = sizes.value_counts().head(top)
    out = counts.rename_axis("width_x_height").reset_index(name="photos")
    out["share"] = out["photos"] / max(len(readable), 1)
    return out


def input_limits(data: EdaData, limits: Limits | None = None) -> pd.DataFrame:
    """How many dataset photos the service would refuse (SRS IF-02, SDD Table 3)."""
    limits = limits or Limits()
    rows = []
    for group, subset in data.groups:
        readable = subset[subset["readable"]]
        n = len(readable)
        pixels = readable["width"].astype(np.int64) * readable["height"].astype(np.int64)
        checks = {
            f"shorter side below {limits.min_side} pixels": (
                np.minimum(readable["width"], readable["height"]) < limits.min_side
            ),
            f"file larger than {limits.max_file_bytes / 1e6:g} MB": readable["file_bytes"]
            > limits.max_file_bytes,
            f"more than {limits.max_pixels / 1e6:g} million pixels": pixels > limits.max_pixels,
            "not a JPEG or PNG file": ~readable["format"].isin(["JPEG", "MPO", "PNG"]),
        }
        any_failure = np.zeros(n, dtype=bool)
        for check, mask in checks.items():
            flags = np.asarray(mask, dtype=bool)
            any_failure |= flags
            rows.append(
                {
                    "group": group,
                    "check": check,
                    "photos": int(flags.sum()),
                    "share": float(flags.mean()) if n else float("nan"),
                }
            )
        rows.append(
            {
                "group": group,
                "check": "refused by at least one limit",
                "photos": int(any_failure.sum()),
                "share": float(any_failure.mean()) if n else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def long_edge_summary(data: EdaData) -> pd.DataFrame:
    """What resizing to each model size does to the development photos."""
    readable = data.development[data.development["readable"]]
    edge = np.maximum(readable["oriented_width"], readable["oriented_height"]).to_numpy(dtype=np.float64)
    rows = []
    for size in ALLOWED_LONG_EDGES:
        rows.append(
            {
                "model_long_edge": size,
                "photos": int(edge.size),
                "enlarged": int((edge < size).sum()),
                "unchanged": int((edge == size).sum()),
                "shrunk": int((edge > size).sum()),
                "share_shrunk": float((edge > size).mean()) if edge.size else float("nan"),
                "median_shrink_factor": float(np.median(edge) / size) if edge.size else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def duplicates_summary(cfg: ExperimentConfig, data: EdaData) -> pd.DataFrame:
    frame = data.frame
    groups = frame.groupby("group_id").size()
    rows: list[dict[str, Any]] = [
        {"item": "Duplicate groups (more than one photo)", "count": int((groups > 1).sum())},
        {"item": "Photos in duplicate groups", "count": int(groups[groups > 1].sum())},
        {"item": "Largest duplicate group", "count": int(groups.max()) if len(groups) else 0},
    ]
    pairs = duplicate_pairs(cfg)
    if pairs is not None:
        for kind in ("exact", "near"):
            rows.append({"item": f"Duplicate pairs: {kind}", "count": int((pairs["kind"] == kind).sum())})
        cross = pairs[(pairs["split_a"] == "holdout") != (pairs["split_b"] == "holdout")]
        rows.append({"item": "Pairs of one training and one holdout photo", "count": len(cross)})
        rows.append(
            {
                "item": f"Near pairs between almost uniform photos (texture below {LOW_TEXTURE:g}): check these first",
                "count": int(low_texture_pairs(pairs).sum()),
            }
        )
    excluded = data.excluded
    rows.append(
        {
            "item": "Training photos excluded because they duplicate a holdout photo",
            "count": int((excluded["exclusion_reason"] == "duplicate_of_holdout").sum()),
        }
    )
    return pd.DataFrame(rows)


def low_texture_pairs(pairs: pd.DataFrame) -> pd.Series:
    """Near-duplicate pairs in which one photo is almost uniform: where a false match is most likely."""
    flatter = pairs[["texture_a", "texture_b"]].min(axis=1)
    return (pairs["kind"] == "near") & (flatter < LOW_TEXTURE)


def duplicate_pairs(cfg: ExperimentConfig) -> pd.DataFrame | None:
    path = manifest_dir(cfg) / "duplicate_pairs.csv"
    if not path.is_file():
        return None
    return pd.read_csv(path, dtype={"image_a": str, "image_b": str, "split_a": str, "split_b": str})


# Tables that need the measurements
def development_measurements(data: EdaData, measured: pd.DataFrame) -> pd.DataFrame:
    """Development photos with labels, file facts and measurements side by side."""
    merged = data.development.merge(measured, on="image_id", how="inner")
    pixels = (merged["width"].astype(np.float64) * merged["height"].astype(np.float64)).clip(lower=1.0)
    merged["bytes_per_pixel"] = merged["file_bytes"].astype(np.float64) / pixels
    return merged


def jpeg_summary(merged: pd.DataFrame) -> pd.DataFrame:
    quality = merged["jpeg_quality"].dropna().to_numpy(dtype=np.float64)
    rows: list[dict[str, Any]] = [{"item": "Photos measured", "value": len(merged), "kind": "count"}]
    if quality.size:
        is_jpeg = merged["jpeg_quality"].notna()
        rows += [
            {"item": "JPEG photos with a quality estimate", "value": int(quality.size), "kind": "count"},
            {
                "item": "Estimated quality: 5th percentile",
                "value": float(np.percentile(quality, 5)),
                "kind": "quality",
            },
            {"item": "Estimated quality: median", "value": float(np.median(quality)), "kind": "quality"},
            {
                "item": "Estimated quality: 95th percentile",
                "value": float(np.percentile(quality, 95)),
                "kind": "quality",
            },
            {
                "item": "Photos whose table is exactly a standard table",
                "value": float(merged.loc[is_jpeg, "jpeg_standard_tables"].mean()),
                "kind": "share",
            },
            {
                "item": "Photos saved as progressive JPEG",
                "value": float(merged.loc[is_jpeg, "progressive"].mean()),
                "kind": "share",
            },
        ]
        sampling = merged["chroma_subsampling"].replace("", np.nan).dropna()
        for name, count in sampling.value_counts().items():
            rows.append(
                {"item": f"Chroma subsampling {name}", "value": float(count) / len(sampling), "kind": "share"}
            )
    return pd.DataFrame(rows, columns=["item", "value", "kind"])


def measures_by_label(merged: pd.DataFrame) -> pd.DataFrame:
    """Quartiles of every measure for photos with and without each label (development)."""
    rows = []
    for label in LABELS:
        for flag in (0, 1):
            subset = merged[merged[label] == flag]
            if subset.empty:
                continue
            row: dict[str, Any] = {"label": label, "positive": flag, "photos": len(subset)}
            for feature in HANDCRAFTED_FEATURES:
                values = subset[feature].to_numpy(dtype=np.float64)
                row[f"{feature}_p25"] = float(np.percentile(values, 25))
                row[f"{feature}_median"] = float(np.median(values))
                row[f"{feature}_p75"] = float(np.percentile(values, 75))
            rows.append(row)
    return pd.DataFrame(rows)
