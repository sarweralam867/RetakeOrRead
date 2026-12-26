"""Other image collections: describe any folder of photos beside the VizWiz data.

The models are trained on VizWiz photos, but the web page assesses frames from a phone's
video stream, and a team may hold further datasets. This module measures any folder of
JPEG or PNG files with the same code and puts it next to the development data, so
differences in size, brightness and sharpness show before a model meets the photos.

A collection needs no labels. If a CSV is given (an ``image`` column with file names and
one 0/1 column per label), its class balance is reported as well.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import ExperimentConfig
from ..duplicates import fingerprint_bytes
from .photos import IMAGE_SUFFIXES, measure_bytes

DEFAULT_MAX_PHOTOS = 2000


@dataclass(frozen=True)
class Collection:
    name: str
    folder: Path
    labels: Path | None = None
    max_photos: int = DEFAULT_MAX_PHOTOS


def parse_collections(cfg: ExperimentConfig, also: list[str] | None = None) -> list[Collection]:
    """Collections from ``paths.extra_image_folders`` in the configuration and from ``--also NAME=FOLDER``."""
    found: dict[str, Collection] = {}
    configured = cfg.raw["paths"].get("extra_image_folders") or {}
    if not isinstance(configured, dict):
        raise ValueError("paths.extra_image_folders must map a name to a folder")
    for name, entry in configured.items():
        if isinstance(entry, dict):
            if "images" not in entry:
                raise ValueError(f"paths.extra_image_folders.{name} needs an 'images' folder")
            found[str(name)] = Collection(
                str(name),
                Path(str(entry["images"])),
                Path(str(entry["labels"])) if entry.get("labels") else None,
                int(entry.get("max_photos", DEFAULT_MAX_PHOTOS)),
            )
        else:
            found[str(name)] = Collection(str(name), Path(str(entry)))
    for item in also or []:
        name, separator, folder = item.partition("=")
        if not separator or not name.strip() or not folder.strip():
            raise ValueError(f"--also expects NAME=FOLDER, got {item!r}")
        found[name.strip()] = Collection(name.strip(), Path(folder.strip()))
    for collection in found.values():
        if not all(ch.isalnum() or ch in "_-" for ch in collection.name):
            raise ValueError(f"collection name {collection.name!r} may only use letters, digits, '_' and '-'")
    return list(found.values())


def list_images(folder: Path) -> list[Path]:
    """Every JPEG and PNG file below ``folder``, in a stable order."""
    if not folder.is_dir():
        raise FileNotFoundError(f"image folder not found: {folder}")
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def _measure_one(path: Path) -> dict[str, Any]:
    row: dict[str, Any] = {"file": path.name, "readable": False}
    try:
        data = path.read_bytes()
    except OSError:
        return row
    fingerprint = fingerprint_bytes(data)
    width, height = fingerprint.oriented_size
    row.update(
        {
            "readable": fingerprint.readable,
            "width": width,
            "height": height,
            "megapixels": round(fingerprint.width * fingerprint.height / 1e6, 4),
            "file_bytes": fingerprint.file_bytes,
            "format": fingerprint.format,
        }
    )
    if fingerprint.readable:
        try:
            row.update(measure_bytes(data))
        except MemoryError:
            raise
        except Exception:
            row["readable"] = False
    return row


def measure_collection(
    collection: Collection, *, seed: int, workers: int = 4, progress: bool = True
) -> tuple[pd.DataFrame, int]:
    """Per-photo facts and measures for a collection (a seeded sample if it is large)."""
    files = list_images(collection.folder)
    found = len(files)
    if found > collection.max_photos:
        rng = np.random.default_rng(seed)
        files = [files[i] for i in np.sort(rng.choice(found, size=collection.max_photos, replace=False))]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        iterator: Any = pool.map(_measure_one, files)
        if progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(iterator, total=len(files), desc=f"measuring {collection.name}", unit="img")
            except ImportError:
                pass
        rows = list(iterator)
    frame = pd.DataFrame(rows)
    if "readable" not in frame.columns:
        frame["readable"] = pd.Series(dtype=bool)
    return frame, found


def _quartiles(values: np.ndarray) -> tuple[float, float, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    low, mid, high = np.percentile(values, [25, 50, 75])
    return float(low), float(mid), float(high)


def summary_row(name: str, frame: pd.DataFrame, found: int) -> dict[str, Any]:
    """One line of the comparison table. ``frame`` needs width, height and the measures."""
    readable = frame[frame["readable"].astype(bool)] if "readable" in frame.columns else frame
    row: dict[str, Any] = {
        "collection": name,
        "photos_found": int(found),
        "photos_measured": len(readable),
        "unreadable": len(frame) - len(readable),
    }
    if readable.empty or "luminance" not in readable.columns:
        return row
    width = readable["width"].to_numpy(dtype=np.float64)
    height = readable["height"].to_numpy(dtype=np.float64)
    row["megapixels_median"] = float(np.median(readable["megapixels"].to_numpy(dtype=np.float64)))
    row["long_edge_median"] = float(np.median(np.maximum(width, height)))
    row["share_portrait"] = float((height > width).mean())
    row["file_megabytes_median"] = float(np.median(readable["file_bytes"].to_numpy(dtype=np.float64)) / 1e6)
    luminance = readable["luminance"].to_numpy(dtype=np.float64)
    sharpness = np.log10(readable["laplacian_variance"].to_numpy(dtype=np.float64) + 1.0)
    row["luminance_p25"], row["luminance_median"], row["luminance_p75"] = _quartiles(luminance)
    row["log_sharpness_p25"], row["log_sharpness_median"], row["log_sharpness_p75"] = _quartiles(sharpness)
    row["dark_pixel_fraction_median"] = float(
        np.median(readable["dark_pixel_fraction"].to_numpy(dtype=np.float64))
    )
    quality = (
        readable["jpeg_quality"].to_numpy(dtype=np.float64)
        if "jpeg_quality" in readable.columns
        else np.array([])
    )
    quality = quality[np.isfinite(quality)]
    row["jpeg_quality_median"] = float(np.median(quality)) if quality.size else float("nan")
    return row


def reference_frame(merged: pd.DataFrame) -> pd.DataFrame:
    """The development photos in the column layout ``summary_row`` expects."""
    out = merged.copy()
    out["width"], out["height"] = merged["oriented_width"], merged["oriented_height"]
    out["readable"] = True
    return out


def collection_labels(collection: Collection) -> pd.DataFrame:
    """Class balance from an optional label CSV: an ``image`` column and 0/1 columns."""
    columns = ["collection", "label", "photos", "positives", "prevalence"]
    if collection.labels is None:
        return pd.DataFrame(columns=columns)
    table = pd.read_csv(collection.labels)
    if "image" not in table.columns:
        raise ValueError(f"{collection.labels}: an 'image' column with the file names is required")
    rows = []
    for column in table.columns:
        if column == "image":
            continue
        values = pd.to_numeric(table[column], errors="coerce").dropna()
        if values.empty or not values.isin([0, 1]).all():
            continue
        rows.append(
            {
                "collection": collection.name,
                "label": column,
                "photos": len(values),
                "positives": int(values.sum()),
                "prevalence": float(values.mean()),
            }
        )
    return pd.DataFrame(rows, columns=columns)
