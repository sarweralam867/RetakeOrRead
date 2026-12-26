"""Readers for the two VizWiz datasets used as unseen tests (SRS 1.6 DR-08, plan 1.2 section 11).

* VizWiz-VQA-Grounding: per visual question, the question, ten answers, the most common
  answer, the photo size and a polygon around the region that answers the question.
* VizWiz-Classification: per photo, ImageNet-style categories and, where the release
  carries them, per-photo quality flags.

Both share the VizWiz photo pool with the Image Quality Issues labels, which belong to the
VizWiz-Captions photos the models are trained on. A photo whose name is in the training
manifest is therefore not unseen and is removed before scoring (``unseen_only``).

The readers accept the shapes the releases have used: a JSON object keyed by photo name, or
a list of records; the photo name under a name key or as any value that looks like a VizWiz
file name; labels under the first key that names categories or labels. Proxy labels are
derived here and documented in ``PROXY_RULES``; they are not human quality labels.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..constants import BLUR, DARKNESS, FRAMING, OBSTRUCTION, OVEREXPOSURE, ROTATION, UNRECOGNIZABILITY

GROUNDING = "grounding"
CLASSIFICATION = "classification"
DATASETS = (GROUNDING, CLASSIFICATION)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
NAME_PATTERN = re.compile(r"VizWiz_(?:train|val|test)_\d+(?:\.jpe?g|\.png)?", re.IGNORECASE)
LABEL_KEYS = (
    "categories",
    "category_ids",
    "category_id",
    "labels",
    "label",
    "classes",
    "class",
    "gt",
    "category",
)
UNANSWERABLE = {"unanswerable", "unsuitable", "unsuitable image"}
BORDER_MARGIN = 0.01  # a region within 1% of the frame edge "touches" it
SMALL_REGION = 0.01  # a region under 1% of the photo is "small"

# Quality-flag names seen in VizWiz releases, mapped to the project's targets.
FLAG_ALIASES = {
    BLUR: ("blr", "blur", "blurry", "blurred"),
    DARKNESS: ("drk", "dark", "darkness", "too_dark"),
    OVEREXPOSURE: ("brt", "bright", "overexposure", "overexposed", "too_bright"),
    FRAMING: ("frm", "framing", "framed", "poor_framing"),
    OBSTRUCTION: ("obs", "obstruction", "obstructed"),
    ROTATION: ("rot", "rotation", "rotated"),
    UNRECOGNIZABILITY: ("unr", "unrecognizable", "unrecognizability"),
}

PROXY_RULES = {
    GROUNDING: {
        UNRECOGNIZABILITY: "most common answer is 'unanswerable' or 'unsuitable' (1) or a real answer (0)",
        FRAMING: f"answer region within {BORDER_MARGIN:.0%} of a frame edge (1) or not (0)",
    },
    CLASSIFICATION: {
        "any": "the release's own per-photo quality flags, where present: votes >= flaw_min_votes, "
        "or a 0/1 flag above 0.5",
    },
}


def image_key(name: Any) -> str:
    """'VizWiz_val_00000001.jpg', a path to it, or 'VizWiz_val_00000001' all become the file name."""
    text = Path(str(name)).name
    return text if text.lower().endswith(IMAGE_SUFFIXES) else text + ".jpg"


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, dict):
        return list(value.values())
    return list(value) if isinstance(value, (list, tuple)) else [value]


def index_images(folders: Iterable[str | Path]) -> dict[str, Path]:
    """Every image under the folders (recursively), by file name. The first one found wins."""
    found: dict[str, Path] = {}
    for folder in folders:
        folder = Path(folder)
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file():
                found.setdefault(path.name, path)
    return found


# VizWiz-VQA-Grounding
def _points(polygon: Any) -> np.ndarray:
    rows = []
    for point in polygon or []:
        if isinstance(point, dict) and "x" in point and "y" in point:
            rows.append((float(point["x"]), float(point["y"])))
        elif isinstance(point, (list, tuple)) and len(point) >= 2:
            rows.append((float(point[0]), float(point[1])))
    return np.array(rows, dtype=float).reshape(-1, 2)


def _area(xy: np.ndarray) -> float:
    if len(xy) < 3:
        return 0.0
    x, y = xy[:, 0], xy[:, 1]
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2)


def _answer_text(answer: Any) -> str:
    return str(answer.get("answer", "")) if isinstance(answer, dict) else str(answer)


def load_grounding(annotation_files: Iterable[str | Path]) -> pd.DataFrame:
    """One row per visual question, with the region measures and the two proxy labels."""
    rows = []
    for path in annotation_files:
        path = Path(path)
        content = json.loads(path.read_text(encoding="utf-8"))
        records = content.items() if isinstance(content, dict) else ((r.get("image"), r) for r in content)
        for key, record in records:
            answers = [_answer_text(a).strip().lower() for a in record.get("answers") or []]
            common = str(record.get("most_common_answer") or "").strip().lower()
            if not common and answers:
                common = max(set(answers), key=answers.count)
            width, height = float(record.get("width") or 0), float(record.get("height") or 0)
            xy = _points(record.get("answer_grounding"))
            if len(xy) and width and height:
                share = _area(xy) / (width * height)
                touches = bool(
                    xy[:, 0].min() <= BORDER_MARGIN * width
                    or xy[:, 0].max() >= (1 - BORDER_MARGIN) * width
                    or xy[:, 1].min() <= BORDER_MARGIN * height
                    or xy[:, 1].max() >= (1 - BORDER_MARGIN) * height
                )
            else:
                share, touches = np.nan, None
            rows.append(
                {
                    "image": image_key(key),
                    "source_file": path.name,
                    "question": str(record.get("question", "")),
                    "most_common_answer": common,
                    "answer_type": str(record.get("answer_type", "")),
                    "width": width,
                    "height": height,
                    "region_share": share,
                    "region_touches_border": touches,
                    f"proxy_{UNRECOGNIZABILITY}": int(common in UNANSWERABLE) if common else np.nan,
                    f"proxy_{FRAMING}": np.nan if touches is None else int(touches),
                }
            )
    return pd.DataFrame(rows)


# VizWiz-Classification
def _record_name(record: dict[str, Any]) -> str | None:
    for key in ("image", "file_name", "filename", "image_name", "name", "img"):
        value = record.get(key)
        if isinstance(value, str) and value:
            return value
    for value in record.values():
        if isinstance(value, str) and NAME_PATTERN.search(value):
            return NAME_PATTERN.search(value).group(0)
    return None


def _labels(value: Any) -> list[Any]:
    if isinstance(value, dict):
        for key in LABEL_KEYS:
            if key in value:
                return _labels(value[key])
        return []
    if isinstance(value, (list, tuple)):
        out: list[Any] = []
        for item in value:
            out.extend(_labels(item) if isinstance(item, (dict, list, tuple)) else [item])
        return out
    return [] if value is None else [value]


def _flags(record: dict[str, Any]) -> dict[str, float]:
    """Numeric or yes/no fields of a record (one level of nesting), lower-cased names."""
    flags: dict[str, float] = {}
    for field, value in record.items():
        if field in LABEL_KEYS:
            continue
        if isinstance(value, dict):
            for key, inner in value.items():
                if isinstance(inner, (bool, int, float)) and not isinstance(inner, str):
                    flags[str(key).lower()] = float(inner)
        elif isinstance(value, (bool, int, float)) and field not in ("id", "image_id", "width", "height"):
            flags[str(field).lower()] = float(value)
    return flags


def proxy_from_flags(flags: dict[str, float], min_votes: int) -> dict[str, float]:
    """Map a record's quality flags to proxy labels. Votes (values above 1) use ``min_votes``."""
    out: dict[str, float] = {}
    for target, aliases in FLAG_ALIASES.items():
        for alias in aliases:
            if alias in flags:
                value = flags[alias]
                out[f"proxy_{target}"] = float(value >= min_votes) if value > 1 else float(value > 0.5)
                break
    return out


def load_classification(
    annotation_files: Iterable[str | Path], label_files: Iterable[str | Path] = (), *, min_votes: int = 2
) -> pd.DataFrame:
    """One row per photo: categories and any proxy labels taken from the release's quality flags."""
    by_image: dict[str, dict[str, Any]] = {}

    def row(name: str) -> dict[str, Any]:
        return by_image.setdefault(image_key(name), {"image": image_key(name), "labels": []})

    for path in annotation_files:
        content = json.loads(Path(path).read_text(encoding="utf-8"))
        records = (
            content.get("images", content.get("annotations", [])) if isinstance(content, dict) else content
        )
        if isinstance(records, dict):
            records = [
                {"image": k, **(v if isinstance(v, dict) else {"labels": v})} for k, v in records.items()
            ]
        for record in records:
            if not isinstance(record, dict):
                continue
            name = _record_name(record)
            if name is None:
                continue
            entry = row(name)
            entry["labels"].extend(_labels(record))
            entry.update(proxy_from_flags(_flags(record), min_votes))
    for path in label_files:
        content = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(content, dict) and isinstance(content.get("images"), list):
            content = content["images"]
        items = content.items() if isinstance(content, dict) else ((_record_name(g), g) for g in content)
        for key, value in items:
            if key is not None:
                row(key)["labels"].extend(_labels(value))
    frame = pd.DataFrame(list(by_image.values()))
    if frame.empty:
        return pd.DataFrame(columns=["image", "labels", "n_labels"])
    frame["n_labels"] = frame["labels"].map(len)
    return frame


# Shared steps
def load_external(name: str, spec: dict[str, Any], *, min_votes: int = 2) -> pd.DataFrame:
    annotations = [Path(p) for p in _as_list(spec.get("annotations"))]
    missing = [str(p) for p in annotations if not p.is_file()]
    if not annotations or missing:
        raise FileNotFoundError(f"{name}: annotation file(s) not found: {missing or 'none configured'}")
    if name == GROUNDING:
        return load_grounding(annotations)
    if name == CLASSIFICATION:
        labels = [Path(p) for p in _as_list(spec.get("labels")) if Path(p).is_file()]
        return load_classification(annotations, labels, min_votes=min_votes)
    raise ValueError(f"unknown external dataset {name!r}; expected one of {DATASETS}")


def unseen_only(frame: pd.DataFrame, training_names: set[str]) -> tuple[pd.DataFrame, int]:
    """Drop photos that are in the training manifest (fitting, tuning or holdout)."""
    seen = frame["image"].isin(training_names)
    return frame.loc[~seen].reset_index(drop=True), int(seen.sum())


def proxy_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith("proxy_") and frame[c].notna().any()]
