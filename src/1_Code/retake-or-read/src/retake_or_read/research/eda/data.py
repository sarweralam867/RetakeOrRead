"""Where the EDA gets its rows.

Two sources give the same table, one row per labelled photo:

* the manifest (``rr manifest``): labels plus file facts, duplicate groups and the fixed
  fitting / tuning / holdout split;
* the two official label files alone, for the days before the photos are on this machine.
  The official training photos are then one undivided set and ``split`` says ``train``.

Either way the official validation photos are the holdout. The EDA describes them (sizes,
label totals) and nothing else: no figure or finding here may be used to choose a model
or a threshold from holdout rows (SRS DR-03, evaluation plan 3.4).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import pandas as pd

from ..annotations import load_annotations
from ..config import ExperimentConfig, LabelRules
from ..manifest import EXCLUDED, FIT, HOLDOUT, TUNE

TRAIN = "train"  # label-file mode: the official training photos, not yet split
MANIFEST = "manifest"
LABEL_FILES = "label files"

DEVELOPMENT = "development"
LABELS: tuple[str, ...] = ("blur", "darkness", "unrecognizable")
LABEL_NAMES = {"blur": "Blur", "darkness": "Darkness", "unrecognizable": "Unrecognizable"}
LABEL_VOTES = {"blur": "votes_BLR", "darkness": "votes_DRK", "unrecognizable": "votes_unrecognizable"}

# Every category the five annotators could mark, in display order. The first three are
# the ones this project predicts.
CATEGORIES: tuple[tuple[str, str, str], ...] = (
    ("BLR", "votes_BLR", "Blur"),
    ("DRK", "votes_DRK", "Darkness"),
    ("UNR", "votes_unrecognizable", "Unrecognizable"),
    ("FRM", "votes_FRM", "Framing"),
    ("ROT", "votes_ROT", "Rotation"),
    ("BRT", "votes_BRT", "Overexposure"),
    ("OBS", "votes_OBS", "Obstruction"),
    ("OTH", "votes_OTH", "Other flaw"),
    ("NON", "votes_NON", "No flaw"),
)
CATEGORY_COLUMN = {key: column for key, column, _ in CATEGORIES}
CATEGORY_NAME = {key: name for key, _, name in CATEGORIES}
PROJECT_CATEGORIES: tuple[str, ...] = ("BLR", "DRK", "UNR")
FLAWS: tuple[str, ...] = ("BLR", "DRK", "FRM", "ROT", "BRT", "OBS", "OTH")  # everything but UNR and NON
FLAW_MIN_VOTES = 2  # the dataset authors' rule for "this photo has the flaw"


@dataclass(frozen=True)
class Partition:
    key: str
    name: str


@dataclass(frozen=True)
class EdaData:
    """The label table and how it was obtained."""

    frame: pd.DataFrame
    source: str  # MANIFEST or LABEL_FILES
    rules: LabelRules
    test_photos: int | None = None  # names in the official test file; its labels are withheld

    @property
    def from_manifest(self) -> bool:
        return self.source == MANIFEST

    @cached_property
    def development(self) -> pd.DataFrame:
        """Photos that may shape the models: fitting and tuning (or all training photos)."""
        keys = [FIT, TUNE] if self.from_manifest else [TRAIN]
        return self.frame[self.frame["split"].isin(keys)]

    @cached_property
    def holdout(self) -> pd.DataFrame:
        return self.frame[self.frame["split"] == HOLDOUT]

    @cached_property
    def excluded(self) -> pd.DataFrame:
        return self.frame[self.frame["split"] == EXCLUDED]

    @property
    def development_name(self) -> str:
        return "development" if self.from_manifest else "training"

    @property
    def partitions(self) -> tuple[Partition, ...]:
        if self.from_manifest:
            return (Partition(FIT, "fitting"), Partition(TUNE, "tuning"), Partition(HOLDOUT, "holdout"))
        return (Partition(TRAIN, "training"), Partition(HOLDOUT, "holdout"))

    def rows(self, key: str) -> pd.DataFrame:
        """Rows of a partition, or of the ``development`` group."""
        if key == DEVELOPMENT:
            return self.development
        return self.frame[self.frame["split"] == key]

    @property
    def groups(self) -> tuple[tuple[str, pd.DataFrame], ...]:
        """The two groups most tables use: (name, rows)."""
        return ((self.development_name, self.development), ("holdout", self.holdout))

    def label_rule(self, label: str) -> int:
        return {
            "blur": self.rules.blur_min_votes,
            "darkness": self.rules.darkness_min_votes,
            "unrecognizable": self.rules.unrecognizable_min_votes,
        }[label]

    def category_rule(self, key: str) -> int:
        """Votes needed for a category to count as present in the label tables."""
        if key == "BLR":
            return self.rules.blur_min_votes
        if key == "DRK":
            return self.rules.darkness_min_votes
        if key == "UNR":
            return self.rules.unrecognizable_min_votes
        return FLAW_MIN_VOTES


def count_test_photos(cfg: ExperimentConfig) -> int | None:
    """Number of names in the official ``test.json`` if it sits beside ``train.json``."""
    path = Path(cfg.annotation_path("train")).with_name("test.json")
    if not path.is_file():
        return None
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return len(records) if isinstance(records, list) else None


def from_manifest(cfg: ExperimentConfig, manifest: pd.DataFrame) -> EdaData:
    return EdaData(manifest.reset_index(drop=True), MANIFEST, cfg.labels, count_test_photos(cfg))


def from_label_files(cfg: ExperimentConfig) -> EdaData:
    """Build the table from ``train.json`` and ``val.json`` without touching any photo."""
    train = load_annotations(cfg.annotation_path("train"), "train", cfg.labels)
    val = load_annotations(cfg.annotation_path("val"), "val", cfg.labels)
    shared = set(train["image_id"]) & set(val["image_id"])
    if shared:
        raise ValueError(f"{len(shared)} image names appear in both label files")
    train["split"] = TRAIN
    val["split"] = HOLDOUT
    frame = (
        pd.concat([train, val], ignore_index=True)
        .sort_values("image_id", kind="stable")
        .reset_index(drop=True)
    )
    return EdaData(frame, LABEL_FILES, cfg.labels, count_test_photos(cfg))
