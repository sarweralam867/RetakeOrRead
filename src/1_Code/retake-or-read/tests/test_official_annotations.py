"""Checks against the real VizWiz annotation files (SRS DR-01, DR-02, DR-05; plan section 3).

Skipped unless the official ``train.json`` and ``val.json`` are present, either in
``data/vizwiz/annotations`` or in the directory named by ``RR_ANNOTATIONS_DIR``.
Only the label files are needed, not the images.

Every number asserted here is quoted in the SRS or the evaluation plan, so a failure
means the downloaded files are not the ones the documents describe.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from retake_or_read.research.annotations import FLAW_KEYS, AnnotationError, load_annotations
from retake_or_read.research.config import load_config
from retake_or_read.research.manifest import FIT, HOLDOUT, TUNE, assign_splits, stratum_of

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = Path(os.environ.get("RR_ANNOTATIONS_DIR") or PROJECT_ROOT / "data" / "vizwiz" / "annotations")

pytestmark = pytest.mark.skipif(
    not ((ANNOTATIONS / "train.json").is_file() and (ANNOTATIONS / "val.json").is_file()),
    reason="official VizWiz annotation files are not present (see scripts/download_vizwiz.py)",
)


@pytest.fixture(scope="module")
def cfg():
    return load_config(PROJECT_ROOT / "config" / "experiment.yaml")


@pytest.fixture(scope="module")
def train(cfg):
    return load_annotations(ANNOTATIONS / "train.json", "train", cfg.labels)


@pytest.fixture(scope="module")
def val(cfg):
    return load_annotations(ANNOTATIONS / "val.json", "val", cfg.labels)


def test_dr01_split_sizes(cfg, train, val):
    expected = cfg.section("expected")
    assert len(train) == expected["train_images"] == 23_431
    assert len(val) == expected["holdout_images"] == 7_750
    assert set(train["image_id"]).isdisjoint(val["image_id"])
    assert (
        train["image_id"].str.match(r"VizWiz_train_\d{8}\.jpg").all()
        and val["image_id"].str.match(r"VizWiz_val_\d{8}\.jpg").all()
    )


def test_votes_are_counts_out_of_five(train, val):
    for frame in (train, val):
        votes = frame[[f"votes_{key}" for key in FLAW_KEYS] + ["votes_unrecognizable"]]
        assert votes.min().min() >= 0 and votes.max().max() == 5


def test_dr05_holdout_label_counts_match_the_documents(cfg, val):
    expected = cfg.section("expected")
    dark, unrecognizable, blur = val["darkness"] == 1, val["unrecognizable"] == 1, val["blur"] == 1
    assert int(blur.sum()) == expected["holdout_blur"] == 3_279
    assert int(dark.sum()) == expected["holdout_darkness"] == 476
    assert int(unrecognizable.sum()) == expected["holdout_unrecognizable"] == 751
    assert int((dark & unrecognizable).sum()) == expected["holdout_dark_unrecognizable"] == 192
    assert int((dark & unrecognizable & ~blur).sum()) == expected["holdout_dark_unrecognizable_no_blur"] == 96
    assert int((dark & ~unrecognizable).sum()) == expected["holdout_dark_recognizable"] == 284


def test_three_vote_label_is_stricter_than_the_dataset_authors_two_vote_label(train, val):
    """The project uses 3 of 5 votes; the dataset authors' loader uses 2. Both are kept."""
    for frame in (train, val):
        strict, loose = int(frame["unrecognizable"].sum()), int(frame["unrecognizable_2votes"].sum())
        assert 0 < strict < loose
        assert (frame.loc[frame["unrecognizable"] == 1, "unrecognizable_2votes"] == 1).all()


def test_dr02_fit_and_tune_sizes_and_stratification(cfg, train, val):
    """Without the images every photo is its own duplicate group; the sizes still follow."""
    frame = pd.concat([train, val], ignore_index=True)
    frame["readable"] = True
    frame["group_id"] = frame["image_id"]
    split = cfg.section("split")
    out = assign_splits(
        frame,
        tune_fraction=float(split["tune_fraction"]),
        seed=cfg.seed,
        stratify=bool(split["stratify"]),
        cross_split=str(split["cross_split_duplicates"]),
    )
    counts = out["split"].value_counts().to_dict()
    assert counts == {FIT: 19_916, HOLDOUT: 7_750, TUNE: 3_515}
    assert set(out.loc[out["official_split"] == "val", "split"]) == {
        HOLDOUT
    }  # DR-03: the official validation split is the holdout

    development = out[out["split"].isin([FIT, TUNE])]
    strata = [
        stratum_of(b, d, u)
        for b, d, u in zip(
            development["blur"], development["darkness"], development["unrecognizable"], strict=True
        )
    ]
    table = pd.crosstab(pd.Series(strata, index=development.index), development["split"])
    for stratum, row in table.iterrows():
        assert abs(row[TUNE] - 0.15 * (row[TUNE] + row[FIT])) < 1.0, (
            stratum
        )  # each label combination keeps its 15% share

    again = assign_splits(
        frame,
        tune_fraction=float(split["tune_fraction"]),
        seed=cfg.seed,
        stratify=bool(split["stratify"]),
        cross_split=str(split["cross_split_duplicates"]),
    )
    assert again["split"].equals(out["split"])  # DR-04: reproducible from the seed


def test_official_test_file_has_no_labels_and_is_refused(cfg):
    path = ANNOTATIONS / "test.json"
    if not path.is_file():
        pytest.skip("test.json is not present")
    with pytest.raises(AnnotationError, match="no vote counts"):
        load_annotations(path, "test", cfg.labels)
