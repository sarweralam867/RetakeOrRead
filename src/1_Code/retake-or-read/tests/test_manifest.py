"""SRS DR-01 to DR-06: annotations, label rules, duplicate grouping, the fixed split and its audits."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from retake_or_read.research import synthetic
from retake_or_read.research.annotations import AnnotationError, load_annotations
from retake_or_read.research.config import LabelRules, load_config
from retake_or_read.research.duplicates import fingerprint_bytes, group_duplicates
from retake_or_read.research.manifest import (
    EXCLUDED,
    FIT,
    HOLDOUT,
    TUNE,
    assign_splits,
    build_manifest,
    choose_tune_groups,
    load_manifest,
)

from .conftest import encode, make_rgb

RULES = LabelRules(2, 2, 3)


def _write(path, records):
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def _record(name, blr=0, drk=0, unrec=0):
    return {
        "image": name,
        "flaws": {
            "FRM": 0,
            "BLR": blr,
            "DRK": drk,
            "BRT": 0,
            "OBS": 0,
            "OTH": 0,
            "NON": 5 - max(blr, drk),
            "ROT": 0,
        },
        "unrecognizable": unrec,
    }


# Annotations and label rules
def test_dr05_label_rules_from_vote_counts(tmp_path):
    records = [
        _record(f"VizWiz_train_{i:08d}.jpg", blr=b, drk=d, unrec=u)
        for i, (b, d, u) in enumerate([(1, 1, 2), (2, 2, 3), (5, 0, 5), (0, 5, 0)])
    ]
    frame = load_annotations(_write(tmp_path / "train.json", records[::-1]), "train", RULES)
    assert frame["image_id"].tolist() == sorted(frame["image_id"])  # sorted, whatever the file order
    assert frame["blur"].tolist() == [0, 1, 1, 0]  # positive from 2 of 5 votes
    assert frame["darkness"].tolist() == [0, 1, 0, 1]
    assert frame["unrecognizable"].tolist() == [0, 1, 1, 0]  # positive from 3 of 5 votes
    assert frame["unrecognizable_2votes"].tolist() == [
        1,
        1,
        1,
        0,
    ]  # the dataset authors' rule, kept for sensitivity


def test_dr01_unusable_annotation_files_are_refused(tmp_path):
    with pytest.raises(AnnotationError, match="no vote counts"):
        load_annotations(
            _write(tmp_path / "test.json", [{"image": "VizWiz_test_00000000.jpg"}]), "train", RULES
        )
    with pytest.raises(AnnotationError, match="twice"):
        load_annotations(_write(tmp_path / "dup.json", [_record("a.jpg"), _record("a.jpg")]), "train", RULES)
    with pytest.raises(AnnotationError, match="vote count"):
        load_annotations(_write(tmp_path / "bad.json", [_record("a.jpg", blr=6)]), "train", RULES)
    with pytest.raises(AnnotationError, match="not found"):
        load_annotations(tmp_path / "missing.json", "train", RULES)


# Duplicates
def test_dr04_duplicates_and_reencoded_copies_share_a_group_and_dark_frames_do_not():
    photo_a, photo_b = make_rgb(480, 360, seed=1), make_rgb(480, 360, seed=2)
    black_1 = np.zeros((360, 480, 3), np.uint8)
    black_2 = np.full((360, 480, 3), 2, np.uint8)
    files = {
        "a.jpg": encode(photo_a, "JPEG", quality=92),
        "a_copy.jpg": encode(photo_a, "JPEG", quality=92),  # identical bytes
        "a_q40.jpg": encode(photo_a, "JPEG", quality=40),  # same photo, re-encoded
        "a_small.jpg": encode(photo_a[::2, ::2], "JPEG", quality=85),  # same photo, half size
        "b.jpg": encode(photo_b, "JPEG", quality=92),
        "black1.jpg": encode(black_1, "JPEG", quality=92),
        "black2.jpg": encode(black_2, "JPEG", quality=92),
    }
    ids = sorted(files)
    groups, pairs = group_duplicates(ids, [fingerprint_bytes(files[i]) for i in ids])
    group = dict(zip(ids, groups, strict=True))
    assert group["a.jpg"] == group["a_copy.jpg"] == group["a_q40.jpg"] == group["a_small.jpg"] == "a.jpg"
    assert group["b.jpg"] == "b.jpg"
    assert group["black1.jpg"] != group["black2.jpg"]  # two different dark frames are not "the same photo"
    assert {p["kind"] for p in pairs} == {"exact", "near"}


def test_unreadable_files_are_flagged_not_fatal():
    fingerprint = fingerprint_bytes(b"\xff\xd8\xff not a real jpeg")
    assert fingerprint.readable is False and fingerprint.error


# Split
def _frame(n_train=400, n_val=100, seed=0):
    rng = np.random.default_rng(seed)
    n = n_train + n_val
    frame = pd.DataFrame(
        {
            "image_id": [f"img_{i:05d}" for i in range(n)],
            "official_split": ["train"] * n_train + ["val"] * n_val,
            "blur": (rng.random(n) < 0.4).astype(int),
            "darkness": (rng.random(n) < 0.08).astype(int),
            "unrecognizable": (rng.random(n) < 0.1).astype(int),
            "readable": True,
        }
    )
    frame["group_id"] = frame["image_id"]
    return frame


def test_dr02_dr03_split_sizes_and_untouched_holdout():
    frame = _frame()
    out = assign_splits(frame, tune_fraction=0.15, seed=713, stratify=True, cross_split="exclude")
    counts = out["split"].value_counts().to_dict()
    assert counts == {FIT: 340, TUNE: 60, HOLDOUT: 100}
    assert set(out.loc[out["official_split"] == "val", "split"]) == {HOLDOUT}
    assert not (out.loc[out["official_split"] == "train", "split"] == HOLDOUT).any()


def test_documented_split_sizes_follow_from_15_percent_of_23431():
    groups = pd.DataFrame({"group_id": [f"g{i:05d}" for i in range(23431)], "size": 1, "stratum": "all"})
    assert int(np.floor(0.15 * 23431 + 0.5)) == 3515
    assert (
        len(choose_tune_groups(groups, 3515, seed=1, stratify=False)) == 3515
    )  # and 19,916 remain for fitting


def test_split_is_reproducible_and_depends_on_the_seed():
    frame = _frame()
    a = assign_splits(frame, tune_fraction=0.15, seed=1, stratify=True, cross_split="exclude")["split"]
    b = assign_splits(frame, tune_fraction=0.15, seed=1, stratify=True, cross_split="exclude")["split"]
    c = assign_splits(frame, tune_fraction=0.15, seed=2, stratify=True, cross_split="exclude")["split"]
    assert a.equals(b) and not a.equals(c)


def test_stratification_keeps_rare_label_prevalence_close():
    frame = _frame(n_train=4000, n_val=10, seed=3)
    out = assign_splits(frame, tune_fraction=0.15, seed=5, stratify=True, cross_split="exclude")
    for label in ("blur", "darkness", "unrecognizable"):
        fit = out.loc[out["split"] == FIT, label].mean()
        tune = out.loc[out["split"] == TUNE, label].mean()
        assert abs(fit - tune) < 0.006


def test_dr04_groups_never_cross_splits_and_holdout_duplicates_are_excluded():
    frame = _frame()
    frame.loc[[0, 1, 2], "group_id"] = "img_00000"  # three training copies of one photo
    frame.loc[[10, 405], "group_id"] = "img_00010"  # a training photo that duplicates a holdout photo
    frame.loc[20, "readable"] = False
    out = assign_splits(frame, tune_fraction=0.15, seed=4, stratify=True, cross_split="exclude")
    assert out.loc[[0, 1, 2], "split"].nunique() == 1
    assert out.loc[10, "split"] == EXCLUDED and out.loc[10, "exclusion_reason"] == "duplicate_of_holdout"
    assert out.loc[405, "split"] == HOLDOUT
    assert out.loc[20, "split"] == EXCLUDED and out.loc[20, "exclusion_reason"] == "unreadable"
    train = out[out["official_split"] == "train"]
    assert (train["split"].isin([FIT, TUNE, EXCLUDED])).all() and len(
        train
    ) == 400  # fit + tune + excluded = all training photos
    modelling = out[out["split"].isin([FIT, TUNE, HOLDOUT])]
    assert (modelling.groupby("group_id")["split"].nunique() == 1).all()
    assert (out["split"] == TUNE).sum() == round(
        0.15 * ((out["split"] == FIT).sum() + (out["split"] == TUNE).sum())
    )


def test_group_quota_is_met_with_multi_photo_groups():
    groups = pd.DataFrame(
        {
            "group_id": [f"g{i:03d}" for i in range(50)],
            "size": [3] * 10 + [1] * 40,
            "stratum": ["x"] * 25 + ["y"] * 25,
        }
    )
    chosen = choose_tune_groups(groups, 11, seed=0, stratify=True)
    assert int(groups[groups["group_id"].isin(chosen)]["size"].sum()) == 11


# Synthetic dataset manifest
@pytest.fixture(scope="module")
def synthetic_manifest(tmp_path_factory):
    root = tmp_path_factory.mktemp("manifest")
    planted = synthetic.generate_dataset(root / "data", n_train=160, n_val=60, seed=2)["planted"]
    cfg = load_config(None, synthetic.config_overrides(root / "data", root / "work", root / "bundles"))
    result = build_manifest(cfg, workers=2, progress=False)
    return cfg, load_manifest(cfg), result, planted


def test_dr06_manifest_is_complete_and_audits_pass(synthetic_manifest):
    cfg, manifest, result, _ = synthetic_manifest
    assert result["audit"]["all_passed"], result["audit"]
    assert len(result["audit"]["checks"]) == 6
    for column in (
        "image_id",
        "width",
        "height",
        "votes_BLR",
        "votes_DRK",
        "votes_unrecognizable",
        "split",
        "file_sha256",
        "group_id",
    ):
        assert column in manifest.columns and manifest[column].notna().all()
    assert (manifest["width"] > 0).all() and manifest["readable"].all()
    counts = manifest["split"].value_counts()
    assert (
        counts[FIT] + counts[TUNE] + counts.get(EXCLUDED, 0) == (manifest["official_split"] == "train").sum()
    )
    assert counts[HOLDOUT] == 60
    assert result["meta"]["seed"] == cfg.seed and len(result["meta"]["manifest_sha256"]) == 64


def test_planted_duplicates_are_found_and_leakage_is_removed(synthetic_manifest):
    _, manifest, _, planted = synthetic_manifest
    by_id = manifest.set_index("image_id")
    for a, b in planted["near_duplicates_within_train"] + planted["exact_duplicates_within_train"]:
        assert by_id.loc[a, "group_id"] == by_id.loc[b, "group_id"]
        assert by_id.loc[a, "split"] == by_id.loc[b, "split"]
    for holdout_id, train_id in planted["train_duplicates_of_val"]:
        assert by_id.loc[holdout_id, "split"] == HOLDOUT
        assert by_id.loc[train_id, "split"] == EXCLUDED
    assert (
        manifest.groupby("group_id").size() > 1
    ).sum() == 5  # exactly the planted groups, no false matches


def test_exif_rotated_photos_report_oriented_dimensions(synthetic_manifest):
    _, manifest, _, planted = synthetic_manifest
    rotated = manifest[manifest["image_id"].isin(planted["exif_rotated"])]
    assert len(rotated) > 0 and (rotated["exif_orientation"] == 6).all()
    assert (rotated["oriented_width"] == rotated["height"]).all() and (
        rotated["oriented_height"] == rotated["width"]
    ).all()


def test_manifest_is_identical_when_rebuilt(synthetic_manifest):
    cfg, manifest, result, _ = synthetic_manifest
    again = build_manifest(cfg, workers=1, progress=False)
    assert again["meta"]["manifest_sha256"] == result["meta"]["manifest_sha256"]
    assert load_manifest(cfg).equals(manifest)


def test_expected_counts_from_the_documents_are_audited(synthetic_manifest, tmp_path):
    cfg, _, _, _ = synthetic_manifest
    strict = load_config(
        None,
        {
            **cfg.raw,
            "expected": {"holdout_blur": 3279},
            "paths": {**cfg.raw["paths"], "work_dir": str(tmp_path / "work")},
        },
    )
    result = build_manifest(strict, workers=2, progress=False)
    check = result["audit"]["checks"]["DR-05 label rules"]
    assert check["passed"] is False and "holdout_blur" in check["differences_from_documents"]
