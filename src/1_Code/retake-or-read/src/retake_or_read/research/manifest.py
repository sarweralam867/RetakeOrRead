"""Dataset manifest, fixed split and audits (SRS DR-01 to DR-06).

``build_manifest`` writes, under ``<work_dir>/manifest``:

* ``manifest.csv``: one row per annotated image with its votes, labels, dimensions,
  checksum, duplicate group and fixed split (``fit``, ``tune``, ``holdout`` or ``excluded``);
* ``duplicate_pairs.csv``: every confirmed duplicate pair;
* ``audit.json``: the DR-01 to DR-06 checks, each with pass or fail and the numbers behind it;
* ``manifest_meta.json``: seed, counts and the manifest's SHA-256.

Split rules:

* all official validation images are the holdout and are never used for fitting or tuning;
* 15% of the eligible official training images are reserved for tuning, the rest for fitting;
* a duplicate group never crosses a split. A training image that duplicates a holdout image
  is excluded from fitting and tuning and counted (docs/DECISIONS.md, D-08), so
  ``fit + tune + excluded`` always equals the number of official training images;
* the split is stratified by the label combination and fully determined by the seed.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..bundle import sha256_file
from .annotations import LABEL_COLUMNS, VOTE_COLUMNS, apply_label_rules, load_annotations
from .config import ExperimentConfig
from .duplicates import Fingerprint, fingerprint_file, group_duplicates

FIT, TUNE, HOLDOUT, EXCLUDED = "fit", "tune", "holdout", "excluded"
MANIFEST_COLUMNS: tuple[str, ...] = (
    "image_id",
    "official_split",
    "split",
    "exclusion_reason",
    "group_id",
    "group_size",
    "width",
    "height",
    "exif_orientation",
    "oriented_width",
    "oriented_height",
    "megapixels",
    "format",
    "mode",
    "file_bytes",
    "file_sha256",
    *VOTE_COLUMNS,
    *LABEL_COLUMNS,
    "unrecognizable_2votes",
    "readable",
    "error",
)
_STRING_COLUMNS = (
    "image_id",
    "official_split",
    "split",
    "exclusion_reason",
    "group_id",
    "format",
    "mode",
    "file_sha256",
    "error",
)


def manifest_dir(cfg: ExperimentConfig) -> Path:
    return cfg.dir("manifest")


def manifest_path(cfg: ExperimentConfig) -> Path:
    return manifest_dir(cfg) / "manifest.csv"


def stratum_of(blur: int, darkness: int, unrecognizable: int) -> str:
    return f"b{int(blur)}d{int(darkness)}u{int(unrecognizable)}"


def choose_tune_groups(groups: pd.DataFrame, n_tune: int, seed: int, stratify: bool) -> set[str]:
    """Pick whole duplicate groups for the tuning set so that it holds ``n_tune`` images.

    ``groups`` has one row per group: ``group_id``, ``size`` and ``stratum``. Quotas per
    stratum are proportional (largest remainder), groups are visited in a seeded random
    order, and a final pass tops up if a multi-image group left a stratum short.
    """
    groups = groups.sort_values("group_id", kind="stable").reset_index(drop=True)
    total = int(groups["size"].sum())
    if not 0 <= n_tune <= total:
        raise ValueError("n_tune is outside the number of available images")
    strata = groups["stratum"].astype(str) if stratify else pd.Series(["all"] * len(groups))
    per_stratum = groups["size"].groupby(strata).sum().sort_index()

    exact = per_stratum * n_tune / max(total, 1)
    quota = np.floor(exact).astype(int)
    remainder = n_tune - int(quota.sum())
    if remainder > 0:
        fractional = (exact - quota).sort_values(ascending=False, kind="stable")
        for name in fractional.index[:remainder]:
            quota[name] += 1

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(groups))
    filled = dict.fromkeys(quota.index, 0)
    chosen: set[str] = set()
    sizes = groups["size"].to_numpy()
    ids = groups["group_id"].to_numpy()
    strata_values = strata.to_numpy()
    for index in order:
        name = strata_values[index]
        if filled[name] + sizes[index] <= quota[name]:
            chosen.add(str(ids[index]))
            filled[name] += int(sizes[index])
    short = n_tune - sum(filled.values())
    if short > 0:
        for index in order:
            if short == 0:
                break
            if str(ids[index]) not in chosen and sizes[index] <= short:
                chosen.add(str(ids[index]))
                short -= int(sizes[index])
    return chosen


def assign_splits(
    frame: pd.DataFrame, *, tune_fraction: float, seed: int, stratify: bool, cross_split: str
) -> pd.DataFrame:
    """Fill ``split`` and ``exclusion_reason`` for a manifest that already has ``group_id``."""
    out = frame.copy()
    out["split"] = ""
    out["exclusion_reason"] = ""
    is_val = (out["official_split"] == "val").to_numpy()
    out.loc[is_val, "split"] = HOLDOUT

    groups_with_holdout = set(out.loc[is_val, "group_id"])
    train = ~is_val
    unreadable = train & ~out["readable"].to_numpy(dtype=bool)
    out.loc[unreadable, ["split", "exclusion_reason"]] = [EXCLUDED, "unreadable"]
    if cross_split == "exclude":
        leaking = train & ~unreadable & out["group_id"].isin(groups_with_holdout).to_numpy()
        out.loc[leaking, ["split", "exclusion_reason"]] = [EXCLUDED, "duplicate_of_holdout"]

    eligible = out[train & (out["split"] == "")]
    if len(eligible):
        representative = (
            eligible.sort_values("image_id", kind="stable").groupby("group_id", sort=True).first()
        )
        group_table = pd.DataFrame(
            {
                "group_id": representative.index.astype(str),
                "size": eligible.groupby("group_id", sort=True).size().to_numpy(),
                "stratum": [
                    stratum_of(b, d, u)
                    for b, d, u in zip(
                        representative["blur"],
                        representative["darkness"],
                        representative["unrecognizable"],
                        strict=True,
                    )
                ],
            }
        )
        n_tune = math.floor(tune_fraction * len(eligible) + 0.5)
        tune_groups = choose_tune_groups(group_table, n_tune, seed, stratify)
        in_tune = eligible["group_id"].isin(tune_groups)
        out.loc[eligible.index[in_tune.to_numpy()], "split"] = TUNE
        out.loc[eligible.index[~in_tune.to_numpy()], "split"] = FIT
    return out


def _fingerprint_all(paths: list[Path], workers: int, progress: bool) -> list[Fingerprint]:
    iterator: Any
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        iterator = pool.map(fingerprint_file, paths)
        if progress:
            try:
                from tqdm import tqdm

                iterator = tqdm(iterator, total=len(paths), desc="reading images", unit="img")
            except ImportError:
                pass
        return list(iterator)


def audit_manifest(
    frame: pd.DataFrame, cfg: ExperimentConfig, n_train_annotations: int, n_val_annotations: int
) -> dict[str, Any]:
    """The DR-01 to DR-06 checks. Each has ``passed`` and the numbers it used."""
    checks: dict[str, Any] = {}
    train = frame[frame["official_split"] == "train"]
    val = frame[frame["official_split"] == "val"]
    counts = frame["split"].value_counts().to_dict()
    n_fit, n_tune = int(counts.get(FIT, 0)), int(counts.get(TUNE, 0))
    n_excluded, n_holdout = int(counts.get(EXCLUDED, 0)), int(counts.get(HOLDOUT, 0))
    expected = cfg.raw.get("expected") or {}

    missing = frame.loc[~frame["readable"].astype(bool), "image_id"].tolist()
    checks["DR-01 official JSON identifiers and vote counts"] = {
        "passed": len(train) == n_train_annotations
        and len(val) == n_val_annotations
        and frame["image_id"].is_unique,
        "train_annotations": n_train_annotations,
        "val_annotations": n_val_annotations,
        "manifest_rows": len(frame),
        "expected_train_images": expected.get("train_images"),
        "expected_holdout_images": expected.get("holdout_images"),
        "counts_match_documents": (
            (expected.get("train_images") in (None, n_train_annotations))
            and (expected.get("holdout_images") in (None, n_val_annotations))
        ),
        "unreadable_or_missing_images": len(missing),
        "unreadable_examples": missing[:10],
    }
    checks["DR-02 fit and tune partition of the training images"] = {
        "passed": n_fit + n_tune + n_excluded == len(train),
        "fit": n_fit,
        "tune": n_tune,
        "excluded": n_excluded,
        "excluded_by_reason": train.loc[train["split"] == EXCLUDED, "exclusion_reason"]
        .value_counts()
        .to_dict(),
        "training_images": len(train),
        "tune_share_of_eligible": round(n_tune / max(n_fit + n_tune, 1), 6),
    }
    checks["DR-03 untouched holdout"] = {
        "passed": n_holdout == len(val)
        and bool((val["split"] == HOLDOUT).all())
        and not bool((train["split"] == HOLDOUT).any()),
        "holdout": n_holdout,
        "validation_images": len(val),
    }
    modelling = frame[frame["split"].isin([FIT, TUNE, HOLDOUT])]
    splits_per_group = modelling.groupby("group_id")["split"].nunique()
    crossing = splits_per_group[splits_per_group > 1]
    checks["DR-04 duplicate groups stay in one split"] = {
        "passed": len(crossing) == 0 or cfg.raw["split"]["cross_split_duplicates"] == "keep",
        "groups_with_more_than_one_image": int((frame.groupby("group_id").size() > 1).sum()),
        "largest_group": int(frame.groupby("group_id").size().max()),
        "review_needed": bool(frame.groupby("group_id").size().max() > 10),
        "review_note": "A group of more than 10 photos is more likely a detector artefact than a real duplicate set; inspect duplicate_pairs.csv.",
        "groups_crossing_splits": len(crossing),
        "crossing_examples": crossing.index.tolist()[:10],
        "detection_enabled": bool(cfg.raw["duplicates"]["enabled"]),
    }
    relabelled = apply_label_rules(frame, cfg.labels)
    labels_ok = all(bool((relabelled[c].to_numpy() == frame[c].to_numpy()).all()) for c in LABEL_COLUMNS)
    holdout = frame[frame["split"] == HOLDOUT]
    observed = {
        "holdout_blur": int(holdout["blur"].sum()),
        "holdout_darkness": int(holdout["darkness"].sum()),
        "holdout_unrecognizable": int(holdout["unrecognizable"].sum()),
        "holdout_dark_unrecognizable": int(
            ((holdout["darkness"] == 1) & (holdout["unrecognizable"] == 1)).sum()
        ),
        "holdout_dark_unrecognizable_no_blur": int(
            ((holdout["darkness"] == 1) & (holdout["unrecognizable"] == 1) & (holdout["blur"] == 0)).sum()
        ),
        "holdout_dark_recognizable": int(
            ((holdout["darkness"] == 1) & (holdout["unrecognizable"] == 0)).sum()
        ),
    }
    differences = {
        k: {"expected": expected[k], "observed": v}
        for k, v in observed.items()
        if expected.get(k) is not None and expected[k] != v
    }
    checks["DR-05 label rules"] = {
        "passed": labels_ok and not differences,
        "rules": {
            "blur": f">={cfg.labels.blur_min_votes}/5",
            "darkness": f">={cfg.labels.darkness_min_votes}/5",
            "unrecognizable": f">={cfg.labels.unrecognizable_min_votes}/5",
        },
        "observed": observed,
        "differences_from_documents": differences,
    }
    required = ["image_id", "width", "height", *VOTE_COLUMNS, "split"]
    readable = frame[frame["readable"].astype(bool)]
    incomplete = int(readable[required].isna().any(axis=1).sum()) + int(
        (readable[["width", "height"]] <= 0).any(axis=1).sum()
    )
    checks["DR-06 manifest fields"] = {
        "passed": incomplete == 0 and bool((frame["split"] != "").all()),
        "rows_with_missing_fields": incomplete,
        "columns": list(frame.columns),
    }
    return {"all_passed": all(c["passed"] for c in checks.values()), "checks": checks}


def build_manifest(cfg: ExperimentConfig, *, workers: int = 8, progress: bool = True) -> dict[str, Any]:
    """Create the manifest and its audit. Returns the metadata that is also written to disk."""
    train = load_annotations(cfg.annotation_path("train"), "train", cfg.labels)
    val = load_annotations(cfg.annotation_path("val"), "val", cfg.labels)
    overlap = set(train["image_id"]) & set(val["image_id"])
    if overlap:
        raise ValueError(f"{len(overlap)} image names appear in both annotation files")
    frame = (
        pd.concat([train, val], ignore_index=True)
        .sort_values("image_id", kind="stable")
        .reset_index(drop=True)
    )

    paths = [cfg.image_path(s, i) for s, i in zip(frame["official_split"], frame["image_id"], strict=True)]
    fingerprints = _fingerprint_all(paths, workers, progress)
    oriented = [fp.oriented_size for fp in fingerprints]
    frame["width"] = [fp.width for fp in fingerprints]
    frame["height"] = [fp.height for fp in fingerprints]
    frame["exif_orientation"] = [fp.exif_orientation for fp in fingerprints]
    frame["oriented_width"] = [w for w, _ in oriented]
    frame["oriented_height"] = [h for _, h in oriented]
    frame["megapixels"] = [round(fp.width * fp.height / 1e6, 4) for fp in fingerprints]
    frame["format"] = [fp.format for fp in fingerprints]
    frame["mode"] = [fp.mode for fp in fingerprints]
    frame["file_bytes"] = [fp.file_bytes for fp in fingerprints]
    frame["file_sha256"] = [fp.file_sha256 for fp in fingerprints]
    frame["readable"] = [fp.readable for fp in fingerprints]
    frame["error"] = [fp.error for fp in fingerprints]

    dup = cfg.raw["duplicates"]
    ids = frame["image_id"].tolist()
    if dup["enabled"]:
        group_ids, pairs = group_duplicates(
            ids,
            fingerprints,
            rms_max=float(dup["rms_max"]),
            relative_max=float(dup["relative_max"]),
            min_texture=float(dup["min_texture"]),
        )
    else:
        group_ids, pairs = list(ids), []
    frame["group_id"] = group_ids
    frame["group_size"] = frame.groupby("group_id")["image_id"].transform("size").astype(int)

    split = cfg.raw["split"]
    frame = assign_splits(
        frame,
        tune_fraction=float(split["tune_fraction"]),
        seed=cfg.seed,
        stratify=bool(split["stratify"]),
        cross_split=str(split["cross_split_duplicates"]),
    )
    frame = frame[list(MANIFEST_COLUMNS)]

    out_dir = manifest_dir(cfg)
    path = manifest_path(cfg)
    frame.to_csv(path, index=False, lineterminator="\n")
    split_of = dict(zip(frame["image_id"], frame["split"], strict=True))
    pair_frame = pd.DataFrame(pairs, columns=["image_a", "image_b", "kind", "rms", "texture_a", "texture_b"])
    pair_frame["split_a"] = pair_frame["image_a"].map(split_of)
    pair_frame["split_b"] = pair_frame["image_b"].map(split_of)
    pair_frame.to_csv(out_dir / "duplicate_pairs.csv", index=False, lineterminator="\n")

    audit = audit_manifest(frame, cfg, len(train), len(val))
    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2, default=str) + "\n", encoding="utf-8")

    counts = {k: int(v) for k, v in frame["split"].value_counts().sort_index().items()}
    prevalence = {
        name: {
            label: round(float(frame.loc[frame["split"] == name, label].mean()), 6) for label in LABEL_COLUMNS
        }
        for name in (FIT, TUNE, HOLDOUT)
        if counts.get(name)
    }
    meta = {
        "seed": cfg.seed,
        "modelling_config_sha256": cfg.modelling_sha256(),
        "annotation_sha256": {
            "train": sha256_file(cfg.annotation_path("train")),
            "val": sha256_file(cfg.annotation_path("val")),
        },
        "split_counts": counts,
        "prevalence": prevalence,
        "duplicate_pairs": len(pair_frame),
        "manifest_sha256": sha256_file(path),
        "audit_passed": audit["all_passed"],
    }
    (out_dir / "manifest_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {"meta": meta, "audit": audit, "path": str(path)}


def load_manifest(cfg: ExperimentConfig) -> pd.DataFrame:
    path = manifest_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; run `rr manifest` first")
    frame = pd.read_csv(
        path, dtype=dict.fromkeys(_STRING_COLUMNS, "string"), keep_default_na=False, na_values=[]
    )
    for column in _STRING_COLUMNS:
        frame[column] = frame[column].astype(object).where(frame[column].notna(), "")
    frame["readable"] = frame["readable"].astype(str).str.lower().isin(["true", "1"])
    return frame.sort_values("image_id", kind="stable").reset_index(drop=True)


def split_frame(manifest: pd.DataFrame, split: str, *, readable_only: bool = True) -> pd.DataFrame:
    """Rows of one split in image-id order."""
    rows = manifest[manifest["split"] == split]
    if readable_only:
        rows = rows[rows["readable"]]
    return rows.sort_values("image_id", kind="stable").reset_index(drop=True)


def manifest_sha256(cfg: ExperimentConfig) -> str:
    return sha256_file(manifest_path(cfg))
