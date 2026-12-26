"""Synthetic stand-in for the VizWiz data, for tests and for a demo model.

It writes a small dataset in the official layout (``train/``, ``val/`` and
``annotations/train.json``, ``annotations/val.json``) with procedurally drawn scenes that are
blurred, darkened or blanked to different degrees, and vote counts that follow those
degradations. It lets the whole pipeline and the web application run before the real
dataset has been downloaded.

Nothing trained on this data says anything about real photographs. A bundle made from it
is marked ``"synthetic": true`` and the web page shows a warning banner.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

SIZES: tuple[tuple[int, int], ...] = ((480, 360), (360, 480), (640, 480), (400, 300), (300, 400), (512, 384))


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def draw_scene(rng: np.random.Generator, width: int, height: int) -> np.ndarray:
    """A sharp, well-lit scene with large shapes and fine "print-like" detail."""
    base = rng.integers(110, 235, size=3).astype(np.float32)
    tilt = rng.uniform(-40, 40, size=3).astype(np.float32)
    ramp = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :, None]
    image = np.clip(
        base[None, None, :] + tilt[None, None, :] * ramp + np.zeros((height, width, 3), np.float32), 0, 255
    ).astype(np.uint8)
    for _ in range(int(rng.integers(3, 8))):
        colour = tuple(int(c) for c in rng.integers(20, 240, size=3))
        x0, y0 = int(rng.integers(0, width - 20)), int(rng.integers(0, height - 20))
        w, h = int(rng.integers(20, max(21, width // 2))), int(rng.integers(20, max(21, height // 2)))
        if rng.random() < 0.5:
            cv2.rectangle(
                image, (x0, y0), (min(width - 1, x0 + w), min(height - 1, y0 + h)), colour, thickness=-1
            )
        else:
            cv2.circle(image, (x0 + w // 2, y0 + h // 2), max(8, min(w, h) // 2), colour, thickness=-1)
    # a light label with rows of small dark marks, like printed text
    lw, lh = int(width * rng.uniform(0.35, 0.7)), int(height * rng.uniform(0.25, 0.5))
    lx, ly = int(rng.integers(0, width - lw)), int(rng.integers(0, height - lh))
    cv2.rectangle(image, (lx, ly), (lx + lw, ly + lh), (245, 245, 240), thickness=-1)
    row = ly + 8
    while row < ly + lh - 8:
        col = lx + 6
        while col < lx + lw - 10:
            mark = int(rng.integers(3, 12))
            if rng.random() < 0.8:
                cv2.rectangle(
                    image, (col, row), (min(lx + lw - 4, col + mark), row + 4), (25, 25, 30), thickness=-1
                )
            col += mark + int(rng.integers(2, 6))
        row += int(rng.integers(8, 13))
    return image


def degrade(
    rng: np.random.Generator,
    image: np.ndarray,
    blur: float,
    dark: float,
    blank: bool,
    *,
    bright: float = 0.0,
    shift: float = 0.0,
    finger: bool = False,
) -> np.ndarray:
    out = image.astype(np.float32)
    if shift > 0.0:  # poor framing: the scene slides out of the photo, the gap is plain wall
        dy, dx = (
            int(shift * out.shape[0]) * int(rng.choice([-1, 1])),
            int(shift * out.shape[1]) * int(rng.choice([-1, 1])),
        )
        moved = np.empty_like(out)
        moved[...] = out.reshape(-1, 3).mean(axis=0)
        ys, yd = (
            (slice(0, out.shape[0] - dy), slice(dy, None))
            if dy >= 0
            else (slice(-dy, None), slice(0, out.shape[0] + dy))
        )
        xs, xd = (
            (slice(0, out.shape[1] - dx), slice(dx, None))
            if dx >= 0
            else (slice(-dx, None), slice(0, out.shape[1] + dx))
        )
        moved[yd, xd] = out[ys, xs]
        out = moved
    if finger:  # obstruction: a large, soft, skin-toned shape from one corner
        h, w = out.shape[:2]
        mask = np.zeros((h, w), np.float32)
        cv2.ellipse(
            mask, (int(w * rng.uniform(0, 0.2)), h), (int(w * 0.35), int(h * 0.55)), 0, 0, 360, 1.0, -1
        )
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=9)[..., None]
        skin = np.array(rng.choice([[200, 150, 120], [140, 95, 70], [90, 60, 45]]), np.float32)
        out = out * (1 - mask) + skin * mask
    if blank:  # lens covered or far too close: an almost uniform frame
        colour = rng.integers(30, 200, size=3).astype(np.float32)
        ramp = np.linspace(-12, 12, out.shape[1], dtype=np.float32)[None, :, None]
        out = np.clip(colour[None, None, :] + ramp + np.zeros_like(out), 0, 255)
    if blur > 0.05:
        if rng.random() < 0.5:
            sigma = 0.5 + 9.0 * blur * blur
            out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma, sigmaY=sigma)
        else:  # camera shake: a horizontal or vertical streak
            length = 1 + int(34 * blur)
            kernel = np.zeros((length, length), np.float32)
            if rng.random() < 0.5:
                kernel[length // 2, :] = 1.0 / length
            else:
                kernel[:, length // 2] = 1.0 / length
            out = cv2.filter2D(out, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    out = out * (1.0 - 0.93 * dark)
    if bright > 0.0:  # overexposure: highlights clip to white
        out = out + bright * (255.0 - out) * 0.9 + 60.0 * bright
    out = out + rng.normal(0.0, 2.0 + 5.0 * dark, size=out.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def sample_photo(rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """One photo and its simulated annotation record (without the image name)."""
    width, height = SIZES[int(rng.integers(0, len(SIZES)))]
    kind = rng.random()
    blur = (
        rng.uniform(0.0, 0.15)
        if kind < 0.55
        else (rng.uniform(0.15, 0.6) if kind < 0.85 else rng.uniform(0.6, 1.0))
    )
    kind = rng.random()
    dark = (
        rng.uniform(0.0, 0.2)
        if kind < 0.85
        else (rng.uniform(0.2, 0.7) if kind < 0.95 else rng.uniform(0.7, 1.0))
    )
    blank = rng.random() < 0.03
    bright = rng.uniform(0.5, 0.9) if dark < 0.2 and rng.random() < 0.08 else 0.0
    shift = rng.uniform(0.25, 0.45) if rng.random() < 0.25 else rng.uniform(0.0, 0.08)
    finger = rng.random() < 0.08
    rotated = rng.random() < 0.10
    scene = draw_scene(rng, width, height)
    if rotated:  # a sideways view: the scene drawn for the other orientation, turned
        scene = np.ascontiguousarray(np.rot90(draw_scene(rng, height, width)))
    image = degrade(rng, scene, blur, dark, blank, bright=bright, shift=shift, finger=finger)

    unrecognizable = max(0.95 * blur**1.2, 0.95 * dark, 0.8 * bright, 1.0 if blank else 0.0) + rng.normal(
        0.0, 0.05
    )
    votes_blur = int(rng.binomial(5, _sigmoid(10.0 * (blur - 0.30))))
    votes_dark = int(rng.binomial(5, _sigmoid(10.0 * (dark - 0.45))))
    votes_unrec = int(rng.binomial(5, _sigmoid(12.0 * (unrecognizable - 0.72))))
    votes_frame = int(rng.binomial(5, _sigmoid(14.0 * (shift - 0.2))))
    votes_rot = int(rng.binomial(5, 0.75 if rotated else 0.03))
    votes_bright = int(rng.binomial(5, _sigmoid(10.0 * (bright - 0.4))))
    votes_obstruction = int(rng.binomial(5, 0.8 if finger or blank else 0.02))
    votes_none = max(
        0, 5 - max(votes_blur, votes_dark, votes_frame, votes_rot, votes_bright, votes_obstruction)
    )
    record = {
        "flaws": {
            "FRM": votes_frame,
            "BLR": votes_blur,
            "DRK": votes_dark,
            "BRT": votes_bright,
            "OBS": votes_obstruction,
            "OTH": 0,
            "NON": votes_none,
            "ROT": votes_rot,
        },
        "unrecognizable": votes_unrec,
        "_clear": bool(
            blur < 0.15
            and dark < 0.2
            and not blank
            and not bright
            and shift < 0.1
            and not finger
            and not rotated
        ),  # removed before the file is written
    }
    return image, record


def _save_jpeg(image: np.ndarray, path: Path, quality: int, orientation: int | None = None) -> None:
    picture = Image.fromarray(image)
    if orientation == 6:  # stored rotated; viewers turn it 90 degrees clockwise
        picture = picture.transpose(Image.Transpose.ROTATE_90)
        exif = Image.Exif()
        exif[0x0112] = 6
        picture.save(path, format="JPEG", quality=quality, exif=exif)
    else:
        picture.save(path, format="JPEG", quality=quality)


def generate_dataset(
    root: str | Path, *, n_train: int = 400, n_val: int = 160, seed: int = 0, with_duplicates: bool = True
) -> dict[str, Any]:
    """Write a synthetic dataset in the official layout and return what was planted in it."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    planted: dict[str, Any] = {
        "near_duplicates_within_train": [],
        "exact_duplicates_within_train": [],
        "train_duplicates_of_val": [],
        "exif_rotated": [],
    }
    annotations: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    images: dict[str, list[np.ndarray]] = {"train": [], "val": []}
    for split, count in (("train", n_train), ("val", n_val)):
        (root / split).mkdir(parents=True, exist_ok=True)
        for index in range(count):
            image, record = sample_photo(rng)
            name = f"VizWiz_{split}_{index:08d}.jpg"
            orientation = 6 if index % 37 == 5 else None
            if orientation:
                planted["exif_rotated"].append(name)
            _save_jpeg(image, root / split / name, int(rng.integers(72, 96)), orientation)
            annotations[split].append({"image": name, **record})
            images[split].append(image)

    if with_duplicates and n_train >= 20 and n_val >= 5:
        # Duplicates are planted from clear, textured photos, the kind the detector is built for.
        clear = {
            split: [i for i, r in enumerate(annotations[split]) if r["_clear"] and i % 37 != 5]
            for split in ("train", "val")
        }
        votes = ("flaws", "unrecognizable")
        next_index = n_train

        def add(split: str, source: int, quality: int | None, key: str) -> None:
            nonlocal next_index
            name = f"VizWiz_train_{next_index:08d}.jpg"
            if quality is None:  # a byte-for-byte copy
                shutil.copyfile(root / split / f"VizWiz_{split}_{source:08d}.jpg", root / "train" / name)
            else:  # the same photo saved again at another JPEG quality
                _save_jpeg(images[split][source], root / "train" / name, quality)
            annotations["train"].append(
                {"image": name, **{k: annotations[split][source][k] for k in votes}, "_clear": True}
            )
            planted[key].append((f"VizWiz_{split}_{source:08d}.jpg", name))
            next_index += 1

        for source in clear["train"][:2]:
            add("train", source, 55, "near_duplicates_within_train")
        for source in clear["train"][2:3]:
            add("train", source, None, "exact_duplicates_within_train")
        for source in clear["val"][:2]:  # leakage: a holdout photo that also sits in training
            add("val", source, 60, "train_duplicates_of_val")

    (root / "annotations").mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        order = rng.permutation(len(annotations[split]))  # the official files are not sorted either
        records = [{k: v for k, v in annotations[split][i].items() if not k.startswith("_")} for i in order]
        (root / "annotations" / f"{split}.json").write_text(json.dumps(records), encoding="utf-8")
    # VizWiz-Captions stand-in for the training photos: five captions each; pre-written
    # ("too severe to recognize") mostly where the photo is unrecognizable, with some noise.
    images, notes = [], []
    for index, record in enumerate(annotations["train"]):
        images.append({"id": index, "file_name": record["image"]})
        severe = record["unrecognizable"] >= 3
        for _ in range(5):
            precanned = bool(rng.random() < (0.8 if severe else 0.05))
            notes.append(
                {
                    "image_id": index,
                    "caption": "Quality issues are too severe to recognize visual content."
                    if precanned
                    else "A photo of an object on a table.",
                    "is_precanned": precanned,
                    "is_rejected": False,
                }
            )
    (root / "annotations" / "captions_train.json").write_text(
        json.dumps({"images": images, "annotations": notes}), encoding="utf-8"
    )
    return {
        "root": str(root),
        "n_train": len(annotations["train"]),
        "n_val": len(annotations["val"]),
        "planted": planted,
        "seed": seed,
    }


def generate_external(
    root: str | Path,
    *,
    n_grounding: int = 120,
    n_classification: int = 120,
    seed: int = 1,
    overlap_from: str | Path | None = None,
) -> dict[str, Any]:
    """Write small stand-ins for VizWiz-VQA-Grounding and VizWiz-Classification.

    Photos are named ``VizWiz_test_*`` (unseen). When ``overlap_from`` names a synthetic
    quality dataset, three of its training photos are added to each set under their own
    names, so that the removal of training photos can be checked.
    """
    root = Path(root)
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {"root": str(root), "overlap": []}
    overlap = []
    if overlap_from is not None:
        overlap = sorted((Path(overlap_from) / "train").glob("VizWiz_train_*.jpg"))[:3]
        out["overlap"] = [p.name for p in overlap]
    categories = ["bottle", "can", "remote control", "laptop", "mug", "book", "banknote", "pill bottle"]

    def photo(folder: Path, name: str) -> dict[str, Any]:
        image, record = sample_photo(rng)
        _save_jpeg(image, folder / name, int(rng.integers(75, 95)))
        return record

    # Grounding: answers, the most common answer and a polygon around the answer region.
    folder = root / "grounding" / "images"
    folder.mkdir(parents=True, exist_ok=True)
    grounding: dict[str, Any] = {}
    names = [f"VizWiz_test_{i:08d}.jpg" for i in range(n_grounding)]
    for name in names:
        record = photo(folder, name)
        width, height = 480, 360
        unanswerable = record["unrecognizable"] >= 3
        answer = "unanswerable" if unanswerable else str(rng.choice(categories))
        framed_badly = record["flaws"]["FRM"] >= 2
        w, h = rng.uniform(0.15, 0.5) * width, rng.uniform(0.15, 0.5) * height
        x0 = 0.0 if framed_badly else rng.uniform(0.05, 0.9 - w / width) * width
        y0 = rng.uniform(0.05, 0.9 - h / height) * height
        grounding[name] = {
            "question": "What is this?",
            "answers": [{"answer": answer, "answer_confidence": "yes"} for _ in range(10)],
            "most_common_answer": answer,
            "answer_type": "unanswerable" if unanswerable else "other",
            "height": height,
            "width": width,
            "answer_grounding": [
                {"x": x0, "y": y0},
                {"x": x0 + w, "y": y0},
                {"x": x0 + w, "y": y0 + h},
                {"x": x0, "y": y0 + h},
            ],
        }
    for source in overlap:
        shutil.copyfile(source, folder / source.name)
        grounding[source.name] = {**grounding[names[0]]}
    (root / "grounding" / "annotations").mkdir(parents=True, exist_ok=True)
    (root / "grounding" / "annotations" / "train.json").write_text(json.dumps(grounding), encoding="utf-8")

    # Classification: categories and per-photo quality flags (votes out of 5).
    folder = root / "classification" / "images"
    folder.mkdir(parents=True, exist_ok=True)
    images = []
    for i in range(n_classification):
        name = f"VizWiz_test_{10_000 + i:08d}.jpg"
        record = photo(folder, name)
        images.append(
            {
                "image": name,
                "categories": [int(rng.integers(0, len(categories)))],
                "flaws": {k: int(v) for k, v in record["flaws"].items()},
                "unrecognizable": int(record["unrecognizable"]),
            }
        )
    for source in overlap:
        shutil.copyfile(source, folder / source.name)
        images.append({"image": source.name, "categories": [0], "flaws": {}, "unrecognizable": 0})
    payload = {"categories": [{"id": i, "name": n} for i, n in enumerate(categories)], "images": images}
    (root / "classification" / "annotations.json").write_text(json.dumps(payload), encoding="utf-8")
    out.update(n_grounding=n_grounding, n_classification=n_classification)
    return out


def external_overrides(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    return {
        "paths": {
            "external": {
                "grounding": {
                    "annotations": [str(root / "grounding" / "annotations" / "train.json")],
                    "images": str(root / "grounding" / "images"),
                },
                "classification": {
                    "annotations": str(root / "classification" / "annotations.json"),
                    "images": str(root / "classification" / "images"),
                },
            }
        }
    }


def config_overrides(
    root: str | Path,
    work_dir: str | Path,
    bundles_dir: str | Path,
    candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Configuration overrides that point the pipeline at a synthetic dataset."""
    root = Path(root)
    overrides: dict[str, Any] = {
        "paths": {
            "annotations": {
                "train": str(root / "annotations" / "train.json"),
                "val": str(root / "annotations" / "val.json"),
            },
            "images": {"train": str(root / "train"), "val": str(root / "val")},
            "captions": [str(root / "annotations" / "captions_train.json")],
            "work_dir": str(work_dir),
            "bundles_dir": str(bundles_dir),
        },
        "expected": {},
    }
    if candidates is not None:
        overrides["candidates"] = candidates
    return overrides


def make_demo_bundle(
    out_dir: str | Path,
    *,
    seed: int = 713,
    n_train: int = 1600,
    n_val: int = 200,
    long_edge: int = 480,
    progress: bool = False,
) -> dict[str, Any]:
    """Train a handcrafted-feature model on synthetic photos and write it as a demo bundle.

    The bundle lets the service and the page run end to end before the real model exists.
    It goes through the same manifest, extraction, training and threshold code as the real
    pipeline, and is labelled synthetic.
    """
    from ..bundle import write_bundle
    from .config import load_config
    from .extract import extract_for_candidates
    from .manifest import TUNE, build_manifest, load_manifest, split_frame
    from .thresholds import tune_thresholds
    from .train import labels_of, load_scorer, load_scores, scores_file, train_all

    out_dir = Path(out_dir)
    with tempfile.TemporaryDirectory(prefix="rr-demo-") as scratch:
        scratch_path = Path(scratch)
        generate_dataset(scratch_path / "data", n_train=n_train, n_val=n_val, seed=seed)
        name = f"handcrafted_{long_edge}"
        cfg = load_config(
            None,
            config_overrides(
                scratch_path / "data",
                scratch_path / "work",
                scratch_path / "bundles",
                [{"name": name, "extractor": "handcrafted", "long_edges": [long_edge]}],
            )
            | {"project": {"seed": seed, "model_version": "0.0.0-synthetic-demo"}},
        )
        build_manifest(cfg, workers=4, progress=progress)
        manifest = load_manifest(cfg)
        extract_for_candidates(cfg, manifest, cfg.candidates, ("fit", "tune"), workers=4, progress=progress)
        train_all(cfg, manifest)
        rows = split_frame(manifest, TUNE)
        _, scores = load_scores(scores_file(cfg, name, TUNE))
        policy = dict(cfg.section("thresholds"))
        tuned = tune_thresholds(scores, labels_of(rows), policy)
        digest = write_bundle(
            out_dir,
            spec=cfg.candidate(name).spec,
            scorer=load_scorer(cfg, name),
            thresholds=tuned["thresholds"],
            model_version=cfg.model_version,
            metadata={
                "candidate": name,
                "role": "synthetic demo",
                "seed": seed,
                "warning": "Trained on procedurally generated images. Not a research model; do not report its results.",
                "tuning_summary": tuned["summary"],
            },
            synthetic=True,
            overwrite=True,
        )
    return {
        "bundle": str(out_dir),
        "manifest_sha256": digest,
        "thresholds": tuned["thresholds"].to_dict(),
        "model_version": "0.0.0-synthetic-demo",
    }
