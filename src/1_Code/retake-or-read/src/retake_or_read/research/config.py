"""Experiment configuration: loading, defaults, validation and a hash of the modelling settings."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..constants import (
    BLUR_MIN_VOTES,
    DARKNESS_MIN_VOTES,
    FLAW_MIN_VOTES,
    UNRECOGNIZABLE_MIN_VOTES,
    VOTES_PER_IMAGE,
)
from ..features import FeatureSpec

DEFAULTS: dict[str, Any] = {
    "project": {"seed": 713, "model_version": "1.0", "synthetic_data": False},
    "paths": {
        "annotations": {
            "train": "data/vizwiz/annotations/train.json",
            "val": "data/vizwiz/annotations/val.json",
        },
        "images": {"train": "data/vizwiz/train", "val": "data/vizwiz/val"},
        "extra_image_folders": {},  # name -> folder: other image collections for `rr eda`
        # Unseen test datasets for `rr external` (SRS 1.6 DR-08): grounding, classification.
        # Each: {annotations: file or list, images: folder or list, labels: optional file(s)}.
        "external": {},
        # VizWiz-Captions annotations of the training photos, for `rr cv --captions` (EXT-07).
        "captions": [],
        "work_dir": "work",
        "bundles_dir": "artifacts/bundles",
    },
    "labels": {
        "blur_min_votes": BLUR_MIN_VOTES,
        "darkness_min_votes": DARKNESS_MIN_VOTES,
        "unrecognizable_min_votes": UNRECOGNIZABLE_MIN_VOTES,
        "flaw_min_votes": FLAW_MIN_VOTES,
    },
    "split": {"tune_fraction": 0.15, "stratify": True, "cross_split_duplicates": "exclude"},
    "duplicates": {"enabled": True, "rms_max": 4.0, "relative_max": 0.2, "min_texture": 3.0},
    "expected": {},
    "candidates": [
        {"name": "handcrafted_320", "extractor": "handcrafted", "long_edges": [320]},
        {"name": "handcrafted_480", "extractor": "handcrafted", "long_edges": [480]},
        {"name": "resnet18_320", "extractor": "resnet18", "long_edges": [320]},
        {"name": "resnet18_480", "extractor": "resnet18", "long_edges": [480]},
    ],
    "classifier": {"C": 1.0, "solver": "lbfgs", "max_iter": 1000, "class_weight": "balanced"},
    "selection": {"ap_tolerance": 0.005, "latency_images": 100, "latency_warmup": 10},
    "thresholds": {
        "max_unnecessary_retake_rate": 0.10,
        "max_unrecognizable_to_continue": 0.10,
        "tu_constraint": "point",
    },
    "evaluation": {"bootstrap_resamples": 2000, "confidence": 0.95},
    "jpeg": {"qualities": [95, 75, 50, 25]},
    "native": {"patch": 64, "block": 8},
}


SYNTHETIC_NOTICE = (
    "> **Synthetic data.** These numbers were computed on computer-drawn pictures. "
    "They show that the workflow runs; they are not a research result."
)


class ConfigError(ValueError):
    pass


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


@dataclass(frozen=True)
class Candidate:
    name: str
    spec: FeatureSpec
    extension: bool

    @property
    def family(self) -> str:
        """Candidates of one family compete on resolution first (SDD 3.5)."""
        return self.spec.extractor


@dataclass(frozen=True)
class LabelRules:
    blur_min_votes: int
    darkness_min_votes: int
    unrecognizable_min_votes: int
    flaw_min_votes: int = FLAW_MIN_VOTES  # framing, rotation, overexposure, obstruction
    votes_total: int = VOTES_PER_IMAGE


@dataclass(frozen=True)
class ExperimentConfig:
    raw: dict[str, Any]
    source: Path | None

    # -- simple accessors -------------------------------------------------------------
    @property
    def seed(self) -> int:
        return int(self.raw["project"]["seed"])

    @property
    def model_version(self) -> str:
        return str(self.raw["project"]["model_version"])

    @property
    def synthetic_data(self) -> bool:
        """True for a dry run on generated pictures: bundles and reports are then marked."""
        return bool(self.raw["project"].get("synthetic_data", False))

    def with_data_notice(self, markdown: str) -> str:
        """Put a warning at the top of a report that was computed on synthetic data."""
        if not self.synthetic_data:
            return markdown
        return SYNTHETIC_NOTICE + "\n\n" + markdown

    @property
    def work_dir(self) -> Path:
        return Path(self.raw["paths"]["work_dir"])

    @property
    def bundles_dir(self) -> Path:
        return Path(self.raw["paths"]["bundles_dir"])

    def annotation_path(self, official_split: str) -> Path:
        return Path(self.raw["paths"]["annotations"][official_split])

    def image_dir(self, official_split: str) -> Path:
        return Path(self.raw["paths"]["images"][official_split])

    def image_path(self, official_split: str, image_id: str) -> Path:
        return self.image_dir(official_split) / image_id

    def external_datasets(self) -> dict[str, dict[str, Any]]:
        """Configured unseen test datasets, by name (``paths.external``)."""
        return {str(k): dict(v) for k, v in (self.raw["paths"].get("external") or {}).items() if v}

    @property
    def labels(self) -> LabelRules:
        section = self.raw["labels"]
        return LabelRules(
            int(section["blur_min_votes"]),
            int(section["darkness_min_votes"]),
            int(section["unrecognizable_min_votes"]),
            int(section.get("flaw_min_votes", FLAW_MIN_VOTES)),
        )

    @property
    def candidates(self) -> tuple[Candidate, ...]:
        out = []
        for entry in self.raw["candidates"]:
            weights = str(entry.get("weights", "IMAGENET1K_V1"))
            spec = FeatureSpec(
                extractor=str(entry["extractor"]),
                long_edges=tuple(int(e) for e in entry["long_edges"]),
                log1p_sharpness=bool(entry.get("log1p_sharpness", False)),
                weights=weights,
                # Only an untrained test backbone ("random") has a seed of its own.
                random_seed=int(entry.get("random_seed", self.seed)) if weights == "random" else 0,
            )
            out.append(Candidate(str(entry["name"]), spec, bool(entry.get("extension", False))))
        return tuple(out)

    def candidate(self, name: str) -> Candidate:
        for candidate in self.candidates:
            if candidate.name == name:
                return candidate
        raise ConfigError(f"unknown candidate {name!r}")

    def section(self, name: str) -> dict[str, Any]:
        return self.raw[name]

    # -- provenance -------------------------------------------------------------------
    def modelling_sha256(self) -> str:
        """Hash of every setting except file locations. Stored in the freeze record."""
        payload = {key: value for key, value in self.raw.items() if key != "paths"}
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    # -- directories ------------------------------------------------------------------
    def dir(self, *parts: str, create: bool = True) -> Path:
        path = self.work_dir.joinpath(*parts)
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path


def _validate(raw: dict[str, Any]) -> None:
    labels = raw["labels"]
    for key in ("blur_min_votes", "darkness_min_votes", "unrecognizable_min_votes", "flaw_min_votes"):
        if not 1 <= int(labels[key]) <= VOTES_PER_IMAGE:
            raise ConfigError(f"labels.{key} must be between 1 and {VOTES_PER_IMAGE}")
    split = raw["split"]
    if not 0.0 < float(split["tune_fraction"]) < 1.0:
        raise ConfigError("split.tune_fraction must be between 0 and 1")
    if split["cross_split_duplicates"] not in ("exclude", "keep"):
        raise ConfigError("split.cross_split_duplicates must be 'exclude' or 'keep'")
    from .external_data import DATASETS

    for name, spec in (raw["paths"].get("external") or {}).items():
        if name not in DATASETS:
            raise ConfigError(
                f"paths.external.{name}: unknown dataset; expected one of {', '.join(DATASETS)}"
            )
        if spec and (not isinstance(spec, dict) or not spec.get("annotations") or not spec.get("images")):
            raise ConfigError(f"paths.external.{name} needs 'annotations' and 'images'")
    names = [str(c.get("name", "")) for c in raw["candidates"]]
    if not names or any(not n for n in names) or len(set(names)) != len(names):
        raise ConfigError("candidates need unique, non-empty names")
    for name in names:
        if not all(ch.isalnum() or ch in "_-" for ch in name):
            raise ConfigError(f"candidate name {name!r} may only use letters, digits, '_' and '-'")
    thresholds = raw["thresholds"]
    for key in ("max_unnecessary_retake_rate", "max_unrecognizable_to_continue"):
        if not 0.0 <= float(thresholds[key]) <= 1.0:
            raise ConfigError(f"thresholds.{key} must be between 0 and 1")
    if thresholds["tu_constraint"] not in ("point", "wilson_upper"):
        raise ConfigError("thresholds.tu_constraint must be 'point' or 'wilson_upper'")
    if int(raw["evaluation"]["bootstrap_resamples"]) < 2000:
        raise ConfigError("evaluation.bootstrap_resamples must be at least 2000 (evaluation plan 10.1)")
    for quality in raw["jpeg"]["qualities"]:
        if not 1 <= int(quality) <= 100:
            raise ConfigError("jpeg.qualities must be between 1 and 100")


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    """Load a YAML file on top of the defaults. ``overrides`` is applied last (used by tests)."""
    raw = copy.deepcopy(DEFAULTS)
    source: Path | None = None
    if path is not None:
        import yaml

        source = Path(path)
        with open(source, encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise ConfigError(f"{source} does not contain a mapping")
        raw = _merge(raw, loaded)
    if overrides:
        raw = _merge(raw, overrides)
    _validate(raw)
    config = ExperimentConfig(raw=raw, source=source)
    config.candidates  # noqa: B018  (builds every FeatureSpec so mistakes surface now)
    return config
