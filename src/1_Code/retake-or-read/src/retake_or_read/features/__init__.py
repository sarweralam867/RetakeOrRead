"""Feature specification and computation for one selected pipeline.

A ``FeatureSpec`` says which extractor runs at which long-edge size. With one size it is
the core design. With two sizes the per-size vectors are concatenated, which is the
EXT-04 multi-resolution comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..constants import DARK_PIXEL_CUTOFF
from ..imaging import resize_long_edge
from .deep import FEATURE_DIMS, is_deep_extractor
from .handcrafted import N_FEATURES as HANDCRAFTED_DIM
from .handcrafted import handcrafted_features

HANDCRAFTED = "handcrafted"
EXTRACTORS: tuple[str, ...] = (HANDCRAFTED, *FEATURE_DIMS)


@dataclass(frozen=True)
class FeatureSpec:
    extractor: str
    long_edges: tuple[int, ...]
    dark_pixel_cutoff: float = DARK_PIXEL_CUTOFF
    log1p_sharpness: bool = False
    weights: str = "IMAGENET1K_V1"
    random_seed: int = 0

    def __post_init__(self) -> None:
        if self.extractor not in EXTRACTORS:
            raise ValueError(f"unknown extractor {self.extractor!r}; choose one of {EXTRACTORS}")
        edges = tuple(int(e) for e in self.long_edges)
        if not edges or any(e < 32 or e > 4096 for e in edges) or len(set(edges)) != len(edges):
            raise ValueError(
                f"long_edges must be distinct sizes between 32 and 4096, got {self.long_edges!r}"
            )
        object.__setattr__(self, "long_edges", edges)

    @property
    def is_deep(self) -> bool:
        return is_deep_extractor(self.extractor)

    @property
    def per_scale_dim(self) -> int:
        return FEATURE_DIMS[self.extractor] if self.is_deep else HANDCRAFTED_DIM

    @property
    def dim(self) -> int:
        return self.per_scale_dim * len(self.long_edges)

    def base_key(self, long_edge: int) -> str:
        """Identifies one cached per-size feature set, including options that change values."""
        if self.is_deep:
            suffix = "" if self.weights == "IMAGENET1K_V1" else f"-{self.weights}{self.random_seed}"
            return f"{self.extractor}{suffix}@{long_edge}"
        suffix = "-log" if self.log1p_sharpness else ""
        cutoff = "" if self.dark_pixel_cutoff == DARK_PIXEL_CUTOFF else f"-dark{self.dark_pixel_cutoff:g}"
        return f"{HANDCRAFTED}{suffix}{cutoff}@{long_edge}"

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": self.extractor,
            "long_edges": list(self.long_edges),
            "feature_dim": self.dim,
        }
        if self.is_deep:
            data["backbone"] = {"arch": self.extractor, "weights": self.weights}
            if self.weights == "random":
                data["backbone"]["random_seed"] = self.random_seed
        else:
            data["options"] = {
                "dark_pixel_cutoff": self.dark_pixel_cutoff,
                "log1p_sharpness": self.log1p_sharpness,
            }
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureSpec:
        options = data.get("options") or {}
        backbone = data.get("backbone") or {}
        spec = cls(
            extractor=str(data["name"]),
            long_edges=tuple(int(e) for e in data["long_edges"]),
            dark_pixel_cutoff=float(options.get("dark_pixel_cutoff", DARK_PIXEL_CUTOFF)),
            log1p_sharpness=bool(options.get("log1p_sharpness", False)),
            weights=str(backbone.get("weights", "IMAGENET1K_V1")),
            random_seed=int(backbone.get("random_seed", 0)),
        )
        declared = data.get("feature_dim")
        if declared is not None and int(declared) != spec.dim:
            raise ValueError(f"feature_dim {declared} does not match the extractor ({spec.dim})")
        return spec


class FeatureComputer:
    """Computes the feature vector of one oriented RGB image for a ``FeatureSpec``."""

    def __init__(
        self,
        spec: FeatureSpec,
        *,
        backbone_state_path: str | Path | None = None,
        torch_threads: int | None = None,
        deep_extractor: Any | None = None,
    ) -> None:
        self.spec = spec
        self._deep = deep_extractor
        if spec.is_deep and self._deep is None:
            from .deep import DeepExtractor

            self._deep = DeepExtractor(
                spec.extractor,
                weights=spec.weights,
                state_dict_path=backbone_state_path,
                random_seed=spec.random_seed,
                num_threads=torch_threads,
            )

    @property
    def deep_extractor(self) -> Any | None:
        return self._deep

    def from_resized(self, resized: np.ndarray) -> np.ndarray:
        """Features of one image that has already been resized to one of the spec's sizes."""
        if self._deep is not None:
            return self._deep.features(resized)
        return handcrafted_features(
            resized,
            dark_pixel_cutoff=self.spec.dark_pixel_cutoff,
            log1p_sharpness=self.spec.log1p_sharpness,
        )

    def compute(self, rgb: np.ndarray) -> np.ndarray:
        """Resize the full frame to each configured long edge and concatenate the features."""
        parts = [self.from_resized(resize_long_edge(rgb, edge)) for edge in self.spec.long_edges]
        vector = parts[0] if len(parts) == 1 else np.concatenate(parts)
        return np.asarray(vector, dtype=np.float64)


__all__ = [
    "EXTRACTORS",
    "HANDCRAFTED",
    "FeatureComputer",
    "FeatureSpec",
    "handcrafted_features",
]
