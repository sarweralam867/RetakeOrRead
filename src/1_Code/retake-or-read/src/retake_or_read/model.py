"""The saved scaler and the three logistic-regression classifiers as plain arrays (SDD 3.5).

Training uses scikit-learn. What it learns is only four arrays: the scaler's mean and
scale, and one weight vector plus intercept per target. Those arrays are stored in an
``.npz`` file and scored here with numpy alone, so

* the deployed service needs neither scikit-learn nor pickle (SDD 7.2), and
* tuning, holdout evaluation and runtime all use this one scoring function, and it gives
  a photo the same score whether it is scored alone or in a batch, so thresholds chosen
  on tuning scores mean the same thing at runtime.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .constants import TARGETS
from .errors import BundleError


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


@dataclass(frozen=True)
class LinearScorer:
    """StandardScaler followed by one logistic regression per target."""

    mean: np.ndarray  # (D,)
    scale: np.ndarray  # (D,), never zero
    coef: np.ndarray  # (len(targets), D), rows in the order of ``targets``
    intercept: np.ndarray  # (len(targets),)
    targets: tuple[str, ...] = TARGETS

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float64).reshape(-1)
        scale = np.asarray(self.scale, dtype=np.float64).reshape(-1)
        coef = np.asarray(self.coef, dtype=np.float64)
        intercept = np.asarray(self.intercept, dtype=np.float64).reshape(-1)
        n_targets = len(self.targets)
        if coef.ndim != 2 or coef.shape != (n_targets, mean.shape[0]):
            raise BundleError(
                f"classifier weights have shape {coef.shape}, expected ({n_targets}, {mean.shape[0]})"
            )
        if scale.shape != mean.shape or intercept.shape != (n_targets,):
            raise BundleError("scaler or intercept arrays have the wrong shape")
        for name, array in (("mean", mean), ("scale", scale), ("coef", coef), ("intercept", intercept)):
            if not np.all(np.isfinite(array)):
                raise BundleError(f"classifier array {name!r} contains non-finite values")
        if np.any(scale == 0.0):
            raise BundleError("scaler scale contains zeros")
        for name, array in (("mean", mean), ("scale", scale), ("coef", coef), ("intercept", intercept)):
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    @property
    def dim(self) -> int:
        return int(self.mean.shape[0])

    def _logits(self, vector: np.ndarray) -> list[float]:
        """Logits of one feature vector, each the exactly rounded sum of its products.

        ``math.fsum`` makes the result independent of how the sum is grouped, so a photo
        gets the same score whether it is scored alone (runtime) or as one row of a large
        matrix (tuning and evaluation). A BLAS matrix product does not guarantee that.
        """
        products = self.coef * ((vector - self.mean) / self.scale)
        return [
            math.fsum(row) + bias
            for row, bias in zip(products.tolist(), self.intercept.tolist(), strict=True)
        ]

    def scores(self, features: np.ndarray) -> np.ndarray:
        """Positive-class scores in [0, 1]: shape (3,) for one vector, (N, 3) for a matrix."""
        x = np.asarray(features, dtype=np.float64)
        single = x.ndim == 1
        x2 = x.reshape(1, -1) if single else x
        if x2.ndim != 2 or x2.shape[1] != self.dim:
            raise ValueError(f"expected {self.dim} features, got shape {x.shape}")
        logits = np.array([self._logits(row) for row in x2], dtype=np.float64).reshape(-1, len(self.targets))
        out = sigmoid(logits)
        return out[0] if single else out

    def save(self, path: str | Path) -> None:
        np.savez(
            str(path),
            scaler_mean=self.mean,
            scaler_scale=self.scale,
            coef=self.coef,
            intercept=self.intercept,
            targets=np.array(self.targets),
        )

    @classmethod
    def load(cls, path: str | Path) -> LinearScorer:
        try:
            with np.load(str(path), allow_pickle=False) as data:
                targets = tuple(str(t) for t in data["targets"].tolist())
                return cls(
                    mean=data["scaler_mean"],
                    scale=data["scaler_scale"],
                    coef=data["coef"],
                    intercept=data["intercept"],
                    targets=targets,
                )
        except BundleError:
            raise
        except Exception as exc:
            raise BundleError(
                f"cannot read classifier file {Path(path).name}: {type(exc).__name__}"
            ) from None

    @classmethod
    def from_sklearn(cls, scaler, classifiers: dict) -> LinearScorer:
        """Export a fitted ``StandardScaler`` and ``{target: LogisticRegression}``."""
        coef = np.vstack([classifiers[t].coef_.reshape(1, -1) for t in TARGETS])
        intercept = np.array([float(classifiers[t].intercept_.reshape(-1)[0]) for t in TARGETS])
        return cls(mean=scaler.mean_.copy(), scale=scaler.scale_.copy(), coef=coef, intercept=intercept)
