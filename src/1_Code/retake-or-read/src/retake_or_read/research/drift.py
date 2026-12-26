"""Population Stability Index and Jensen-Shannon distance between two samples (plan 1.2 section 11).

Continuous scores are binned at the reference sample's deciles; categories (decisions) are
compared directly. Empty bins get a small floor so that PSI stays finite. The JSD uses base 2,
so it lies between 0 (same distribution) and 1.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

EPSILON = 1e-4


def shares(counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total <= 0:
        raise ValueError("an empty sample has no distribution")
    return np.clip(counts / total, EPSILON, None) / np.clip(counts / total, EPSILON, None).sum()


def psi(reference_counts: Sequence[float], new_counts: Sequence[float]) -> float:
    p, q = shares(np.asarray(reference_counts)), shares(np.asarray(new_counts))
    return float(np.sum((q - p) * np.log(q / p)))


def jsd(reference_counts: Sequence[float], new_counts: Sequence[float]) -> float:
    p, q = shares(np.asarray(reference_counts)), shares(np.asarray(new_counts))
    m = (p + q) / 2
    divergence = 0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m))
    return float(np.sqrt(max(divergence, 0.0)))


def decile_edges(reference: np.ndarray) -> np.ndarray:
    inner = np.unique(np.quantile(np.asarray(reference, float), np.linspace(0.1, 0.9, 9)))
    return np.concatenate([[-np.inf], inner, [np.inf]])


def psi_reading(value: float) -> str:
    """The usual reading of PSI: below 0.1 stable, 0.1 to 0.25 moderate shift, above 0.25 large shift."""
    if value < 0.1:
        return "stable"
    return "moderate shift" if value < 0.25 else "large shift"


def compare_continuous(reference: np.ndarray, new: np.ndarray) -> dict[str, Any]:
    edges = decile_edges(reference)
    ref_counts = np.histogram(reference, edges)[0]
    new_counts = np.histogram(new, edges)[0]
    value = psi(ref_counts, new_counts)
    return {
        "psi": value,
        "psi_reading": psi_reading(value),
        "jsd": jsd(ref_counts, new_counts),
        "reference_median": float(np.median(reference)),
        "new_median": float(np.median(new)),
        "bins": len(edges) - 1,
    }


def compare_categories(
    reference: Sequence[Any], new: Sequence[Any], categories: Sequence[Any]
) -> dict[str, Any]:
    ref = np.array([sum(1 for r in reference if r == c) for c in categories], float)
    out = np.array([sum(1 for r in new if r == c) for c in categories], float)
    value = psi(ref, out)
    return {
        "psi": value,
        "psi_reading": psi_reading(value),
        "jsd": jsd(ref, out),
        "reference_shares": {str(c): float(v) for c, v in zip(categories, ref / ref.sum(), strict=True)},
        "new_shares": {str(c): float(v) for c, v in zip(categories, out / out.sum(), strict=True)},
    }
