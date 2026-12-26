"""Statistical procedures named in the evaluation plan, section 10.

* Wilson score intervals for recall and subgroup proportions (10.4);
* paired bootstrap on image identifiers for AP and F1 differences (10.1);
* McNemar's exact test for paired binary correctness only (10.2);
* Fisher's exact test for unnecessary-retake rates between two groups (10.3);
* Cohen's and Fleiss' kappa for reviewer agreement in the audits.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


def _z(confidence: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf(0.5 + confidence / 2.0))


def level_text(confidence: float) -> str:
    """0.95 -> '95%'. Report text states the level that was actually used."""
    return f"{100 * confidence:g}%"


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> dict[str, Any]:
    """Wilson score interval for a proportion. With n = 0 the bounds are NaN."""
    if n <= 0:
        return {
            "value": float("nan"),
            "low": float("nan"),
            "high": float("nan"),
            "numerator": int(successes),
            "denominator": 0,
            "confidence": confidence,
        }
    z = _z(confidence)
    p = successes / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return {
        "value": p,
        "low": 0.0 if successes == 0 else max(0.0, centre - half),
        "high": 1.0 if successes == n else min(1.0, centre + half),
        "numerator": int(successes),
        "denominator": int(n),
        "confidence": confidence,
    }


def wilson_upper(successes: np.ndarray, n: int, confidence: float = 0.95) -> np.ndarray:
    """Vectorised upper Wilson bound, used by the optional margin rule for TU."""
    k = np.asarray(successes, dtype=np.float64)
    if n <= 0:
        return np.full(k.shape, np.nan)
    z = _z(confidence)
    p = k / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return np.minimum(1.0, centre + half)


def paired_bootstrap(
    n: int,
    statistic: Callable[[np.ndarray], float],
    *,
    n_resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Percentile bootstrap for a statistic of paired data.

    ``statistic(indices)`` receives one resample of the image positions (the same positions
    for both conditions, which is what makes it paired) and returns, for example, the AP
    difference between two models. The interval is the 2.5th to 97.5th percentile of the
    resampled values for 95% confidence.
    """
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    rng = np.random.default_rng(seed)
    point = float(statistic(np.arange(n)))
    values = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        values[i] = statistic(rng.integers(0, n, size=n))
    finite = values[np.isfinite(values)]
    alpha = (1.0 - confidence) / 2.0
    if finite.size:
        low, high = (float(q) for q in np.quantile(finite, [alpha, 1.0 - alpha]))
    else:
        low = high = float("nan")
    return {
        "value": point,
        "low": low,
        "high": high,
        "confidence": confidence,
        "n": int(n),
        "resamples": int(n_resamples),
        "resamples_used": int(finite.size),
        "seed": int(seed),
        "excludes_zero": bool(finite.size and (low > 0.0 or high < 0.0)),
    }


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, Any]:
    """Exact (binomial) McNemar test on paired correctness of the same photos."""
    a = np.asarray(correct_a).astype(bool)
    b = np.asarray(correct_b).astype(bool)
    if a.shape != b.shape:
        raise ValueError("paired inputs must have the same shape")
    only_a = int(np.count_nonzero(a & ~b))
    only_b = int(np.count_nonzero(~a & b))
    discordant = only_a + only_b
    if discordant == 0:
        p_value = 1.0
    else:
        from scipy.stats import binomtest

        p_value = float(binomtest(min(only_a, only_b), discordant, 0.5, alternative="two-sided").pvalue)
    return {
        "n": int(a.size),
        "both_correct": int(np.count_nonzero(a & b)),
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "both_wrong": int(np.count_nonzero(~a & ~b)),
        "p_value": p_value,
        "test": "McNemar exact (two-sided binomial on discordant pairs)",
    }


def fisher_exact(events_a: int, n_a: int, events_b: int, n_b: int) -> dict[str, Any]:
    """Two-sided Fisher's exact test for event rates in two independent groups."""
    from scipy.stats import fisher_exact as _fisher

    table = [[int(events_a), int(n_a - events_a)], [int(events_b), int(n_b - events_b)]]
    if min(n_a, n_b) <= 0:
        return {
            "table": table,
            "odds_ratio": float("nan"),
            "p_value": float("nan"),
            "test": "Fisher exact (two-sided)",
        }
    odds_ratio, p_value = _fisher(table, alternative="two-sided")
    return {
        "table": table,
        "odds_ratio": float(odds_ratio),
        "p_value": float(p_value),
        "test": "Fisher exact (two-sided)",
    }


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> dict[str, Any]:
    """Cohen's kappa for two raters over the same items."""
    a = list(a)
    b = list(b)
    if len(a) != len(b):
        raise ValueError("both raters must rate the same items")
    n = len(a)
    if n == 0:
        return {"n": 0, "agreement": float("nan"), "kappa": float("nan")}
    categories = sorted({*a, *b}, key=str)
    observed = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    expected = sum((a.count(c) / n) * (b.count(c) / n) for c in categories)
    kappa = float("nan") if math.isclose(expected, 1.0) else (observed - expected) / (1.0 - expected)
    return {"n": n, "agreement": observed, "kappa": kappa, "categories": [str(c) for c in categories]}


def fleiss_kappa(ratings: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """Fleiss' kappa. ``ratings`` holds one sequence per item with the same number of raters each."""
    items = [list(r) for r in ratings]
    n_items = len(items)
    if n_items == 0:
        return {"n": 0, "raters": 0, "agreement": float("nan"), "kappa": float("nan")}
    raters = len(items[0])
    if raters < 2 or any(len(r) != raters for r in items):
        raise ValueError("every item needs the same number of ratings (at least two)")
    categories = sorted({c for r in items for c in r}, key=str)
    counts = np.array([[r.count(c) for c in categories] for r in items], dtype=np.float64)
    per_item = (np.sum(counts * counts, axis=1) - raters) / (raters * (raters - 1))
    observed = float(per_item.mean())
    proportions = counts.sum(axis=0) / (n_items * raters)
    expected = float(np.sum(proportions**2))
    kappa = float("nan") if math.isclose(expected, 1.0) else (observed - expected) / (1.0 - expected)
    return {
        "n": n_items,
        "raters": raters,
        "agreement": observed,
        "kappa": kappa,
        "categories": [str(c) for c in categories],
    }
