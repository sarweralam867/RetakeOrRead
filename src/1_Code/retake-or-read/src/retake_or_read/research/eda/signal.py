"""How much each simple measure, taken alone, says about each label.

For every measure and label the table gives the AUC: the chance that a randomly chosen
positive photo has a higher value than a randomly chosen negative one (ties count half).
0.5 is no information; values below 0.5 mean the measure is lower for positive photos.
``separation`` folds the two directions together: ``max(AUC, 1 - AUC)``.

The AUC depends only on the order of the values, so a log scale would not change it.
Everything here is computed on development photos. It describes the data; it is not a
model, and it uses no holdout photo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ...constants import HANDCRAFTED_FEATURES
from .data import LABELS

FILE_MEASURES: tuple[str, ...] = ("megapixels", "bytes_per_pixel", "jpeg_quality")
MEASURES: tuple[str, ...] = (*HANDCRAFTED_FEATURES, *FILE_MEASURES)


def auc(values: np.ndarray, positive: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney), with ties counted half. NaN when a class is empty."""
    from scipy.stats import rankdata

    values = np.asarray(values, dtype=np.float64)
    positive = np.asarray(positive, dtype=bool)
    keep = np.isfinite(values)
    values, positive = values[keep], positive[keep]
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(values)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def measure_signal(merged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label in LABELS:
        positive = merged[label].to_numpy().astype(bool)
        for measure in MEASURES:
            if measure not in merged.columns:
                continue
            values = merged[measure].to_numpy(dtype=np.float64)
            keep = np.isfinite(values)
            value = auc(values, positive)
            rows.append(
                {
                    "measure": measure,
                    "label": label,
                    "positives": int((positive & keep).sum()),
                    "negatives": int((~positive & keep).sum()),
                    "auc": value,
                    "separation": max(value, 1.0 - value) if np.isfinite(value) else float("nan"),
                    "direction": ("higher" if value >= 0.5 else "lower") if np.isfinite(value) else "",
                    "model_feature": measure in HANDCRAFTED_FEATURES,
                }
            )
    return pd.DataFrame(rows)


def measure_correlation(merged: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation between the five model features (development photos)."""
    features = list(HANDCRAFTED_FEATURES)
    if len(merged) < 3:
        matrix = pd.DataFrame(np.nan, index=features, columns=features)
    else:
        matrix = merged[features].corr(method="spearman")
    return matrix.rename_axis("measure").reset_index()
