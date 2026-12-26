"""Evaluation metrics with their numerators and denominators (SRS MR-06, evaluation plan 6).

Every rate is returned together with the counts it was computed from, because the plan
requires all reported metrics to include sample counts and denominators.

Definitions (photos, with "unrecognizable" from the label rule):

* retake recall            = unrecognizable photos assigned Retake / all unrecognizable photos
* unnecessary-retake rate  = recognizable photos assigned Retake / all recognizable photos
* Unsure share             = photos assigned Unsure / all photos
* Retake precision         = unrecognizable photos assigned Retake / all photos assigned Retake
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..constants import CONTINUE, DECISIONS, RETAKE, UNSURE


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Average precision as scikit-learn defines it: sum over distinct thresholds of
    (recall step) x precision. Returns NaN when there is no positive example."""
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0 or y.size == 0:
        return float("nan")
    order = np.argsort(-s, kind="stable")
    y_sorted = y[order]
    s_sorted = s[order]
    last_of_tie = np.flatnonzero(np.diff(s_sorted) != 0)
    ends = np.concatenate([last_of_tie, [y.size - 1]])
    true_positives = np.cumsum(y_sorted)[ends].astype(np.float64)
    predicted_positives = (ends + 1).astype(np.float64)
    precision = true_positives / predicted_positives
    recall = true_positives / n_pos
    return float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))


def _ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def binary_metrics(y_true: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    """Precision, recall and F1 of a binary prediction with the confusion counts."""
    y = np.asarray(y_true).astype(bool)
    p = np.asarray(predicted).astype(bool)
    tp = int(np.count_nonzero(y & p))
    fp = int(np.count_nonzero(~y & p))
    fn = int(np.count_nonzero(y & ~p))
    tn = int(np.count_nonzero(~y & ~p))
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else float("nan")
    return {
        "n": int(y.size),
        "positives": tp + fn,
        "predicted_positives": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def f1_score(y_true: np.ndarray, predicted: np.ndarray) -> float:
    return binary_metrics(y_true, predicted)["f1"]


def decisions_from_scores(unrecognizability: np.ndarray, tl: float, tu: float) -> np.ndarray:
    """Vectorised form of ``decision.decide`` for the three-state decision."""
    s = np.asarray(unrecognizability, dtype=np.float64)
    return np.where(s < tl, CONTINUE, np.where(s < tu, UNSURE, RETAKE)).astype(object)


def decision_metrics(unrecognizable: np.ndarray, decisions: np.ndarray) -> dict[str, Any]:
    """Retake recall, unnecessary-retake rate, Unsure share and related rates with their counts."""
    y = np.asarray(unrecognizable).astype(bool)
    d = np.asarray(decisions, dtype=object)
    n = int(y.size)
    n_unrec = int(y.sum())
    n_rec = n - n_unrec
    retake = d == RETAKE
    unsure = d == UNSURE
    cont = d == CONTINUE
    retake_unrec = int(np.count_nonzero(retake & y))
    retake_rec = int(np.count_nonzero(retake & ~y))
    continue_unrec = int(np.count_nonzero(cont & y))
    return {
        "n": n,
        "unrecognizable": n_unrec,
        "recognizable": n_rec,
        "retake_recall": {
            "value": _ratio(retake_unrec, n_unrec),
            "numerator": retake_unrec,
            "denominator": n_unrec,
        },
        "unnecessary_retake_rate": {
            "value": _ratio(retake_rec, n_rec),
            "numerator": retake_rec,
            "denominator": n_rec,
        },
        "unsure_share": {
            "value": _ratio(int(unsure.sum()), n),
            "numerator": int(unsure.sum()),
            "denominator": n,
        },
        "continue_share": {
            "value": _ratio(int(cont.sum()), n),
            "numerator": int(cont.sum()),
            "denominator": n,
        },
        "retake_share": {
            "value": _ratio(int(retake.sum()), n),
            "numerator": int(retake.sum()),
            "denominator": n,
        },
        "retake_precision": {
            "value": _ratio(retake_unrec, int(retake.sum())),
            "numerator": retake_unrec,
            "denominator": int(retake.sum()),
        },
        "unrecognizable_to_continue_rate": {
            "value": _ratio(continue_unrec, n_unrec),
            "numerator": continue_unrec,
            "denominator": n_unrec,
        },
    }


def transition_table(before: np.ndarray, after: np.ndarray) -> dict[str, dict[str, int]]:
    """Counts of decision changes in both directions: rows are ``before``, columns ``after``."""
    b = np.asarray(before, dtype=object)
    a = np.asarray(after, dtype=object)
    return {
        row: {col: int(np.count_nonzero((b == row) & (a == col))) for col in DECISIONS} for row in DECISIONS
    }


def changed_share(before: np.ndarray, after: np.ndarray) -> dict[str, Any]:
    b = np.asarray(before, dtype=object)
    a = np.asarray(after, dtype=object)
    changed = int(np.count_nonzero(b != a))
    return {"value": _ratio(changed, int(b.size)), "numerator": changed, "denominator": int(b.size)}


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney form, ties count one half). NaN with one class."""
    y = np.asarray(y_true).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    from scipy.stats import rankdata

    ranks = rankdata(np.asarray(scores, dtype=np.float64))
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean structural similarity of two greyscale images of the same size, 0-255 scale.

    Wang et al. (2004): Gaussian window with sigma 1.5, K1 = 0.01, K2 = 0.03.
    """
    import cv2

    if a.shape != b.shape:
        raise ValueError("SSIM needs two images of the same size")
    x, y = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(image: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(image, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)

    mu_x, mu_y = blur(x), blur(y)
    var_x = blur(x * x) - mu_x**2
    var_y = blur(y * y) - mu_y**2
    cov = blur(x * y) - mu_x * mu_y
    index = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2))
    return float(index.mean())
