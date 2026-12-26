"""Threshold selection on tuning data (SRS THR-01 to THR-03, evaluation plan 5).

The SRS states the rules but not the candidate set or tie-breaks. They are fixed here
(docs/DECISIONS.md, D-09):

* Candidates: 0, every midpoint between two neighbouring distinct tuning scores, and 1 when
  the highest score is below 1. This covers every way a threshold can divide the tuning
  photos, and a midpoint is not sensitive to the last digits of a score.
* TU (THR-01): among candidates whose unnecessary-retake rate on recognizable tuning photos
  is at most 10%, take the highest retake recall. Candidates that tie on recall differ only
  in unnecessary retakes, so the highest threshold among them is chosen.
* TL (THR-02): the highest candidate below TU that sends at most 10% of unrecognizable
  tuning photos to Continue.
* TB and TD (THR-03): the candidate with the best F1 for blur and for darkness; ties go to
  the higher threshold. Since SRS 1.6 the same rule sets TF (framing), TR (rotation),
  TE (overexposure) and TO (obstruction). The same rule gives an analysis-only cutoff for the
  unrecognizability F1 that MR-06 asks for.

Each selection returns the full candidate table so the audit can verify that the chosen
value follows the recorded rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..constants import FLAWS, TARGETS, THRESHOLD_KEYS, UNRECOGNIZABILITY
from ..decision import Thresholds
from .metrics import decision_metrics, decisions_from_scores
from .stats import wilson_upper

_EPS = 1e-9


class ThresholdError(RuntimeError):
    pass


@dataclass
class Selection:
    value: float
    table: pd.DataFrame
    summary: dict[str, Any]


def candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    """Every distinct way to split the scores with the rule ``score >= threshold``."""
    values = np.unique(np.asarray(scores, dtype=np.float64))
    if values.size == 0:
        raise ThresholdError("no tuning scores")
    if np.any(~np.isfinite(values)) or values[0] < 0.0 or values[-1] > 1.0:
        raise ThresholdError("tuning scores must be finite numbers in [0, 1]")
    midpoints = (values[:-1] + values[1:]) / 2.0
    # Two neighbouring floats can average back to the lower one; then use the upper value.
    midpoints = np.where(midpoints > values[:-1], midpoints, values[1:])
    parts = [np.array([0.0]), midpoints]
    if values[-1] < 1.0:
        parts.append(np.array([1.0]))
    return np.unique(np.concatenate(parts))


def _count_at_or_above(sorted_scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return sorted_scores.size - np.searchsorted(sorted_scores, thresholds, side="left")


def _split(scores: np.ndarray, positive: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(positive).astype(bool)
    if s.shape != y.shape:
        raise ThresholdError("scores and labels must have the same length")
    return np.sort(s[y]), np.sort(s[~y])


def select_upper(
    scores: np.ndarray,
    unrecognizable: np.ndarray,
    *,
    max_unnecessary_rate: float = 0.10,
    constraint: str = "point",
    confidence: float = 0.95,
) -> Selection:
    """THR-01: the Retake threshold TU."""
    pos, neg = _split(scores, unrecognizable)
    if pos.size == 0 or neg.size == 0:
        raise ThresholdError("tuning data needs both recognizable and unrecognizable photos")
    candidates = candidate_thresholds(scores)
    retake_unrec = _count_at_or_above(pos, candidates)
    retake_rec = _count_at_or_above(neg, candidates)
    rate = retake_rec / neg.size
    upper = wilson_upper(retake_rec, neg.size, confidence)
    if constraint == "point":
        feasible = retake_rec <= max_unnecessary_rate * neg.size + _EPS
    elif constraint == "wilson_upper":
        feasible = upper <= max_unnecessary_rate + _EPS
    else:
        raise ThresholdError(f"unknown constraint {constraint!r}")
    if not feasible.any():
        raise ThresholdError("no candidate keeps unnecessary retakes within the limit")
    best_recall_count = int(retake_unrec[feasible].max())
    chosen_index = int(np.flatnonzero(feasible & (retake_unrec == best_recall_count)).max())

    table = pd.DataFrame(
        {
            "threshold": candidates,
            "retake_unrecognizable": retake_unrec,
            "unrecognizable": pos.size,
            "retake_recall": retake_unrec / pos.size,
            "retake_recognizable": retake_rec,
            "recognizable": neg.size,
            "unnecessary_retake_rate": rate,
            "unnecessary_retake_rate_upper": upper,
            "feasible": feasible,
            "selected": np.arange(candidates.size) == chosen_index,
        }
    )
    summary = {
        "rule": "maximize retake recall subject to the unnecessary-retake limit; ties to the highest threshold",
        "constraint": constraint,
        "limit": max_unnecessary_rate,
        "confidence": confidence if constraint == "wilson_upper" else None,
        "candidates": int(candidates.size),
        "feasible_candidates": int(feasible.sum()),
        "retake_recall": {
            "value": float(retake_unrec[chosen_index] / pos.size),
            "numerator": int(retake_unrec[chosen_index]),
            "denominator": int(pos.size),
        },
        "unnecessary_retake_rate": {
            "value": float(rate[chosen_index]),
            "numerator": int(retake_rec[chosen_index]),
            "denominator": int(neg.size),
        },
        "unnecessary_retake_rate_upper_bound": float(upper[chosen_index]),
    }
    return Selection(float(candidates[chosen_index]), table, summary)


def select_lower(
    scores: np.ndarray, unrecognizable: np.ndarray, tu: float, *, max_miss_rate: float = 0.10
) -> Selection:
    """THR-02: the Continue threshold TL, strictly below TU."""
    pos, neg = _split(scores, unrecognizable)
    if pos.size == 0:
        raise ThresholdError("tuning data has no unrecognizable photos")
    candidates = candidate_thresholds(scores)
    candidates = candidates[candidates < tu]
    if candidates.size == 0:
        raise ThresholdError("no candidate lies below TU, so TL < TU cannot be satisfied")
    continue_unrec = pos.size - _count_at_or_above(pos, candidates)
    continue_rec = neg.size - _count_at_or_above(neg, candidates)
    feasible = continue_unrec <= max_miss_rate * pos.size + _EPS
    if not feasible.any():
        raise ThresholdError("no candidate below TU keeps missed unrecognizable photos within the limit")
    chosen_index = int(np.flatnonzero(feasible).max())
    table = pd.DataFrame(
        {
            "threshold": candidates,
            "continue_unrecognizable": continue_unrec,
            "unrecognizable": pos.size,
            "unrecognizable_to_continue_rate": continue_unrec / pos.size,
            "continue_recognizable": continue_rec,
            "recognizable": neg.size,
            "feasible": feasible,
            "selected": np.arange(candidates.size) == chosen_index,
        }
    )
    summary = {
        "rule": "highest candidate below TU within the limit on unrecognizable photos sent to Continue",
        "limit": max_miss_rate,
        "candidates_below_tu": int(candidates.size),
        "unrecognizable_to_continue_rate": {
            "value": float(continue_unrec[chosen_index] / pos.size),
            "numerator": int(continue_unrec[chosen_index]),
            "denominator": int(pos.size),
        },
    }
    return Selection(float(candidates[chosen_index]), table, summary)


def select_f1(scores: np.ndarray, positive: np.ndarray) -> Selection:
    """THR-03: the cutoff with the best F1; ties go to the higher threshold."""
    pos, neg = _split(scores, positive)
    if pos.size == 0:
        raise ThresholdError("tuning data has no positive photos for this target")
    candidates = candidate_thresholds(scores)
    tp = _count_at_or_above(pos, candidates)
    fp = _count_at_or_above(neg, candidates)
    fn = pos.size - tp
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros(candidates.size), where=denominator > 0)
    best = f1.max()
    chosen_index = int(np.flatnonzero(np.isclose(f1, best, rtol=0.0, atol=1e-12)).max())
    table = pd.DataFrame(
        {
            "threshold": candidates,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": np.divide(tp, tp + fp, out=np.zeros(candidates.size), where=(tp + fp) > 0),
            "recall": tp / pos.size,
            "f1": f1,
            "selected": np.arange(candidates.size) == chosen_index,
        }
    )
    summary = {
        "rule": "maximize F1; ties to the highest threshold",
        "f1": float(f1[chosen_index]),
        "tp": int(tp[chosen_index]),
        "fp": int(fp[chosen_index]),
        "fn": int(fn[chosen_index]),
        "positives": int(pos.size),
        "n": int(pos.size + neg.size),
    }
    return Selection(float(candidates[chosen_index]), table, summary)


def tune_thresholds(
    scores: np.ndarray, labels: dict[str, np.ndarray], policy: dict[str, Any]
) -> dict[str, Any]:
    """Select TU, TL, the six flaw thresholds and the analysis-only F1 cutoff from tuning scores.

    ``scores`` has shape (N, len(TARGETS)) in the order of ``constants.TARGETS``; ``labels`` maps each
    target to its binary labels.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] != len(TARGETS):
        raise ThresholdError("expected one score column per target")
    column = {name: scores[:, index] for index, name in enumerate(TARGETS)}
    y_unrec = np.asarray(labels[UNRECOGNIZABILITY]).astype(bool)

    upper = select_upper(
        column[UNRECOGNIZABILITY],
        y_unrec,
        max_unnecessary_rate=float(policy["max_unnecessary_retake_rate"]),
        constraint=str(policy.get("tu_constraint", "point")),
        confidence=float(policy.get("confidence", 0.95)),
    )
    lower = select_lower(
        column[UNRECOGNIZABILITY],
        y_unrec,
        upper.value,
        max_miss_rate=float(policy["max_unrecognizable_to_continue"]),
    )
    flaw_selections = {
        THRESHOLD_KEYS[flaw]: select_f1(column[flaw], labels[flaw]) for flaw in FLAWS if flaw in column
    }
    unrec_f1 = select_f1(column[UNRECOGNIZABILITY], y_unrec)

    thresholds = Thresholds(
        tl=lower.value,
        tu=upper.value,
        **{key.lower(): selection.value for key, selection in flaw_selections.items()},
    )
    decisions = decisions_from_scores(column[UNRECOGNIZABILITY], thresholds.tl, thresholds.tu)
    return {
        "thresholds": thresholds,
        "analysis_cutoffs": {"TF_unrecognizability": unrec_f1.value},
        "summary": {
            "TU": upper.summary,
            "TL": lower.summary,
            **{key: selection.summary for key, selection in flaw_selections.items()},
            "TF_unrecognizability": unrec_f1.summary,
            "tuning_decisions": decision_metrics(y_unrec, decisions),
        },
        "tables": {
            "TU": upper.table,
            "TL": lower.table,
            **{key: selection.table for key, selection in flaw_selections.items()},
            "TF_unrecognizability": unrec_f1.table,
        },
    }
