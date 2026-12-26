"""SRS THR-01 to THR-03: the selected thresholds follow the recorded rules (checked by brute force)."""

from __future__ import annotations

import numpy as np
import pytest

from retake_or_read.constants import TARGETS
from retake_or_read.research import thresholds as T


def _data(seed: int, n: int = 300, ties: bool = False):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.15
    y[:3] = True
    y[3:6] = False
    scores = np.clip(rng.normal(0.35 + 0.3 * y, 0.18), 0.0, 1.0)
    if ties:
        scores = np.round(scores, 1)
    return scores, y


def _rate(scores, y, t):
    return ((scores >= t) & ~y).sum() / (~y).sum()


def _recall(scores, y, t):
    return ((scores >= t) & y).sum() / y.sum()


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("ties", [False, True])
def test_thr01_tu_has_the_highest_recall_among_candidates_within_the_limit(seed, ties):
    scores, y = _data(seed, ties=ties)
    selection = T.select_upper(scores, y, max_unnecessary_rate=0.10)
    tu = selection.value
    assert _rate(scores, y, tu) <= 0.10 + 1e-12
    # No threshold of any kind (every observed score and every candidate) does better.
    for t in np.concatenate([np.unique(scores), T.candidate_thresholds(scores)]):
        if _rate(scores, y, t) <= 0.10 + 1e-12:
            assert _recall(scores, y, t) <= _recall(scores, y, tu) + 1e-12
    # Tie-break: among equal recall, the highest threshold (fewest unnecessary retakes).
    equal = [
        t
        for t in T.candidate_thresholds(scores)
        if _rate(scores, y, t) <= 0.10 + 1e-12 and _recall(scores, y, t) == _recall(scores, y, tu)
    ]
    assert tu == max(equal)
    table = selection.table
    assert int(table["selected"].sum()) == 1 and bool(table.loc[table["selected"], "feasible"].iloc[0])


@pytest.mark.parametrize("seed", range(12))
def test_thr02_tl_is_the_highest_candidate_below_tu_within_the_limit(seed):
    scores, y = _data(seed)
    tu = T.select_upper(scores, y).value
    tl = T.select_lower(scores, y, tu, max_miss_rate=0.10).value
    assert tl < tu
    missed = ((scores < tl) & y).sum() / y.sum()
    assert missed <= 0.10 + 1e-12
    higher = [t for t in T.candidate_thresholds(scores) if tl < t < tu]
    assert all(((scores < t) & y).sum() / y.sum() > 0.10 + 1e-12 for t in higher)


@pytest.mark.parametrize("seed", range(8))
def test_thr03_blur_and_darkness_cutoffs_maximise_f1(seed):
    scores, y = _data(seed, ties=seed % 2 == 0)
    selection = T.select_f1(scores, y)

    def f1(t):
        tp = ((scores >= t) & y).sum()
        fp = ((scores >= t) & ~y).sum()
        fn = ((scores < t) & y).sum()
        return 2 * tp / (2 * tp + fp + fn)

    best = max(f1(t) for t in T.candidate_thresholds(scores))
    assert selection.summary["f1"] == pytest.approx(best)
    assert f1(selection.value) == pytest.approx(best)


def test_wilson_margin_rule_is_stricter_than_the_point_rule():
    scores, y = _data(3, n=2000)
    point = T.select_upper(scores, y, constraint="point")
    margin = T.select_upper(scores, y, constraint="wilson_upper")
    assert margin.value >= point.value
    assert margin.summary["unnecessary_retake_rate_upper_bound"] <= 0.10 + 1e-9
    assert point.summary["unnecessary_retake_rate"]["value"] <= 0.10 + 1e-12


def test_candidates_cover_every_split_and_stay_in_range():
    scores = np.array([0.2, 0.2, 0.5, 0.9])
    candidates = T.candidate_thresholds(scores)
    assert candidates[0] == 0.0 and candidates[-1] == 1.0
    assert sorted({int((scores >= t).sum()) for t in candidates}) == [0, 1, 2, 4]
    # a saturated top score leaves no way to predict nothing, and no candidate above 1
    assert T.candidate_thresholds(np.array([0.5, 1.0])).max() <= 1.0


def test_degenerate_tuning_data_is_reported_not_guessed():
    scores = np.linspace(0.1, 0.9, 20)
    with pytest.raises(T.ThresholdError):
        T.select_upper(scores, np.zeros(20, bool))
    with pytest.raises(T.ThresholdError):
        T.select_lower(scores, np.ones(20, bool), 0.0)  # nothing can lie below TU = 0
    with pytest.raises(T.ThresholdError):
        T.candidate_thresholds(np.array([0.2, float("nan")]))


def test_tune_thresholds_returns_valid_frozen_values_and_audit_tables():
    rng = np.random.default_rng(5)
    n = 600
    labels = {
        t: (rng.random(n) < p).astype(int)
        for t, p in zip(TARGETS, (0.4, 0.1, 0.12, 0.2, 0.08, 0.06, 0.07), strict=True)
    }
    scores = np.column_stack([np.clip(rng.normal(0.3 + 0.35 * labels[t], 0.15), 0, 1) for t in TARGETS])
    tuned = T.tune_thresholds(
        scores,
        labels,
        {
            "max_unnecessary_retake_rate": 0.10,
            "max_unrecognizable_to_continue": 0.10,
            "tu_constraint": "point",
        },
    )
    th = tuned["thresholds"]
    assert 0.0 <= th.tl < th.tu <= 1.0 and 0.0 <= th.tb <= 1.0 and 0.0 <= th.td <= 1.0
    assert set(tuned["tables"]) == {"TU", "TL", "TB", "TD", "TF", "TR", "TE", "TO", "TF_unrecognizability"}
    frozen = tuned["thresholds"].to_dict()
    assert set(frozen) == {"TL", "TU", "TB", "TD", "TF", "TR", "TE", "TO"}
    assert all(0.0 <= value <= 1.0 for value in frozen.values())
    decisions = tuned["summary"]["tuning_decisions"]
    assert decisions["unnecessary_retake_rate"]["value"] <= 0.10 + 1e-12
    assert decisions["unrecognizable_to_continue_rate"]["value"] <= 0.10 + 1e-12
