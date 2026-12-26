"""SRS MR-06 and evaluation plan 6 and 10: metrics with denominators and the statistical procedures."""

from __future__ import annotations

import numpy as np
import pytest

from retake_or_read.constants import CONTINUE, RETAKE, UNSURE
from retake_or_read.research import metrics as M
from retake_or_read.research import stats as S


def test_average_precision_matches_scikit_learn_including_ties():
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(0)
    for trial in range(40):
        y = rng.random(200) < 0.2
        y[0] = True
        scores = rng.random(200)
        if trial % 2:
            scores = np.round(scores, 1)
        assert M.average_precision(y, scores) == pytest.approx(average_precision_score(y, scores), abs=1e-12)
    assert np.isnan(M.average_precision(np.zeros(5, bool), np.arange(5.0)))


def test_binary_metrics_report_counts_and_rates():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0], bool)
    predicted = np.array([1, 1, 0, 1, 0, 0, 0, 0], bool)
    m = M.binary_metrics(y, predicted)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 4)
    assert (
        m["precision"] == pytest.approx(2 / 3)
        and m["recall"] == pytest.approx(2 / 3)
        and m["f1"] == pytest.approx(2 / 3)
    )
    assert m["n"] == 8 and m["positives"] == 3
    empty = M.binary_metrics(np.zeros(4, bool), np.zeros(4, bool))
    assert np.isnan(empty["precision"]) and np.isnan(empty["recall"]) and np.isnan(empty["f1"])


def test_decision_metrics_use_the_plan_definitions_and_denominators():
    unrecognizable = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], bool)
    decisions = np.array(
        [RETAKE, RETAKE, UNSURE, CONTINUE, RETAKE, UNSURE, CONTINUE, CONTINUE, CONTINUE, CONTINUE],
        dtype=object,
    )
    d = M.decision_metrics(unrecognizable, decisions)
    assert d["retake_recall"] == {
        "value": 0.5,
        "numerator": 2,
        "denominator": 4,
    }  # unrecognizable assigned Retake / all unrecognizable
    assert d["unnecessary_retake_rate"] == {
        "value": pytest.approx(1 / 6),
        "numerator": 1,
        "denominator": 6,
    }  # recognizable assigned Retake / all recognizable
    assert d["unsure_share"] == {"value": 0.2, "numerator": 2, "denominator": 10}
    assert d["retake_precision"] == {"value": pytest.approx(2 / 3), "numerator": 2, "denominator": 3}
    assert d["unrecognizable_to_continue_rate"]["numerator"] == 1


def test_transition_table_counts_changes_in_both_directions():
    before = np.array([CONTINUE, CONTINUE, UNSURE, RETAKE, RETAKE], dtype=object)
    after = np.array([CONTINUE, RETAKE, CONTINUE, RETAKE, UNSURE], dtype=object)
    table = M.transition_table(before, after)
    assert table[CONTINUE][RETAKE] == 1 and table[RETAKE][UNSURE] == 1 and table[UNSURE][CONTINUE] == 1
    assert sum(sum(row.values()) for row in table.values()) == 5
    assert M.changed_share(before, after) == {"value": 0.6, "numerator": 3, "denominator": 5}


def test_wilson_interval_matches_published_values():
    interval = S.wilson_interval(5, 50)
    assert (round(interval["low"], 4), round(interval["high"], 4)) == (0.0435, 0.2136)
    assert S.wilson_interval(0, 20)["low"] == 0.0 and S.wilson_interval(20, 20)["high"] == 1.0
    assert np.isnan(S.wilson_interval(0, 0)["low"])
    assert S.wilson_upper(np.array([5]), 50)[0] == pytest.approx(interval["high"])


def test_paired_bootstrap_is_reproducible_and_finds_a_real_difference():
    rng = np.random.default_rng(1)
    y = rng.random(1500) < 0.12
    strong = np.clip(rng.normal(0.3 + 0.4 * y, 0.15), 0, 1)
    weak = np.clip(rng.normal(0.3 + 0.1 * y, 0.15), 0, 1)

    def difference(idx):
        return M.average_precision(y[idx], strong[idx]) - M.average_precision(y[idx], weak[idx])

    first = S.paired_bootstrap(len(y), difference, n_resamples=2000, seed=7)
    second = S.paired_bootstrap(len(y), difference, n_resamples=2000, seed=7)
    assert first == second
    assert (
        first["resamples"] == 2000
        and first["low"] < first["value"] < first["high"]
        and first["excludes_zero"]
    )
    same = S.paired_bootstrap(len(y), lambda idx: 0.0, n_resamples=2000, seed=1)
    assert same["low"] == same["high"] == 0.0 and not same["excludes_zero"]


def test_mcnemar_exact_agrees_with_the_binomial_test():
    from scipy.stats import binomtest

    a = np.array([1] * 30 + [0] * 5 + [1] * 12 + [0] * 3, bool)
    b = np.array([1] * 30 + [0] * 5 + [0] * 12 + [1] * 3, bool)
    result = S.mcnemar_exact(a, b)
    assert (result["only_a_correct"], result["only_b_correct"]) == (12, 3)
    assert result["p_value"] == pytest.approx(binomtest(3, 15, 0.5).pvalue)
    assert S.mcnemar_exact(a, a)["p_value"] == 1.0


def test_fisher_exact_matches_scipy_and_handles_empty_groups():
    from scipy.stats import fisher_exact

    result = S.fisher_exact(30, 284, 600, 6715)
    assert result["p_value"] == pytest.approx(fisher_exact([[30, 254], [600, 6115]])[1])
    assert np.isnan(S.fisher_exact(0, 0, 3, 10)["p_value"])


def test_kappa_statistics():
    from sklearn.metrics import cohen_kappa_score

    a = list("aabbabbbaaab")
    b = list("aabbbabbaabb")
    assert S.cohen_kappa(a, b)["kappa"] == pytest.approx(cohen_kappa_score(a, b))
    perfect = S.fleiss_kappa([list("aaa"), list("bbb"), list("aaa"), list("bbb")])
    assert perfect["kappa"] == pytest.approx(1.0)
    # Worked example with a known value: 4 items, 3 raters.
    assert S.fleiss_kappa([list("aaa"), list("aab"), list("bbb"), list("abb")])["kappa"] == pytest.approx(
        1 / 3
    )


def test_report_text_states_the_confidence_level_that_was_used():
    from retake_or_read.research.evaluate import pct
    from retake_or_read.research.stats import level_text

    assert (level_text(0.95), level_text(0.9), level_text(0.995)) == ("95%", "90%", "99.5%")
    metric = {"value": 0.25, "numerator": 5, "denominator": 20, **{"ci_low": 0.11, "ci_high": 0.47}}
    assert pct({**metric, "confidence": 0.90}) == "25.0% (5/20), 90% CI 11.0 to 47.0"
    assert pct(metric) == "25.0% (5/20), CI 11.0 to 47.0"  # never a level that was not recorded
    assert pct({"value": None, "numerator": 0, "denominator": 0}) == "n/a (0/0)"
