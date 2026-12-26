"""SRS FR-02, FR-03 and Table 5; SDD 4.1 and 4.2: decision boundaries, advice and exact wording."""

from __future__ import annotations

import math

import numpy as np
import pytest

from retake_or_read import constants as c
from retake_or_read.decision import Thresholds, decide, decide_scores
from retake_or_read.errors import BundleError
from retake_or_read.research.metrics import decisions_from_scores

T = Thresholds(tl=0.30, tu=0.70, tb=0.50, td=0.60)


def test_exact_messages_match_srs_table_5():
    assert c.MSG_CONTINUE == "The photo is likely recognizable."
    assert (
        c.MSG_UNSURE
        == "The photo quality is uncertain. The existing photo can be used or another photo can be captured."
    )
    assert c.MSG_RETAKE_BLUR == "Hold the phone steady and try again."
    assert c.MSG_RETAKE_DARK == "Try again with more light."
    assert c.MSG_RETAKE_GENERAL == "The photo may not be clear enough. Please try again."


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, c.CONTINUE),
        (math.nextafter(0.30, 0.0), c.CONTINUE),  # just below TL
        (0.30, c.UNSURE),  # TL itself is Unsure: TL <= Su < TU
        (0.50, c.UNSURE),
        (math.nextafter(0.70, 0.0), c.UNSURE),  # just below TU
        (0.70, c.RETAKE),  # TU itself is Retake: Su >= TU
        (1.0, c.RETAKE),
    ],
)
def test_fr02_boundary_scores_give_the_right_category(score, expected):
    assert decide(score, 0.0, 0.0, T).decision == expected


def test_fr03_no_flaw_advice_for_continue_or_unsure_even_with_high_flaw_scores():
    for score in (0.1, 0.5):
        outcome = decide(score, 0.99, 0.99, T)
        assert c.MSG_RETAKE_BLUR not in outcome.advice
        assert c.MSG_RETAKE_DARK not in outcome.advice
        assert c.MSG_RETAKE_GENERAL not in outcome.advice
        assert len(outcome.advice) == 1
    assert decide(0.1, 0.99, 0.99, T).advice == (c.MSG_CONTINUE,)
    assert decide(0.5, 0.99, 0.99, T).advice == (c.MSG_UNSURE,)


@pytest.mark.parametrize(
    ("blur", "dark", "expected"),
    [
        (0.50, 0.59, (c.MSG_RETAKE_BLUR,)),  # blur at TB counts, darkness just below TD does not
        (0.49, 0.60, (c.MSG_RETAKE_DARK,)),
        (0.90, 0.90, (c.MSG_RETAKE_BLUR, c.MSG_RETAKE_DARK)),  # two separate items, blur first
        (0.10, 0.10, (c.MSG_RETAKE_GENERAL,)),
    ],
)
def test_retake_advice_rules(blur, dark, expected):
    outcome = decide(0.9, blur, dark, T)
    assert outcome.decision == c.RETAKE
    assert outcome.advice == expected


def test_blur_and_darkness_never_change_the_decision():
    rng = np.random.default_rng(0)
    for su in (0.1, 0.3, 0.69, 0.7, 0.95):
        decisions = {decide(su, float(b), float(d), T).decision for b, d in rng.random((50, 2))}
        assert len(decisions) == 1


def test_vectorised_decisions_agree_with_the_runtime_rule():
    rng = np.random.default_rng(1)
    scores = np.concatenate([rng.random(500), [T.tl, T.tu, 0.0, 1.0]])
    vectorised = decisions_from_scores(scores, T.tl, T.tu)
    assert vectorised.tolist() == [decide(float(s), 0.0, 0.0, T).decision for s in scores]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tl": 0.7, "tu": 0.7, "tb": 0.5, "td": 0.5},  # TL must be strictly below TU
        {"tl": 0.8, "tu": 0.7, "tb": 0.5, "td": 0.5},
        {"tl": -0.1, "tu": 0.7, "tb": 0.5, "td": 0.5},
        {"tl": 0.3, "tu": 1.1, "tb": 0.5, "td": 0.5},
        {"tl": 0.3, "tu": 0.7, "tb": float("nan"), "td": 0.5},
        {"tl": 0.3, "tu": 0.7, "tb": 0.5, "td": float("inf")},
        {"tl": "0.3", "tu": 0.7, "tb": 0.5, "td": 0.5},
        {"tl": True, "tu": 0.7, "tb": 0.5, "td": 0.5},
    ],
)
def test_sdd_4_1_invalid_thresholds_are_rejected(kwargs):
    with pytest.raises(BundleError):
        Thresholds(**kwargs)


def test_missing_threshold_is_rejected():
    with pytest.raises(BundleError):
        Thresholds.from_dict({"TL": 0.1, "TU": 0.9, "TB": 0.5})
    with pytest.raises(BundleError):
        Thresholds.from_dict(None)


@pytest.mark.parametrize("bad", [float("nan"), -0.01, 1.01, float("inf")])
def test_non_finite_or_out_of_range_scores_never_produce_a_decision(bad):
    with pytest.raises(ValueError):
        decide(bad, 0.5, 0.5, T)
    with pytest.raises(ValueError):
        decide(0.5, bad, 0.5, T)


# SRS 1.6: framing, rotation, overexposure and obstruction
T7 = Thresholds(tl=0.30, tu=0.70, tb=0.50, td=0.60, tf=0.55, tr=0.65, te=0.45, to=0.40)
QUIET = {
    "blur": 0.0,
    "darkness": 0.0,
    "framing": 0.0,
    "rotation": 0.0,
    "overexposure": 0.0,
    "obstruction": 0.0,
}


def test_new_messages_are_short_actionable_sentences():
    assert (
        c.MSG_RETAKE_BRIGHT == "There may be too much light or glare. Move away from the light and try again."
    )
    assert c.MSG_RETAKE_OBSTRUCTION == (
        "Something may be covering the lens or the object. Move your fingers away and try again."
    )
    assert c.MSG_RETAKE_FRAMING == (
        "Part of the object may be outside the photo. Hold the phone a little farther away and try again."
    )
    assert (
        c.MSG_RETAKE_ROTATION == "The photo may be tilted or sideways. Hold the phone upright and try again."
    )
    assert c.FLAWS == ("blur", "darkness", "overexposure", "obstruction", "framing", "rotation")
    assert c.THRESHOLD_KEYS == {
        "blur": "TB",
        "darkness": "TD",
        "unrecognizability": "TU",
        "framing": "TF",
        "rotation": "TR",
        "overexposure": "TE",
        "obstruction": "TO",
    }


@pytest.mark.parametrize(
    ("flaw", "message", "threshold"),
    [
        ("framing", c.MSG_RETAKE_FRAMING, 0.55),
        ("rotation", c.MSG_RETAKE_ROTATION, 0.65),
        ("overexposure", c.MSG_RETAKE_BRIGHT, 0.45),
        ("obstruction", c.MSG_RETAKE_OBSTRUCTION, 0.40),
    ],
)
def test_each_new_flaw_flags_at_its_own_threshold(flaw, message, threshold):
    at = decide_scores({**QUIET, "unrecognizability": 0.9, flaw: threshold}, T7)
    assert at.issues == (flaw,) and at.advice == (message,)
    below = decide_scores({**QUIET, "unrecognizability": 0.9, flaw: math.nextafter(threshold, 0.0)}, T7)
    assert below.issues == () and below.advice == (c.MSG_RETAKE_GENERAL,)


def test_at_most_two_messages_in_priority_order_and_issues_lists_every_flag():
    everything = decide_scores({**{k: 0.99 for k in QUIET}, "unrecognizability": 0.9}, T7)
    assert everything.issues == c.FLAWS
    assert everything.advice == (c.MSG_RETAKE_BLUR, c.MSG_RETAKE_DARK)
    two = decide_scores({**QUIET, "unrecognizability": 0.9, "rotation": 0.9, "obstruction": 0.9}, T7)
    assert two.advice == (c.MSG_RETAKE_OBSTRUCTION, c.MSG_RETAKE_ROTATION)


def test_issues_are_reported_with_every_decision_but_advice_stays_retake_only():
    scores = {**QUIET, "framing": 0.9, "overexposure": 0.9}
    for u, decision, advice in ((0.1, c.CONTINUE, c.MSG_CONTINUE), (0.5, c.UNSURE, c.MSG_UNSURE)):
        outcome = decide_scores({**scores, "unrecognizability": u}, T7)
        assert outcome.decision == decision and outcome.advice == (advice,)
        assert outcome.issues == ("overexposure", "framing")


def test_thresholds_round_trip_all_eight_keys_and_old_four_key_configs_are_refused():
    assert Thresholds.from_dict(T7.to_dict()) == T7
    with pytest.raises(BundleError, match="TF"):
        Thresholds.from_dict({"TL": 0.3, "TU": 0.7, "TB": 0.5, "TD": 0.5})


def test_new_flaws_never_change_the_decision():
    rng = np.random.default_rng(11)
    for su in (0.1, 0.5, 0.9):
        decisions = {
            decide_scores(
                {"unrecognizability": su, **dict(zip(QUIET, rng.random(6), strict=True))}, T7
            ).decision
            for _ in range(50)
        }
        assert len(decisions) == 1
