"""Plan 1.2 sections 13 to 15: synthetic flaws, cross-validation statistics, ROC-AUC and SSIM."""

from __future__ import annotations

import itertools

import cv2
import numpy as np
import pandas as pd
import pytest

from retake_or_read.constants import FLAWS, LABEL_COLUMN, TARGETS
from retake_or_read.research import augment
from retake_or_read.research.cv import corrected_t_test, fold_ids
from retake_or_read.research.metrics import roc_auc, ssim

from .conftest import make_rgb


def _sharpness(rgb: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


@pytest.mark.parametrize("flaw", FLAWS)
def test_dr09_every_flaw_keeps_size_and_type_and_is_reproducible(flaw):
    image = make_rgb(320, 240, seed=1)
    degrade = augment.DEGRADATIONS[flaw]
    a = degrade(image, 0.8, np.random.default_rng(3))
    b = degrade(image, 0.8, np.random.default_rng(3))
    assert a.shape == image.shape and a.dtype == np.uint8 and np.array_equal(a, b)
    assert not np.array_equal(a, image)
    with pytest.raises(ValueError):
        degrade(image, 1.5, np.random.default_rng(0))


def test_flaws_move_the_photo_in_the_expected_direction():
    image, rng = make_rgb(320, 240, seed=2), np.random.default_rng(0)
    assert _sharpness(augment.motion_blur(image, 1.0, rng)) < 0.5 * _sharpness(image)
    assert augment.darken(image, 1.0, rng).mean() < 0.25 * image.mean()
    assert augment.overexpose(image, 1.0, rng).mean() > 0.9 * 255
    for flaw in (augment.motion_blur, augment.darken, augment.overexpose, augment.occlude, augment.rotate):
        assert np.array_equal(flaw(image, 0.0, rng), image)  # severity 0 leaves the photo unchanged
    means = [augment.darken(image, s, rng).mean() for s in augment.SEVERITIES]
    assert all(x >= y for x, y in itertools.pairwise(means))


def test_augmented_copies_give_one_copy_per_flaw_in_the_upper_range():
    copies = augment.augmented_copies(make_rgb(160, 120, seed=3), np.random.default_rng(5))
    assert [flaw for flaw, _, _ in copies] == list(augment.DEGRADATIONS)
    assert all(augment.AUGMENT_RANGE[0] <= s <= augment.AUGMENT_RANGE[1] for _, s, _ in copies)


def test_roc_auc_matches_the_definition_and_handles_ties():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(1)
    y = rng.random(500) < 0.2
    s = np.round(rng.random(500) + 0.3 * y, 2)  # rounded, so there are ties
    assert roc_auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert np.isnan(roc_auc(np.zeros(5), np.arange(5)))


def test_ssim_is_one_for_identical_images_and_falls_with_damage():
    grey = cv2.cvtColor(make_rgb(320, 240, seed=4), cv2.COLOR_RGB2GRAY).astype(np.float64)
    assert ssim(grey, grey) == pytest.approx(1.0)
    noisy = np.clip(grey + np.random.default_rng(0).normal(0, 25, grey.shape), 0, 255)
    assert ssim(grey, noisy) < 0.9
    with pytest.raises(ValueError):
        ssim(grey, grey[:10])


def test_corrected_t_test_is_more_cautious_than_the_naive_one():
    from scipy.stats import ttest_1samp

    d = np.array([0.02, 0.03, 0.01, 0.025, 0.015])
    corrected = corrected_t_test(d, n_train=800, n_test=200)
    naive = ttest_1samp(d, 0.0)
    assert corrected["mean"] == pytest.approx(0.02)
    assert corrected["p_value"] > naive.pvalue and abs(corrected["t"]) < abs(naive.statistic)
    assert corrected_t_test(np.zeros(5), 800, 200)["p_value"] == 1.0


def test_folds_keep_duplicate_groups_together_and_cover_every_row():
    rng = np.random.default_rng(0)
    n = 300
    rows = pd.DataFrame({LABEL_COLUMN[t]: (rng.random(n) < 0.2).astype(int) for t in TARGETS})
    rows["group_id"] = [f"g{i // 3}" if i < 60 else f"s{i}" for i in range(n)]
    folds = fold_ids(rows, 5, seed=1)
    assert set(folds) == set(range(5))
    assert rows.assign(fold=folds).groupby("group_id")["fold"].nunique().max() == 1
