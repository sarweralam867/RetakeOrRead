"""SRS MR-01, MR-03; SDD 3.3, 3.5, 7.2: handcrafted features, the exported classifier and the bundle."""

from __future__ import annotations

import json
import warnings

import cv2
import numpy as np
import pytest

from retake_or_read.bundle import (
    CLASSIFIER_FILE,
    CONFIG_FILE,
    MANIFEST_FILE,
    load_bundle,
    sha256_file,
    write_bundle,
)
from retake_or_read.constants import HANDCRAFTED_FEATURES, TARGETS
from retake_or_read.decision import Thresholds
from retake_or_read.errors import BundleError
from retake_or_read.features import FeatureComputer, FeatureSpec
from retake_or_read.features.handcrafted import gradient_magnitude, handcrafted_features, laplacian, luma
from retake_or_read.model import LinearScorer, sigmoid
from retake_or_read.pipeline import AssessmentPipeline

from .conftest import jpeg_bytes, make_rgb

THRESHOLDS = Thresholds(0.3, 0.7, 0.5, 0.5)


# Handcrafted features
def test_mr01_vector_holds_the_five_measures_in_the_documented_order():
    assert HANDCRAFTED_FEATURES == (
        "luminance",
        "dark_pixel_fraction",
        "contrast",
        "laplacian_variance",
        "gradient_strength",
    )
    vector = handcrafted_features(make_rgb())
    assert vector.shape == (5,) and vector.dtype == np.float64 and np.all(np.isfinite(vector))


def test_luma_uses_the_documented_weights_on_the_0_to_255_scale():
    pixel = np.array([[[10, 100, 200]]], np.uint8)
    assert luma(pixel)[0, 0] == pytest.approx(0.299 * 10 + 0.587 * 100 + 0.114 * 200, abs=1e-3)
    assert luma(np.full((2, 2, 3), 255, np.uint8)).max() == pytest.approx(255.0, abs=1e-3)


def test_constant_images_have_exact_feature_values():
    white = handcrafted_features(np.full((80, 100, 3), 255, np.uint8))
    assert white == pytest.approx([1.0, 0.0, 0.0, 0.0, 0.0], abs=1e-6)
    black = handcrafted_features(np.zeros((80, 100, 3), np.uint8))
    assert black == pytest.approx([0.0, 1.0, 0.0, 0.0, 0.0], abs=1e-6)


def test_dark_pixel_cutoff_is_strictly_below_64():
    image = np.zeros((10, 10, 3), np.uint8)
    image[:5] = 63  # Y = 63 counts as dark
    image[5:] = 64  # Y = 64 does not
    assert handcrafted_features(image)[1] == pytest.approx(0.5)


def test_sdd_laplacian_and_sobel_settings_are_pinned():
    impulse = np.zeros((7, 7), np.float32)
    impulse[3, 3] = 1.0
    # OpenCV ksize=3 gives this kernel, not the 4-neighbour one (that is ksize=1).
    assert laplacian(impulse)[2:5, 2:5].tolist() == [[2.0, 0.0, 2.0], [0.0, -8.0, 0.0], [2.0, 0.0, 2.0]]
    four_neighbour = cv2.Laplacian(impulse, cv2.CV_32F, ksize=1)[2:5, 2:5].tolist()
    assert four_neighbour == [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]
    ramp = np.tile(np.arange(20, dtype=np.float32), (20, 1))  # slope 1 along x
    magnitude = gradient_magnitude(ramp)
    assert magnitude[10, 10] == pytest.approx(8.0)  # Sobel 3x3 sums to 8 per unit slope
    assert magnitude[10, 0] == pytest.approx(0.0)  # BORDER_REFLECT_101 mirrors the edge


def test_blur_lowers_sharpness_and_darkening_lowers_luminance():
    sharp = make_rgb(320, 240, seed=4)
    blurred = cv2.GaussianBlur(sharp, (0, 0), 4.0)
    dark = (sharp * 0.15).astype(np.uint8)
    f_sharp, f_blur, f_dark = (handcrafted_features(x) for x in (sharp, blurred, dark))
    assert f_blur[3] < 0.2 * f_sharp[3] and f_blur[4] < f_sharp[4]
    assert f_dark[0] < 0.25 * f_sharp[0] and f_dark[1] > f_sharp[1]


def test_log_option_is_recorded_and_changes_only_the_two_sharpness_values():
    image = make_rgb()
    raw, logged = handcrafted_features(image), handcrafted_features(image, log1p_sharpness=True)
    assert logged[:3] == pytest.approx(raw[:3])
    assert logged[3:] == pytest.approx(np.log1p(raw[3:]))
    spec = FeatureSpec("handcrafted", (480,), log1p_sharpness=True)
    assert FeatureSpec.from_dict(spec.to_dict()) == spec
    assert spec.base_key(480) != FeatureSpec("handcrafted", (480,)).base_key(480)


def test_two_sizes_concatenate_per_size_vectors():
    image = make_rgb(640, 480)
    both = FeatureComputer(FeatureSpec("handcrafted", (320, 480))).compute(image)
    small = FeatureComputer(FeatureSpec("handcrafted", (320,))).compute(image)
    large = FeatureComputer(FeatureSpec("handcrafted", (480,))).compute(image)
    assert both.shape == (10,) and np.array_equal(both, np.concatenate([small, large]))


def test_feature_spec_rejects_unknown_extractors_and_sizes():
    with pytest.raises(ValueError):
        FeatureSpec("vgg99", (320,))
    with pytest.raises(ValueError):
        FeatureSpec("handcrafted", ())
    with pytest.raises(ValueError):
        FeatureSpec("handcrafted", (320, 320))


# Exported classifier
def _random_scorer(dim: int = 5, seed: int = 0) -> LinearScorer:
    rng = np.random.default_rng(seed)
    return LinearScorer(
        mean=rng.normal(size=dim),
        scale=rng.uniform(0.5, 2, size=dim),
        coef=rng.normal(size=(len(TARGETS), dim)),
        intercept=rng.normal(size=len(TARGETS)),
    )


def test_exported_scorer_reproduces_scikit_learn_probabilities():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(2)
    x = rng.normal(size=(400, 9)) * rng.uniform(0.1, 50, size=9)
    labels = {t: (x[:, i] + rng.normal(size=400) > 0).astype(int) for i, t in enumerate(TARGETS)}
    scaler = StandardScaler().fit(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the classifier settings must not trigger deprecations
        models = {
            t: LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, class_weight="balanced").fit(
                scaler.transform(x), labels[t]
            )
            for t in TARGETS
        }
    scorer = LinearScorer.from_sklearn(scaler, models)
    expected = np.column_stack([models[t].predict_proba(scaler.transform(x))[:, 1] for t in TARGETS])
    assert np.allclose(scorer.scores(x), expected, rtol=0, atol=1e-12)
    assert scorer.scores(x[0]).shape == (len(TARGETS),)


def test_a_photo_scores_the_same_alone_and_in_a_batch():
    """Thresholds are tuned on batch scores and applied to single photos, so the two must be identical."""
    rng = np.random.default_rng(7)
    scorer = _random_scorer(dim=512, seed=3)
    x = rng.normal(size=(64, 512)) * rng.uniform(0.01, 100, size=512)
    batch = scorer.scores(x)
    for i in (0, 1, 17, 63):
        assert np.array_equal(batch[i], scorer.scores(x[i]))
        assert np.array_equal(batch[i], scorer.scores(x[i : i + 1])[0])
        assert np.array_equal(batch[i], scorer.scores(np.ascontiguousarray(x[::-1])[63 - i]))


def test_sigmoid_is_stable_at_the_extremes():
    values = sigmoid(np.array([-1000.0, -40.0, 0.0, 40.0, 1000.0]))
    assert np.all(np.isfinite(values)) and values[0] == 0.0 and values[2] == 0.5 and values[-1] == 1.0


def test_scorer_rejects_bad_arrays():
    with pytest.raises(BundleError):
        LinearScorer(mean=np.zeros(5), scale=np.ones(5), coef=np.zeros((2, 5)), intercept=np.zeros(7))
    with pytest.raises(BundleError):
        LinearScorer(mean=np.zeros(5), scale=np.zeros(5), coef=np.zeros((7, 5)), intercept=np.zeros(7))
    with pytest.raises(BundleError):
        LinearScorer(mean=np.zeros(5), scale=np.ones(5), coef=np.full((7, 5), np.nan), intercept=np.zeros(7))


# Bundle
@pytest.fixture()
def bundle_dir(tmp_path):
    path = tmp_path / "bundle"
    write_bundle(
        path,
        spec=FeatureSpec("handcrafted", (320,)),
        scorer=_random_scorer(),
        thresholds=THRESHOLDS,
        model_version="9.9",
    )
    return path


def test_bundle_round_trip_keeps_scores_and_thresholds_exact(bundle_dir):
    bundle = load_bundle(bundle_dir)
    original = _random_scorer()
    x = np.random.default_rng(1).normal(size=(20, 5))
    assert np.array_equal(bundle.scorer.scores(x), original.scores(x))
    assert bundle.thresholds == THRESHOLDS and bundle.model_version == "9.9" and bundle.synthetic is False
    assert sorted(p.name for p in bundle_dir.iterdir()) == sorted(
        [CONFIG_FILE, CLASSIFIER_FILE, MANIFEST_FILE]
    )


def test_classifier_file_holds_plain_arrays_and_needs_no_pickle(bundle_dir):
    with np.load(bundle_dir / CLASSIFIER_FILE, allow_pickle=False) as data:
        assert set(data.files) == {"scaler_mean", "scaler_scale", "coef", "intercept", "targets"}


def test_sdd_7_2_any_changed_file_fails_the_checksum(bundle_dir):
    config = json.loads((bundle_dir / CONFIG_FILE).read_text())
    config["thresholds"]["TU"] = 0.99
    (bundle_dir / CONFIG_FILE).write_text(json.dumps(config))
    with pytest.raises(BundleError, match="checksum"):
        load_bundle(bundle_dir)


def test_missing_file_or_manifest_is_rejected(bundle_dir, tmp_path):
    (bundle_dir / CLASSIFIER_FILE).unlink()
    with pytest.raises(BundleError):
        load_bundle(bundle_dir)
    with pytest.raises(BundleError):
        load_bundle(tmp_path / "nowhere")


def test_pinned_manifest_digest_detects_a_rewritten_manifest(bundle_dir):
    digest = sha256_file(bundle_dir / MANIFEST_FILE)
    assert load_bundle(bundle_dir, digest).manifest_sha256 == digest
    with pytest.raises(BundleError, match="pinned"):
        load_bundle(bundle_dir, "0" * 64)


def test_invalid_thresholds_in_a_correctly_checksummed_bundle_are_still_rejected(tmp_path):
    path = tmp_path / "bad"
    write_bundle(
        path,
        spec=FeatureSpec("handcrafted", (320,)),
        scorer=_random_scorer(),
        thresholds=THRESHOLDS,
        model_version="1",
    )
    config = json.loads((path / CONFIG_FILE).read_text())
    config["thresholds"]["TL"] = 0.9  # TL above TU
    (path / CONFIG_FILE).write_text(json.dumps(config))
    manifest = json.loads((path / MANIFEST_FILE).read_text())
    manifest["files"][CONFIG_FILE] = {
        "sha256": sha256_file(path / CONFIG_FILE),
        "bytes": (path / CONFIG_FILE).stat().st_size,
    }
    (path / MANIFEST_FILE).write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="TL"):
        load_bundle(path)


def test_bundle_refuses_mismatched_dimensions_and_overwriting(tmp_path):
    with pytest.raises(BundleError):
        write_bundle(
            tmp_path / "a",
            spec=FeatureSpec("handcrafted", (320, 480)),
            scorer=_random_scorer(5),
            thresholds=THRESHOLDS,
            model_version="1",
        )
    write_bundle(
        tmp_path / "b",
        spec=FeatureSpec("handcrafted", (320,)),
        scorer=_random_scorer(),
        thresholds=THRESHOLDS,
        model_version="1",
    )
    with pytest.raises(BundleError):
        write_bundle(
            tmp_path / "b",
            spec=FeatureSpec("handcrafted", (320,)),
            scorer=_random_scorer(),
            thresholds=THRESHOLDS,
            model_version="2",
        )


# Pipeline
def test_fr01_pipeline_returns_the_scores_issues_a_decision_and_advice(bundle_dir):
    pipeline = AssessmentPipeline.from_dir(bundle_dir)
    pipeline.warm_up()
    response = pipeline.assess_bytes(jpeg_bytes(640, 480)).to_response()
    assert set(response) == {"decision", "scores", "issues", "advice"}
    assert list(response["scores"]) == list(TARGETS)
    assert all(issue in TARGETS and issue != "unrecognizability" for issue in response["issues"])
    assert all(isinstance(v, float) and 0.0 <= v <= 1.0 for v in response["scores"].values())
    assert response["decision"] in ("Continue", "Unsure", "Retake") and len(response["advice"]) >= 1


def test_pipeline_is_deterministic_and_matches_the_step_by_step_computation(bundle_dir):
    from retake_or_read.imaging import decode_rgb

    pipeline = AssessmentPipeline.from_dir(bundle_dir)
    data = jpeg_bytes(500, 333, seed=9)
    first, second = pipeline.assess_bytes(data), pipeline.assess_bytes(data)
    assert first == second
    manual = pipeline.bundle.scorer.scores(FeatureComputer(pipeline.bundle.spec).compute(decode_rgb(data)))
    assert [first.scores[t] for t in TARGETS] == manual.tolist()
