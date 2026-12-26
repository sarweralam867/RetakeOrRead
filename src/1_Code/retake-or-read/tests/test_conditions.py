"""EXT-09: image conditions (rain, dust, water, old, blurry, degraded) with confidence scores."""

from __future__ import annotations

import csv
import json
import time

import numpy as np
import pytest

from retake_or_read.cli import main
from retake_or_read.conditions import (
    CONDITION_LABELS,
    CONDITIONS,
    CUE_DESCRIPTIONS,
    CUE_NAMES,
    ConditionAnalyzer,
    ConditionModel,
    ConditionModelError,
    condition_cues,
)
from retake_or_read.pipeline import AssessmentPipeline
from retake_or_read.research.condition_synth import GENERATORS, clean_variant
from retake_or_read.service.app import create_app
from retake_or_read.service.settings import Settings

from .conftest import LiveServer, encode, jpeg_bytes, make_rgb


@pytest.fixture(scope="module")
def photo() -> np.ndarray:
    """A natural photo when scikit-image is installed, otherwise the structured test picture."""
    try:
        import skimage.data
    except ImportError:
        return make_rgb(512, 384, seed=3)
    return np.ascontiguousarray(skimage.data.coffee())


@pytest.fixture(scope="module")
def analyzer() -> ConditionAnalyzer:
    return ConditionAnalyzer()


# Cues
def test_every_cue_is_described_and_finite_for_ordinary_and_awkward_photos():
    assert len(CUE_NAMES) == len(set(CUE_NAMES)) == len(CUE_DESCRIPTIONS) == 28
    awkward = [
        make_rgb(640, 480),
        make_rgb(64, 64),
        np.full((200, 300, 3), 128, np.uint8),  # one flat colour
        np.zeros((100, 120, 3), np.uint8),  # black
        np.full((90, 70, 3), 255, np.uint8),  # white
        np.repeat(make_rgb(300, 200)[..., :1], 3, axis=2),  # gray
        make_rgb(3000, 2000, seed=4),  # large: measured at 512 and 1024 px
    ]
    for image in awkward:
        cues = condition_cues(image)
        assert cues.shape == (len(CUE_NAMES),) and np.all(np.isfinite(cues)), image.shape


def test_cues_reject_anything_but_rgb_uint8():
    with pytest.raises(ValueError):
        condition_cues(np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError):
        condition_cues(np.zeros((10, 10, 3), np.float32))


def test_cues_are_deterministic(photo):
    assert condition_cues(photo).tolist() == condition_cues(photo.copy()).tolist()


# Packaged model
def test_packaged_model_is_plain_json_covering_all_six_conditions():
    from importlib import resources

    data = json.loads(resources.files("retake_or_read").joinpath("conditions_model.json").read_text())
    model = ConditionModel.from_dict(data)
    assert model.conditions == CONDITIONS and model.cue_names == CUE_NAMES
    assert np.all((model.thresholds >= 0.5) & (model.thresholds < 1))
    assert "fitted_on" in model.provenance and "synthetic" in model.provenance["fitted_on"]
    assert ConditionModel.from_dict(model.to_dict()) == model


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d.update(cues=d["cues"][:-1]), "other cues"),
        (lambda d: d["conditions"].pop("rain"), "exactly"),
        (lambda d: d["conditions"]["old"].update(intercept=float("nan")), "finite"),
        (lambda d: d["conditions"]["dust"].update(threshold=1.0), "between 0 and 1"),
        (lambda d: d.update(scale=[0.0] * len(d["scale"])), "finite"),
        (lambda d: d.pop("mean"), "incomplete"),
    ],
)
def test_a_broken_model_is_refused(change, message):
    data = ConditionModel.load().to_dict()
    change(data)
    with pytest.raises(ConditionModelError, match=message):
        ConditionModel.from_dict(data)


def test_unusual_cues_cannot_dominate_a_confidence(analyzer):
    model = analyzer.model
    extreme = model.mean + 1000 * model.scale
    assert np.allclose(model.standardize(extreme), model.clip)
    assert np.all(np.isfinite(model.confidences(extreme)))


# Confidences
def test_report_lists_every_condition_with_a_confidence_and_sorts_the_detected_ones(analyzer, photo):
    report = analyzer.analyze(photo)
    body = report.to_response()
    assert list(body["conditions"]) == list(CONDITIONS)
    for name, entry in body["conditions"].items():
        assert 0.0 <= entry["confidence"] <= 1.0 and isinstance(entry["detected"], bool)
        threshold = analyzer.model.thresholds[CONDITIONS.index(name)]
        assert entry["detected"] == (entry["confidence"] >= threshold)
    confidences = [body["conditions"][n]["confidence"] for n in body["detected_conditions"]]
    assert confidences == sorted(confidences, reverse=True)
    assert set(CONDITION_LABELS) == set(CONDITIONS)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_each_condition_rises_with_its_synthetic_strength(analyzer, photo, condition):
    """The dose-response check of the stress test, for the conditions: none -> strong."""
    index = CONDITIONS.index(condition)
    none, strong = [], []
    for seed in range(4):
        clean = clean_variant(photo, np.random.default_rng(seed))
        none.append(analyzer.model.confidences(condition_cues(clean))[index])
        made = GENERATORS[condition](clean, 0.9, np.random.default_rng(100 + seed))
        strong.append(analyzer.model.confidences(condition_cues(made))[index])
    assert np.mean(strong) > np.mean(none) + 0.2, (condition, none, strong)


@pytest.mark.parametrize("condition", ["rain", "old", "blurry", "degraded"])
def test_strong_conditions_are_detected_on_a_natural_photo(analyzer, condition):
    skimage_data = pytest.importorskip("skimage.data")
    photo = np.ascontiguousarray(skimage_data.astronaut())
    made = GENERATORS[condition](photo, 1.0, np.random.default_rng(5))
    assert condition in analyzer.analyze(made).detected


def test_generators_keep_the_photo_valid_and_severity_zero_changes_nothing(photo):
    rng = np.random.default_rng(0)
    for name, generate in GENERATORS.items():
        assert np.array_equal(generate(photo, 0.0, rng), photo), name
        out = generate(photo, 0.7, rng)
        assert out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == 3, name
        with pytest.raises(ValueError):
            generate(photo, 1.5, rng)


# Pipeline and service
def test_conditions_never_change_the_decision(demo_bundle):
    plain = AssessmentPipeline.from_dir(demo_bundle)
    with_conditions = AssessmentPipeline.from_dir(demo_bundle, conditions=ConditionAnalyzer())
    for seed in range(4):
        data = jpeg_bytes(480, 360, seed=seed)
        a, b = plain.assess_bytes(data), with_conditions.assess_bytes(data)
        assert (a.decision, a.advice, a.scores, a.issues) == (b.decision, b.advice, b.scores, b.issues)
        assert a.conditions is None and b.conditions is not None
        response = b.to_response()
        assert set(response) == {
            "decision",
            "scores",
            "issues",
            "advice",
            "conditions",
            "detected_conditions",
        }


def test_api_returns_conditions_and_config_describes_them(live):
    body = live.post_image(jpeg_bytes(640, 480)).json()
    assert list(body["conditions"]) == list(CONDITIONS)
    assert all(
        0 <= v["confidence"] <= 1 and isinstance(v["detected"], bool) for v in body["conditions"].values()
    )
    assert set(body["detected_conditions"]) <= set(CONDITIONS)
    config = live.get("/api/v1/config").json()["conditions"]
    assert config["enabled"] is True and config["names"] == list(CONDITIONS)
    assert config["labels"] == CONDITION_LABELS
    spec = live.get("/api/v1/openapi.json").json()
    assert "ConditionScore" in json.dumps(spec)


def _wait(client, status: str, seconds: float = 30.0) -> None:
    deadline = time.monotonic() + seconds
    while client.get("/api/v1/health").json()["status"] != status and time.monotonic() < deadline:
        time.sleep(0.1)


def test_conditions_can_be_switched_off(demo_bundle, tmp_path):
    settings = Settings.from_env({"RR_BUNDLE_DIR": str(demo_bundle), "RR_FEATURE_CONDITIONS": "0"})
    assert settings.feature_conditions is False
    app = create_app(Settings(bundle_dir=demo_bundle, spool_dir=tmp_path / "spool", feature_conditions=False))
    with LiveServer(app) as client:
        client.wait_until_ready()
        body = client.post_image(jpeg_bytes()).json()
        assert "conditions" not in body and "detected_conditions" not in body
        assert client.get("/api/v1/config").json()["conditions"]["enabled"] is False


def test_an_unreadable_condition_model_keeps_the_service_unavailable(demo_bundle, tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text('{"cues": []}')
    app = create_app(Settings(bundle_dir=demo_bundle, spool_dir=tmp_path / "spool", conditions_model=broken))
    with LiveServer(app) as client:
        _wait(client, "failed")
        health = client.get("/api/v1/health")
        assert health.status == 503 and "condition model" in health.json()["reason"]


def test_another_condition_model_can_be_served(demo_bundle, tmp_path):
    data = ConditionModel.load().to_dict()
    data["conditions"]["rain"]["intercept"] = 40.0  # always confident of rain
    data["conditions"]["rain"]["coef"] = [0.0] * len(CUE_NAMES)
    path = tmp_path / "model.json"
    path.write_text(json.dumps(data))
    app = create_app(Settings(bundle_dir=demo_bundle, spool_dir=tmp_path / "spool", conditions_model=path))
    with LiveServer(app) as client:
        client.wait_until_ready()
        body = client.post_image(jpeg_bytes()).json()
        assert body["conditions"]["rain"]["detected"] is True and body["detected_conditions"][0] == "rain"


# CLI
def test_cli_analyze_prints_every_condition(tmp_path, photo, capsys):
    path = tmp_path / "photo.jpg"
    path.write_bytes(encode(photo, "JPEG", quality=92))
    assert main(["conditions", "analyze", str(path), "--json", "--explain"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert list(result["conditions"]) == list(CONDITIONS)
    assert all(len(result["evidence"][c]) == 3 for c in CONDITIONS)
    assert main(["conditions", "analyze", str(path)]) == 0
    table = capsys.readouterr().out
    assert all(label in table for label in CONDITION_LABELS.values()) and "detected:" in table


@pytest.mark.slow
def test_cli_fit_and_evaluate_round_trip(tmp_path, capsys):
    folder = tmp_path / "clear"
    folder.mkdir()
    for seed in range(2):
        (folder / f"clear{seed}.png").write_bytes(encode(make_rgb(420, 320, seed=seed), "PNG"))
    out = tmp_path / "model.json"
    assert (
        main(
            [
                "conditions",
                "fit",
                "--images",
                str(folder),
                "--bases",
                "8",
                "--workers",
                "1",
                "--out",
                str(out),
                "--report",
                str(tmp_path / "fit"),
                "--no-progress",
            ]
        )
        == 0
    )
    model = ConditionModel.load(out)
    assert model.provenance["bases"] == 8 and (tmp_path / "fit" / "summary.md").is_file()
    assert "leave one source photo out" in capsys.readouterr().out

    photos = tmp_path / "labelled"
    photos.mkdir()
    rng = np.random.default_rng(1)
    rows = []
    for i in range(6):
        image = make_rgb(400, 300, seed=10 + i)
        rain = i % 2
        if rain:
            image = GENERATORS["rain"](image, 0.9, rng)
        (photos / f"p{i}.jpg").write_bytes(encode(image, "JPEG", quality=92))
        for annotator in (1, 2, 3):
            rows.append({"image": f"p{i}.jpg", "annotator": f"a{annotator}", "rain": rain, "old": 0})
    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "annotator", "rain", "old"])
        writer.writeheader()
        writer.writerows(rows)
    report_dir = tmp_path / "evaluate"
    assert (
        main(
            [
                "conditions",
                "evaluate",
                "--labels",
                str(labels),
                "--images",
                str(photos),
                "--model",
                str(out),
                "--out",
                str(report_dir),
            ]
        )
        == 0
    )
    metrics = json.loads((report_dir / "metrics.json").read_text())
    assert metrics["photos"] == 6 and metrics["conditions"]["rain"]["positives"] == 3
    assert "auroc" in metrics["conditions"]["rain"] and (report_dir / "per_photo.csv").is_file()
