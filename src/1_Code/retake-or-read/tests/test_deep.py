"""The frozen-CNN path (SRS MR-02, EXT-01, EXT-04; SDD 3.4).

These tests use an untrained backbone with a fixed seed ("random" weights), so they need
torch and torchvision but no download. They check the plumbing: shapes, determinism, the
self-contained bundle and the service worker. They say nothing about model quality.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from retake_or_read.bundle import BACKBONE_FILE, MANIFEST_FILE, load_bundle, write_bundle  # noqa: E402
from retake_or_read.constants import DECISIONS, TARGETS  # noqa: E402
from retake_or_read.decision import Thresholds  # noqa: E402
from retake_or_read.errors import BundleError  # noqa: E402
from retake_or_read.features import FeatureComputer, FeatureSpec  # noqa: E402
from retake_or_read.features.deep import FEATURE_DIMS, DeepExtractor  # noqa: E402
from retake_or_read.imaging import resize_long_edge  # noqa: E402
from retake_or_read.model import LinearScorer  # noqa: E402
from retake_or_read.pipeline import AssessmentPipeline  # noqa: E402
from retake_or_read.service.app import create_app  # noqa: E402
from retake_or_read.service.settings import Settings  # noqa: E402

from .conftest import LiveServer, jpeg_bytes, make_rgb  # noqa: E402

pytestmark = pytest.mark.deep

THRESHOLDS = Thresholds(tl=0.3, tu=0.7, tb=0.5, td=0.5)


@pytest.fixture(scope="module")
def resnet():
    return DeepExtractor("resnet18", weights="random", random_seed=5, num_threads=1)


def _scorer(dim: int, seed: int = 0) -> LinearScorer:
    rng = np.random.default_rng(seed)
    return LinearScorer(
        mean=rng.normal(size=dim),
        scale=rng.uniform(0.5, 2.0, size=dim),
        coef=rng.normal(size=(len(TARGETS), dim)) / np.sqrt(dim),
        intercept=rng.normal(size=len(TARGETS)),
        targets=TARGETS,
    )


def test_mr02_output_is_the_512_value_pooled_vector_for_any_frame_shape(resnet):
    """Full frame, no crop and no padding: adaptive pooling takes every aspect ratio."""
    for width, height in ((320, 240), (240, 320), (320, 320), (320, 107), (480, 360)):
        vector = resnet.features(make_rgb(width, height, seed=width + height))
        assert vector.shape == (512,) and vector.dtype == np.float64 and np.all(np.isfinite(vector))
        assert np.all(vector >= 0)  # after ReLU and average pooling
    with pytest.raises(ValueError):
        resnet.features(np.zeros((32, 32), dtype=np.uint8))


def test_backbone_is_frozen_in_evaluation_mode_without_a_classification_layer(resnet):
    model = resnet._model
    assert isinstance(model.fc, torch.nn.Identity)
    assert not model.training and all(not p.requires_grad for p in model.parameters())


def test_features_are_deterministic_and_independent_of_other_images(resnet):
    """One image at a time, so a feature never depends on what else was processed (SDD 3.4)."""
    first, other = make_rgb(320, 240, seed=1), make_rgb(320, 240, seed=2)
    alone = resnet.features(first)
    resnet.features(other)
    np.testing.assert_array_equal(resnet.features(first), alone)
    assert not np.allclose(resnet.features(other), alone)


def test_random_test_weights_are_seeded_and_leave_the_global_generator_alone():
    torch.manual_seed(123)
    expected_next = torch.rand(3)
    torch.manual_seed(123)
    a = DeepExtractor("resnet18", weights="random", random_seed=9, num_threads=1)
    assert torch.equal(torch.rand(3), expected_next)  # building a backbone did not consume the global stream
    b = DeepExtractor("resnet18", weights="random", random_seed=9, num_threads=1)
    c = DeepExtractor("resnet18", weights="random", random_seed=10, num_threads=1)
    image = make_rgb(160, 120, seed=3)
    np.testing.assert_array_equal(a.features(image), b.features(image))
    assert not np.allclose(a.features(image), c.features(image))


@pytest.mark.parametrize("arch", ["mobilenet_v3_small", "efficientnet_b0"])
def test_ext01_other_backbones_use_the_same_code(arch):
    extractor = DeepExtractor(arch, weights="random", random_seed=1, num_threads=1)
    vector = extractor.features(make_rgb(320, 240, seed=4))
    assert vector.shape == (FEATURE_DIMS[arch],) and np.all(np.isfinite(vector))
    with pytest.raises(ValueError, match="unsupported backbone"):
        DeepExtractor("resnet99")


def test_ext04_two_resolutions_are_concatenated(resnet):
    spec = FeatureSpec("resnet18", (320, 480), weights="random", random_seed=5)
    computer = FeatureComputer(spec, deep_extractor=resnet)
    image = make_rgb(800, 600, seed=6)
    combined = computer.compute(image)
    assert spec.dim == 1024 and combined.shape == (1024,)
    np.testing.assert_array_equal(combined[:512], resnet.features(resize_long_edge(image, 320)))
    np.testing.assert_array_equal(combined[512:], resnet.features(resize_long_edge(image, 480)))


def test_bundle_carries_the_backbone_and_reproduces_the_scores(resnet, tmp_path):
    spec = FeatureSpec("resnet18", (320,), weights="random", random_seed=5)
    scorer = _scorer(512)
    with pytest.raises(BundleError, match="backbone"):
        write_bundle(tmp_path / "missing", spec=spec, scorer=scorer, thresholds=THRESHOLDS, model_version="1")
    digest = write_bundle(
        tmp_path / "bundle",
        spec=spec,
        scorer=scorer,
        thresholds=THRESHOLDS,
        model_version="deep-test",
        deep_extractor=resnet,
    )

    manifest = json.loads((tmp_path / "bundle" / MANIFEST_FILE).read_text())
    assert BACKBONE_FILE in manifest["files"] and manifest["files"][BACKBONE_FILE]["bytes"] > 40_000_000

    bundle = load_bundle(tmp_path / "bundle", digest)
    assert bundle.spec == spec and bundle.backbone_path == tmp_path / "bundle" / BACKBONE_FILE
    pipeline = AssessmentPipeline(
        bundle, torch_threads=1
    )  # loads the weights from the bundle, not from a download
    photo = jpeg_bytes(640, 480, seed=8)
    result = pipeline.assess_bytes(photo)
    assert result.decision in DECISIONS

    from retake_or_read.imaging import decode_rgb

    direct = scorer.scores(resnet.features(resize_long_edge(decode_rgb(photo), 320)))
    assert [result.scores[name] for name in TARGETS] == direct.tolist()  # identical, to the last bit

    # A changed weights file is refused before anything is loaded from it.
    weights = tmp_path / "bundle" / BACKBONE_FILE
    data = bytearray(weights.read_bytes())
    data[len(data) // 2] ^= 0x01
    weights.write_bytes(bytes(data))
    with pytest.raises(BundleError, match="checksum mismatch"):
        load_bundle(tmp_path / "bundle")


def test_weights_file_must_be_plain_tensors(tmp_path, capsys):
    """The state dict is read with weights_only=True, so a pickle with code in it is refused."""
    import pickle

    class Payload:
        def __reduce__(self):
            return (print, ("this must never run",))

    path = tmp_path / "evil.pth"
    path.write_bytes(pickle.dumps({"layer": Payload()}, protocol=2))
    with pytest.raises(pickle.UnpicklingError):
        DeepExtractor("resnet18", state_dict_path=path)
    assert "this must never run" not in capsys.readouterr().out


@pytest.mark.slow
def test_research_workflow_and_service_with_a_deep_candidate(tmp_path):
    """Extraction, training, selection, freezing and the HTTP service with a CNN bundle."""
    from retake_or_read.research import synthetic
    from retake_or_read.research.config import load_config
    from retake_or_read.research.evaluate import run_holdout_evaluation
    from retake_or_read.research.extract import extract_for_candidates
    from retake_or_read.research.freeze import frozen_bundle_dirs, run_freeze, run_thresholds
    from retake_or_read.research.manifest import FIT, TUNE, build_manifest, load_manifest
    from retake_or_read.research.selection import frozen_names, run_selection
    from retake_or_read.research.train import train_all

    synthetic.generate_dataset(tmp_path / "data", n_train=150, n_val=60, seed=9)
    candidates = [
        {"name": "handcrafted_320", "extractor": "handcrafted", "long_edges": [320]},
        {"name": "resnet18_320", "extractor": "resnet18", "long_edges": [320], "weights": "random"},
    ]
    overrides = synthetic.config_overrides(
        tmp_path / "data", tmp_path / "work", tmp_path / "bundles", candidates
    )
    overrides["selection"] = {"ap_tolerance": 0.005, "latency_images": 6, "latency_warmup": 1}
    cfg = load_config(None, overrides)
    build_manifest(cfg, workers=2, progress=False)
    manifest = load_manifest(cfg)
    extract_for_candidates(cfg, manifest, cfg.candidates, (FIT, TUNE), workers=1, progress=False)
    records = {record["candidate"]: record for record in train_all(cfg, manifest)}
    assert records["resnet18_320"]["extractor"]["feature_dim"] == 512
    selection = run_selection(cfg, manifest, torch_threads=1)
    assert set(frozen_names(cfg, selection)) == {
        "handcrafted_320",
        "resnet18_320",
    }  # both pipeline winners, for RQ1
    assert selection["candidates"]["resnet18_320"]["p95_ms"] > 0
    run_thresholds(cfg, manifest)
    record = run_freeze(cfg, manifest)
    bundles = frozen_bundle_dirs(record)
    assert (bundles["resnet18_320"] / BACKBONE_FILE).is_file() and not (
        bundles["handcrafted_320"] / BACKBONE_FILE
    ).exists()
    report = run_holdout_evaluation(cfg, manifest, progress=False)
    assert set(report["models"]) == {"handcrafted_320", "resnet18_320"}

    app = create_app(
        Settings(
            bundle_dir=bundles["resnet18_320"],
            spool_dir=tmp_path / "spool",
            torch_threads=1,
            log_level="WARNING",
        )
    )
    with LiveServer(app) as client:
        client.wait_until_ready(60)
        reply = client.post_image(jpeg_bytes(640, 480, seed=3))
        assert reply.status == 200 and reply.json()["decision"] in DECISIONS
        offline = AssessmentPipeline.from_dir(bundles["resnet18_320"], torch_threads=1).assess_bytes(
            jpeg_bytes(640, 480, seed=3)
        )
        assert reply.json()["scores"] == {
            name: offline.scores[name] for name in TARGETS
        }  # service and research agree exactly


def test_mr08_gradcam_and_saliency_explain_the_logit_the_service_scores(resnet):
    """The explained logit is the service's own: sigmoid(logit) equals the returned score."""
    from retake_or_read.imaging import decode_rgb
    from retake_or_read.research.explain import gradient_maps, iou, region_mask

    spec = FeatureSpec("resnet18", (320,), weights="random", random_seed=5)
    scorer = _scorer(512, seed=4)
    pipeline = AssessmentPipeline(
        type("B", (), {"spec": spec, "scorer": scorer, "thresholds": THRESHOLDS, "backbone_path": None})(),
        feature_computer=FeatureComputer(spec, deep_extractor=resnet),
    )
    rgb = decode_rgb(jpeg_bytes(640, 480, seed=8))
    score = pipeline.assess_rgb(rgb).scores
    for target in ("blur", "unrecognizability", "framing"):
        maps = gradient_maps(pipeline, rgb, target)
        assert 1 / (1 + np.exp(-maps["logit"])) == pytest.approx(score[target], abs=1e-9)
        assert maps["gradcam"].shape == maps["saliency"].shape == maps["image"].shape[:2] == (240, 320)
        for name in ("gradcam", "saliency"):
            assert maps[name].min() >= 0 and maps[name].max() <= 1 + 1e-6 and np.isfinite(maps[name]).all()
        flipped = gradient_maps(pipeline, rgb, target, sign=-1.0)
        assert flipped["logit"] == pytest.approx(maps["logit"])
    square = [{"x": 0, "y": 0}, {"x": 320, "y": 0}, {"x": 320, "y": 120}, {"x": 0, "y": 120}]
    mask = region_mask(square, 640, 480, (240, 320))
    assert (
        mask.mean() == pytest.approx(0.125, abs=0.01) and iou(mask, mask) == 1.0
    )  # half wide, a quarter high
