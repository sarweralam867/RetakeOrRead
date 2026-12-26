"""One selected runtime pipeline: bytes -> oriented RGB -> features -> scores -> decision.

This is the single path of SDD Figure 1. The inference worker uses it for every
request, and the research code uses the same object for holdout evaluation, the JPEG
experiment and latency measurement, so no second implementation can drift.

With a ``ConditionAnalyzer`` (SRS 1.7 EXT-09) the same oriented photo is also analysed for
rain, dust, water, an old photo, blur and degradation. The conditions are reported beside
the decision and never change it. The service turns this on; the research commands that
measure the frozen model leave it off.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import errors
from .bundle import LoadedBundle, load_bundle
from .conditions import ConditionAnalyzer, ConditionReport
from .constants import TARGETS
from .decision import decide_scores
from .features import FeatureComputer
from .imaging import Limits, decode_rgb, inspect_image


@dataclass(frozen=True)
class Assessment:
    decision: str
    advice: tuple[str, ...]
    scores: dict[str, float]
    issues: tuple[str, ...]
    conditions: ConditionReport | None = None

    @property
    def blur_flag(self) -> bool:
        return "blur" in self.issues

    @property
    def darkness_flag(self) -> bool:
        return "darkness" in self.issues

    def to_response(self) -> dict[str, Any]:
        """The decision part of the HTTP 200 body (SDD 5.2). Scores are not rounded.

        With condition analysis, ``conditions`` and ``detected_conditions`` are added."""
        body: dict[str, Any] = {
            "decision": self.decision,
            "scores": {name: self.scores[name] for name in TARGETS},
            "issues": list(self.issues),
            "advice": list(self.advice),
        }
        if self.conditions is not None:
            body.update(self.conditions.to_response())
        return body


class AssessmentPipeline:
    def __init__(
        self,
        bundle: LoadedBundle,
        *,
        limits: Limits | None = None,
        torch_threads: int | None = None,
        feature_computer: FeatureComputer | None = None,
        conditions: ConditionAnalyzer | None = None,
    ) -> None:
        self.bundle = bundle
        self.limits = limits or Limits()
        self.conditions = conditions
        self.features = feature_computer or FeatureComputer(
            bundle.spec, backbone_state_path=bundle.backbone_path, torch_threads=torch_threads
        )

    @classmethod
    def from_dir(
        cls,
        bundle_dir: str | Path,
        *,
        expected_manifest_sha256: str | None = None,
        limits: Limits | None = None,
        torch_threads: int | None = None,
        conditions: ConditionAnalyzer | None = None,
    ) -> AssessmentPipeline:
        bundle = load_bundle(bundle_dir, expected_manifest_sha256)
        return cls(bundle, limits=limits, torch_threads=torch_threads, conditions=conditions)

    # -- scoring -----------------------------------------------------------------------
    def scores_from_features(self, features: np.ndarray) -> np.ndarray:
        """Scores in the order of ``constants.TARGETS`` for one vector or a matrix."""
        return self.bundle.scorer.scores(features)

    def assess_scores(self, scores: np.ndarray) -> Assessment:
        values = np.asarray(scores, dtype=np.float64).reshape(-1)
        if values.shape[0] != len(TARGETS) or not np.all(np.isfinite(values)):
            raise errors.inference_failed()
        named = {name: float(value) for name, value in zip(TARGETS, values, strict=True)}
        outcome = decide_scores(named, self.bundle.thresholds)
        return Assessment(outcome.decision, outcome.advice, named, outcome.issues)

    def assess_rgb(self, rgb: np.ndarray) -> Assessment:
        """Assess an oriented RGB image (already decoded)."""
        assessment = self.assess_scores(self.scores_from_features(self.features.compute(rgb)))
        if self.conditions is None:
            return assessment
        try:
            report = self.conditions.analyze(rgb)
        except Exception:
            raise errors.inference_failed() from None
        return Assessment(
            assessment.decision, assessment.advice, assessment.scores, assessment.issues, report
        )

    def assess_bytes(self, data: bytes, *, validate: bool = True) -> Assessment:
        """Assess one encoded image. ``validate=False`` skips the upload limits for trusted dataset files."""
        if validate:
            inspect_image(data, self.limits)
        return self.assess_rgb(decode_rgb(data))

    # -- service support ---------------------------------------------------------------
    def warm_up(self) -> None:
        """Run one synthetic image through the whole path so the first request is not slow
        and so a broken model is found before the worker reports ready."""
        y, x = np.mgrid[0:96, 0:128]
        image = np.stack([(x * 2) % 256, (y * 2) % 256, ((x + y) * 3) % 256], axis=2).astype(np.uint8)
        self.assess_rgb(image)

    def public_info(self) -> dict[str, Any]:
        return self.bundle.public_info()
