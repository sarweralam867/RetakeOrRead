"""Three-state decision and retake advice from frozen thresholds (SRS FR-02, FR-03; SDD 4).

    Su <  TL          -> Continue
    TL <= Su < TU     -> Unsure
    Su >= TU          -> Retake, then the flaw thresholds choose the advice

The unrecognizability score alone decides. The six flaw scores (blur, darkness,
overexposure, obstruction, framing, rotation) never change the decision. Each is compared
with its own threshold (TB, TD, TE, TO, TF, TR); the flaws at or above their threshold are
the photo's ``issues``. Issues are reported with every result, but advice about them is
given only with Retake (SRS FR-03), at most two messages, in the order of ``FLAWS``.

``advice`` always holds the exact SRS Table 5 text for the returned decision: one message
for Continue, one for Unsure, and one or two for Retake (docs/DECISIONS.md, D-01).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .constants import (
    BLUR,
    CONTINUE,
    DARKNESS,
    FLAWS,
    FRAMING,
    MAX_ADVICE_MESSAGES,
    MSG_CONTINUE,
    MSG_RETAKE_BLUR,
    MSG_RETAKE_BRIGHT,
    MSG_RETAKE_DARK,
    MSG_RETAKE_FRAMING,
    MSG_RETAKE_GENERAL,
    MSG_RETAKE_OBSTRUCTION,
    MSG_RETAKE_ROTATION,
    MSG_UNSURE,
    OBSTRUCTION,
    OVEREXPOSURE,
    RETAKE,
    ROTATION,
    THRESHOLD_KEYS,
    UNRECOGNIZABILITY,
    UNSURE,
)
from .errors import BundleError

ADVICE: dict[str, str] = {
    BLUR: MSG_RETAKE_BLUR,
    DARKNESS: MSG_RETAKE_DARK,
    OVEREXPOSURE: MSG_RETAKE_BRIGHT,
    OBSTRUCTION: MSG_RETAKE_OBSTRUCTION,
    FRAMING: MSG_RETAKE_FRAMING,
    ROTATION: MSG_RETAKE_ROTATION,
}
_FLAW_FIELDS = {
    "tb": BLUR,
    "td": DARKNESS,
    "tf": FRAMING,
    "tr": ROTATION,
    "te": OVEREXPOSURE,
    "to": OBSTRUCTION,
}


@dataclass(frozen=True)
class Thresholds:
    """TL and TU on the unrecognizability score; one flag threshold per flaw.

    TB blur, TD darkness, TF framing, TR rotation, TE overexposure, TO obstruction.
    """

    tl: float
    tu: float
    tb: float
    td: float
    tf: float = field(default=1.0)
    tr: float = field(default=1.0)
    te: float = field(default=1.0)
    to: float = field(default=1.0)

    def __post_init__(self) -> None:
        for name in ("tl", "tu", *_FLAW_FIELDS):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise BundleError(f"threshold {name.upper()} is not a number")
            if not math.isfinite(value) or not 0.0 <= float(value) <= 1.0:
                raise BundleError(f"threshold {name.upper()} must be a finite number between 0 and 1")
            object.__setattr__(self, name, float(value))
        if not self.tl < self.tu:
            raise BundleError("TL must be strictly less than TU")

    def for_flaw(self, flaw: str) -> float:
        return float(getattr(self, THRESHOLD_KEYS[flaw].lower()))

    def to_dict(self) -> dict[str, float]:
        return {
            "TL": self.tl,
            "TU": self.tu,
            "TB": self.tb,
            "TD": self.td,
            "TF": self.tf,
            "TR": self.tr,
            "TE": self.te,
            "TO": self.to,
        }

    @classmethod
    def from_dict(cls, data: Any) -> Thresholds:
        if not isinstance(data, dict):
            raise BundleError("thresholds are missing from the model configuration")
        try:
            return cls(**{key.lower(): data[key] for key in ("TL", "TU", "TB", "TD", "TF", "TR", "TE", "TO")})
        except KeyError as exc:
            raise BundleError(f"threshold {exc.args[0]} is missing from the model configuration") from None


@dataclass(frozen=True)
class Outcome:
    decision: str
    advice: tuple[str, ...]
    issues: tuple[str, ...]  # flaws at or above their threshold, in the order of FLAWS

    @property
    def blur_flag(self) -> bool:  # used by the EXT-06 repeated-blur tracking
        return BLUR in self.issues

    @property
    def darkness_flag(self) -> bool:
        return DARKNESS in self.issues


def _check(name: str, value: float) -> None:
    if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} score {value!r} is not a finite number in [0, 1]")


def decide_scores(scores: Mapping[str, float], thresholds: Thresholds) -> Outcome:
    """Apply the frozen thresholds to a full set of scores (one per target)."""
    unrecognizability = scores[UNRECOGNIZABILITY]
    _check(UNRECOGNIZABILITY, unrecognizability)
    issues = []
    for flaw in FLAWS:
        if flaw not in scores:
            continue
        _check(flaw, scores[flaw])
        if scores[flaw] >= thresholds.for_flaw(flaw):
            issues.append(flaw)

    if unrecognizability < thresholds.tl:
        return Outcome(CONTINUE, (MSG_CONTINUE,), tuple(issues))
    if unrecognizability < thresholds.tu:
        return Outcome(UNSURE, (MSG_UNSURE,), tuple(issues))
    advice = [ADVICE[flaw] for flaw in issues][:MAX_ADVICE_MESSAGES] or [MSG_RETAKE_GENERAL]
    return Outcome(RETAKE, tuple(advice), tuple(issues))


def decide(unrecognizability: float, blur: float, darkness: float, thresholds: Thresholds) -> Outcome:
    """The SRS 1.4 form: three scores only (the other flaws count as absent)."""
    return decide_scores({UNRECOGNIZABILITY: unrecognizability, BLUR: blur, DARKNESS: darkness}, thresholds)
