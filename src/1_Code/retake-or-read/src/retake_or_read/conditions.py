"""Image condition analysis: rain, dust, water, an old photo, blur and degradation (SRS 1.7 EXT-09).

Each photo gets a confidence between 0 and 1 for six conditions:

    rain       rain streaks in the scene
    dust       dusty or hazy air, or dust specks on the lens
    water      water drops on the lens
    old        an old, faded or yellowed photo (a print or scan)
    blurry     out of focus or moved
    degraded   noise, heavy compression, low resolution or banding

Two steps, both deterministic and computed on this machine only (no photo leaves the
process):

1. **Cues.** ``condition_cues`` measures 28 named image properties with OpenCV and NumPy:
   sharpness, spectral detail, noise, JPEG blockiness, the dark channel (haze), colour
   cast, fading, vignetting, and the shapes found by morphology and blob detection
   (streaks, drops, specks, scratches). Every cue is explained in ``CUE_DESCRIPTIONS``.
2. **Confidence.** One logistic regression per condition maps the standardized cues to
   a confidence. The weights are plain numbers in a JSON file (no pickle). The packaged
   file ``conditions_model.json`` was fitted by ``rr conditions fit`` on controlled
   synthetic conditions added to clear photos (``research/condition_synth.py``); its
   ``provenance`` says on what. A confidence assumes the condition is as likely as not
   beforehand: it ranks photos and is not a real-world frequency.

The conditions are reported beside the decision and never change it: Continue, Unsure
and Retake come from the frozen model alone (docs/DECISIONS.md, D-35).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .features.handcrafted import luma

RAIN = "rain"
DUST = "dust"
WATER = "water"
OLD = "old"
BLURRY = "blurry"
DEGRADED = "degraded"
CONDITIONS: tuple[str, ...] = (RAIN, DUST, WATER, OLD, BLURRY, DEGRADED)

CONDITION_LABELS: dict[str, str] = {
    RAIN: "Rain",
    DUST: "Dust or haze",
    WATER: "Water on the lens",
    OLD: "Old or faded photo",
    BLURRY: "Blurry",
    DEGRADED: "Degraded (noise, compression or low resolution)",
}

WORK_LONG_EDGE = 512  # most cues are measured at this size, so they do not depend on the camera
DETAIL_LONG_EDGE = 1024  # noise is measured at this size (or smaller, never enlarged)
BLOCK_CROP = 1024  # JPEG blockiness is measured on a native-resolution crop of this size
GRID = 8  # patches per side for the local sharpness cues

CUE_DESCRIPTIONS: dict[str, str] = {
    "sharpness": "log(1 + variance of the 3x3 Laplacian), whole frame",
    "edge_strength": "log(1 + mean Sobel gradient magnitude)",
    "sharp_region": "90th percentile over an 8x8 grid of log(1 + patch Laplacian variance)",
    "high_frequency": "log10 share of spectral energy above 0.25 cycles per pixel",
    "noise": "log(1 + noise standard deviation), Immerkaer's estimator at up to 1024 px",
    "blockiness": "log ratio of pixel steps on the JPEG 8x8 grid to steps elsewhere, native resolution",
    "resolution": "log2(long edge / 512) of the photo as received, at most 1 (1024 px and more count alike)",
    "gray_levels": "share of the 256 gray levels in use",
    "dark_channel": "mean dark channel (15x15 minimum of min(R, G, B)): haze lifts it",
    "contrast": "standard deviation of the gray image / 255",
    "dynamic_range": "(1st to 99th percentile of gray) / 255",
    "black_point": "1st percentile of gray / 255: fading lifts it",
    "saturation": "mean HSV saturation",
    "warmth": "(mean red - mean blue) / 255",
    "channel_correlation": "mean correlation between the R, G and B channels: near 1 when monochrome or sepia",
    "sepia_share": "share of pixels with a brown-yellow hue, moderate saturation and some light",
    "luminance": "mean gray / 255",
    "vignetting": "log(brightest of the four corners / centre): negative only when every corner is darker",
    "streak_share": "area share of thin bright elongated shapes (white top-hat)",
    "streak_alignment": "share of those shapes within 15 degrees of their main direction",
    "streak_count": "log(1 + number of thin bright elongated shapes)",
    "streak_coherence": "orientation coherence of the top-hat image (structure tensor)",
    "drop_count": "log(1 + circles of drop size found by the Hough transform)",
    "blurred_discs": "log(1 + those circles whose inside is much softer than the ring around them)",
    "sharpness_spread": "standard deviation over an 8x8 grid of log(1 + patch Laplacian variance)",
    "highlight_dots": "log(1 + small round spots much brighter than their surroundings)",
    "speck_count": "log(1 + small dark specks in smooth areas, per smooth area)",
    "scratch_count": "log(1 + long thin light or dark lines)",
}
CUE_NAMES: tuple[str, ...] = tuple(CUE_DESCRIPTIONS)

DEFAULT_MODEL_PATH = "conditions_model.json"  # inside the package


# Cue extraction
def _resize_long(image: np.ndarray, long_edge: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = long_edge / max(h, w)
    if scale >= 1.0:
        return image
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _patch_log_lapvar(gray: np.ndarray) -> np.ndarray:
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    h, w = gray.shape
    values = []
    for i in range(GRID):
        for j in range(GRID):
            patch = lap[i * h // GRID : (i + 1) * h // GRID, j * w // GRID : (j + 1) * w // GRID]
            if patch.size:
                values.append(math.log1p(float(patch.astype(np.float64).var())))
    return np.asarray(values)


def _high_frequency(gray: np.ndarray) -> float:
    g = gray.astype(np.float64)
    g = g - g.mean()
    h, w = g.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    power = np.abs(np.fft.rfft2(g * window)) ** 2
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    radius = np.sqrt(fx * fx + fy * fy)
    total = power[radius > 0.02].sum()
    high = power[radius > 0.25].sum()
    return float(np.log10(high / total + 1e-6)) if total > 0 else -6.0


def _noise_sigma(gray: np.ndarray) -> float:
    """Immerkaer (1996): sigma = sqrt(pi / 2) / (6 (W - 2) (H - 2)) * sum |I * N|."""
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    response = cv2.filter2D(gray, cv2.CV_32F, kernel)[1:-1, 1:-1]
    return float(
        math.sqrt(math.pi / 2.0) * np.abs(response).astype(np.float64).sum() / (6.0 * (w - 2) * (h - 2))
    )


def _blockiness(gray_native: np.ndarray) -> float:
    h, w = gray_native.shape
    ch, cw = min(h, BLOCK_CROP), min(w, BLOCK_CROP)
    y0 = ((h - ch) // 2) // 8 * 8
    x0 = ((w - cw) // 2) // 8 * 8
    crop = gray_native[y0 : y0 + ch, x0 : x0 + cw].astype(np.float64)
    ratios = []
    for axis in (0, 1):
        steps = np.abs(np.diff(crop, axis=axis))
        n = steps.shape[axis]
        if n < 16:
            continue
        index = np.arange(n)
        on_grid = (index % 8) == 7  # the step between pixel 8k+7 and 8k+8
        a = steps.take(np.nonzero(on_grid)[0], axis=axis).mean()
        b = steps.take(np.nonzero(~on_grid)[0], axis=axis).mean()
        ratios.append((a + 1e-3) / (b + 1e-3))
    return float(np.log(np.mean(ratios))) if ratios else 0.0


def _elongated_shapes(
    binary: np.ndarray, min_length: float, min_aspect: float
) -> list[tuple[float, float, float]]:
    """(length, angle in degrees 0-180, area) of connected shapes that are long and thin."""
    count, _, _stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    shapes = []
    if count <= 1:
        return shapes
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        if len(contour) < 5:
            continue
        (_, _), (a, b), angle = cv2.minAreaRect(contour)
        length, width = max(a, b), max(min(a, b), 1.0)
        if length >= min_length and length / width >= min_aspect:
            # minAreaRect's angle belongs to the side of length ``a``
            direction = angle if a >= b else angle + 90.0
            shapes.append((float(length), float(direction % 180.0), float(cv2.contourArea(contour) + length)))
    return shapes


def _alignment(shapes: Sequence[tuple[float, float, float]]) -> float:
    if not shapes:
        return 0.0
    lengths = np.array([s[0] for s in shapes])
    angles = np.radians(np.array([s[1] for s in shapes]) * 2.0)  # doubled: 0 and 180 are the same line
    main = math.atan2(float((lengths * np.sin(angles)).sum()), float((lengths * np.cos(angles)).sum())) / 2.0
    difference = np.abs(((np.degrees(angles / 2.0 - main) + 90.0) % 180.0) - 90.0)
    return float(lengths[difference <= 15.0].sum() / lengths.sum())


def _coherence(image: np.ndarray) -> float:
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 3.0)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), 3.0)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), 3.0)
    trace = jxx + jyy
    coherence = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (trace + 1e-6)
    weight = trace.sum()
    return float((coherence * trace).sum() / weight) if weight > 0 else 0.0


def _round_small(binary: np.ndarray, *, max_area: float, max_box: float) -> int:
    """Connected shapes of 2 to ``max_area`` pixels that fit in a ``max_box`` square and are not lines."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    widths, heights = stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]
    box = np.maximum(widths, heights)
    squat = np.minimum(widths, heights) * 3 >= box
    return int(np.count_nonzero((areas >= 2) & (areas <= max_area) & (box <= max(max_box, 3)) & squat))


def _blurred_discs(lap: np.ndarray, circles: Sequence[Sequence[float]]) -> int:
    """Circles whose inside has under 40% of the Laplacian variance of the ring just outside."""
    h, w = lap.shape
    count = 0
    for x, y, r in circles:
        x0, x1 = int(max(0, x - 1.6 * r)), int(min(w, x + 1.6 * r + 1))
        y0, y1 = int(max(0, y - 1.6 * r)), int(min(h, y + 1.6 * r + 1))
        if x1 - x0 < 5 or y1 - y0 < 5:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2) / max(r, 1.0)
        patch = lap[y0:y1, x0:x1]
        inner, ring = patch[d <= 0.7], patch[(d >= 1.15) & (d <= 1.6)]
        if inner.size >= 9 and ring.size >= 9 and inner.var() < 0.4 * ring.var():
            count += 1
    return count


def condition_cues(rgb: np.ndarray) -> np.ndarray:
    """The 28 cues of ``CUE_NAMES`` for one oriented RGB ``uint8`` photo at any resolution."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected an RGB uint8 image of shape (height, width, 3)")
    h0, w0 = rgb.shape[:2]
    work = _resize_long(rgb, WORK_LONG_EDGE)
    gray = luma(work)
    h, w = gray.shape
    area = float(h * w)
    cues: dict[str, float] = {}

    # sharpness and detail
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    cues["sharpness"] = math.log1p(float(lap.astype(np.float64).var()))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    cues["edge_strength"] = math.log1p(float(np.sqrt(gx * gx + gy * gy).astype(np.float64).mean()))
    patches = _patch_log_lapvar(gray)
    cues["sharp_region"] = float(np.percentile(patches, 90))
    cues["high_frequency"] = _high_frequency(gray)

    # degradation
    detail = luma(_resize_long(rgb, DETAIL_LONG_EDGE))
    cues["noise"] = math.log1p(_noise_sigma(detail))
    cues["blockiness"] = _blockiness(luma(rgb) if max(h0, w0) <= 4 * BLOCK_CROP else detail)
    cues["resolution"] = min(1.0, math.log2(max(h0, w0) / WORK_LONG_EDGE))
    histogram = np.bincount(np.clip(gray, 0, 255).astype(np.uint8).ravel(), minlength=256)
    cues["gray_levels"] = float(np.count_nonzero(histogram > 0.0005 * area) / 256.0)

    # haze, colour and fading
    channels = work.astype(np.float32) / 255.0
    darkest = channels.min(axis=2)
    dark_channel = cv2.erode(darkest, np.ones((15, 15), np.uint8))
    cues["dark_channel"] = float(dark_channel.mean())
    g01 = gray / 255.0
    cues["contrast"] = float(g01.std())
    p1, p99 = np.percentile(g01, [1, 99])
    cues["dynamic_range"] = float(p99 - p1)
    cues["black_point"] = float(p1)
    hsv = cv2.cvtColor(work, cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1].astype(np.float32) / 255.0
    val = hsv[..., 2].astype(np.float32) / 255.0
    hue = hsv[..., 0].astype(np.float32) * 2.0  # degrees
    cues["saturation"] = float(sat.mean())
    means = channels.reshape(-1, 3).mean(axis=0)
    cues["warmth"] = float(means[0] - means[2])
    sample = channels[::4, ::4].reshape(-1, 3).astype(np.float64)
    stds = sample.std(axis=0)
    if np.all(stds > 1e-6):
        corr = np.corrcoef(sample.T)
        cues["channel_correlation"] = float((corr[0, 1] + corr[0, 2] + corr[1, 2]) / 3.0)
    else:
        cues["channel_correlation"] = 1.0
    sepia = (hue >= 15) & (hue <= 50) & (sat >= 0.12) & (sat <= 0.65) & (val >= 0.15)
    cues["sepia_share"] = float(sepia.mean())
    cues["luminance"] = float(g01.mean())
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    centre = g01[r <= 0.5].mean() if np.any(r <= 0.5) else g01.mean()
    ch, cw = max(1, h // 6), max(1, w // 6)
    corners = max(
        float(g01[:ch, :cw].mean()),
        float(g01[:ch, -cw:].mean()),
        float(g01[-ch:, :cw].mean()),
        float(g01[-ch:, -cw:].mean()),
    )
    cues["vignetting"] = float(np.log((corners + 0.02) / (centre + 0.02)))

    # thin bright streaks: rain
    gray8 = np.clip(gray, 0, 255).astype(np.uint8)
    tophat = cv2.morphologyEx(gray8, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    cut = max(12.0, float(tophat.mean() + 2.5 * tophat.std()))
    bright = (tophat > cut).astype(np.uint8)
    streaks = _elongated_shapes(bright, min_length=0.025 * max(h, w), min_aspect=4.0)
    cues["streak_share"] = float(sum(s[2] for s in streaks) / area)
    cues["streak_alignment"] = _alignment(streaks)
    cues["streak_count"] = math.log1p(len(streaks))
    cues["streak_coherence"] = _coherence(tophat.astype(np.float32))

    # drops on the lens
    short = min(h, w)
    smoothed = cv2.medianBlur(gray8, 5)
    circles = cv2.HoughCircles(  # the "ALT" variant keeps only near-perfect circles: few in ordinary scenes
        smoothed,
        cv2.HOUGH_GRADIENT_ALT,
        dp=1.5,
        minDist=max(4.0, 0.03 * short),
        param1=150,
        param2=0.75,
        minRadius=max(3, int(0.015 * short)),
        maxRadius=max(4, int(0.08 * short)),
    )
    found = [] if circles is None else circles[0]
    cues["drop_count"] = math.log1p(len(found))
    cues["blurred_discs"] = math.log1p(_blurred_discs(lap, found))
    cues["sharpness_spread"] = float(patches.std())
    spot_top = cv2.morphologyEx(gray8, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    spots = ((spot_top > 45) & (gray8 > 150)).astype(np.uint8)
    cues["highlight_dots"] = math.log1p(_round_small(spots, max_area=0.0006 * area, max_box=0.03 * short))

    # specks and scratches
    blackhat = cv2.morphologyEx(
        gray8, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )
    background = cv2.medianBlur(gray8, 7).astype(np.float32)
    mean_b = cv2.blur(background, (15, 15))
    local_std = np.sqrt(np.maximum(cv2.blur(background * background, (15, 15)) - mean_b * mean_b, 0))
    smooth = local_std < 10.0
    specks = ((blackhat > 10) & smooth).astype(np.uint8)
    smooth_share = float(smooth.mean())
    count = _round_small(specks, max_area=60, max_box=12)
    cues["speck_count"] = math.log1p(count / (smooth_share + 0.05))
    lines = np.maximum(
        bright, (blackhat > max(12.0, float(blackhat.mean() + 2.5 * blackhat.std()))).astype(np.uint8)
    )
    scratches = _elongated_shapes(lines, min_length=0.15 * min(h, w), min_aspect=8.0)
    cues["scratch_count"] = math.log1p(len(scratches))

    return np.array([cues[name] for name in CUE_NAMES], dtype=np.float64)


# Confidence model
class ConditionModelError(ValueError):
    pass


@dataclass(frozen=True)
class ConditionModel:
    """Standardization plus one logistic regression per condition, read from JSON."""

    cue_names: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray  # (conditions, cues)
    intercept: np.ndarray  # (conditions,)
    thresholds: np.ndarray  # (conditions,): a confidence at or above it counts as detected
    conditions: tuple[str, ...]
    provenance: dict[str, Any]
    clip: float = 3.0  # standardized cues are limited to +-clip, so no single unusual cue can dominate

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ConditionModel):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        return hash(json.dumps(self.to_dict(), sort_keys=True))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConditionModel:
        try:
            cue_names = tuple(data["cues"])
            if cue_names != CUE_NAMES:
                raise ConditionModelError("the model was fitted on other cues than this version computes")
            n = len(cue_names)
            mean = np.asarray(data["mean"], dtype=np.float64)
            scale = np.asarray(data["scale"], dtype=np.float64)
            entries = data["conditions"]
            conditions = tuple(entries)
            if set(conditions) != set(CONDITIONS):
                raise ConditionModelError(f"the model must cover exactly {', '.join(CONDITIONS)}")
            conditions = CONDITIONS
            coef = np.asarray([entries[c]["coef"] for c in conditions], dtype=np.float64)
            intercept = np.asarray([entries[c]["intercept"] for c in conditions], dtype=np.float64)
            thresholds = np.asarray([entries[c].get("threshold", 0.5) for c in conditions], dtype=np.float64)
            clip = float(data.get("clip", 3.0))
        except (KeyError, TypeError) as exc:
            raise ConditionModelError(f"condition model is incomplete ({exc})") from None
        arrays = (mean, scale, coef, intercept, thresholds)
        if mean.shape != (n,) or scale.shape != (n,) or coef.shape != (len(conditions), n):
            raise ConditionModelError("condition model arrays have the wrong shape")
        if not all(np.all(np.isfinite(a)) for a in arrays) or np.any(scale <= 0):
            raise ConditionModelError("condition model holds a value that is not a finite number")
        if np.any((thresholds <= 0) | (thresholds >= 1)):
            raise ConditionModelError("condition thresholds must lie strictly between 0 and 1")
        if not math.isfinite(clip) or clip <= 0:
            raise ConditionModelError("clip must be a positive number")
        return cls(
            cue_names,
            mean,
            scale,
            coef,
            intercept,
            thresholds,
            conditions,
            dict(data.get("provenance", {})),
            clip,
        )

    @classmethod
    def load(cls, path: str | Path | None = None) -> ConditionModel:
        if path is None:
            text = resources.files("retake_or_read").joinpath(DEFAULT_MODEL_PATH).read_text(encoding="utf-8")
        else:
            text = Path(path).read_text(encoding="utf-8")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConditionModelError(f"condition model is not valid JSON ({exc.msg})") from None
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "retake-or-read conditions model 1",
            "cues": list(self.cue_names),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "clip": self.clip,
            "conditions": {
                name: {
                    "coef": self.coef[i].tolist(),
                    "intercept": float(self.intercept[i]),
                    "threshold": float(self.thresholds[i]),
                }
                for i, name in enumerate(self.conditions)
            },
            "provenance": self.provenance,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1) + "\n", encoding="utf-8")

    def standardize(self, cues: np.ndarray) -> np.ndarray:
        return np.clip((np.asarray(cues, dtype=np.float64) - self.mean) / self.scale, -self.clip, self.clip)

    def confidences(self, cues: np.ndarray) -> np.ndarray:
        """Confidence per condition (order of ``CONDITIONS``) for one cue vector or a matrix."""
        z = self.standardize(cues)
        logits = np.clip(z @ self.coef.T + self.intercept, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def contributions(self, cues: np.ndarray) -> dict[str, list[tuple[str, float]]]:
        """Per condition, the cues sorted by how much they push the confidence (coef x z)."""
        z = self.standardize(np.asarray(cues, dtype=np.float64).reshape(-1))
        out = {}
        for i, name in enumerate(self.conditions):
            parts = sorted(zip(self.cue_names, self.coef[i] * z, strict=True), key=lambda p: -abs(p[1]))
            out[name] = [(cue, float(value)) for cue, value in parts]
        return out


# Results
@dataclass(frozen=True)
class ConditionResult:
    name: str
    confidence: float
    detected: bool

    @property
    def label(self) -> str:
        return CONDITION_LABELS[self.name]


@dataclass(frozen=True)
class ConditionReport:
    results: tuple[ConditionResult, ...]

    def __getitem__(self, name: str) -> ConditionResult:
        for result in self.results:
            if result.name == name:
                return result
        raise KeyError(name)

    @property
    def detected(self) -> tuple[str, ...]:
        """Detected conditions, most confident first."""
        found = [r for r in self.results if r.detected]
        return tuple(r.name for r in sorted(found, key=lambda r: -r.confidence))

    def to_response(self) -> dict[str, Any]:
        return {
            "conditions": {
                r.name: {"confidence": r.confidence, "detected": r.detected} for r in self.results
            },
            "detected_conditions": list(self.detected),
        }


class ConditionAnalyzer:
    """Cues plus confidences. Cheap to build; the model is read once."""

    def __init__(self, model: ConditionModel | None = None) -> None:
        self.model = model or ConditionModel.load()

    @classmethod
    def from_path(cls, path: str | Path | None) -> ConditionAnalyzer:
        return cls(ConditionModel.load(path))

    def analyze_cues(self, cues: np.ndarray) -> ConditionReport:
        confidences = self.model.confidences(cues).reshape(-1)
        if confidences.shape[0] != len(CONDITIONS) or not np.all(np.isfinite(confidences)):
            raise ConditionModelError("condition confidences could not be computed")
        return ConditionReport(
            tuple(
                ConditionResult(name, float(value), bool(value >= self.model.thresholds[i]))
                for i, (name, value) in enumerate(zip(self.model.conditions, confidences, strict=True))
            )
        )

    def analyze(self, rgb: np.ndarray) -> ConditionReport:
        return self.analyze_cues(condition_cues(rgb))
