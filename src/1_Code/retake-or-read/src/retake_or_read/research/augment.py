"""Controlled synthetic flaws on real photos (SRS 1.6 DR-09; evaluation plan 1.2 section 13).

Each function takes an RGB ``uint8`` photo and a severity between 0 (unchanged) and 1
(strongest) and returns a new photo of the same size. The settings are explicit, so a
copy's flaw and its strength are known exactly. Two uses, both outside tuning and testing:

* augmentation (``rr cv --augment``): clear real photos of the training folds get one copy
  per flaw at a severity drawn from [0.5, 1]; the copy is a positive for that flaw only;
* the stress test (``rr stress``): clear tuning photos at severities 0, 0.1, ..., 1, to
  check that each score rises with its flaw and to find where the advice changes.

Unrecognizability is never given to a synthetic copy: how strong a flaw must be before a
sighted person can no longer recognise the object is exactly what the human labels say,
and a simulation cannot.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from ..constants import BLUR, DARKNESS, FRAMING, OBSTRUCTION, OVEREXPOSURE, ROTATION

Degrade = Callable[[np.ndarray, float, np.random.Generator], np.ndarray]


def _check(image: np.ndarray, severity: float) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected an RGB uint8 image")
    if not 0.0 <= severity <= 1.0:
        raise ValueError("severity must be between 0 and 1")


def motion_blur(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    """A straight motion-blur kernel; its length grows to 6% of the long edge at severity 1."""
    _check(image, severity)
    length = round(severity * 0.06 * max(image.shape[:2]))
    if length < 2:
        return image.copy()
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0
    angle = float(rng.uniform(0, 180))
    rotation = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rotation, (length, length))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT)


def darken(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    """Less light: a gamma curve and a gain, about 1/7 of the brightness at severity 1."""
    _check(image, severity)
    x = np.arange(256, dtype=np.float32) / 255.0
    table = 255.0 * (x ** (1.0 + 1.5 * severity)) * (1.0 - 0.85 * severity)
    return cv2.LUT(image, np.clip(table, 0, 255).astype(np.uint8))


def overexpose(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    """Too much light: values pushed towards white, highlights clip."""
    _check(image, severity)
    x = np.arange(256, dtype=np.float32)
    table = x + severity * (255.0 - x) * 0.9 + 60.0 * severity
    return cv2.LUT(image, np.clip(table, 0, 255).astype(np.uint8))


def rotate(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    """Tilt by up to 90 degrees about the centre, the frame size kept, edges replicated."""
    _check(image, severity)
    if severity == 0.0:
        return image.copy()
    h, w = image.shape[:2]
    angle = 90.0 * severity * float(rng.choice([-1.0, 1.0]))
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)


def shift_out(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    """Poor framing: the scene slides out of the frame by up to half its width or height."""
    _check(image, severity)
    h, w = image.shape[:2]
    dx = round(severity * 0.5 * w) * int(rng.choice([-1, 1]))
    dy = round(severity * 0.5 * h * rng.uniform(0, 1)) * int(rng.choice([-1, 1]))
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)


def occlude(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    """A soft, skin-toned shape from a lower corner, covering up to about 45% of the frame."""
    _check(image, severity)
    if severity == 0.0:
        return image.copy()
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    corner_x = int(w * rng.uniform(0.0, 0.25)) if rng.random() < 0.5 else int(w * rng.uniform(0.75, 1.0))
    axes = (max(1, int(w * 0.55 * severity)), max(1, int(h * 0.75 * severity)))
    cv2.ellipse(mask, (corner_x, h), axes, float(rng.uniform(-30, 30)), 0, 360, 255, -1)
    soft = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(1.0, 0.02 * w)).astype(np.float32)[..., None] / 255.0
    tone = np.array(rng.choice([[205, 160, 130], [150, 105, 80], [95, 65, 50]]), np.float32)
    return np.clip(image * (1 - soft) + tone * soft, 0, 255).astype(np.uint8)


DEGRADATIONS: dict[str, Degrade] = {
    BLUR: motion_blur,
    DARKNESS: darken,
    OVEREXPOSURE: overexpose,
    OBSTRUCTION: occlude,
    FRAMING: shift_out,
    ROTATION: rotate,
}
SEVERITIES = tuple(round(0.1 * i, 1) for i in range(11))
AUGMENT_RANGE = (0.5, 1.0)


def augmented_copies(image: np.ndarray, rng: np.random.Generator) -> list[tuple[str, float, np.ndarray]]:
    """One copy per flaw at a random severity in ``AUGMENT_RANGE``."""
    out = []
    for flaw, degrade in DEGRADATIONS.items():
        severity = float(rng.uniform(*AUGMENT_RANGE))
        out.append((flaw, severity, degrade(image, severity, rng)))
    return out
