"""The five handcrafted image-quality features (SRS MR-01, SDD 3.3).

All five are computed on the resized full frame. Grayscale stays in float32 on the
0-255 scale so that training and runtime see identical values.

Note on the Laplacian: the SDD fixes OpenCV ``ksize=3``. For that aperture OpenCV uses
the kernel ``[[2, 0, 2], [0, -8, 0], [2, 0, 2]]``, not the 4-neighbour kernel
``[[0, 1, 0], [1, -4, 1], [0, 1, 0]]`` (that is ``ksize=1``). A test pins this so that a
port to another library reproduces the same numbers.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..constants import DARK_PIXEL_CUTOFF, HANDCRAFTED_FEATURES, LUMA_WEIGHTS

_BORDER = cv2.BORDER_REFLECT_101
N_FEATURES = len(HANDCRAFTED_FEATURES)


def luma(rgb: np.ndarray) -> np.ndarray:
    """Y = 0.299 R + 0.587 G + 0.114 B as float32 on the 0-255 scale."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected an RGB array of shape (height, width, 3)")
    channels = rgb.astype(np.float32)
    weights = np.asarray(LUMA_WEIGHTS, dtype=np.float32)
    return np.ascontiguousarray(channels @ weights)


def laplacian(gray: np.ndarray) -> np.ndarray:
    """3 x 3 Laplacian response with the SDD's fixed OpenCV settings."""
    return cv2.Laplacian(gray, cv2.CV_32F, ksize=3, scale=1, delta=0, borderType=_BORDER)


def gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    """sqrt(Gx^2 + Gy^2) from 3 x 3 Sobel kernels with the SDD's fixed OpenCV settings."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=1, delta=0, borderType=_BORDER)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=1, delta=0, borderType=_BORDER)
    return np.sqrt(gx * gx + gy * gy)


def handcrafted_features(
    rgb: np.ndarray,
    *,
    dark_pixel_cutoff: float = DARK_PIXEL_CUTOFF,
    log1p_sharpness: bool = False,
) -> np.ndarray:
    """Return the five features in the order of ``constants.HANDCRAFTED_FEATURES``.

    ``log1p_sharpness`` applies ``log(1 + x)`` to the Laplacian variance and the gradient
    strength. It is off by default because the SDD defines the raw values; it exists so the
    transform can be compared on tuning data (docs/DECISIONS.md, D-12).
    """
    gray = luma(rgb)
    gray64 = gray.astype(np.float64)
    luminance = float(gray64.mean() / 255.0)
    dark_fraction = float(np.count_nonzero(gray < np.float32(dark_pixel_cutoff)) / gray.size)
    contrast = float(gray64.std() / 255.0)
    laplacian_variance = float(laplacian(gray).astype(np.float64).var())
    gradient_strength = float(gradient_magnitude(gray).astype(np.float64).mean())
    if log1p_sharpness:
        laplacian_variance = float(np.log1p(laplacian_variance))
        gradient_strength = float(np.log1p(gradient_strength))
    return np.array(
        [luminance, dark_fraction, contrast, laplacian_variance, gradient_strength], dtype=np.float64
    )
