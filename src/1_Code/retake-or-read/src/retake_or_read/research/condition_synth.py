"""Controlled synthetic image conditions for fitting and testing the condition model (EXT-09).

Like ``augment.py`` for the six flaws, each function takes a clear RGB ``uint8`` photo and
a severity between 0 (unchanged) and 1 (strongest) and returns a new photo; the random
choices come from the generator passed in, so a copy's condition and strength are known
exactly. These copies are the labels the condition model is fitted on (``rr conditions
fit``); real photos with human labels are what it is validated on (``rr conditions
evaluate``).

    rain       bright, thin, slanted streaks over a dimmer, hazier scene
    water      round drops on the lens: each shows the scene blurred and upside down,
               with a darker rim and a highlight
    dust       dusty air (a brownish veil) and/or out-of-focus specks on the lens
    old        sepia or warm monochrome, faded blacks, yellowing, vignetting, grain,
               scratches and a little softness
    blurry     out of focus (Gaussian) or moved (motion blur)
    degraded   sensor noise, heavy JPEG compression, low resolution or banding (one to three)

``clean_variant`` makes the negatives harder: ordinary changes of exposure, contrast,
colour and mild compression that are none of the six conditions.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from ..conditions import BLURRY, DEGRADED, DUST, OLD, RAIN, WATER
from .augment import motion_blur

Generator = Callable[[np.ndarray, float, np.random.Generator], np.ndarray]


def _check(image: np.ndarray, severity: float) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected an RGB uint8 image")
    if not 0.0 <= severity <= 1.0:
        raise ValueError("severity must be between 0 and 1")


def _scale(image: np.ndarray) -> float:
    return max(image.shape[:2]) / 512.0


def add_rain(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    _check(image, severity)
    if severity == 0.0:
        return image.copy()
    h, w = image.shape[:2]
    s = _scale(image)
    layer = np.zeros((h, w), np.float32)
    count = int((120 + 1400 * severity) * (h * w) / 512.0**2 * rng.uniform(0.7, 1.3))
    main = np.radians(rng.normal(0.0, 14.0))  # from vertical
    for _ in range(count):
        angle = main + np.radians(rng.normal(0.0, 2.5))
        length = rng.uniform(0.03, 0.11) * h * (0.6 + 0.4 * severity)
        x, y = rng.uniform(0, w), rng.uniform(-0.1 * h, h)
        dx, dy = np.sin(angle) * length, np.cos(angle) * length
        thickness = max(1, round(rng.choice([1, 1, 1, 2]) * s))
        cv2.line(
            layer,
            (int(x), int(y)),
            (int(x + dx), int(y + dy)),
            float(rng.uniform(0.35, 1.0)),
            thickness,
            cv2.LINE_AA,
        )
    layer = cv2.GaussianBlur(layer, (0, 0), 0.6 * s)
    base = image.astype(np.float32) / 255.0
    dim = 1.0 - 0.22 * severity
    veil = 0.16 * severity
    base = base * dim + veil * np.array([0.78, 0.8, 0.82], np.float32)
    strength = 0.35 + 0.5 * severity
    out = 1.0 - (1.0 - base) * (1.0 - np.clip(layer * strength, 0, 1)[..., None] * 0.9)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def add_water_drops(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    _check(image, severity)
    if severity == 0.0:
        return image.copy()
    h, w = image.shape[:2]
    short = min(h, w)
    count = round(3 + 38 * severity * rng.uniform(0.6, 1.3))
    radii = rng.uniform(0.018, 0.075, size=count) * short * rng.uniform(0.8, 1.2)
    blurred = cv2.GaussianBlur(image, (0, 0), max(1.5, 0.012 * short))
    map_x, map_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mask = np.zeros((h, w), np.float32)
    rim = np.zeros((h, w), np.float32)
    shine = np.zeros((h, w), np.float32)
    for radius in radii:
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        ry = radius * rng.uniform(0.8, 1.15)
        x0, x1 = int(max(0, cx - radius - 2)), int(min(w, cx + radius + 3))
        y0, y1 = int(max(0, cy - ry - 2)), int(min(h, cy + ry + 3))
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        u, v = (xx - cx) / radius, (yy - cy) / ry
        d = np.sqrt(u * u + v * v)
        inside = d <= 1.0
        k = rng.uniform(1.5, 3.0)  # a drop is a small lens: the scene inside is inverted and wider
        map_x[y0:y1, x0:x1] = np.where(inside, np.clip(cx - (xx - cx) * k, 0, w - 1), map_x[y0:y1, x0:x1])
        map_y[y0:y1, x0:x1] = np.where(inside, np.clip(cy - (yy - cy) * k, 0, h - 1), map_y[y0:y1, x0:x1])
        mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], np.clip((1.0 - d) * 8.0, 0, 1))
        rim[y0:y1, x0:x1] = np.maximum(rim[y0:y1, x0:x1], np.clip(1.0 - np.abs(d - 0.9) * 8.0, 0, 1))
        hx, hy = (xx - (cx - 0.35 * radius)) / (0.22 * radius), (yy - (cy - 0.4 * ry)) / (0.15 * ry)
        shine[y0:y1, x0:x1] = np.maximum(shine[y0:y1, x0:x1], np.clip(1.0 - (hx * hx + hy * hy), 0, 1))
    inverted = cv2.remap(blurred, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    out = image.astype(np.float32)
    m = cv2.GaussianBlur(mask, (0, 0), 1.0)[..., None]
    out = out * (1 - m) + inverted.astype(np.float32) * m
    out *= 1.0 - 0.45 * cv2.GaussianBlur(rim, (0, 0), 0.8)[..., None]
    out += (255.0 - out) * 0.85 * cv2.GaussianBlur(shine, (0, 0), 0.8)[..., None]
    if severity > 0.6:  # a wet lens softens the whole picture a little
        out = out * 0.8 + cv2.GaussianBlur(out, (0, 0), 0.006 * short) * 0.2
    return np.clip(out, 0, 255).astype(np.uint8)


def add_dust(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    _check(image, severity)
    if severity == 0.0:
        return image.copy()
    h, w = image.shape[:2]
    s = _scale(image)
    mode = rng.choice(["haze", "specks", "both"], p=[0.45, 0.2, 0.35])
    out = image.astype(np.float32)
    if mode in ("haze", "both"):
        airlight = np.array([200, 178, 140], np.float32) + rng.normal(0, 12, 3).astype(np.float32)
        depth = np.linspace(0.85, 1.15, h, dtype=np.float32)[
            :, None, None
        ]  # thicker towards the top or bottom
        if rng.random() < 0.5:
            depth = depth[::-1]
        veil = np.clip((0.25 + 0.5 * severity) * depth, 0, 0.9)
        out = out * (1 - veil) + airlight * veil
    if mode in ("specks", "both"):
        layer = np.zeros((h, w), np.float32)
        count = int((40 + 500 * severity) * (h * w) / 512.0**2)
        for _ in range(count):
            radius = max(1, round(rng.uniform(1.0, 4.5) * s))
            cv2.circle(
                layer,
                (int(rng.uniform(0, w)), int(rng.uniform(0, h))),
                radius,
                float(rng.uniform(0.15, 0.55)),
                -1,
                cv2.LINE_AA,
            )
        for _ in range(int(8 + 30 * severity)):  # out-of-focus dust: larger soft discs
            cv2.circle(
                layer,
                (int(rng.uniform(0, w)), int(rng.uniform(0, h))),
                max(2, int(rng.uniform(5, 14) * s)),
                float(rng.uniform(0.08, 0.2)),
                -1,
                cv2.LINE_AA,
            )
        layer = cv2.GaussianBlur(layer, (0, 0), 0.8 * s)[..., None]
        out = out * (1 - layer) + 55.0 * layer
    return np.clip(out, 0, 255).astype(np.uint8)


def age_photo(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    _check(image, severity)
    if severity == 0.0:
        return image.copy()
    h, w = image.shape[:2]
    s = _scale(image)
    x = image.astype(np.float32) / 255.0
    if rng.random() < 0.7:  # sepia
        matrix = np.array([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]], np.float32)
        toned = np.clip(x @ matrix.T, 0, 1)
    else:  # warm monochrome
        gray = (x @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
        toned = gray * np.array([1.0, 0.95, 0.82], np.float32)
    mix = 0.45 + 0.55 * severity
    x = x * (1 - mix) + toned * mix
    fade = 0.15 + 0.35 * severity  # lifted blacks, lowered whites, yellowed paper
    paper = np.array([0.93, 0.86, 0.68], np.float32)
    x = x * (1 - fade) + paper * fade * 0.55 + fade * 0.08
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    x *= (1.0 - (0.15 + 0.35 * severity) * np.clip(r2 / 2.0, 0, 1))[..., None]
    x = cv2.GaussianBlur(x, (0, 0), (0.5 + 0.9 * severity) * s)
    grain = rng.normal(0, (0.015 + 0.035 * severity), (h, w)).astype(np.float32)
    x += cv2.GaussianBlur(grain, (0, 0), 0.7 * s)[..., None]
    scratches = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(1, 3 + int(12 * severity)))):
        x0 = rng.uniform(0, w)
        slope = rng.normal(0, 0.08)
        y0, y1 = rng.uniform(0, 0.4 * h), rng.uniform(0.55 * h, h)
        cv2.line(
            scratches,
            (int(x0), int(y0)),
            (int(x0 + slope * (y1 - y0)), int(y1)),
            float(rng.uniform(0.3, 0.8)),
            1,
            cv2.LINE_AA,
        )
    sign = 1.0 if rng.random() < 0.75 else -1.0  # mostly light scratches, some dark
    x += sign * scratches[..., None] * 0.6
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def make_blurry(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    _check(image, severity)
    if severity == 0.0:
        return image.copy()
    if rng.random() < 0.5:
        sigma = (0.8 + 5.5 * severity) * _scale(image)
        return cv2.GaussianBlur(image, (0, 0), sigma)
    return motion_blur(image, min(1.0, 0.25 + 0.75 * severity), rng)


def _jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    ok, encoded = cv2.imencode(
        ".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def degrade(image: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    _check(image, severity)
    if severity == 0.0:
        return image.copy()
    ops = list(rng.permutation(["noise", "jpeg", "lowres", "banding"]))[: int(rng.integers(1, 4))]
    out = image
    if "lowres" in ops:  # a low-resolution capture: the photo really is small
        factor = 1.0 / (1.6 + 4.5 * severity)
        h, w = out.shape[:2]
        size = (max(64, int(w * factor)), max(64, int(h * factor)))
        out = cv2.resize(out, size, interpolation=cv2.INTER_AREA)
        if rng.random() < 0.4:  # sometimes enlarged again afterwards
            out = cv2.resize(
                out, (w, h), interpolation=cv2.INTER_NEAREST if rng.random() < 0.5 else cv2.INTER_LINEAR
            )
    if "banding" in ops:
        levels = round(48 - 40 * severity)
        step = 256.0 / max(levels, 2)
        out = (np.floor(out.astype(np.float32) / step) * step + step / 2).clip(0, 255).astype(np.uint8)
    if "noise" in ops:
        sigma = 5.0 + 28.0 * severity
        noise = rng.normal(0, sigma, out.shape[:2] + ((3,) if rng.random() < 0.5 else (1,))).astype(
            np.float32
        )
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if "jpeg" in ops or not ops:
        out = _jpeg(out, round(40 - 35 * severity))
    return out


GENERATORS: dict[str, Generator] = {
    RAIN: add_rain,
    DUST: add_dust,
    WATER: add_water_drops,
    OLD: age_photo,
    BLURRY: make_blurry,
    DEGRADED: degrade,
}


def _textured_surface(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Replace part of the frame with a rough grey-brown surface: noise at several scales plus grit."""
    h, w = x.shape[:2]
    texture = np.zeros((h, w), np.float32)
    for size, weight in ((4, 0.5), (16, 0.3), (64, 0.2)):
        small = rng.normal(0, 1, (max(2, h // size), max(2, w // size))).astype(np.float32)
        texture += weight * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    grit = (rng.random((h, w)) < rng.uniform(0.01, 0.05)).astype(np.float32)
    texture = 0.45 + 0.08 * texture + 0.35 * cv2.GaussianBlur(grit, (0, 0), 0.6)
    tone = np.array([1.0, 0.97, 0.9], np.float32) * rng.uniform(0.7, 1.2)
    surface = np.clip(texture[..., None] * tone, 0, 1)
    edge = rng.uniform(0.0, 0.6)  # the surface fills the frame below this height
    mask = (np.linspace(0, 1, h, dtype=np.float32) >= edge)[:, None, None].astype(np.float32)
    mask = cv2.GaussianBlur(mask[..., 0], (0, 0), 0.02 * h)[..., None]
    return x * (1 - mask) + surface * mask


def clean_variant(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """An ordinary photo: exposure, contrast, colour and light changes and mild compression only.

    The harder variants are scenes that share one cue with a condition but are none of them:
    warm light (street lamps, sunset) against an old photo's colour, night against haze and
    blur, muted colour against fading, and a few long thin lines (wires, poles, railings)
    against rain streaks.
    """
    h, w = image.shape[:2]
    x = image.astype(np.float32) / 255.0
    gamma = float(np.exp(rng.normal(0.0, 0.35)))  # darker and brighter scenes
    x = x**gamma * rng.uniform(0.55, 1.1)
    x = (x - x.mean()) * rng.uniform(0.85, 1.2) + x.mean()
    x *= np.exp(rng.normal(0, 0.05, 3)).astype(np.float32)  # white balance
    x = np.clip(x, 0.0, 1.0)
    if rng.random() < 0.25:  # warm light: sodium street lamps, tungsten, sunset
        x = np.clip(
            x
            * np.array(
                [1.0 + rng.uniform(0.1, 0.4), 1.0 + rng.uniform(-0.05, 0.1), 1.0 - rng.uniform(0.25, 0.6)],
                np.float32,
            ),
            0.0,
            1.0,
        )
    if rng.random() < 0.15:  # night: deep shadows with a few bright lights
        x = x ** rng.uniform(1.8, 2.8) * rng.uniform(0.5, 0.9)
        for _ in range(int(rng.integers(1, 6))):
            cv2.circle(
                x,
                (int(rng.uniform(0, w)), int(rng.uniform(0, h))),
                int(rng.uniform(2, 0.02 * max(h, w) + 3)),
                (1.0, float(rng.uniform(0.7, 1.0)), float(rng.uniform(0.4, 1.0))),
                -1,
                cv2.LINE_AA,
            )
    if rng.random() < 0.2:  # muted colour, sometimes under cool fluorescent light
        gray = (x @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
        mix = rng.uniform(0.3, 0.9)
        x = x * (1 - mix) + gray * mix
        if rng.random() < 0.5:
            x *= np.array([0.95, 1.03, 1.02 + rng.uniform(0, 0.1)], np.float32)
    if rng.random() < 0.15:  # textured ground: gravel, concrete, sand
        x = _textured_surface(x, rng)
    if rng.random() < 0.2:  # a few long thin lines: wires, poles, railings
        for _ in range(int(rng.integers(1, 7))):
            p0 = (int(rng.uniform(-0.2, 1.2) * w), int(rng.uniform(0, 0.6) * h))
            p1 = (int(rng.uniform(-0.2, 1.2) * w), int(rng.uniform(0.0, 1.0) * h))
            shade = float(rng.choice([0.05, 0.15, 0.85]))
            cv2.line(x, p0, p1, (shade, shade, shade), int(rng.integers(1, 3)), cv2.LINE_AA)
    out = np.clip(x * 255.0, 0, 255).astype(np.uint8)
    if rng.random() < 0.7:
        out = _jpeg(out, int(rng.integers(80, 97)))
    return out
