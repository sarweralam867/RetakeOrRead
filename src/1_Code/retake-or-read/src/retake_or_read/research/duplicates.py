"""Finding duplicate photos and re-encoded versions of the same photo (SRS DR-04).

The SRS requires that "duplicates and JPEG versions of each photo" stay in one split but
does not say how they are recognised. This module defines it (docs/DECISIONS.md, D-08):

* exact duplicate: identical file bytes (SHA-256);
* same photo, re-encoded or resized: the root-mean-square difference between the two
  16 x 16 grayscale thumbnails is at most ``rms_max`` grey levels and at most
  ``relative_max`` times the texture of the flatter photo, and the aspect ratios match.
  Every pair of photos is compared, so no pair is missed by a hashing shortcut.

Re-encoding a photo, even at JPEG quality 25 or at a third of its size, moves its
thumbnail by about one grey level, while different photos are typically tens of levels
apart. The relative limit matters for low-contrast photos: two different dim frames can be
only a few grey levels apart, so the closer a photo is to uniform, the closer a match must
be. Photos below ``min_texture`` (black frames, a covered lens) are grouped only when
their bytes are identical. Otherwise every dark frame would land in one "duplicate" group
and bias the split.

These limits were set on synthetic re-encodes, not on VizWiz. Review the pairs file after
the first manifest build and adjust them if needed.

Every confirmed pair is written to ``duplicate_pairs.csv`` so the audit can look at them.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..imaging import to_rgb

THUMB_SIDE = 16
_ROTATED_ORIENTATIONS = (5, 6, 7, 8)


@dataclass
class Fingerprint:
    readable: bool
    error: str = ""
    file_sha256: str = ""
    file_bytes: int = 0
    width: int = 0  # as stored
    height: int = 0
    exif_orientation: int = 1
    format: str = ""
    mode: str = ""
    texture: float = 0.0  # standard deviation of the thumbnail, 0-255 scale
    thumb: np.ndarray | None = None  # (16, 16) float32, oriented

    @property
    def oriented_size(self) -> tuple[int, int]:
        if self.exif_orientation in _ROTATED_ORIENTATIONS:
            return self.height, self.width
        return self.width, self.height


def fingerprint_bytes(data: bytes) -> Fingerprint:
    fp = Fingerprint(readable=False, file_sha256=hashlib.sha256(data).hexdigest(), file_bytes=len(data))
    try:
        img = Image.open(io.BytesIO(data))
        fp.format = img.format or ""
        fp.width, fp.height = img.size
        fp.mode = img.mode
        try:
            fp.exif_orientation = int(img.getexif().get(0x0112, 1) or 1)
        except Exception:
            fp.exif_orientation = 1
        if fp.exif_orientation not in range(1, 9):
            fp.exif_orientation = 1
        img.draft("L", (8 * THUMB_SIDE, 8 * THUMB_SIDE))  # fast reduced-size JPEG decode
        img.load()
        with contextlib.suppress(ValueError, TypeError, KeyError, AttributeError, SyntaxError):
            img = ImageOps.exif_transpose(img)
        gray = np.asarray(to_rgb(img).convert("L"), dtype=np.float32)
        thumb = cv2.resize(gray, (THUMB_SIDE, THUMB_SIDE), interpolation=cv2.INTER_AREA)
        fp.thumb = thumb
        fp.texture = float(thumb.astype(np.float64).std())
        fp.readable = True
    except MemoryError:
        raise
    except Exception as exc:
        fp.error = f"{type(exc).__name__}: {exc}"[:200]
    return fp


def fingerprint_file(path: str | Path) -> Fingerprint:
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        return Fingerprint(readable=False, error=f"{type(exc).__name__}: {exc.strerror or exc}"[:200])
    return fingerprint_bytes(data)


class _UnionFind:
    """Components whose root is always their smallest index."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        root = i
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[i] != root:
            self.parent[i], i = root, self.parent[i]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra < rb:
            self.parent[rb] = ra
        elif rb < ra:
            self.parent[ra] = rb


def _close_pairs(
    vectors: np.ndarray, max_squared_distance: float, chunk: int = 1024
) -> list[tuple[int, int, float]]:
    """All pairs (i < j) whose squared Euclidean distance is within the limit, checked exactly."""
    n = vectors.shape[0]
    norms = np.einsum("ij,ij->i", vectors, vectors)
    slack = 1e-4 * float(norms.max(initial=1.0)) + 1.0  # float32 rounding of the dot-product shortcut
    pairs: list[tuple[int, int, float]] = []
    for start in range(0, n, chunk):
        block = vectors[start : start + chunk]
        approx = norms[start : start + chunk, None] + norms[None, :] - 2.0 * (block @ vectors.T)
        rows, cols = np.nonzero(approx <= max_squared_distance + slack)
        for r, c in zip(rows.tolist(), cols.tolist(), strict=True):
            i = start + r
            if c <= i:
                continue
            difference = vectors[i].astype(np.float64) - vectors[c].astype(np.float64)
            exact = float(difference @ difference)
            if exact <= max_squared_distance:
                pairs.append((i, c, exact))
    return pairs


def group_duplicates(
    image_ids: list[str],
    fingerprints: list[Fingerprint],
    *,
    rms_max: float = 4.0,
    relative_max: float = 0.2,
    min_texture: float = 3.0,
    aspect_tolerance: float = 0.03,
) -> tuple[list[str], list[dict]]:
    """Return one group id per image (the smallest image id in its group) and the confirmed pairs.

    ``image_ids`` must be sorted so that group ids are deterministic.
    """
    n = len(image_ids)
    if len(fingerprints) != n:
        raise ValueError("one fingerprint per image is required")
    uf = _UnionFind(n)
    pairs: list[dict] = []

    # 1. identical bytes
    first_with_hash: dict[str, int] = {}
    for i, fp in enumerate(fingerprints):
        if not fp.file_sha256 or fp.file_bytes == 0:
            continue
        j = first_with_hash.setdefault(fp.file_sha256, i)
        if j != i:
            uf.union(j, i)
            pairs.append(
                {
                    "image_a": image_ids[j],
                    "image_b": image_ids[i],
                    "kind": "exact",
                    "rms": 0.0,
                    "texture_a": round(fingerprints[j].texture, 2),
                    "texture_b": round(fingerprints[i].texture, 2),
                }
            )

    # 2. re-encoded or resized versions; near-uniform photos are left to the exact match above
    eligible = [
        i
        for i, fp in enumerate(fingerprints)
        if fp.readable and fp.thumb is not None and fp.texture >= min_texture
    ]
    if len(eligible) >= 2 and rms_max > 0:
        vectors = np.stack([fingerprints[i].thumb.reshape(-1) for i in eligible]).astype(np.float32)
        dim = vectors.shape[1]
        aspects = np.array(
            [
                np.log(max(fingerprints[i].oriented_size[0], 1) / max(fingerprints[i].oriented_size[1], 1))
                for i in eligible
            ]
        )
        for a, b, squared in _close_pairs(vectors, dim * rms_max * rms_max):
            if abs(aspects[a] - aspects[b]) > aspect_tolerance:
                continue
            ga, gb = eligible[a], eligible[b]
            fa, fb = fingerprints[ga], fingerprints[gb]
            rms = (squared / dim) ** 0.5
            if rms > relative_max * min(fa.texture, fb.texture):
                continue
            if fa.file_sha256 == fb.file_sha256:
                continue  # already recorded as exact
            uf.union(ga, gb)
            pairs.append(
                {
                    "image_a": image_ids[ga],
                    "image_b": image_ids[gb],
                    "kind": "near",
                    "rms": round(rms, 3),
                    "texture_a": round(fa.texture, 2),
                    "texture_b": round(fb.texture, 2),
                }
            )

    group_ids = [image_ids[uf.find(i)] for i in range(n)]
    return group_ids, pairs
