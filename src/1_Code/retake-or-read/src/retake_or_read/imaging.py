"""Image validation and preprocessing shared by training, tuning, holdout and runtime (SDD 3.1, 3.2).

Order of operations, which is fixed:

1. check the file signature and header (format, animation, pixel count, minimum size);
2. decode, then apply the EXIF orientation;
3. convert to three-channel RGB, compositing transparency over white;
4. resize the full frame so that the long edge has the selected size, preserving the
   aspect ratio: area interpolation to shrink, linear interpolation to enlarge;
5. never crop and never pad.

``inspect_image`` only reads the header, so the API process can reject bad uploads
cheaply. ``decode_rgb`` does the full decode and runs inside the inference worker.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageFile, ImageOps

from . import errors
from .constants import ALPHA_BACKGROUND_RGB, MAX_DECODED_PIXELS, MAX_FILE_BYTES, MIN_SIDE_PIXELS

# A truncated file is a corrupted image (HTTP 422), not something to decode partially.
ImageFile.LOAD_TRUNCATED_IMAGES = False

JPEG_SIGNATURE = b"\xff\xd8\xff"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# Pillow reports a JPEG that carries extra pictures (gain map, depth map, a second view)
# as "MPO". Such files are ordinary still photos from phone cameras, so they are accepted
# as JPEG and only the primary picture is used (docs/DECISIONS.md, D-05).
_PIL_FORMATS = {"jpeg": ("JPEG", "MPO"), "png": ("PNG",)}


@dataclass(frozen=True)
class Limits:
    """Input limits from SRS IF-02 and SDD 3.1."""

    max_file_bytes: int = MAX_FILE_BYTES
    min_side: int = MIN_SIDE_PIXELS
    max_pixels: int = MAX_DECODED_PIXELS

    def to_dict(self) -> dict[str, int]:
        return {
            "max_file_bytes": self.max_file_bytes,
            "min_side": self.min_side,
            "max_pixels": self.max_pixels,
        }

    @classmethod
    def from_dict(cls, data: dict[str, int]) -> Limits:
        return cls(int(data["max_file_bytes"]), int(data["min_side"]), int(data["max_pixels"]))


@dataclass(frozen=True)
class ImageInfo:
    """What the header says about an upload. Width and height are as stored, before EXIF rotation."""

    container: str  # "jpeg" or "png", from the file signature
    pil_format: str  # "JPEG", "MPO" or "PNG"
    width: int
    height: int
    mode: str
    n_bytes: int


def sniff_container(data: bytes) -> str | None:
    """Return "jpeg" or "png" from the file signature, never from a file name or MIME type."""
    if data[:3] == JPEG_SIGNATURE:
        return "jpeg"
    if data[:8] == PNG_SIGNATURE:
        return "png"
    return None


def _open_lazy(data: bytes) -> Image.Image:
    """Open without decoding pixel data. Pillow's own bomb warning becomes an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        return Image.open(io.BytesIO(data))


def inspect_image(data: bytes, limits: Limits | None = None) -> ImageInfo:
    """Validate an upload from its bytes and header only.

    Raises ``AssessmentError`` with the status codes of SDD 5.3:
    413 too many bytes, 415 not JPEG/PNG, 422 corrupted, animated, too small or too many pixels.
    """
    limits = limits or Limits()
    n_bytes = len(data)
    if n_bytes > limits.max_file_bytes:
        raise errors.file_too_large(limits.max_file_bytes)
    if n_bytes == 0:
        raise errors.invalid_image()
    container = sniff_container(data)
    if container is None:
        raise errors.unsupported_format()

    try:
        img = _open_lazy(data)
        pil_format = img.format or ""
        width, height = img.size
        mode = img.mode
        animated = pil_format == "PNG" and bool(getattr(img, "is_animated", False))
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise errors.image_too_many_pixels(limits.max_pixels) from None
    except MemoryError:
        raise
    except Exception:  # any decoder complaint about the header means a corrupted file
        raise errors.invalid_image() from None

    if pil_format not in _PIL_FORMATS[container]:
        raise errors.invalid_image()
    if animated:
        raise errors.animated_image()
    if width * height > limits.max_pixels:
        raise errors.image_too_many_pixels(limits.max_pixels)
    if min(width, height) < limits.min_side:
        raise errors.image_too_small(limits.min_side)
    return ImageInfo(container, pil_format, int(width), int(height), mode, n_bytes)


def _flatten_alpha(img: Image.Image) -> Image.Image:
    """Composite over the white background and drop the alpha channel."""
    rgba = img.convert("RGBA")
    background = Image.new("RGB", rgba.size, ALPHA_BACKGROUND_RGB)
    background.paste(rgba, mask=rgba.getchannel("A"))
    return background


def _sixteen_bit_to_rgb(img: Image.Image) -> Image.Image:
    values = np.asarray(img).astype(np.float64)
    if img.mode == "I" and values.size and float(values.max()) <= 255.0:
        scaled = values  # 8-bit data stored in a 32-bit container
    else:
        scaled = np.floor(values / 257.0 + 0.5)  # 65535 -> 255
    gray = np.clip(scaled, 0, 255).astype(np.uint8)
    return Image.fromarray(gray).convert("RGB")


def to_rgb(img: Image.Image) -> Image.Image:
    """Convert any decoded JPEG/PNG colour mode to 8-bit RGB (SDD 3.2).

    The SDD names RGB, grayscale and RGBA. Palette, bilevel, 16-bit and CMYK files are
    converted as well instead of rejected (docs/DECISIONS.md, D-05).
    """
    mode = img.mode
    has_colour_key = "transparency" in img.info
    if mode == "RGB" and not has_colour_key:
        return img
    if mode in ("RGBA", "LA", "PA", "RGBa", "La") or has_colour_key:
        return _flatten_alpha(img)
    if mode in ("L", "P", "CMYK", "YCbCr", "LAB", "HSV"):
        return img.convert("RGB")
    if mode == "1":
        return img.convert("L").convert("RGB")
    if mode == "I" or mode.startswith("I;16"):
        return _sixteen_bit_to_rgb(img)
    raise errors.invalid_image()


def decode_rgb(data: bytes, *, apply_exif_orientation: bool = True) -> np.ndarray:
    """Fully decode to an oriented ``uint8`` RGB array of shape (height, width, 3)."""
    try:
        img = _open_lazy(data)
        img.load()
        if apply_exif_orientation:
            # An unreadable EXIF block keeps the stored orientation.
            with contextlib.suppress(ValueError, TypeError, KeyError, AttributeError, SyntaxError):
                img = ImageOps.exif_transpose(img)
        rgb = np.array(to_rgb(img), dtype=np.uint8)
    except errors.AssessmentError:
        raise
    except MemoryError:
        raise
    except Exception:
        raise errors.invalid_image() from None
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] < 1 or rgb.shape[1] < 1:
        raise errors.invalid_image()
    return np.ascontiguousarray(rgb)


def resized_shape(height: int, width: int, long_edge: int) -> tuple[int, int]:
    """Target (height, width): long edge exact, short edge rounded half up, at least 1 pixel."""
    long_side = max(height, width)
    short_side = min(height, width)
    new_short = max(1, (2 * short_side * long_edge + long_side) // (2 * long_side))
    return (long_edge, new_short) if height >= width else (new_short, long_edge)


def resize_long_edge(rgb: np.ndarray, long_edge: int) -> np.ndarray:
    """Resize the full frame to the given long edge. No crop, no padding (SRS MR-04)."""
    if long_edge < 1:
        raise ValueError("long_edge must be positive")
    height, width = rgb.shape[:2]
    new_h, new_w = resized_shape(height, width, long_edge)
    if (new_h, new_w) == (height, width):
        return rgb
    shrinking = max(height, width) > long_edge
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    out = cv2.resize(rgb, (new_w, new_h), interpolation=interpolation)
    if out.ndim == 2:  # defensive: keep three channels
        out = np.repeat(out[:, :, None], 3, axis=2)
    return np.ascontiguousarray(out)


def load_validated_rgb(data: bytes, limits: Limits | None = None) -> np.ndarray:
    """Header checks followed by a full decode: the runtime path for one upload."""
    inspect_image(data, limits)
    return decode_rgb(data)
