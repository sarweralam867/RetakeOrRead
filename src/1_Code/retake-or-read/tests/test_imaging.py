"""SRS IF-02, MR-04; SDD 3.1 and 3.2: input limits, formats, orientation, colour modes and resizing."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from retake_or_read import imaging
from retake_or_read.errors import AssessmentError
from retake_or_read.imaging import Limits

from .conftest import encode, jpeg_bytes, make_rgb, png_bytes


def _code(data: bytes, limits: Limits | None = None) -> tuple[str, int]:
    with pytest.raises(AssessmentError) as info:
        imaging.inspect_image(data, limits)
    return info.value.code, info.value.status


# Format
def test_jpeg_and_png_are_accepted_by_signature():
    assert imaging.inspect_image(jpeg_bytes()).container == "jpeg"
    assert imaging.inspect_image(png_bytes()).container == "png"


@pytest.mark.parametrize("fmt", ["GIF", "BMP", "WEBP", "TIFF"])
def test_other_formats_are_unsupported_415(fmt):
    assert _code(encode(make_rgb(), fmt)) == ("UNSUPPORTED_FORMAT", 415)


def test_file_name_and_mime_type_are_never_trusted():
    # GIF bytes are rejected whatever they claim to be; only the bytes are inspected.
    assert _code(encode(make_rgb(), "GIF")) == ("UNSUPPORTED_FORMAT", 415)
    assert _code(b"not an image at all") == ("UNSUPPORTED_FORMAT", 415)


def test_corrupted_and_empty_files_are_422():
    # A truncated JPEG can still have a readable header, so it is the full decode that rejects it.
    with pytest.raises(AssessmentError) as info:
        imaging.load_validated_rgb(jpeg_bytes()[:1500])
    assert (info.value.code, info.value.status) == ("INVALID_IMAGE", 422)
    assert _code(b"") == ("INVALID_IMAGE", 422)
    assert _code(b"\xff\xd8\xff" + b"\x00" * 64) == ("INVALID_IMAGE", 422)
    assert _code(b"\x89PNG\r\n\x1a\n" + b"garbage" * 10) == ("INVALID_IMAGE", 422)


def test_animated_png_is_rejected_422():
    frames = [Image.fromarray(make_rgb(seed=s)).convert("RGBA") for s in (0, 1)]
    buffer = io.BytesIO()
    frames[0].save(buffer, format="PNG", save_all=True, append_images=frames[1:], duration=100)
    assert _code(buffer.getvalue()) == ("ANIMATED_IMAGE", 422)


def test_multi_picture_jpeg_is_a_still_photo_and_uses_its_first_frame():
    """Phones write multi-picture JPEGs (gain map, depth). Pillow calls them MPO and animated."""
    first, second = make_rgb(seed=1), make_rgb(seed=2)[::-1].copy()
    buffer = io.BytesIO()
    Image.fromarray(first).save(
        buffer, format="MPO", save_all=True, append_images=[Image.fromarray(second)], quality=95
    )
    data = buffer.getvalue()
    info = imaging.inspect_image(data)
    assert (info.container, info.pil_format) == ("jpeg", "MPO")
    decoded = imaging.decode_rgb(data)
    reference = imaging.decode_rgb(encode(first, "JPEG", quality=95))
    assert decoded.shape == first.shape
    assert np.abs(decoded.astype(int) - reference.astype(int)).mean() < 2.0


# Size limits
def test_minimum_size_is_64_by_64_inclusive():
    assert imaging.inspect_image(jpeg_bytes(64, 64)).width == 64
    assert _code(jpeg_bytes(63, 64)) == ("IMAGE_TOO_SMALL", 422)
    assert _code(jpeg_bytes(64, 63)) == ("IMAGE_TOO_SMALL", 422)
    assert _code(png_bytes(200, 10)) == ("IMAGE_TOO_SMALL", 422)


def test_pixel_count_limit_is_checked_from_the_header_before_decoding():
    limits = Limits(max_pixels=100 * 100)
    assert imaging.inspect_image(png_bytes(100, 100), limits).height == 100
    assert _code(png_bytes(101, 100), limits) == ("IMAGE_TOO_MANY_PIXELS", 422)


def test_default_limits_are_the_documented_ones():
    limits = Limits()
    assert (limits.max_file_bytes, limits.min_side, limits.max_pixels) == (10_000_000, 64, 20_000_000)


def test_file_size_limit_is_inclusive():
    limits = Limits(max_file_bytes=5000)
    exact = b"\xff\xd8\xff" + b"0" * 4997
    assert _code(exact, limits) == ("INVALID_IMAGE", 422)  # passes the size check, then fails as an image
    assert _code(exact + b"0", limits) == ("FILE_TOO_LARGE", 413)


# Decoding
def test_exif_orientation_is_applied_before_anything_else():
    image = make_rgb(200, 120)
    exif = Image.Exif()
    exif[0x0112] = 6  # stored rotated; display needs 90 degrees clockwise
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=95, exif=exif)
    decoded = imaging.decode_rgb(buffer.getvalue())
    assert decoded.shape[:2] == (200, 120)
    assert imaging.decode_rgb(buffer.getvalue(), apply_exif_orientation=False).shape[:2] == (120, 200)


def test_grayscale_becomes_three_identical_channels():
    gray = np.linspace(0, 255, 80 * 90).reshape(80, 90).astype(np.uint8)
    decoded = imaging.decode_rgb(encode(gray, "PNG"))
    assert decoded.shape == (80, 90, 3)
    assert (
        np.array_equal(decoded[..., 0], gray)
        and np.array_equal(decoded[..., 1], gray)
        and np.array_equal(decoded[..., 2], gray)
    )


def test_transparency_is_composited_over_white():
    rgba = np.zeros((70, 70, 4), np.uint8)
    rgba[..., 0] = 200  # red everywhere
    rgba[:, 35:, 3] = 255  # opaque right half, fully transparent left half
    decoded = imaging.decode_rgb(encode(rgba, "PNG"))
    assert decoded[10, 5].tolist() == [255, 255, 255]
    assert decoded[10, 60].tolist() == [200, 0, 0]
    half = rgba.copy()
    half[..., 3] = 128
    blended = imaging.decode_rgb(encode(half, "PNG"))[0, 0].astype(int)
    assert abs(blended[0] - 227) <= 1 and abs(blended[1] - 127) <= 1  # 200*a + 255*(1-a), 0*a + 255*(1-a)


def test_palette_and_16_bit_images_are_converted():
    palette = Image.fromarray(make_rgb(90, 80)).quantize(16)
    buffer = io.BytesIO()
    palette.save(buffer, format="PNG")
    assert imaging.decode_rgb(buffer.getvalue()).shape == (80, 90, 3)
    sixteen = (np.linspace(0, 65535, 70 * 70).reshape(70, 70)).astype(np.uint16)
    buffer = io.BytesIO()
    Image.fromarray(sixteen).save(buffer, format="PNG")
    decoded = imaging.decode_rgb(buffer.getvalue())
    assert decoded.dtype == np.uint8 and decoded[0, 0, 0] == 0 and decoded[-1, -1, 0] == 255


# Resizing
@pytest.mark.parametrize(
    ("height", "width", "edge", "expected"),
    [
        (3000, 4000, 480, (360, 480)),
        (4000, 3000, 320, (320, 240)),
        (100, 100, 320, (320, 320)),
        (333, 500, 320, (213, 320)),  # 213.12 rounds to 213
        (64, 20000, 320, (1, 320)),  # extreme aspect ratio keeps at least one pixel
        (241, 320, 320, (241, 320)),
    ],
)
def test_long_edge_resize_keeps_the_full_frame_and_aspect_ratio(height, width, edge, expected):
    assert imaging.resized_shape(height, width, edge) == expected


def test_resize_never_crops_or_pads_and_picks_the_interpolation_by_direction():
    big = make_rgb(800, 600, seed=3)
    small = imaging.resize_long_edge(big, 320)
    assert small.shape == (240, 320, 3)
    # Area interpolation of a constant image stays constant: no padding colour sneaks in.
    constant = np.full((600, 800, 3), 77, np.uint8)
    assert np.all(imaging.resize_long_edge(constant, 480) == 77)
    up = imaging.resize_long_edge(make_rgb(160, 120), 320)
    assert up.shape == (240, 320, 3)
    same = make_rgb(320, 240)
    assert imaging.resize_long_edge(same, 320) is same
