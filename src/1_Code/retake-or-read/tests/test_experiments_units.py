"""Evaluation plan 7.1 and 7.3: JPEG re-encoding and the native-resolution patch features."""

from __future__ import annotations

import io

import cv2
import numpy as np
import pytest
from PIL import Image, JpegImagePlugin

from retake_or_read.imaging import decode_rgb
from retake_or_read.research.jpeg_experiment import reencode_jpeg, source_subsampling
from retake_or_read.research.native_patch import NATIVE_FEATURES, native_features

from .conftest import encode, make_rgb


# JPEG re-encoding
@pytest.mark.parametrize("subsampling", [0, 1, 2])
@pytest.mark.parametrize("quality", [95, 75, 50, 25])
def test_reencoding_keeps_dimensions_and_chroma_subsampling(subsampling, quality):
    source = encode(make_rgb(200, 136, seed=3), "JPEG", quality=92, subsampling=subsampling)
    variant = reencode_jpeg(source, quality)
    image = Image.open(io.BytesIO(variant))
    assert image.format == "JPEG" and image.size == (200, 136)
    assert JpegImagePlugin.get_sampling(image) == subsampling


def test_lower_quality_means_a_smaller_file_and_a_larger_change():
    source = encode(make_rgb(320, 240, seed=5), "JPEG", quality=95)
    reference = decode_rgb(source).astype(int)
    sizes, errors = [], []
    for quality in (95, 75, 50, 25):
        variant = reencode_jpeg(source, quality)
        sizes.append(len(variant))
        errors.append(np.abs(decode_rgb(variant).astype(int) - reference).mean())
    assert sizes == sorted(sizes, reverse=True)
    assert errors == sorted(errors)


def test_reencoding_carries_the_exif_orientation_so_variants_are_not_rotated():
    image = make_rgb(200, 120, seed=1)
    exif = Image.Exif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=95, exif=exif)
    source = buffer.getvalue()
    variant = reencode_jpeg(source, 50)
    assert Image.open(io.BytesIO(variant)).getexif().get(0x0112) == 6
    assert decode_rgb(variant).shape == decode_rgb(source).shape == (200, 120, 3)


def test_non_jpeg_and_grayscale_sources_are_handled():
    assert source_subsampling(Image.open(io.BytesIO(encode(make_rgb(), "PNG")))) is None
    png_variant = Image.open(io.BytesIO(reencode_jpeg(encode(make_rgb(100, 80), "PNG"), 75)))
    assert png_variant.format == "JPEG" and png_variant.size == (100, 80)
    gray = np.linspace(0, 255, 80 * 100).reshape(80, 100).astype(np.uint8)
    gray_variant = Image.open(io.BytesIO(reencode_jpeg(encode(gray, "JPEG", quality=90), 50)))
    assert gray_variant.mode == "L" and gray_variant.size == (100, 80)


# Native-resolution features
def test_native_vector_has_twelve_named_values():
    assert len(NATIVE_FEATURES) == 12 and NATIVE_FEATURES[-2:] == (
        "block_boundary_excess_median",
        "block_boundary_excess_iqr",
    )
    vector = native_features(make_rgb(320, 200))
    assert vector.shape == (12,) and np.all(np.isfinite(vector))


def test_constant_image_has_zero_spread_and_no_blockiness():
    vector = native_features(np.full((128, 192, 3), 128, np.uint8))
    assert vector[0] == pytest.approx(128 / 255, abs=1e-6)  # luminance median
    assert np.allclose(vector[1:], 0.0, atol=1e-6) or vector[2] == 0.0
    assert vector[-2] == pytest.approx(0.0, abs=1e-9) and vector[-1] == pytest.approx(0.0, abs=1e-9)


def test_block_boundary_feature_detects_an_8_pixel_block_grid():
    rng = np.random.default_rng(0)
    smooth = cv2.GaussianBlur(rng.integers(0, 256, size=(192, 256, 3)).astype(np.uint8), (0, 0), 6)
    blocky = smooth.copy()
    for y in range(0, 192, 8):  # give every 8 x 8 block its own offset: steps appear exactly at block edges
        for x in range(0, 256, 8):
            blocky[y : y + 8, x : x + 8] = np.clip(
                blocky[y : y + 8, x : x + 8].astype(int) + int(rng.integers(-12, 13)), 0, 255
            )
    aligned = native_features(blocky)[-2]
    assert aligned > native_features(smooth)[-2] + 2.0
    # Shifted by 4 pixels the same steps fall in the middle of each block, away from the
    # boundary and from its two neighbouring pixel pairs, so the excess disappears.
    assert abs(native_features(blocky[4:132, 4:196])[-2]) < 0.1 * aligned


def test_heavy_jpeg_compression_raises_the_block_boundary_feature():
    rng = np.random.default_rng(2)
    textured = cv2.GaussianBlur(rng.integers(0, 256, size=(256, 320, 3)).astype(np.uint8), (0, 0), 2)
    source = encode(textured, "JPEG", quality=95)
    light = native_features(decode_rgb(source, apply_exif_orientation=False))
    heavy = native_features(decode_rgb(reencode_jpeg(source, 10), apply_exif_orientation=False))
    assert heavy[-2] > light[-2]


def test_partial_tiles_are_dropped_and_tiny_images_fall_back_to_one_tile():
    image = make_rgb(200, 150, seed=4)  # 3 x 2 complete tiles of 64 pixels
    full, cropped = native_features(image), native_features(image[:128, :192])
    pixel_based = [0, 1, 2, 3, 4, 5, 10, 11]  # luminance, dark fraction, contrast, block boundary
    assert np.array_equal(full[pixel_based], cropped[pixel_based])
    # The filters run on the whole photo, so only the outermost pixel row and column of the
    # kept tiles see different neighbours: the two filter-based features move slightly.
    assert np.allclose(full[6:10], cropped[6:10], rtol=0.02)
    assert native_features(make_rgb(60, 40)).shape == (12,)
    with pytest.raises(ValueError):
        native_features(make_rgb(10, 10))
    with pytest.raises(ValueError):
        native_features(image, patch=60, block=8)
