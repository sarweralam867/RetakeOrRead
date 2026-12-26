"""SRS 1.6 DR-08, MR-07 and EXT-08: unseen-set readers, drift measures and the API baselines."""

from __future__ import annotations

import json

import numpy as np
import pytest

from retake_or_read.research import api_baseline as api
from retake_or_read.research import drift
from retake_or_read.research.external_data import (
    load_classification,
    load_external,
    load_grounding,
    proxy_from_flags,
    unseen_only,
)

from .conftest import jpeg_bytes


# Readers
def test_grounding_proxies_from_answers_and_the_answer_region(tmp_path):
    path = tmp_path / "train.json"
    box = [{"x": 100, "y": 50}, {"x": 200, "y": 50}, {"x": 200, "y": 150}, {"x": 100, "y": 150}]
    edge = [{"x": 0, "y": 50}, {"x": 120, "y": 50}, {"x": 120, "y": 150}, {"x": 0, "y": 150}]
    path.write_text(
        json.dumps(
            {
                "VizWiz_test_00000001.jpg": {
                    "answers": [{"answer": "soup"}] * 10,
                    "most_common_answer": "soup",
                    "width": 400,
                    "height": 300,
                    "answer_grounding": box,
                },
                "VizWiz_test_00000002.jpg": {
                    "answers": ["unanswerable"] * 10,
                    "width": 400,
                    "height": 300,
                    "answer_grounding": edge,
                },
            }
        )
    )
    frame = load_grounding([path]).set_index("image")
    first, second = frame.loc["VizWiz_test_00000001.jpg"], frame.loc["VizWiz_test_00000002.jpg"]
    assert first["proxy_unrecognizability"] == 0 and first["proxy_framing"] == 0
    assert first["region_share"] == pytest.approx(100 * 100 / (400 * 300))
    assert second["most_common_answer"] == "unanswerable"  # taken from the answers when not given
    assert second["proxy_unrecognizability"] == 1 and second["proxy_framing"] == 1


def test_classification_reads_categories_and_maps_quality_flags(tmp_path):
    path = tmp_path / "annotations.json"
    path.write_text(
        json.dumps(
            {
                "categories": [{"id": 0, "name": "mug"}],
                "images": [
                    {
                        "file_name": "VizWiz_test_00000003.jpg",
                        "categories": [0, 4],
                        "flaws": {"BLR": 3, "ROT": 1},
                    },
                    {"image": "VizWiz_test_00000004", "label": 2, "unrecognizable": True, "dark": False},
                ],
            }
        )
    )
    frame = load_classification([path], min_votes=2).set_index("image")
    one, two = frame.loc["VizWiz_test_00000003.jpg"], frame.loc["VizWiz_test_00000004.jpg"]
    assert one["labels"] == [0, 4] and one["n_labels"] == 2
    assert one["proxy_blur"] == 1.0 and one["proxy_rotation"] == 1.0  # 3 votes; a 0/1 flag of 1
    assert two["proxy_unrecognizability"] == 1.0 and two["proxy_darkness"] == 0.0
    assert proxy_from_flags({"frm": 1.0}, 2) == {"proxy_framing": 1.0}
    assert proxy_from_flags({"frm": 1.0, "obs": 2.0}, 3) == {"proxy_framing": 1.0, "proxy_obstruction": 0.0}


def test_unseen_only_drops_training_photos_and_counts_them(tmp_path):
    import pandas as pd

    frame = pd.DataFrame({"image": ["VizWiz_train_00000001.jpg", "VizWiz_test_00000001.jpg"]})
    kept, removed = unseen_only(frame, {"VizWiz_train_00000001.jpg"})
    assert kept["image"].tolist() == ["VizWiz_test_00000001.jpg"] and removed == 1


def test_missing_annotation_files_are_reported_by_name(tmp_path):
    with pytest.raises(FileNotFoundError, match="grounding"):
        load_external("grounding", {"annotations": str(tmp_path / "nope.json"), "images": str(tmp_path)})


# Drift
def test_psi_and_jsd_are_zero_for_the_same_sample_and_grow_with_a_shift():
    rng = np.random.default_rng(0)
    reference = rng.beta(2, 5, size=4000)
    same = drift.compare_continuous(reference, reference)
    assert same["psi"] == pytest.approx(0.0, abs=1e-12) and same["jsd"] == pytest.approx(0.0, abs=1e-6)
    moved = drift.compare_continuous(reference, rng.beta(5, 2, size=4000))
    assert moved["psi"] > 0.25 and moved["psi_reading"] == "large shift" and 0 < moved["jsd"] <= 1
    cats = drift.compare_categories(
        ["Retake"] * 10 + ["Continue"] * 90,
        ["Retake"] * 50 + ["Continue"] * 50,
        ["Continue", "Unsure", "Retake"],
    )
    assert cats["new_shares"]["Retake"] == 0.5 and cats["psi"] > 0.25


# API baselines
REKOGNITION = {
    "Labels": [
        {
            "Name": "Bottle",
            "Confidence": 92.0,
            "Instances": [
                {"Confidence": 88.0, "BoundingBox": {"Left": 0.0, "Top": 0.2, "Width": 0.3, "Height": 0.5}}
            ],
        },
        {"Name": "Text", "Confidence": 40.0, "Instances": []},
    ],
    "ImageProperties": {"Quality": {"Brightness": 30.0, "Sharpness": 20.0, "Contrast": 50.0}},
}
GOOGLE = {
    "responses": [
        {
            "labelAnnotations": [{"description": "Bottle", "score": 0.8}],
            "localizedObjectAnnotations": [
                {
                    "name": "Bottle",
                    "score": 0.7,
                    "boundingPoly": {
                        "normalizedVertices": [
                            {"x": 0.2, "y": 0.2},
                            {"x": 0.6, "y": 0.2},
                            {"x": 0.6, "y": 1.0},
                            {"x": 0.2, "y": 1.0},
                        ]
                    },
                }
            ],
            "imagePropertiesAnnotation": {
                "dominantColors": {
                    "colors": [
                        {"color": {"red": 255, "green": 255, "blue": 255}, "pixelFraction": 0.5},
                        {"color": {}, "pixelFraction": 0.5},
                    ]
                }
            },
        }
    ]
}
SIGHTENGINE = {
    "status": "success",
    "sharpness": 0.9,
    "brightness": 0.25,
    "contrast": 0.6,
    "quality": {"score": 0.7},
}


def test_provider_responses_map_to_target_scores():
    r = api.rekognition_scores(REKOGNITION)
    assert r == pytest.approx(
        {"blur": 0.8, "darkness": 0.7, "overexposure": 0.3, "framing": 0.88, "unrecognizability": 0.08}
    )
    g = api.google_scores(GOOGLE)
    assert g == pytest.approx(
        {"unrecognizability": 0.2, "framing": 0.7, "darkness": 0.5, "overexposure": 0.5}
    )
    assert "blur" not in g  # Cloud Vision measures blur on faces only
    s = api.sightengine_scores(SIGHTENGINE)
    assert s == pytest.approx({"blur": 0.1, "darkness": 0.75, "overexposure": 0.25, "unrecognizability": 0.3})
    with pytest.raises(RuntimeError):
        api.sightengine_scores({"status": "failure", "error": {"message": "bad key"}})


def test_requests_carry_the_photo_and_the_documented_features():
    data = jpeg_bytes(64, 48)
    assert api.rekognition_request(data)["Features"] == ["GENERAL_LABELS", "IMAGE_PROPERTIES"]
    features = {f["type"] for f in api.google_request(data)["requests"][0]["features"]}
    assert features == {"LABEL_DETECTION", "OBJECT_LOCALIZATION", "IMAGE_PROPERTIES"}
    assert api.sightengine_request(data) == {"models": "properties,quality", "media": data}


def test_local_provider_scores_a_blurred_photo_as_blurrier():
    pytest.importorskip("skimage")
    import io

    from PIL import Image, ImageFilter

    from .conftest import make_rgb

    sharp = Image.fromarray(make_rgb(320, 240, seed=3))
    blurred = sharp.filter(ImageFilter.GaussianBlur(4))

    def encode(image):
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=92)
        return buffer.getvalue()

    a, b = api.local_scores(encode(sharp)), api.local_scores(encode(blurred))
    assert b["blur"] > a["blur"] and all(0 <= v <= 1 for v in {**a, **b}.values())


def test_cloud_scores_are_cached_so_a_photo_is_sent_once(tmp_path):
    path = tmp_path / "VizWiz_val_00000001.jpg"
    path.write_bytes(jpeg_bytes(64, 48))
    calls = []

    def transport(url, request):
        calls.append(url)
        return SIGHTENGINE

    cache = tmp_path / "cache.jsonl"
    first = api.provider_scores("sightengine", [(path.name, path)], cache, transport=transport)
    second = api.provider_scores("sightengine", [(path.name, path)], cache, transport=transport)
    assert len(calls) == 1 and calls[0] == api.SIGHTENGINE_URL
    assert first.equals(second) and first.loc[0, "api_blur"] == pytest.approx(0.1)


def test_cloud_providers_need_explicit_permission_to_upload():
    with pytest.raises(SystemExit, match="--allow-upload"):
        api.run_api_baseline(None, None, "rekognition")  # refused before any data is touched
    with pytest.raises(SystemExit, match="unknown provider"):
        api.run_api_baseline(None, None, "clarifai")
