"""`rr api-baseline`: existing image-quality APIs as baselines (SRS 1.6 EXT-08; plan 1.2 section 12).

Each provider turns its own measurements into scores on the project's targets, so that they
can be ranked with average precision against the VizWiz quality labels, beside the frozen
model on the same photos. Nothing is tuned on these scores.

Providers and what each can measure (``PROVIDERS[...]["targets"]``):

* ``local`` - no network. scikit-image ``measure.blur_effect`` (Crete et al. 2007; 0 sharp,
  1 most blurred) for blur; mean luminance for darkness; the share of clipped highlights
  for overexposure; the larger of blur and darkness for unrecognizability.
* ``rekognition`` - Amazon Rekognition ``DetectLabels`` with ``IMAGE_PROPERTIES`` (Quality:
  Sharpness, Brightness, 0-100) and ``GENERAL_LABELS`` (instance boxes). Blur is 1 - sharpness,
  darkness 1 - brightness, overexposure brightness; framing is the confidence of the most
  confident object whose box touches the frame edge; unrecognizability is 1 - the top label
  confidence. Needs boto3 and AWS credentials in the usual places.
* ``google`` - Google Cloud Vision ``images:annotate`` with ``LABEL_DETECTION``,
  ``OBJECT_LOCALIZATION`` and ``IMAGE_PROPERTIES``. Darkness and overexposure come from the
  dominant colours' luminance weighted by pixel share; framing and unrecognizability as for
  Rekognition. Cloud Vision reports blur and exposure for faces only, so it gives no blur
  score here. Needs ``GOOGLE_VISION_API_KEY``.
* ``sightengine`` - Sightengine ``check.json`` with the ``properties`` and ``quality`` models:
  blur 1 - sharpness, darkness 1 - brightness, overexposure brightness, unrecognizability
  1 - quality score. Needs ``SIGHTENGINE_API_USER`` and ``SIGHTENGINE_API_SECRET``.

Privacy (SRS 1.6 NFR-07): the cloud providers receive dataset photos only, never photos sent
to the web service, and only when ``--allow-upload`` is given. Responses are cached per photo
so that a rerun does not send a photo twice.
"""

from __future__ import annotations

import base64
import json
import os
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..constants import (
    BLUR,
    DARKNESS,
    FRAMING,
    LABEL_COLUMN,
    OVEREXPOSURE,
    TARGETS,
    UNRECOGNIZABILITY,
)
from ..imaging import decode_rgb
from .config import ExperimentConfig
from .envinfo import environment_record, write_json
from .manifest import HOLDOUT, TUNE, split_frame
from .metrics import average_precision
from .stats import paired_bootstrap

BORDER = 0.01
Transport = Callable[[str, dict[str, Any]], dict[str, Any]]


# Shared helpers
def _clip(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def _touches_border(left: float, top: float, width: float, height: float) -> bool:
    return left <= BORDER or top <= BORDER or left + width >= 1 - BORDER or top + height >= 1 - BORDER


def _luminance(red: float, green: float, blue: float) -> float:
    return 0.299 * red + 0.587 * green + 0.114 * blue


# Local: scikit-image and plain image statistics
def local_scores(data: bytes) -> dict[str, float]:
    try:
        from skimage.measure import blur_effect
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit("the local baseline needs scikit-image: pip install -e '.[api]'") from exc
    rgb = decode_rgb(data)
    grey = rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    blur = _clip(blur_effect(grey, h_size=11))
    darkness = _clip(1.0 - grey.mean() / 255.0)
    overexposure = _clip(float(np.mean(grey >= 250.0)) * 4.0)  # a quarter of the frame clipped scores 1
    return {
        BLUR: blur,
        DARKNESS: darkness,
        OVEREXPOSURE: overexposure,
        UNRECOGNIZABILITY: max(blur, darkness),
    }


# Amazon Rekognition
def rekognition_request(data: bytes) -> dict[str, Any]:
    return {
        "Image": {"Bytes": data},
        "Features": ["GENERAL_LABELS", "IMAGE_PROPERTIES"],
        "Settings": {"ImageProperties": {"MaxDominantColors": 1}},
    }


def rekognition_scores(response: dict[str, Any]) -> dict[str, float]:
    quality = (response.get("ImageProperties") or {}).get("Quality") or {}
    labels = response.get("Labels") or []
    top = max((float(label.get("Confidence", 0.0)) for label in labels), default=0.0)
    edge = 0.0
    for label in labels:
        for instance in label.get("Instances") or []:
            box = instance.get("BoundingBox") or {}
            if box and _touches_border(box["Left"], box["Top"], box["Width"], box["Height"]):
                edge = max(edge, float(instance.get("Confidence", 0.0)))
    out = {UNRECOGNIZABILITY: _clip(1 - top / 100), FRAMING: _clip(edge / 100)}
    if "Sharpness" in quality:
        out[BLUR] = _clip(1 - float(quality["Sharpness"]) / 100)
    if "Brightness" in quality:
        out[DARKNESS] = _clip(1 - float(quality["Brightness"]) / 100)
        out[OVEREXPOSURE] = _clip(float(quality["Brightness"]) / 100)
    return out


def rekognition_transport() -> Transport:  # pragma: no cover - needs AWS
    try:
        import boto3
    except ImportError as exc:
        raise SystemExit("the rekognition baseline needs boto3: pip install -e '.[api]'") from exc
    client = boto3.client("rekognition")
    return lambda _url, request: client.detect_labels(**request)


# Google Cloud Vision
GOOGLE_URL = "https://vision.googleapis.com/v1/images:annotate"


def google_request(data: bytes) -> dict[str, Any]:
    return {
        "requests": [
            {
                "image": {"content": base64.b64encode(data).decode("ascii")},
                "features": [
                    {"type": "LABEL_DETECTION", "maxResults": 10},
                    {"type": "OBJECT_LOCALIZATION", "maxResults": 10},
                    {"type": "IMAGE_PROPERTIES"},
                ],
            }
        ]
    }


def google_scores(response: dict[str, Any]) -> dict[str, float]:
    result = (response.get("responses") or [{}])[0]
    if "error" in result:
        raise RuntimeError(f"Cloud Vision error: {result['error']}")
    labels = result.get("labelAnnotations") or []
    top = max((float(label.get("score", 0.0)) for label in labels), default=0.0)
    edge = 0.0
    for obj in result.get("localizedObjectAnnotations") or []:
        vertices = (obj.get("boundingPoly") or {}).get("normalizedVertices") or []
        xs = [float(v.get("x", 0.0)) for v in vertices]
        ys = [float(v.get("y", 0.0)) for v in vertices]
        if xs and ys and _touches_border(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)):
            edge = max(edge, float(obj.get("score", 0.0)))
    out = {UNRECOGNIZABILITY: _clip(1 - top), FRAMING: _clip(edge)}
    colours = ((result.get("imagePropertiesAnnotation") or {}).get("dominantColors") or {}).get(
        "colors"
    ) or []
    weight = sum(float(c.get("pixelFraction", 0.0)) for c in colours)
    if weight > 0:
        lum = (
            sum(
                float(c.get("pixelFraction", 0.0))
                * _luminance(*(float(c["color"].get(k, 0.0)) for k in ("red", "green", "blue")))
                for c in colours
            )
            / weight
        )
        out[DARKNESS] = _clip(1 - lum / 255)
        out[OVEREXPOSURE] = _clip(lum / 255)
    return out


def google_transport() -> Transport:  # pragma: no cover - needs a key
    import requests

    key = os.environ.get("GOOGLE_VISION_API_KEY")
    if not key:
        raise SystemExit("set GOOGLE_VISION_API_KEY for the google baseline")

    def send(url: str, request: dict[str, Any]) -> dict[str, Any]:
        reply = requests.post(url, params={"key": key}, json=request, timeout=60)
        reply.raise_for_status()
        return reply.json()

    return send


# Sightengine
SIGHTENGINE_URL = "https://api.sightengine.com/1.0/check.json"


def sightengine_request(data: bytes) -> dict[str, Any]:
    return {"models": "properties,quality", "media": data}


def sightengine_scores(response: dict[str, Any]) -> dict[str, float]:
    if response.get("status") not in (None, "success"):
        raise RuntimeError(f"Sightengine error: {response.get('error')}")
    out: dict[str, float] = {}
    if "sharpness" in response:
        out[BLUR] = _clip(1 - float(response["sharpness"]))
    if "brightness" in response:
        out[DARKNESS] = _clip(1 - float(response["brightness"]))
        out[OVEREXPOSURE] = _clip(float(response["brightness"]))
    quality = response.get("quality") or {}
    if "score" in quality:
        out[UNRECOGNIZABILITY] = _clip(1 - float(quality["score"]))
    return out


def sightengine_transport() -> Transport:  # pragma: no cover - needs a key
    import requests

    user, secret = os.environ.get("SIGHTENGINE_API_USER"), os.environ.get("SIGHTENGINE_API_SECRET")
    if not user or not secret:
        raise SystemExit("set SIGHTENGINE_API_USER and SIGHTENGINE_API_SECRET for the sightengine baseline")

    def send(url: str, request: dict[str, Any]) -> dict[str, Any]:
        files = {"media": (f"{uuid.uuid4().hex}.jpg", request["media"], "image/jpeg")}
        data = {"models": request["models"], "api_user": user, "api_secret": secret}
        reply = requests.post(url, data=data, files=files, timeout=60)
        reply.raise_for_status()
        return reply.json()

    return send


PROVIDERS: dict[str, dict[str, Any]] = {
    "local": {"cloud": False, "targets": (BLUR, DARKNESS, OVEREXPOSURE, UNRECOGNIZABILITY)},
    "rekognition": {
        "cloud": True,
        "url": "rekognition:DetectLabels",
        "request": rekognition_request,
        "scores": rekognition_scores,
        "transport": rekognition_transport,
        "targets": (BLUR, DARKNESS, OVEREXPOSURE, FRAMING, UNRECOGNIZABILITY),
    },
    "google": {
        "cloud": True,
        "url": GOOGLE_URL,
        "request": google_request,
        "scores": google_scores,
        "transport": google_transport,
        "targets": (DARKNESS, OVEREXPOSURE, FRAMING, UNRECOGNIZABILITY),
    },
    "sightengine": {
        "cloud": True,
        "url": SIGHTENGINE_URL,
        "request": sightengine_request,
        "scores": sightengine_scores,
        "transport": sightengine_transport,
        "targets": (BLUR, DARKNESS, OVEREXPOSURE, UNRECOGNIZABILITY),
    },
}


# Run
def _cache(path: Path) -> dict[str, dict[str, float]]:
    if not path.is_file():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            out[entry["image_id"]] = entry["scores"]
    return out


def provider_scores(
    provider: str,
    photos: list[tuple[str, Path]],
    cache_path: Path,
    *,
    transport: Transport | None = None,
    progress: bool = False,
) -> pd.DataFrame:
    """Scores per photo from one provider, cached in ``cache_path`` (JSON lines)."""
    spec = PROVIDERS[provider]
    cached = _cache(cache_path)
    send = None
    rows = []
    iterator = photos
    if progress:
        from tqdm import tqdm

        iterator = tqdm(photos, desc=provider, unit="photo")
    with open(cache_path, "a", encoding="utf-8") as cache:
        for image_id, path in iterator:
            if image_id not in cached:
                data = path.read_bytes()
                if spec["cloud"]:
                    send = send or transport or spec["transport"]()
                    scores = spec["scores"](send(spec["url"], spec["request"](data)))
                else:
                    scores = local_scores(data)
                cached[image_id] = scores
                cache.write(json.dumps({"image_id": image_id, "scores": scores}) + "\n")
            rows.append({"image_id": image_id, **{f"api_{k}": v for k, v in cached[image_id].items()}})
    return pd.DataFrame(rows)


def run_api_baseline(
    cfg: ExperimentConfig,
    manifest: pd.DataFrame,
    provider: str,
    *,
    split: str = HOLDOUT,
    sample: int | None = 300,
    allow_upload: bool = False,
    transport: Transport | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    if provider not in PROVIDERS:
        raise SystemExit(f"unknown provider {provider!r}; expected one of {', '.join(PROVIDERS)}")
    spec = PROVIDERS[provider]
    if spec["cloud"] and not allow_upload:
        raise SystemExit(
            f"{provider} sends each photo to an outside service. Dataset photos only: add --allow-upload "
            "to confirm (photos sent to the web service are never used here)."
        )
    if split not in (TUNE, HOLDOUT):
        raise SystemExit("--split must be 'tune' or 'holdout'")

    record = None
    if split == HOLDOUT:
        from .freeze import log_holdout_access, require_freeze

        record = require_freeze(cfg)
        log_holdout_access(cfg, "api-baseline", record, {"provider": provider, "sample": sample})
    rows = split_frame(manifest, split)
    if sample is not None and sample < len(rows):
        rows = rows.sample(n=sample, random_state=cfg.seed).sort_values("image_id").reset_index(drop=True)
    photos = [(r.image_id, cfg.image_path(r.official_split, r.image_id)) for r in rows.itertuples()]

    out_dir = cfg.dir("reports", "api_baseline", provider)
    scored = provider_scores(
        provider, photos, out_dir / f"cache__{split}.jsonl", transport=transport, progress=progress
    )
    frame = rows[["image_id", *[LABEL_COLUMN[t] for t in TARGETS]]].merge(scored, on="image_id")

    model_name = None
    if record is not None:
        model_name = record["selected"]
        predictions = cfg.work_dir / "reports" / "holdout" / f"predictions__{model_name}.csv"
        if predictions.is_file():
            model = pd.read_csv(predictions, usecols=["image_id", *[f"score_{t}" for t in TARGETS]])
            frame = frame.merge(model, on="image_id", how="left")

    settings = cfg.section("evaluation")
    targets: dict[str, Any] = {}
    for offset, target in enumerate(TARGETS):
        column = f"api_{target}"
        if column not in frame or frame[column].isna().all():
            continue
        y = frame[LABEL_COLUMN[target]].to_numpy().astype(int)
        api = frame[column].to_numpy()
        entry: dict[str, Any] = {"n": len(y), "positives": int(y.sum())}
        entry["api_average_precision"] = average_precision(y, api) if 0 < y.sum() < len(y) else None
        model_column = f"score_{target}"
        if model_column in frame and frame[model_column].notna().all() and 0 < y.sum() < len(y):
            ours = frame[model_column].to_numpy()
            entry["model_average_precision"] = average_precision(y, ours)
            entry["model_minus_api"] = paired_bootstrap(
                len(y),
                lambda idx, y=y, a=api, o=ours: (
                    average_precision(y[idx], o[idx]) - average_precision(y[idx], a[idx])
                ),
                n_resamples=int(settings["bootstrap_resamples"]),
                seed=cfg.seed + 301 + offset,
                confidence=float(settings["confidence"]),
            )
        targets[target] = entry

    frame.to_csv(out_dir / f"scores__{split}.csv", index=False, lineterminator="\n")
    report = {
        "synthetic_data": cfg.synthetic_data,
        "provider": provider,
        "split": split,
        "photos": len(frame),
        "sample": sample,
        "compared_with": model_name,
        "targets": targets,
        "environment": environment_record(),
    }
    write_json(out_dir / f"metrics__{split}.json", report)
    (out_dir / f"summary__{split}.md").write_text(
        cfg.with_data_notice(summary_markdown(report)), encoding="utf-8"
    )
    return report


def summary_markdown(report: dict[str, Any]) -> str:
    def num(v: Any) -> str:
        return "n/a" if v is None else f"{v:.3f}"

    lines = [
        f"# API baseline: {report['provider']} on {report['photos']:,} {report['split']} photos",
        "",
        "| Target | Positives | API AP | Model AP | Model minus API (interval) |",
        "|---|---|---|---|---|",
    ]
    for target, m in report["targets"].items():
        diff = m.get("model_minus_api")
        interval = f"{diff['value']:+.3f} ({diff['low']:+.3f} to {diff['high']:+.3f})" if diff else "n/a"
        lines.append(
            f"| {target} | {m['positives']:,} | {num(m['api_average_precision'])} | "
            f"{num(m.get('model_average_precision'))} | {interval} |"
        )
    lines += ["", "AP ranks photos; it needs no threshold, so nothing was tuned for the API."]
    return "\n".join(lines)
