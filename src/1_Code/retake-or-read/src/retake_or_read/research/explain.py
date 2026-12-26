"""`rr explain`: Grad-CAM and vanilla-gradient saliency maps (SRS 1.6 MR-08; plan 1.2 section 15).

For a CNN bundle, each target's logit is a linear function of the pooled backbone features:
``z_t = sum_j coef_tj * (f_j - mean_j) / scale_j + intercept_t``. Gradients of ``z_t`` give

* Grad-CAM (Selvaraju et al. 2017) on the last convolutional block: channel weights are the
  spatial mean of the gradients, the map is ReLU of the weighted sum of activations,
  upsampled to the photo; with global average pooling and a linear head it equals CAM;
* a saliency map (Simonyan et al. 2014): the largest absolute input gradient over the
  three colour channels at each pixel.

Maps are drawn for the photos that score highest on each target among clear and flawed
tuning photos. With ``--grounding`` the evidence for recognition (Grad-CAM of the negative
unrecognizability logit) is compared with the human answer region of unseen
VizWiz-VQA-Grounding photos: IoU of the map above half its maximum with the region, and
the pointing game (is the map's peak inside the region?), beside a centre-prior baseline.

A handcrafted bundle is interpretable by design: its five standardised coefficients per
target are written instead. The holdout is not read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from ..constants import HANDCRAFTED_FEATURES, LABEL_COLUMN, TARGETS, UNRECOGNIZABILITY
from ..imaging import decode_rgb, resize_long_edge
from ..pipeline import AssessmentPipeline
from .config import ExperimentConfig
from .envinfo import environment_record, write_json
from .manifest import TUNE, split_frame


def gradient_maps(
    pipeline: AssessmentPipeline, rgb: np.ndarray, target: str, *, sign: float = 1.0
) -> dict[str, Any]:
    """Grad-CAM and saliency for one photo and one target logit, at the bundle's first size."""
    import torch

    extractor = pipeline.features.deep_extractor
    if extractor is None:
        raise ValueError("gradient maps need a CNN bundle")
    model, layer, mean, std = extractor.gradient_parts()
    scorer = pipeline.bundle.scorer
    index = TARGETS.index(target)
    dim = extractor.dim
    resized = resize_long_edge(rgb, pipeline.bundle.spec.long_edges[0])
    x = torch.from_numpy(np.ascontiguousarray(resized)).permute(2, 0, 1).unsqueeze(0).float().div(255.0)
    x = ((x - mean) / std).requires_grad_(True)
    stored: dict[str, Any] = {}
    handle = layer.register_forward_hook(lambda _m, _i, out: stored.__setitem__("a", out))
    try:
        with torch.enable_grad():
            features = model(x).reshape(-1).double()
            coef = torch.from_numpy(np.array(scorer.coef[index, :dim]))
            centre = torch.from_numpy(np.array(scorer.mean[:dim]))
            scale = torch.from_numpy(np.array(scorer.scale[:dim]))
            logit = ((features - centre) / scale * coef).sum() + float(scorer.intercept[index])
            activation = stored["a"]
            grad_a, grad_x = torch.autograd.grad(sign * logit, [activation, x])
    finally:
        handle.remove()
    weights = grad_a.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activation).sum(dim=1))[0].detach().numpy().astype(np.float32)
    h, w = resized.shape[:2]
    cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    cam = cam / cam.max() if cam.max() > 0 else cam
    saliency = grad_x.abs().amax(dim=1)[0].detach().numpy().astype(np.float32)
    saliency = saliency / saliency.max() if saliency.max() > 0 else saliency
    return {"image": resized, "gradcam": cam, "saliency": saliency, "logit": float(logit.detach())}


def region_mask(polygon: Any, width: float, height: float, shape: tuple[int, int]) -> np.ndarray:
    """The answer polygon drawn into a mask of ``shape`` (rows, columns)."""
    from .external_data import _points

    xy = _points(polygon)
    mask = np.zeros(shape, np.uint8)
    if len(xy) >= 3 and width and height:
        scaled = np.round(xy * [shape[1] / width, shape[0] / height]).astype(np.int32)
        cv2.fillPoly(mask, [scaled], 1)
    return mask.astype(bool)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else float("nan")


def centre_prior(shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    y, x = np.mgrid[0:h, 0:w]
    return np.exp(-(((x - w / 2) / (w / 4)) ** 2 + ((y - h / 2) / (h / 4)) ** 2) / 2).astype(np.float32)


def overlay(image: np.ndarray, heat: np.ndarray) -> np.ndarray:
    colour = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    return cv2.addWeighted(image, 0.55, colour, 0.45, 0)


def plot_sheet(items: list[dict[str, Any]], target: str, path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(items), 3, figsize=(9, 2.9 * len(items)), dpi=130, squeeze=False)
    for row, item in zip(axes, items, strict=True):
        row[0].imshow(item["image"])
        row[0].set_title(
            f"{item['image_id']}\n{target} score {item['score']:.2f}, label {item['label']}", fontsize=7
        )
        row[1].imshow(overlay(item["image"], item["gradcam"]))
        row[1].set_title("Grad-CAM (last conv block)", fontsize=7)
        row[2].imshow(item["saliency"], cmap="magma")
        row[2].set_title("Saliency |d logit / d pixel|", fontsize=7)
        for ax in row:
            ax.axis("off")
    fig.suptitle(
        f"What drives the {target} score (Grad-CAM: red = strongest evidence; saliency: bright = most sensitive pixels)",
        fontsize=9,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _bundle(cfg: ExperimentConfig, bundle: str | None) -> tuple[AssessmentPipeline, str]:
    if bundle:
        return AssessmentPipeline.from_dir(bundle), Path(bundle).name
    from .freeze import require_freeze

    record = require_freeze(cfg)
    for name in dict.fromkeys([record["selected"], *record["bundles"]]):
        pipeline = AssessmentPipeline.from_dir(record["bundles"][name]["path"])
        if pipeline.bundle.spec.is_deep:
            return pipeline, name
    return AssessmentPipeline.from_dir(record["bundles"][record["selected"]]["path"]), record["selected"]


def handcrafted_coefficients(pipeline: AssessmentPipeline) -> dict[str, dict[str, float]]:
    scorer = pipeline.bundle.scorer
    names = [f"{f}@{e}" for e in pipeline.bundle.spec.long_edges for f in HANDCRAFTED_FEATURES]
    return {t: dict(zip(names, map(float, scorer.coef[i]), strict=True)) for i, t in enumerate(TARGETS)}


def run_explain(
    cfg: ExperimentConfig,
    manifest: pd.DataFrame,
    *,
    bundle: str | None = None,
    per_target: int = 4,
    grounding: int = 0,
    progress: bool = True,
) -> dict[str, Any]:
    pipeline, name = _bundle(cfg, bundle)
    out_dir = cfg.dir("reports", "explain")
    report: dict[str, Any] = {
        "synthetic_data": cfg.synthetic_data,
        "bundle": name,
        "environment": environment_record(),
    }
    if not pipeline.bundle.spec.is_deep:
        report["method"] = "standardised logistic-regression coefficients (handcrafted bundle)"
        report["coefficients"] = handcrafted_coefficients(pipeline)
        write_json(out_dir / "metrics.json", report)
        (out_dir / "summary.md").write_text(cfg.with_data_notice(summary_markdown(report)), encoding="utf-8")
        return report

    rows = split_frame(manifest, TUNE)
    scored = []
    for row in rows.itertuples():
        data = cfg.image_path(row.official_split, row.image_id).read_bytes()
        scored.append(
            {
                "image_id": row.image_id,
                "official_split": row.official_split,
                **pipeline.assess_bytes(data, validate=False).scores,
            }
        )
    label_columns = {column: f"label_{target}" for target, column in LABEL_COLUMN.items()}
    labels = rows[["image_id", *LABEL_COLUMN.values()]].rename(columns=label_columns)
    scores = pd.DataFrame(scored).merge(labels, on="image_id")
    report["method"] = "Grad-CAM and vanilla-gradient saliency of each target logit"
    report["sheets"] = {}
    for target in TARGETS:
        top = scores.sort_values(target, ascending=False).head(per_target)
        items = []
        for row in top.itertuples():
            rgb = decode_rgb(cfg.image_path(row.official_split, row.image_id).read_bytes())
            maps = gradient_maps(pipeline, rgb, target)
            items.append(
                {
                    **maps,
                    "image_id": row.image_id,
                    "score": getattr(row, target),
                    "label": int(getattr(row, f"label_{target}")),
                }
            )
        report["sheets"][target] = plot_sheet(items, target, out_dir / f"explain_{target}.png").name

    if grounding:
        report["grounding"] = grounding_agreement(cfg, manifest, pipeline, grounding)
    write_json(out_dir / "metrics.json", report)
    (out_dir / "summary.md").write_text(cfg.with_data_notice(summary_markdown(report)), encoding="utf-8")
    return report


def grounding_agreement(
    cfg: ExperimentConfig, manifest: pd.DataFrame, pipeline: AssessmentPipeline, n: int
) -> dict[str, Any]:
    """IoU and pointing game of the recognition evidence against human answer regions."""
    from .external_data import index_images, load_external, unseen_only

    spec = cfg.external_datasets().get("grounding")
    if not spec:
        return {"skipped": "paths.external.grounding is not configured"}
    frame = load_external("grounding", spec)
    frame, _ = unseen_only(frame, set(manifest["image_id"].astype(str)))
    frame = frame[frame["proxy_unrecognizability"] == 0]
    paths = index_images(spec["images"] if isinstance(spec["images"], list) else [spec["images"]])
    frame = frame[frame["image"].isin(paths)]
    frame = frame.sample(n=min(n, len(frame)), random_state=cfg.seed)
    import json

    polygons = {}
    for file in spec["annotations"] if isinstance(spec["annotations"], list) else [spec["annotations"]]:
        content = json.loads(Path(file).read_text(encoding="utf-8"))
        items = content.items() if isinstance(content, dict) else ((r.get("image"), r) for r in content)
        for key, record in items:
            polygons[Path(str(key)).name] = record
    results = []
    for row in frame.itertuples():
        rgb = decode_rgb(paths[row.image].read_bytes())
        maps = gradient_maps(pipeline, rgb, UNRECOGNIZABILITY, sign=-1.0)  # evidence for "recognizable"
        record = polygons.get(row.image, {})
        mask = region_mask(record.get("answer_grounding"), row.width, row.height, maps["gradcam"].shape)
        if not mask.any():
            continue
        cam, prior = maps["gradcam"], centre_prior(mask.shape)
        peak = np.unravel_index(int(np.argmax(cam)), cam.shape)
        prior_peak = np.unravel_index(int(np.argmax(prior)), prior.shape)
        results.append(
            {
                "image": row.image,
                "iou": iou(cam >= 0.5, mask),
                "pointing_hit": bool(mask[peak]),
                "centre_prior_iou": iou(prior >= 0.5, mask),
                "centre_prior_hit": bool(mask[prior_peak]),
                "region_share": float(mask.mean()),
            }
        )
    table = pd.DataFrame(results)
    if table.empty:
        return {"photos": 0}
    from .stats import wilson_interval

    return {
        "photos": len(table),
        "mean_iou": float(table["iou"].mean()),
        "mean_iou_centre_prior": float(table["centre_prior_iou"].mean()),
        "pointing_game": wilson_interval(int(table["pointing_hit"].sum()), len(table)),
        "pointing_game_centre_prior": wilson_interval(int(table["centre_prior_hit"].sum()), len(table)),
    }


def summary_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Explanations for bundle {report['bundle']}", "", f"Method: {report['method']}.", ""]
    if "coefficients" in report:
        targets = list(report["coefficients"])
        features = list(report["coefficients"][targets[0]])
        lines += ["| Feature | " + " | ".join(targets) + " |", "|---" * (len(targets) + 1) + "|"]
        for feature in features:
            lines.append(
                f"| {feature} | "
                + " | ".join(f"{report['coefficients'][t][feature]:+.2f}" for t in targets)
                + " |"
            )
        lines += [
            "",
            "Each coefficient is per standard deviation of the feature; the sign gives the direction.",
        ]
        return "\n".join(lines)
    for target, sheet in report["sheets"].items():
        lines += [f"## {target}", "", f"![{target}]({sheet})", ""]
    g = report.get("grounding")
    if g and g.get("photos"):
        lines += [
            "## Does the model look at the object? (unseen VizWiz-VQA-Grounding photos)",
            "",
            "| Measure | Grad-CAM of the recognition evidence | Centre-prior baseline |",
            "|---|---|---|",
            f"| Mean IoU with the answer region | {g['mean_iou']:.3f} | {g['mean_iou_centre_prior']:.3f} |",
            f"| Pointing game (peak inside region) | {100 * g['pointing_game']['value']:.1f}% | "
            f"{100 * g['pointing_game_centre_prior']['value']:.1f}% |",
            "",
            f"{g['photos']:,} answerable photos. The map is the Grad-CAM of the negative "
            "unrecognizability logit, thresholded at half its maximum.",
        ]
    return "\n".join(lines)
