"""Run the EDA: tables, figures, findings and the report, in one call.

``run_eda`` works at two levels and decides by what it is given:

* without a manifest it reads the two label files and writes the label analysis;
* with a manifest it adds the photo analysis (files, sizes, compression, brightness,
  sharpness, duplicates, example sheets).

Everything lands under ``<work_dir>/eda``: ``eda_report.html`` and ``eda_report.md``,
``findings.md``, ``eda_summary.json``, ``figures/`` and ``tables/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ...constants import HANDCRAFTED_FEATURES
from ...imaging import Limits
from ..config import SYNTHETIC_NOTICE, ExperimentConfig
from ..envinfo import utc_now, write_json
from . import collections as collections_module
from . import figures, labels, photos, sheets, signal
from .data import LABEL_NAMES, LABELS, EdaData, from_label_files, from_manifest
from .findings import (
    Finding,
    collection_findings,
    file_findings,
    label_findings,
    measurement_findings,
)
from .report import Exhibit, Report, Section, TableBlock, display, findings_markdown, to_html, to_markdown

FIGURES, TABLES = "figures", "tables"
CACHE_NAME = "photo_measurements.csv"


def _prepare(out_dir: Path) -> tuple[Path, Path]:
    """Empty the output folders of a previous run. The measurement cache is kept."""
    figures_dir, tables_dir = out_dir / FIGURES, out_dir / TABLES
    for folder, patterns in ((figures_dir, ("*.png", "*.jpg")), (tables_dir, ("*.csv",))):
        folder.mkdir(parents=True, exist_ok=True)
        for pattern in patterns:
            for old in folder.glob(pattern):
                old.unlink()
    for pattern in ("*.png", "*.csv"):  # files that earlier versions wrote next to the report
        for old in out_dir.glob(pattern):
            if old.name != CACHE_NAME:
                old.unlink()
    return figures_dir, tables_dir


def _interval(frame: pd.DataFrame, low: str, high: str, scale: float = 100.0, unit: str = "%") -> list[str]:
    return [
        "" if not (np.isfinite(a) and np.isfinite(b)) else f"{scale * a:.1f}{unit} to {scale * b:.1f}{unit}"
        for a, b in zip(frame[low], frame[high], strict=True)
    ]


# Sections from the labels
def _label_sections(data: EdaData, tables: dict[str, pd.DataFrame]) -> list[Section]:
    dev = data.development_name
    sections: list[Section] = []

    sections.append(
        Section(
            "The data",
            "VizWiz Image Quality Issues: photos taken by blind people, each marked by five crowd workers. "
            "A record holds, per photo, how many of the five chose each flaw category and how many found "
            "the content unrecognizable. The official validation photos are this project's holdout.",
            tables=[
                TableBlock(
                    "Photos",
                    display(tables["dataset_overview"], {"item": ("", "text"), "photos": ("Photos", "int")}),
                    "dataset_overview.csv",
                ),
                TableBlock(
                    "Checks on the label files",
                    display(
                        tables["label_checks"], {"check": ("Check", "text"), "value": ("Result", "auto")}
                    ),
                    "label_checks.csv",
                ),
            ],
        )
    )

    balance = tables["class_balance"].copy()
    balance["interval"] = _interval(balance, "ci_low", "ci_high")
    balance["label"] = balance["label"].map(LABEL_NAMES)
    sections.append(
        Section(
            "Class balance",
            "How often each of the three predicted labels occurs. The holdout row is description only.",
            figures=[Exhibit(f"{FIGURES}/fig01_class_balance.png", "Label prevalence in each partition.")],
            tables=[
                TableBlock(
                    "Prevalence by partition",
                    display(
                        balance,
                        {
                            "partition": ("Partition", "text"),
                            "label": ("Label", "text"),
                            "photos": ("Photos", "int"),
                            "positives": ("Positive", "int"),
                            "prevalence": ("Prevalence", "pct"),
                            "interval": ("95% interval", "text"),
                        },
                    ),
                    "class_balance.csv",
                )
            ],
        )
    )

    prevalence = tables["category_prevalence"]
    sections.append(
        Section(
            "What the annotators marked",
            "The annotators could mark eight flaw categories, several per photo. This project predicts "
            "blur and darkness, and whether the photo is unrecognizable; the other categories are context.",
            figures=[
                Exhibit(
                    f"{FIGURES}/fig02_flaw_categories.png",
                    f"Share of {dev} photos with each mark. Blue: what this project predicts.",
                )
            ],
            tables=[
                TableBlock(
                    f"Votes per category, {dev} photos",
                    display(
                        prevalence[prevalence["group"] == dev],
                        {
                            "name": ("Category", "text"),
                            "mean_votes": ("Mean votes of 5", "f2"),
                            "share_1plus": ("At least 1 vote", "pct"),
                            "share_2plus": ("At least 2", "pct"),
                            "share_3plus": ("At least 3", "pct"),
                        },
                    ),
                    "category_prevalence.csv",
                )
            ],
        )
    )

    agreement = tables["agreement"]
    sections.append(
        Section(
            "Annotator agreement",
            "How far the five annotators agree. Fleiss' kappa corrects the raw agreement for the agreement "
            "expected by chance: 0 is chance, 1 is full agreement.",
            figures=[
                Exhibit(
                    f"{FIGURES}/fig03_votes.png",
                    "Votes out of five for the three predicted labels. Blue bars count as positive under the project's rules.",
                ),
                Exhibit(f"{FIGURES}/fig04_agreement.png", "Fleiss' kappa for every category."),
            ],
            tables=[
                TableBlock(
                    f"Agreement, {dev} photos",
                    display(
                        agreement[agreement["group"] == dev],
                        {
                            "name": ("Category", "text"),
                            "fleiss_kappa": ("Fleiss' kappa", "f2"),
                            "pairwise_agreement": ("Annotator pairs that agree", "pct"),
                            "unanimous_share": ("All five agree", "pct"),
                            "split_share": ("Split 2 to 3", "pct"),
                        },
                    ),
                    "agreement.csv",
                )
            ],
            notes=[
                "By the usual reading of kappa (Landis and Koch), 0.21 to 0.40 is fair and 0.41 to 0.60 moderate agreement."
            ],
        )
    )

    rule = tables["vote_rule"]
    wide = (
        rule[rule["group"] == dev]
        .pivot(index="label", columns="min_votes", values="prevalence")
        .reindex(list(LABELS))
        .reset_index()
    )
    wide["label"] = wide["label"].map(LABEL_NAMES)
    wide["rule"] = [f"{data.label_rule(label)} of 5" for label in LABELS]
    columns: dict[Any, tuple[str, str]] = {"label": ("Label", "text"), "rule": ("Project rule", "text")}
    columns.update({votes: (f"At least {votes}", "pct") for votes in range(1, 6)})
    sections.append(
        Section(
            "The vote rule",
            "A label becomes positive from a minimum number of votes. The table shows how much the choice "
            "of that minimum changes the share of positive photos.",
            figures=[
                Exhibit(
                    f"{FIGURES}/fig05_vote_rule.png",
                    "Share of positive photos for every possible minimum number of votes. Rings mark the project's rules.",
                )
            ],
            tables=[
                TableBlock(f"Positive {dev} photos by minimum votes", display(wide, columns), "vote_rule.csv")
            ],
            notes=[
                "The dataset authors count a photo as unrecognizable from 2 votes. This project asks for a majority, 3 of 5."
            ],
        )
    )

    overlap = tables["label_overlap"]
    sections.append(
        Section(
            "Label overlap",
            "Every combination of the three labels.",
            figures=[Exhibit(f"{FIGURES}/fig06_label_overlap.png", f"Label combinations in the {dev} data.")],
            tables=[
                TableBlock(
                    f"Combinations, {dev} photos",
                    display(
                        overlap[overlap["group"] == dev].sort_values("photos", ascending=False),
                        {
                            "combination": ("Combination", "text"),
                            "photos": ("Photos", "int"),
                            "share": ("Share", "pct"),
                        },
                    ),
                    "label_overlap.csv",
                )
            ],
        )
    )

    by_flaw = tables["unrecognizable_by_flaw"]
    advice = tables["advice_coverage"]
    other = tables["flaws_without_advice"]
    sections.append(
        Section(
            "What makes a photo unrecognizable",
            "Two questions per mark: how many unrecognizable photos carry it (how much of the problem advice "
            "about it could reach), and how many photos carrying it are unrecognizable (how alarming it is).",
            figures=[
                Exhibit(
                    f"{FIGURES}/fig07_unrecognizable_by_flaw.png",
                    "Left: share of unrecognizable photos with each mark. Right: share of photos with the mark that are unrecognizable. Blue: marks the app has advice for.",
                ),
                Exhibit(
                    f"{FIGURES}/fig08_unrecognizable_by_votes.png",
                    "Share of unrecognizable photos by the number of annotators who marked blur or darkness.",
                ),
            ],
            tables=[
                TableBlock(
                    f"Marks and unrecognizable photos, {dev} data",
                    display(
                        by_flaw[by_flaw["group"] == dev].sort_values("coverage", ascending=False),
                        {
                            "name": ("Mark", "text"),
                            "photos_with": ("Photos with it", "int"),
                            "rate_with": ("Of those, unrecognizable", "pct"),
                            "rate_without": ("Unrecognizable without it", "pct"),
                            "risk_ratio": ("Ratio", "f1"),
                            "coverage": ("Unrecognizable photos with it", "pct"),
                        },
                    ),
                    "unrecognizable_by_flaw.csv",
                ),
                TableBlock(
                    "Which advice could apply to an unrecognizable photo",
                    display(
                        advice,
                        {
                            "group": ("Data", "text"),
                            "case": ("Labels on the photo", "text"),
                            "photos": ("Photos", "int"),
                            "share_of_unrecognizable": ("Share of unrecognizable", "pct"),
                        },
                    ),
                    "advice_coverage.csv",
                ),
                TableBlock(
                    f"Unrecognizable {dev} photos with neither label: what else was marked",
                    display(
                        other[other["group"] == dev].sort_values("share", ascending=False),
                        {"name": ("Mark", "text"), "photos": ("Photos", "int"), "share": ("Share", "pct")},
                    ),
                    "flaws_without_advice.csv",
                ),
            ],
        )
    )

    comparison = tables["split_comparison"].copy()
    comparison["interval"] = _interval(comparison, "ci_low_points", "ci_high_points", scale=1.0, unit="")
    sizes = tables["subgroup_sizes"]
    sections.append(
        Section(
            f"{dev.capitalize()} data and holdout",
            "The holdout is described here and used for nothing else. The comparison shows whether it looks "
            f"like the {dev} data; the second table shows how precise a result on each analysis group can be.",
            tables=[
                TableBlock(
                    "Label prevalence",
                    display(
                        comparison,
                        {
                            "label": ("Label", "text"),
                            f"{dev}_prevalence": (dev.capitalize(), "pct"),
                            "holdout_prevalence": ("Holdout", "pct"),
                            "difference_points": ("Difference, points", "points"),
                            "interval": ("95% interval", "text"),
                            "p_value": ("p", "p"),
                        },
                    ),
                    "split_comparison.csv",
                ),
                TableBlock(
                    "Analysis groups and the precision they allow",
                    display(
                        sizes,
                        {
                            "data": ("Data", "text"),
                            "group": ("Group", "text"),
                            "photos": ("Photos", "int"),
                            "half_width_at_80": ("± points at a rate of 80%", "f1"),
                            "half_width_at_50": ("± points at 50%", "f1"),
                        },
                    ),
                    "subgroup_sizes.csv",
                ),
            ],
            notes=[
                "The p-value comes from a two-proportion test and is descriptive: nothing is decided from it. "
                "The ± columns are half the width of a 95% Wilson interval."
            ],
        )
    )
    return sections


# Sections from the photos
def _file_sections(data: EdaData, tables: dict[str, pd.DataFrame], figure_names: set[str]) -> list[Section]:
    dev = data.development_name
    limits = tables["input_limits"]
    edges = tables["long_edge"]
    size_figures = [
        Exhibit(f"{FIGURES}/fig09_dimensions.png", f"Resolution and aspect ratio of the {dev} photos.")
    ]
    size_figures.append(
        Exhibit(
            f"{FIGURES}/fig10_long_edge.png", "Long edge of the photos against the two model input sizes."
        )
    )
    sections = [
        Section(
            "Files",
            "Whether the image files on disk match the label files.",
            tables=[
                TableBlock(
                    "File check",
                    display(tables["integrity"], {"item": ("", "text"), "count": ("Count", "int")}),
                    "integrity.csv",
                )
            ],
        ),
        Section(
            "Photo sizes and formats",
            "Sizes are as a viewer shows the photo, after the EXIF rotation. The models see every photo "
            "resized to a long edge of 320 or 480 pixels, without cropping.",
            figures=size_figures,
            tables=[
                TableBlock(
                    f"Size summary, {dev} photos",
                    display(
                        tables["dimensions"].assign(
                            measure=tables["dimensions"]["measure"].map(photos.SIZE_MEASURES)
                        ),
                        {
                            "measure": ("Measure", "text"),
                            "min": ("Min", "auto"),
                            "p05": ("5th pct.", "auto"),
                            "median": ("Median", "auto"),
                            "p95": ("95th pct.", "auto"),
                            "max": ("Max", "auto"),
                        },
                    ),
                    "dimensions.csv",
                ),
                TableBlock(
                    "Most common sizes",
                    display(
                        tables["common_sizes"],
                        {
                            "width_x_height": ("Width x height", "text"),
                            "photos": ("Photos", "int"),
                            "share": ("Share", "pct"),
                        },
                    ),
                    "common_sizes.csv",
                ),
                TableBlock(
                    "Orientation",
                    display(
                        tables["orientation"],
                        {
                            "orientation": ("Orientation", "text"),
                            "photos": ("Photos", "int"),
                            "share": ("Share", "pct"),
                            "exif_rotated": ("Stored rotated", "int"),
                        },
                    ),
                    "orientation.csv",
                ),
                TableBlock(
                    "What resizing does",
                    display(
                        edges,
                        {
                            "model_long_edge": ("Model long edge", "int"),
                            "shrunk": ("Shrunk", "int"),
                            "unchanged": ("Unchanged", "int"),
                            "enlarged": ("Enlarged", "int"),
                            "median_shrink_factor": ("Median long edge / model size", "f1"),
                        },
                    ),
                    "long_edge.csv",
                ),
                TableBlock(
                    "Photos the service's input limits would refuse",
                    display(
                        limits,
                        {
                            "group": ("Data", "text"),
                            "check": ("Limit", "text"),
                            "photos": ("Photos", "int"),
                            "share": ("Share", "pct"),
                        },
                    ),
                    "input_limits.csv",
                ),
            ],
        ),
    ]
    duplicate_figures = (
        [Exhibit(f"{FIGURES}/fig16_duplicates.jpg", "Confirmed duplicate pairs, side by side.")]
        if "fig16_duplicates.jpg" in figure_names
        else []
    )
    sections.append(
        Section(
            "Duplicates",
            "The same photo twice, as an identical file or as a re-saved or resized copy. A duplicate group "
            "must stay on one side of every split, or a model is tested on a photo it was trained on.",
            figures=duplicate_figures,
            tables=[
                TableBlock(
                    "Duplicate check",
                    display(tables["duplicates"], {"item": ("", "text"), "count": ("Count", "int")}),
                    "duplicates.csv",
                )
            ],
            notes=["Every pair is listed in `manifest/duplicate_pairs.csv`."],
        )
    )
    return sections


def _measurement_sections(data: EdaData, tables: dict[str, pd.DataFrame]) -> list[Section]:
    dev = data.development_name
    by_label = tables["measures_by_label"].copy()
    by_label["label"] = by_label["label"].map(LABEL_NAMES)
    by_label["group"] = np.where(by_label["positive"] == 1, "with the label", "without")
    columns: dict[str, tuple[str, str]] = {
        "label": ("Label", "text"),
        "group": ("Photos", "text"),
        "photos": ("Count", "int"),
        "luminance_median": ("Luminance", "f2"),
        "dark_pixel_fraction_median": ("Dark-pixel fraction", "f2"),
        "contrast_median": ("Contrast", "f2"),
        "laplacian_variance_median": ("Laplacian variance", "f1"),
        "gradient_strength_median": ("Gradient strength", "f1"),
    }
    signal_table = tables["measure_signal"]
    wide = signal_table.pivot(index="measure", columns="label", values="auc")
    order = [m for m in signal.MEASURES if m in wide.index]
    wide = wide.reindex(order).reset_index()
    wide["measure"] = wide["measure"].map(figures.MEASURE_NAMES)
    wide["kind"] = ["model feature" if m in HANDCRAFTED_FEATURES else "file fact" for m in order]
    return [
        Section(
            "Compression of the released photos",
            "How strongly the dataset's JPEG files are already compressed. The quality is estimated from each "
            "file's quantization table, on the scale of the encoder used in the compression experiment.",
            figures=[
                Exhibit(
                    f"{FIGURES}/fig11_jpeg.png",
                    "Estimated JPEG quality with the experiment's levels marked, and the chroma subsampling in use.",
                )
            ],
            tables=[
                TableBlock(
                    f"Compression, {dev} photos",
                    pd.DataFrame(
                        {
                            "": tables["jpeg"]["item"],
                            "Value": [
                                f"{100.0 * value:.1f}%" if kind == "share" else f"{value:,.0f}"
                                for value, kind in zip(
                                    tables["jpeg"]["value"], tables["jpeg"]["kind"], strict=True
                                )
                            ],
                        }
                    ),
                    "jpeg.csv",
                )
            ],
            notes=[
                "Cameras often use their own tables, so the estimate is the standard quality whose table is closest. In `jpeg.csv` the shares are fractions of 1."
            ],
        ),
        Section(
            "Brightness and sharpness by label",
            "The five handcrafted measures, computed with the models' own code at a 480-pixel long edge, "
            "for photos with and without each label.",
            figures=[
                Exhibit(
                    f"{FIGURES}/fig12_brightness_sharpness.png",
                    "Luminance by darkness label and sharpness by blur label.",
                )
            ],
            tables=[
                TableBlock(f"Medians, {dev} photos", display(by_label, columns), "measures_by_label.csv")
            ],
        ),
        Section(
            "What each measure says about each label",
            "The AUC of one measure taken alone: the chance that a random positive photo has a higher value "
            "than a random negative one. 0.5 is no information; below 0.5 the measure is lower for positive photos.",
            figures=[
                Exhibit(
                    f"{FIGURES}/fig13_feature_signal.png",
                    "Separation by a single measure, folded so that 0.5 is chance and 1 is perfect. Arrows give the direction.",
                ),
                Exhibit(
                    f"{FIGURES}/fig14_feature_correlation.png",
                    "Spearman correlation between the five model features.",
                ),
            ],
            tables=[
                TableBlock(
                    f"AUC of each measure alone, {dev} photos",
                    display(
                        wide,
                        {
                            "measure": ("Measure", "text"),
                            "kind": ("Kind", "text"),
                            "blur": ("Blur", "f2"),
                            "darkness": ("Darkness", "f2"),
                            "unrecognizable": ("Unrecognizable", "f2"),
                        },
                    ),
                    "measure_signal.csv",
                )
            ],
            notes=["This describes the data. It is not a model and uses no holdout photo."],
        ),
    ]


# Run
def run_eda(
    cfg: ExperimentConfig,
    manifest: pd.DataFrame | None = None,
    *,
    workers: int = 4,
    progress: bool = True,
    with_image_stats: bool = True,
    sample: int | None = None,
    also: list[str] | None = None,
    refresh: bool = False,
    examples: bool = True,
) -> dict[str, Any]:
    """Write the EDA and return its summary (also saved as ``eda_summary.json``)."""
    if sample is not None and sample < 1:
        raise ValueError("--sample must be at least 1")
    out_dir = cfg.dir("eda")
    figures_dir, tables_dir = _prepare(out_dir)
    data = from_manifest(cfg, manifest) if manifest is not None else from_label_files(cfg)
    confidence = float(cfg.section("evaluation")["confidence"])
    dev = data.development_name
    extra = collections_module.parse_collections(cfg, also)

    # Labels
    tables: dict[str, pd.DataFrame] = {
        "dataset_overview": labels.dataset_overview(data),
        "label_checks": labels.label_checks(data),
        "class_balance": labels.class_balance(data, confidence),
        "category_prevalence": labels.category_prevalence(data),
        "vote_distribution": labels.vote_distribution(data),
        "agreement": labels.agreement(data),
        "vote_rule": labels.vote_rule(data),
        "label_overlap": labels.label_overlap(data),
        "unrecognizable_by_flaw": labels.unrecognizable_by_flaw(data, confidence),
        "unrecognizable_by_votes": labels.unrecognizable_by_votes(data, confidence),
        "advice_coverage": labels.advice_coverage(data),
        "flaws_without_advice": labels.flaws_without_advice(data),
        "vote_correlation": labels.vote_correlation(data),
        "split_comparison": labels.split_comparison(data, confidence),
        "subgroup_sizes": labels.subgroup_sizes(data, confidence),
    }
    figures.class_balance(tables["class_balance"], data, figures_dir / "fig01_class_balance.png")
    figures.flaw_categories(tables["category_prevalence"], data, figures_dir / "fig02_flaw_categories.png")
    figures.votes(tables["vote_distribution"], data, figures_dir / "fig03_votes.png")
    figures.agreement(tables["agreement"], data, figures_dir / "fig04_agreement.png")
    figures.vote_rule(tables["vote_rule"], data, figures_dir / "fig05_vote_rule.png")
    figures.label_overlap(tables["label_overlap"], data, figures_dir / "fig06_label_overlap.png")
    figures.unrecognizable_by_flaw(
        tables["unrecognizable_by_flaw"],
        tables["class_balance"],
        data,
        figures_dir / "fig07_unrecognizable_by_flaw.png",
    )
    figures.unrecognizable_by_votes(
        tables["unrecognizable_by_votes"], data, figures_dir / "fig08_unrecognizable_by_votes.png"
    )
    findings: list[Finding] = label_findings(data, tables)
    sections = _label_sections(data, tables)
    notices: list[str] = []
    measurement_info: dict[str, Any] | None = None
    merged = pd.DataFrame()

    # Photos
    if data.from_manifest:
        limits = Limits()
        tables["integrity"] = photos.integrity(cfg, data)
        tables["dimensions"] = photos.dimension_summary(data)
        tables["orientation"] = photos.orientation_counts(data)
        tables["common_sizes"] = photos.common_sizes(data)
        tables["input_limits"] = photos.input_limits(data, limits)
        tables["long_edge"] = photos.long_edge_summary(data)
        tables["duplicates"] = photos.duplicates_summary(cfg, data)
        figures.dimensions(data, figures_dir / "fig09_dimensions.png")
        figures.long_edge(data, figures_dir / "fig10_long_edge.png")
        if examples:
            sheets.duplicate_sheet(
                cfg, data, photos.duplicate_pairs(cfg), figures_dir / "fig16_duplicates.jpg"
            )
        written = {p.name for p in figures_dir.iterdir()}
        findings += file_findings(data, tables, limits)
        sections += _file_sections(data, tables, written)

        if with_image_stats:
            measured, measurement_info = photos.measure_photos(
                cfg, data, out_dir, workers=workers, progress=progress, sample=sample, refresh=refresh
            )
            merged = photos.development_measurements(data, measured)
            if measurement_info["sampled"]:
                notices.append(
                    f"The photo measurements (compression, brightness, sharpness) cover a random sample of "
                    f"{measurement_info['measured']:,} of {measurement_info['readable_photos']:,} readable photos "
                    f"(seed {cfg.seed}). Run `rr eda` without `--sample` to measure all of them."
                )
            unmeasured = measurement_info["requested"] - measurement_info["measured"]
            if unmeasured:
                notices.append(
                    f"{unmeasured:,} photos that the manifest lists as readable could not be measured: their "
                    "files are missing or cannot be decoded now. Rebuild the manifest if the photos have moved."
                )
            if len(merged):
                tables["jpeg"] = photos.jpeg_summary(merged)
                tables["measures_by_label"] = photos.measures_by_label(merged)
                tables["measure_signal"] = signal.measure_signal(merged)
                tables["measure_correlation"] = signal.measure_correlation(merged)
                qualities = [int(q) for q in cfg.section("jpeg")["qualities"]]
                figures.jpeg(merged, qualities, data, figures_dir / "fig11_jpeg.png")
                figures.brightness_sharpness(merged, figures_dir / "fig12_brightness_sharpness.png")
                figures.measure_signal(
                    tables["measure_signal"], data, figures_dir / "fig13_feature_signal.png"
                )
                figures.correlation(
                    tables["measure_correlation"],
                    figures.MEASURE_NAMES,
                    "How the five model features move together",
                    f"Spearman correlation, {dev} photos",
                    figures_dir / "fig14_feature_correlation.png",
                )
                findings += measurement_findings(data, tables, merged, qualities)
                sections += _measurement_sections(data, tables)
        else:
            notices.append(
                "The per-photo measurements were skipped (`--skip-image-stats`), so the sections on "
                "compression, brightness and sharpness are missing."
            )

        if examples:
            used = sheets.example_sheets(cfg, data, figures_dir)
            if len(used):
                tables["example_photos"] = used
                sections.append(
                    Section(
                        "Example photos",
                        f"What photos with each label look like: random {dev} photos, drawn with seed {cfg.seed}.",
                        figures=[
                            Exhibit(f"{FIGURES}/{sheet}", str(group))
                            for sheet, group in used.drop_duplicates("sheet")[["sheet", "group"]].itertuples(
                                index=False, name=None
                            )
                        ],
                        notes=[
                            "These are private photos from people's homes. Look at every example before it goes on a "
                            "slide, and replace any that shows a person, an address, a card or a screen: "
                            "`example_photos.csv` lists the files used."
                        ],
                    )
                )
    else:
        notices.append(
            "This run read the label files only. The photo sections (files, sizes, compression, brightness, "
            "sharpness, duplicates, examples) appear once `rr manifest` has read the photos and `rr eda` is run again."
        )

    # Other image collections
    if extra:
        rows = []
        reference: str | None = None
        if len(merged):
            reference = f"VizWiz {dev}"
            rows.append(
                collections_module.summary_row(
                    reference, collections_module.reference_frame(merged), len(merged)
                )
            )
        label_rows = []
        for collection in extra:
            frame, found = collections_module.measure_collection(
                collection, seed=cfg.seed, workers=workers, progress=progress
            )
            frame.to_csv(tables_dir / f"collection_{collection.name}.csv", index=False, lineterminator="\n")
            rows.append(collections_module.summary_row(collection.name, frame, found))
            label_rows.append(collections_module.collection_labels(collection))
        summary = pd.DataFrame(rows)
        tables["collections"] = summary
        collection_tables = []
        if "luminance_median" in summary.columns:
            figures.collections(
                summary.dropna(subset=["luminance_median"]), figures_dir / "fig17_collections.png"
            )
            collection_tables.append(
                TableBlock(
                    "Collections side by side",
                    display(
                        summary,
                        {
                            "collection": ("Collection", "text"),
                            "photos_found": ("Photos found", "int"),
                            "photos_measured": ("Measured", "int"),
                            "megapixels_median": ("Megapixels", "f1"),
                            "long_edge_median": ("Long edge", "int"),
                            "share_portrait": ("Portrait", "pct0"),
                            "luminance_median": ("Luminance", "f2"),
                            "log_sharpness_median": ("Log sharpness", "f2"),
                            "jpeg_quality_median": ("JPEG quality", "int"),
                        },
                    ),
                    "collections.csv",
                )
            )
        labelled = [frame for frame in label_rows if len(frame)]
        if labelled:
            tables["collection_labels"] = pd.concat(labelled, ignore_index=True)
            collection_tables.append(
                TableBlock(
                    "Class balance from the collections' own label files",
                    display(
                        tables["collection_labels"],
                        {
                            "collection": ("Collection", "text"),
                            "label": ("Label", "text"),
                            "photos": ("Photos", "int"),
                            "positives": ("Positive", "int"),
                            "prevalence": ("Prevalence", "pct"),
                        },
                    ),
                    "collection_labels.csv",
                )
            )
        findings += collection_findings(summary, reference)
        sections.append(
            Section(
                "Other image collections",
                "Further folders of photos, measured with the same code. Medians are over the photos measured; "
                "a large folder is sampled.",
                figures=(
                    [
                        Exhibit(
                            f"{FIGURES}/fig17_collections.png", "Brightness and sharpness of each collection."
                        )
                    ]
                    if (figures_dir / "fig17_collections.png").is_file()
                    else []
                ),
                tables=collection_tables,
            )
        )

    # Write
    for name, table in tables.items():
        table.to_csv(tables_dir / f"{name}.csv", index=False, lineterminator="\n")
    generated = utc_now()
    source_text = (
        "the manifest (labels and photos)"
        if data.from_manifest
        else "the two official label files (no photos)"
    )
    report = Report(
        "Exploratory data analysis: Retake or Read",
        [
            f"Generated {generated} from {source_text}.",
            f"Seed {cfg.seed}.",
            f"Charts show the {dev} photos unless they say otherwise.",
        ],
        notices,
        findings,
        sections,
    )
    (out_dir / "eda_report.md").write_text(cfg.with_data_notice(to_markdown(report)), encoding="utf-8")
    html_report = report
    if cfg.synthetic_data:
        html_report = Report(
            report.title, report.meta, [SYNTHETIC_NOTICE.lstrip("> "), *notices], findings, sections
        )
    (out_dir / "eda_report.html").write_text(to_html(html_report, out_dir), encoding="utf-8")
    (out_dir / "findings.md").write_text(
        cfg.with_data_notice("# EDA findings\n\n" + findings_markdown(findings)), encoding="utf-8"
    )
    summary = {
        "output_dir": str(out_dir),
        "generated_utc": generated,
        "source": data.source,
        "synthetic_data": cfg.synthetic_data,
        "report_html": str(out_dir / "eda_report.html"),
        "report_markdown": str(out_dir / "eda_report.md"),
        "findings_markdown": str(out_dir / "findings.md"),
        "photo_measurements": measurement_info,
        "notices": notices,
        "findings": [finding.to_dict() for finding in findings],
        "figures": sorted(p.name for p in figures_dir.iterdir() if p.suffix in (".png", ".jpg")),
        "tables": sorted(p.name for p in tables_dir.glob("*.csv")),
    }
    write_json(out_dir / "eda_summary.json", summary)
    return summary


def summary_text(summary: dict[str, Any]) -> str:
    """What ``rr eda`` prints: where things are, then the findings."""
    out_dir = Path(summary["output_dir"])
    lines = [
        f"EDA written to {out_dir}",
        "  eda_report.html   open in a browser: every figure, table and finding in one file",
        "  findings.md       the findings as text",
        f"  figures/          {len(summary['figures'])} figures for slides",
        f"  tables/           {len(summary['tables'])} CSV tables with every number",
        "",
    ]
    for notice in summary["notices"]:
        lines += [f"Note: {notice}", ""]
    lines.append("Findings")
    for index, finding in enumerate(summary["findings"], start=1):
        lines.append(f"{index:>2}. {finding['title']}. {finding['text']}")
    return "\n".join(lines)
