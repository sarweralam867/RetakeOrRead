"""Exploratory data analysis (SRS DR-07, evaluation plan 3.4): tables, findings, report, command.

Three layers are tested: the label tables against values worked out by hand, a whole run
on generated pictures (labels alone, then with photos), and, when the official label
files are present, the numbers the EDA guide quotes.
"""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from retake_or_read import cli
from retake_or_read.research.annotations import apply_label_rules
from retake_or_read.research.config import LabelRules, load_config
from retake_or_read.research.eda import collections, labels, photos, run_eda, signal
from retake_or_read.research.eda.data import LABEL_FILES, MANIFEST, EdaData, from_label_files
from retake_or_read.research.eda.report import (
    Exhibit,
    Report,
    Section,
    TableBlock,
    display,
    to_html,
    to_markdown,
)
from retake_or_read.research.manifest import build_manifest, load_manifest
from retake_or_read.research.stats import fleiss_kappa, wilson_interval
from retake_or_read.research.synthetic import config_overrides, generate_dataset

from .conftest import encode, make_rgb

RULES = LabelRules(2, 2, 3)
FLAW_COLUMNS = ("BLR", "BRT", "DRK", "FRM", "NON", "OBS", "OTH", "ROT")


def label_table(rows: list[dict[str, int]], split: str = "train") -> pd.DataFrame:
    """A small label table: each row gives votes; missing categories are zero."""
    records = []
    for index, row in enumerate(rows):
        record = {"image_id": f"VizWiz_{split}_{index:08d}.jpg", "official_split": split, "split": split}
        for key in FLAW_COLUMNS:
            record[f"votes_{key}"] = int(row.get(key, 0))
        record["votes_unrecognizable"] = int(row.get("UNR", 0))
        records.append(record)
    return apply_label_rules(pd.DataFrame(records), RULES)


def tiny_data() -> EdaData:
    train = label_table(
        [
            {"BLR": 5, "UNR": 4},  # blurred and unrecognizable
            {"BLR": 4, "UNR": 0},
            {"BLR": 2, "DRK": 3, "UNR": 3},  # both labels, unrecognizable
            {"DRK": 5, "UNR": 5},  # dark only, unrecognizable
            {"FRM": 3, "UNR": 3},  # neither label, unrecognizable: only general advice
            {"NON": 5},
            {"NON": 4, "BLR": 1},
            {"NON": 5, "UNR": 2},  # 2 votes: positive for the dataset authors, negative here
        ]
    )
    holdout = label_table([{"BLR": 3, "UNR": 3}, {"NON": 5}, {"DRK": 2}, {"NON": 5}], split="val")
    holdout["split"] = "holdout"
    return EdaData(pd.concat([train, holdout], ignore_index=True), LABEL_FILES, RULES, test_photos=7)


# Label tables, by hand
def test_class_balance_counts_positives_under_the_project_rules():
    balance = labels.class_balance(tiny_data()).set_index(["partition", "label"])
    assert balance.loc[("training", "blur"), "positives"] == 3  # 5, 4 and 2 votes
    assert balance.loc[("training", "darkness"), "positives"] == 2
    assert balance.loc[("training", "unrecognizable"), "positives"] == 4  # the 2-vote photo is negative
    assert balance.loc[("training", "unrecognizable"), "prevalence"] == pytest.approx(0.5)
    assert balance.loc[("holdout", "unrecognizable"), "photos"] == 4
    interval = wilson_interval(4, 8)
    assert balance.loc[("training", "unrecognizable"), "ci_low"] == pytest.approx(interval["low"])


def test_fleiss_kappa_from_vote_counts_equals_the_rater_by_rater_formula():
    votes = np.array([5, 4, 2, 0, 0, 1, 3, 5, 0, 2])
    kappa, pairwise = labels.fleiss_kappa_from_votes(votes)
    reference = fleiss_kappa([["yes"] * v + ["no"] * (5 - v) for v in votes])
    assert kappa == pytest.approx(reference["kappa"])
    assert pairwise == pytest.approx(reference["agreement"])
    assert labels.fleiss_kappa_from_votes(np.array([5, 0, 5, 0]))[0] == pytest.approx(1.0)  # always unanimous
    assert math.isnan(labels.fleiss_kappa_from_votes(np.array([0, 0, 0]))[0])  # one answer only: undefined
    assert math.isnan(labels.fleiss_kappa_from_votes(np.array([]))[0])


def test_vote_rule_table_marks_the_project_rule_and_never_rises():
    table = labels.vote_rule(tiny_data())
    training = table[table["group"] == "training"]
    for label in ("blur", "darkness", "unrecognizable"):
        rows = training[training["label"] == label].sort_values("min_votes")
        assert rows["positives"].is_monotonic_decreasing
        assert rows[rows["project_rule"]]["min_votes"].tolist() == [
            RULES.unrecognizable_min_votes if label == "unrecognizable" else 2
        ]
    unrecognizable = training[training["label"] == "unrecognizable"].set_index("min_votes")["positives"]
    assert unrecognizable[2] == 5 and unrecognizable[3] == 4


def test_what_makes_a_photo_unrecognizable():
    data = tiny_data()
    by_flaw = labels.unrecognizable_by_flaw(data)
    training = by_flaw[by_flaw["group"] == "training"].set_index("category")
    assert training.loc["BLR", "photos_with"] == 3 and training.loc["BLR", "unrecognizable_with"] == 2
    assert training.loc["BLR", "rate_with"] == pytest.approx(2 / 3)
    assert training.loc["BLR", "rate_without"] == pytest.approx(2 / 5)
    assert training.loc["BLR", "coverage"] == pytest.approx(2 / 4)
    assert training.loc["DRK", "rate_with"] == pytest.approx(1.0)
    assert training.loc["NON", "unrecognizable_with"] == 0  # the 2-vote photo is not unrecognizable

    advice = labels.advice_coverage(data)
    training_advice = advice[advice["group"] == "training"].set_index("case")["photos"]
    assert training_advice.to_dict() == {
        "blur label only": 1,
        "darkness label only": 1,
        "both labels": 1,
        "neither label (general advice only)": 1,
    }
    assert advice[advice["group"] == "training"]["share_of_unrecognizable"].sum() == pytest.approx(1.0)

    rest = labels.flaws_without_advice(data)
    framing = rest[(rest["group"] == "training") & (rest["category"] == "FRM")].iloc[0]
    assert framing["photos"] == 1 and framing["photos_in_group"] == 1

    by_votes = labels.unrecognizable_by_votes(data)
    five_dark = by_votes[
        (by_votes["group"] == "training") & (by_votes["category"] == "DRK") & (by_votes["votes"] == 5)
    ]
    assert five_dark["photos"].iloc[0] == 1 and five_dark["rate"].iloc[0] == 1.0


def test_split_comparison_is_holdout_minus_development_with_a_score_interval():
    data = tiny_data()
    row = labels.split_comparison(data).set_index("label").loc["Blur"]
    assert row["training_prevalence"] == pytest.approx(3 / 8) and row["holdout_prevalence"] == pytest.approx(
        1 / 4
    )
    assert row["difference_points"] == pytest.approx(100 * (1 / 4 - 3 / 8))
    assert row["ci_low_points"] < row["difference_points"] < row["ci_high_points"]
    pooled = 4 / 12
    z = (1 / 4 - 3 / 8) / math.sqrt(pooled * (1 - pooled) * (1 / 8 + 1 / 4))
    from scipy.stats import norm

    assert row["p_value"] == pytest.approx(2 * norm.sf(abs(z)))


def test_subgroup_precision_shrinks_with_more_photos():
    assert labels.half_width_points(96, 0.8) == pytest.approx(7.9, abs=0.1)  # the figure quoted in the guide
    assert labels.half_width_points(192, 0.8) < labels.half_width_points(96, 0.8)
    assert math.isnan(labels.half_width_points(0, 0.8))
    sizes = labels.subgroup_sizes(tiny_data()).set_index("group")
    assert sizes.loc["Unrecognizable (retake recall)", "photos"] == 1
    assert sizes.loc["Dark and recognizable (plan 8.1)", "photos"] == 1


def test_overview_and_checks_describe_the_label_files():
    data = tiny_data()
    overview = labels.dataset_overview(data).set_index("item")["photos"]
    assert overview["Official training photos with labels"] == 8
    assert overview["Official test photos (labels withheld, not used)"] == 7
    checks = labels.label_checks(data).set_index("check")["value"]
    assert checks["Photo names listed more than once"] == 0 and checks["Vote counts outside 0 to 5"] == 0
    broken = data.frame.copy()
    broken.loc[0, "votes_BLR"] = 9
    assert (
        labels.label_checks(EdaData(broken, LABEL_FILES, RULES)).set_index("check")["value"][
            "Vote counts outside 0 to 5"
        ]
        == 1
    )


# Photo measurements
@pytest.mark.parametrize("quality", [25, 50, 75, 90, 95])
def test_jpeg_quality_is_recovered_from_the_quantization_table(quality):
    facts = photos.jpeg_facts(encode(make_rgb(160, 120, seed=quality), "JPEG", quality=quality))
    assert facts["jpeg_quality"] == quality and facts["jpeg_standard_tables"] is True
    assert facts["chroma_subsampling"] == "4:2:0" and facts["progressive"] is False


def test_jpeg_facts_for_other_encodings():
    full = photos.jpeg_facts(encode(make_rgb(96, 96), "JPEG", quality=80, subsampling=0, progressive=True))
    assert full["chroma_subsampling"] == "4:4:4" and full["progressive"] is True
    gray = io.BytesIO()
    Image.fromarray(make_rgb(96, 96)).convert("L").save(gray, format="JPEG", quality=85)
    assert photos.jpeg_facts(gray.getvalue())["chroma_subsampling"] == "grayscale"
    png = photos.jpeg_facts(encode(make_rgb(96, 96), "PNG"))
    assert math.isnan(png["jpeg_quality"]) and png["chroma_subsampling"] == ""
    assert math.isnan(photos.jpeg_facts(b"not an image")["jpeg_quality"])
    custom = [min(255, 3 * v + 1) for v in photos._reference_tables()[74]]  # nobody's standard table
    quality, exact = photos.estimate_jpeg_quality(custom)
    assert 1 <= quality <= 100 and exact is False


def test_measure_bytes_uses_the_models_own_feature_code():
    from retake_or_read.features.handcrafted import handcrafted_features
    from retake_or_read.imaging import decode_rgb, resize_long_edge

    data = encode(make_rgb(800, 600, seed=3), "JPEG", quality=88)
    measured = photos.measure_bytes(data)
    expected = handcrafted_features(resize_long_edge(decode_rgb(data), photos.MEASURE_LONG_EDGE))
    assert [measured[name] for name in ("luminance", "dark_pixel_fraction", "contrast")] == pytest.approx(
        expected[:3]
    )
    assert measured["laplacian_variance"] == pytest.approx(expected[3])
    assert photos.measure_file("/nonexistent/photo.jpg") is None


def test_auc_counts_ties_as_half_and_folds_direction():
    assert signal.auc(np.array([1, 2, 3, 4]), np.array([0, 0, 1, 1])) == 1.0
    assert signal.auc(np.array([4, 3, 2, 1]), np.array([0, 0, 1, 1])) == 0.0
    assert signal.auc(np.array([1, 1, 1, 1]), np.array([0, 1, 0, 1])) == 0.5
    assert math.isnan(signal.auc(np.array([1, 2]), np.array([1, 1])))
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    values, flags = rng.normal(size=200).round(1), rng.random(200) < 0.3
    assert signal.auc(values, flags) == pytest.approx(roc_auc_score(flags, values))


# End-to-end run with synthetic images
@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("eda")
    generate_dataset(root / "data", n_train=260, n_val=90, seed=21)
    extra = root / "own_photos"
    (extra / "nested").mkdir(parents=True)
    names = []
    for index in range(6):
        picture = np.clip(make_rgb(640, 480, seed=index).astype(np.int16) + 40, 0, 255).astype(np.uint8)
        name = f"shot_{index}.jpg"
        (extra / ("nested" if index == 0 else "") / name).write_bytes(encode(picture, "JPEG", quality=70))
        names.append(name)
    (extra / "scan.png").write_bytes(encode(make_rgb(320, 200, seed=9), "PNG"))
    (extra / "damaged.jpg").write_bytes(b"\xff\xd8\xff damaged")
    (extra / "labels.csv").write_text(
        "image,blur,comment\n"
        + "".join(f"{name},{index % 2},free text\n" for index, name in enumerate(names)),
        encoding="utf-8",
    )
    return root


def config_for(root: Path, work: str, **paths):
    overrides = config_overrides(root / "data", root / work, root / "bundles")
    overrides["paths"].update(paths)
    overrides["project"] = {"seed": 5, "synthetic_data": True}
    return load_config(None, overrides)


@pytest.fixture(scope="module")
def label_run(dataset):
    cfg = config_for(dataset, "work-labels")
    return cfg, run_eda(cfg, None, progress=False)


@pytest.fixture(scope="module")
def photo_run(dataset):
    cfg = config_for(
        dataset,
        "work-photos",
        extra_image_folders={
            "own": {
                "images": str(dataset / "own_photos"),
                "labels": str(dataset / "own_photos" / "labels.csv"),
            }
        },
    )
    build_manifest(cfg, workers=2, progress=False)
    return cfg, run_eda(cfg, load_manifest(cfg), workers=2, progress=False)


def test_label_files_alone_give_the_label_analysis(label_run):
    cfg, summary = label_run
    out = Path(summary["output_dir"])
    assert summary["source"] == LABEL_FILES and summary["photo_measurements"] is None
    assert summary["figures"] == [
        "fig01_class_balance.png",
        "fig02_flaw_categories.png",
        "fig03_votes.png",
        "fig04_agreement.png",
        "fig05_vote_rule.png",
        "fig06_label_overlap.png",
        "fig07_unrecognizable_by_flaw.png",
        "fig08_unrecognizable_by_votes.png",
    ]
    for name in (
        "class_balance",
        "agreement",
        "unrecognizable_by_flaw",
        "split_comparison",
        "subgroup_sizes",
    ):
        assert (out / "tables" / f"{name}.csv").is_file(), name
    keys = [finding["key"] for finding in summary["findings"]]
    assert keys[:4] == ["data", "class_balance", "categories", "agreement"] and "advice_coverage" in keys
    assert all(finding["source"] == "labels" for finding in summary["findings"])
    assert any("label files only" in notice for notice in summary["notices"])
    assert not (cfg.work_dir / "manifest").exists()  # nothing but the report folder was created
    assert json.loads((out / "eda_summary.json").read_text())["tables"] == summary["tables"]


def test_reports_are_complete_and_the_html_stands_alone(label_run):
    _, summary = label_run
    out = Path(summary["output_dir"])
    markdown = (out / "eda_report.md").read_text(encoding="utf-8")
    assert markdown.startswith("> **Synthetic data.**")  # a dry run is marked like every other report
    assert "![Label prevalence in each partition.](figures/fig01_class_balance.png)" in markdown
    assert "## Findings" in markdown and "*What it changes:*" in markdown
    page = (out / "eda_report.html").read_text(encoding="utf-8")
    assert page.count("data:image/png;base64,") == len(summary["figures"])
    assert 'src="figures/' not in page and "<script" not in page and "http" not in page.split("</style>")[1]
    assert "<strong>Synthetic data.</strong>" in page
    assert (out / "findings.md").read_text(encoding="utf-8").count("*What it changes:*") == len(
        summary["findings"]
    )


def test_with_a_manifest_the_photo_analysis_is_added(photo_run):
    cfg, summary = photo_run
    out = Path(summary["output_dir"])
    assert summary["source"] == MANIFEST
    for name in (
        "fig09_dimensions.png",
        "fig10_long_edge.png",
        "fig11_jpeg.png",
        "fig12_brightness_sharpness.png",
        "fig13_feature_signal.png",
        "fig14_feature_correlation.png",
        "fig15_examples_blur.jpg",
        "fig15_examples_unrecognizable.jpg",
        "fig16_duplicates.jpg",
        "fig17_collections.png",
    ):
        assert name in summary["figures"], name
    keys = {finding["key"] for finding in summary["findings"]}
    assert {
        "files",
        "sizes",
        "input_limits",
        "duplicates",
        "jpeg",
        "brightness",
        "sharpness",
        "collection_own",
    } <= keys
    info = summary["photo_measurements"]
    assert info["measured"] == info["readable_photos"] == len(load_manifest(cfg)) and not info["sampled"]

    integrity = pd.read_csv(out / "tables" / "integrity.csv").set_index("item")["count"]
    assert integrity["Labelled photos"] == integrity["Labelled photos with a readable file"]
    assert integrity["Image files in train/ without a label"] == 0
    duplicates = pd.read_csv(out / "tables" / "duplicates.csv").set_index("item")["count"]
    assert duplicates["Pairs of one training and one holdout photo"] >= 2  # two were planted
    signal_table = pd.read_csv(out / "tables" / "measure_signal.csv")
    dark = signal_table[
        (signal_table["measure"] == "luminance") & (signal_table["label"] == "darkness")
    ].iloc[0]
    assert dark["direction"] == "lower" and dark["separation"] > 0.8  # darkened pictures are darker
    quality = pd.read_csv(out / "photo_measurements.csv")["jpeg_quality"]
    assert quality.between(50, 100).all()  # the generator saves at 55 to 95

    used = pd.read_csv(out / "tables" / "example_photos.csv")
    manifest = load_manifest(cfg).set_index("image_id")
    assert set(manifest.loc[used["image_id"], "split"]) <= {"fit", "tune"}  # never a holdout photo on a slide


def test_other_image_folders_are_described_beside_the_dataset(photo_run):
    _, summary = photo_run
    out = Path(summary["output_dir"])
    table = pd.read_csv(out / "tables" / "collections.csv").set_index("collection")
    assert list(table.index) == ["VizWiz development", "own"]
    assert (
        table.loc["own", "photos_found"] == 8 and table.loc["own", "photos_measured"] == 7
    )  # one file is damaged
    assert table.loc["own", "long_edge_median"] == 640
    per_photo = pd.read_csv(out / "tables" / "collection_own.csv")
    assert set(per_photo["file"]) >= {"shot_0.jpg", "scan.png", "damaged.jpg"}  # nested folders are read too
    own_labels = pd.read_csv(out / "tables" / "collection_labels.csv")
    assert own_labels.to_dict("records") == [
        {"collection": "own", "label": "blur", "photos": 6, "positives": 3, "prevalence": 0.5}
    ]


def test_measurements_are_cached_and_a_sample_can_be_topped_up(dataset):
    cfg = config_for(dataset, "work-sample")
    build_manifest(cfg, workers=2, progress=False)
    manifest = load_manifest(cfg)
    first = run_eda(cfg, manifest, workers=2, progress=False, sample=60, examples=False)
    info = first["photo_measurements"]
    assert info["sampled"] and info["measured"] == 60 and info["newly_measured"] == 60
    assert any("random sample of 60" in notice for notice in first["notices"])
    again = run_eda(cfg, manifest, workers=2, progress=False, sample=60, examples=False)
    assert again["photo_measurements"]["newly_measured"] == 0  # same seed, same photos, all cached
    full = run_eda(cfg, manifest, workers=2, progress=False, examples=False)
    assert full["photo_measurements"]["newly_measured"] == len(manifest) - 60
    assert not any(name.startswith("fig15") or name.startswith("fig16") for name in full["figures"])
    refreshed = run_eda(cfg, manifest, workers=2, progress=False, sample=10, refresh=True, examples=False)
    assert refreshed["photo_measurements"]["newly_measured"] == 10
    with pytest.raises(ValueError):
        run_eda(cfg, manifest, sample=0)


def test_a_sample_keeps_every_label_combination_in_proportion(photo_run):
    cfg, _ = photo_run
    manifest = load_manifest(cfg)
    sample = photos.choose_sample(manifest, 120, seed=1)
    assert len(sample) == 120 and sample["image_id"].is_unique
    assert sample["image_id"].tolist() == photos.choose_sample(manifest, 120, seed=1)["image_id"].tolist()
    assert sample["image_id"].tolist() != photos.choose_sample(manifest, 120, seed=2)["image_id"].tolist()
    assert abs(sample["blur"].mean() - manifest["blur"].mean()) < 0.03
    assert len(photos.choose_sample(manifest, 10**6, seed=1)) == len(manifest)


def test_missing_and_damaged_files_are_reported_not_fatal(dataset, tmp_path):
    import shutil

    copy = tmp_path / "data"
    shutil.copytree(dataset / "data", copy)
    train = sorted((copy / "train").glob("*.jpg"))
    train[0].unlink()
    train[1].write_bytes(b"\xff\xd8\xff broken")
    (copy / "train" / "stray_photo.jpg").write_bytes(encode(make_rgb(200, 150), "JPEG"))
    cfg = load_config(None, config_overrides(copy, tmp_path / "work", tmp_path / "bundles"))
    build_manifest(cfg, workers=2, progress=False)
    summary = run_eda(cfg, load_manifest(cfg), workers=2, progress=False, examples=False)
    integrity = pd.read_csv(Path(summary["output_dir"]) / "tables" / "integrity.csv").set_index("item")[
        "count"
    ]
    assert integrity["Labelled photos whose file is missing"] == 1
    assert integrity["Labelled photos whose file cannot be decoded"] == 1
    assert integrity["Image files in train/ without a label"] == 1
    files = next(finding for finding in summary["findings"] if finding["key"] == "files")
    assert files["title"] == "Some files are missing" and "Repair the download" in files["implication"]


def test_extra_folders_never_change_the_modelling_hash(dataset):
    plain = config_for(dataset, "w")
    with_folder = config_for(dataset, "w", extra_image_folders={"own": str(dataset / "own_photos")})
    assert (
        plain.modelling_sha256() == with_folder.modelling_sha256()
    )  # a folder to describe is not a model setting
    parsed = collections.parse_collections(with_folder, ["second=/tmp/somewhere"])
    assert [(c.name, c.folder.name) for c in parsed] == [("own", "own_photos"), ("second", "somewhere")]
    for bad in (["no-equals-sign"], ["=folder"], ["name="], ["bad name=/tmp"]):
        with pytest.raises(ValueError):
            collections.parse_collections(plain, bad)
    with pytest.raises(FileNotFoundError):
        collections.list_images(dataset / "no-such-folder")


def test_every_file_the_guide_names_is_written(photo_run):
    """docs/EDA.md tells the team which figure goes on which slide; the names must exist."""
    import fnmatch
    import re

    _, summary = photo_run
    written = (
        set(summary["figures"]) | set(summary["tables"]) | {"findings.md", "eda_report.html", "eda_report.md"}
    )
    guide = (Path(__file__).resolve().parents[1] / "docs" / "EDA.md").read_text(encoding="utf-8")
    table = guide.split("## What to present")[1].split("## Findings from the official label files")[0]
    named = set(re.findall(r"`([\w*]+\.(?:png|jpg|csv|md))`", table))
    assert len(named) >= 18
    for name in named:
        assert fnmatch.filter(written, name), f"{name} is named in docs/EDA.md but not written by rr eda"
    for finding in summary["findings"]:
        for name in finding["evidence"]:
            assert name in written, f"finding {finding['key']} points at {name}"


# Report rendering
def test_report_text_is_escaped_and_numbers_are_formatted(tmp_path):
    figures = tmp_path / "figures"
    figures.mkdir()
    Image.new("RGB", (4, 4), (10, 20, 30)).save(figures / "tiny.png")
    table = display(
        pd.DataFrame(
            {
                "name": ["<b>bold</b>"],
                "share": [0.1234],
                "n": [12345.0],
                "p": [0.00004],
                "gap": [float("nan")],
            }
        ),
        {
            "name": ("Name", "text"),
            "share": ("Share", "pct"),
            "n": ("N", "int"),
            "p": ("p", "p"),
            "gap": ("Gap", "f2"),
        },
    )
    assert table.iloc[0].tolist() == ["<b>bold</b>", "12.3%", "12,345", "< 0.001", ""]
    report = Report(
        "Title & more",
        ["Generated now."],
        ["**Careful.** Use `rr eda` again."],
        [],
        [
            Section(
                "One <section>",
                "Lead with *emphasis*.",
                [Exhibit("figures/tiny.png", "A <caption>")],
                [TableBlock("T", table, "t.csv")],
            )
        ],
    )
    page = to_html(report, tmp_path)
    assert "<b>bold</b>" not in page and "&lt;b&gt;bold&lt;/b&gt;" in page
    assert (
        "<strong>Careful.</strong>" in page and "<code>rr eda</code>" in page and "<em>emphasis</em>" in page
    )
    assert 'id="one-section"' in page and 'alt="A &lt;caption&gt;"' in page
    assert "class=num>12.3%" in page and "<title>Title &amp; more</title>" in page
    assert "| Name | Share | N | p | Gap |" in to_markdown(report)


# CLI
CONFIG = """
project: {{seed: 5, synthetic_data: true}}
paths:
  annotations: {{train: {data}/annotations/train.json, val: {data}/annotations/val.json}}
  images: {{train: {data}/train, val: {data}/val}}
  work_dir: {work}
  bundles_dir: {work}/bundles
expected: {{}}
"""


def test_rr_eda_runs_on_label_files_before_any_manifest(dataset, tmp_path, capsys):
    config = tmp_path / "experiment.yaml"
    config.write_text(
        CONFIG.format(data=(dataset / "data").as_posix(), work=(tmp_path / "work").as_posix()),
        encoding="utf-8",
    )
    assert cli.main(["eda", "--config", str(config), "--labels-only", "--no-progress"]) == 0
    printed = capsys.readouterr()
    assert "eda_report.html" in printed.out and " 1. What the data is." in printed.out
    assert (tmp_path / "work" / "eda" / "eda_report.html").is_file()

    assert (
        cli.main(["eda", "--config", str(config), "--no-progress"]) == 0
    )  # no manifest: falls back and says so
    assert "No manifest yet" in capsys.readouterr().err

    assert cli.main(["manifest", "--config", str(config), "--no-progress", "--workers", "2"]) == 0
    capsys.readouterr()
    code = cli.main(
        [
            "eda",
            "--config",
            str(config),
            "--no-progress",
            "--sample",
            "40",
            "--no-examples",
            "--also",
            f"own={dataset / 'own_photos'}",
        ]
    )
    printed = capsys.readouterr()
    assert code == 0 and "random sample of 40" in printed.out and "Collection 'own'" in printed.out
    stale = tmp_path / "work" / "eda" / "figures" / "old_figure.png"
    stale.write_bytes(b"x")
    assert cli.main(["eda", "--config", str(config), "--labels-only", "--no-progress"]) == 0
    assert not stale.exists()  # a new run leaves no figure of an earlier one behind
    assert (tmp_path / "work" / "eda" / "photo_measurements.csv").is_file()  # the cache survives

    assert cli.main(["eda", "--config", str(config), "--labels-only", "--also", "broken"]) == 1
    assert "NAME=FOLDER" in capsys.readouterr().err


# Notebook
NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "eda.ipynb"


def _cell_source(cell: dict) -> str:
    source = cell["source"]
    return "".join(source) if isinstance(source, list) else source


def test_the_notebook_is_stored_clean_and_calls_names_that_exist():
    import ast
    import importlib

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) >= 8
    for cell in code_cells:
        assert not cell.get("outputs") and cell.get("execution_count") is None  # no stale numbers in the file
        for node in ast.walk(ast.parse(_cell_source(cell))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("retake_or_read"):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(module, alias.name), f"{node.module}.{alias.name}"


RUN_NOTEBOOK = """
import sys
import nbformat
from nbclient import NotebookClient

notebook = nbformat.read(sys.argv[1], as_version=4)
NotebookClient(notebook, timeout=600, kernel_name="python3").execute()
text = "".join(
    output.get("text", "")
    for cell in notebook.cells if cell.cell_type == "code"
    for output in cell.get("outputs", []) if output.get("output_type") == "stream"
)
images = sum(
    1 for cell in notebook.cells if cell.cell_type == "code"
    for output in cell.get("outputs", []) if "image/png" in output.get("data", {}) or "image/jpeg" in output.get("data", {})
)
print(text)
print("IMAGES", images)
"""


@pytest.mark.slow
def test_the_notebook_runs_from_labels_to_the_photo_analysis(dataset, tmp_path):
    pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    import subprocess
    import sys

    config = tmp_path / "experiment.yaml"
    config.write_text(
        CONFIG.format(data=(dataset / "data").as_posix(), work=(tmp_path / "work").as_posix()),
        encoding="utf-8",
    )
    environment = {**os.environ, "RR_CONFIG": str(config), "RR_PROJECT": str(NOTEBOOK.parents[1])}
    done = subprocess.run(  # its own process: the kernel's warnings are not this suite's
        [sys.executable, "-W", "ignore", "-c", RUN_NOTEBOOK, str(NOTEBOOK)],
        capture_output=True,
        text=True,
        timeout=900,
        env=environment,
        cwd=tmp_path,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert "manifest audit passed: True" in done.stdout and "eda_report.html" in done.stdout
    assert int(done.stdout.rsplit("IMAGES", 1)[1]) >= 16  # label figures, photo figures and sheets were shown


# Official label files
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = Path(os.environ.get("RR_ANNOTATIONS_DIR") or PROJECT_ROOT / "data" / "vizwiz" / "annotations")
official = pytest.mark.skipif(
    not ((ANNOTATIONS / "train.json").is_file() and (ANNOTATIONS / "val.json").is_file()),
    reason="official VizWiz annotation files are not present (see scripts/download_vizwiz.py)",
)


@official
def test_label_findings_on_the_official_files(tmp_path):
    """The numbers quoted in the EDA guide. A failure means the files or the tables changed."""
    cfg = load_config(
        None,
        {
            "paths": {
                "annotations": {
                    "train": str(ANNOTATIONS / "train.json"),
                    "val": str(ANNOTATIONS / "val.json"),
                },
                "work_dir": str(tmp_path / "work"),
            }
        },
    )
    data = from_label_files(cfg)
    assert (len(data.development), len(data.holdout)) == (23_431, 7_750)

    balance = labels.class_balance(data).set_index(["partition", "label"])["positives"]
    assert balance[("training", "blur")] == 9_552 and balance[("training", "darkness")] == 1_367
    assert balance[("training", "unrecognizable")] == 2_134 and balance[("holdout", "unrecognizable")] == 751

    agreement = labels.agreement(data)
    kappa = agreement[agreement["group"] == "training"].set_index("category")["fleiss_kappa"]
    assert kappa[["BLR", "DRK", "UNR"]].round(2).tolist() == [0.41, 0.27, 0.37]

    prevalence = labels.category_prevalence(data)
    training = prevalence[prevalence["group"] == "training"].set_index("category")["share_at_rule"]
    assert training.drop(["UNR", "NON"]).idxmax() == "FRM" and training["FRM"] == pytest.approx(
        0.552, abs=5e-4
    )

    by_flaw = labels.unrecognizable_by_flaw(data)
    flaws = by_flaw[by_flaw["group"] == "training"].set_index("category")
    assert flaws.loc["DRK", "rate_with"] == pytest.approx(539 / 1367) and flaws.loc[
        "BLR", "rate_with"
    ] == pytest.approx(1575 / 9552)
    assert flaws.loc["BLR", "coverage"] == pytest.approx(1575 / 2134)

    advice = labels.advice_coverage(data)
    neither = advice[(advice["group"] == "training") & advice["case"].str.startswith("neither")].iloc[0]
    assert neither["photos"] == 273 and neither["share_of_unrecognizable"] == pytest.approx(0.128, abs=5e-4)

    rule = labels.vote_rule(data)
    unrecognizable = rule[(rule["group"] == "training") & (rule["label"] == "unrecognizable")].set_index(
        "min_votes"
    )
    assert unrecognizable.loc[2, "positives"] - unrecognizable.loc[3, "positives"] == 1_424

    comparison = labels.split_comparison(data).set_index("label")
    assert comparison.loc["Blur", "difference_points"] == pytest.approx(1.54, abs=0.01)
    assert comparison.loc["Blur", "p_value"] == pytest.approx(0.017, abs=0.001)

    sizes = labels.subgroup_sizes(data).set_index("group")["photos"]
    assert sizes["Dark and unrecognizable (plan 9)"] == 192
    assert sizes["Dark and unrecognizable, no blur label (plan 9)"] == 96
    assert sizes["Dark and recognizable (plan 8.1)"] == 284

    summary = run_eda(cfg, None, progress=False)
    assert len(summary["findings"]) == 9 and data.test_photos in (None, 8_000)
