"""The findings in words: what each table says and what it changes in the project.

Every sentence is assembled from the numbers of this run, so the text is as true for the
real dataset as for a dry run on generated pictures. A finding has two parts: the
observation with its numbers, and the consequence for the project. Slides can quote the
first and argue from the second.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from ...imaging import Limits
from .data import CATEGORY_NAME, FLAWS, LABEL_VOTES, EdaData

LABELS_SOURCE = "labels"
PHOTOS_SOURCE = "photos"


@dataclass(frozen=True)
class Finding:
    key: str
    source: str  # "labels" (from the vote counts alone) or "photos" (needs the image files)
    title: str
    text: str
    implication: str
    evidence: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def pct(value: float, digits: int = 1) -> str:
    return "n/a" if value is None or not np.isfinite(value) else f"{100.0 * float(value):.{digits}f}%"


def num(value: float) -> str:
    return f"{int(value):,}"


def _join(parts: list[str]) -> str:
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _row(frame: pd.DataFrame, **conditions: Any) -> pd.Series:
    mask = np.ones(len(frame), dtype=bool)
    for column, value in conditions.items():
        mask &= (frame[column] == value).to_numpy()
    selected = frame[mask]
    if selected.empty:
        raise KeyError(conditions)
    return selected.iloc[0]


# From the labels
def label_findings(data: EdaData, tables: dict[str, pd.DataFrame]) -> list[Finding]:
    dev_name = data.development_name
    development, holdout = data.development, data.holdout
    n_dev = len(development)
    findings: list[Finding] = []

    # 1. the data
    checks = tables["label_checks"].set_index("check")["value"]
    problems = [
        name
        for name in (
            "Photo names listed more than once",
            "Missing vote counts",
            "Vote counts outside 0 to 5",
        )
        if name in checks.index and checks[name] > 0
    ]
    if data.from_manifest:
        fit, tune = len(data.rows("fit")), len(data.rows("tune"))
        text = (
            f"The project works with {num(n_dev)} development photos ({num(fit)} for fitting, "
            f"{num(tune)} for tuning) and {num(len(holdout))} holdout photos."
        )
        if len(data.excluded):
            reasons = data.excluded["exclusion_reason"].value_counts().sort_index()
            detail = _join(
                [f"{num(count)} {str(reason).replace('_', ' ')}" for reason, count in reasons.items()]
            )
            text += (
                f" {num(len(data.excluded))} training photos are left out of fitting and tuning ({detail})."
            )
    else:
        text = (
            f"The label files cover {num(n_dev)} training and {num(len(holdout))} validation photos, "
            "each marked by five annotators."
        )
    if data.test_photos is not None:
        text += f" The official test file lists {num(data.test_photos)} photos without labels, so the project cannot use it."
    text += (
        " The labels are clean: no missing or out-of-range vote counts and no photo listed twice."
        if not problems
        else f" The labels need a look before modelling: {_join([p.lower() for p in problems])} (see `label_checks.csv`)."
    )
    findings.append(
        Finding(
            "data",
            LABELS_SOURCE,
            "What the data is",
            text,
            "The validation photos are the holdout. This report describes them, and nothing in it may be "
            "used to choose a model or a threshold from them.",
            ("dataset_overview.csv", "label_checks.csv"),
        )
    )
    if n_dev == 0:
        return findings

    # 2. class balance
    share = {label: float(development[label].mean()) for label in LABEL_VOTES}
    positives = {label: int(development[label].sum()) for label in LABEL_VOTES}
    rarest = min(positives, key=lambda label: positives[label])
    findings.append(
        Finding(
            "class_balance",
            LABELS_SOURCE,
            "The labels are unbalanced",
            f"In the {dev_name} data {pct(share['blur'])} of photos have a blur label, "
            f"{pct(share['darkness'])} a darkness label and {pct(share['unrecognizable'])} are unrecognizable "
            f"({num(positives['unrecognizable'])} photos).",
            "A model that never says Retake would look accurate, so Average Precision, class weights and a "
            f"stratified tuning split are the right tools (SRS MR-03, MR-06). The {rarest} label has the "
            f"fewest positive photos ({num(positives[rarest])}), so its results carry the widest intervals.",
            ("fig01_class_balance.png", "class_balance.csv"),
        )
    )

    # 3. what else the annotators marked
    prevalence = tables["category_prevalence"]
    dev_prevalence = prevalence[prevalence["group"] == dev_name].set_index("category")
    flaws = dev_prevalence.loc[list(FLAWS)].sort_values("share_at_rule", ascending=False)
    top = [
        f"{flaws.loc[key, 'name'].lower()} ({pct(flaws.loc[key, 'share_at_rule'])})"
        for key in flaws.index[:3]
    ]
    top_key = str(flaws.index[0])
    text = (
        f"The most common flaws are {_join(top)}, counted from two of five votes. "
        f"{pct(dev_prevalence.loc['NON', 'share_at_rule'])} of photos have at least two 'no flaw' votes."
    )
    if top_key in ("BLR", "DRK"):
        implication = (
            f"The app's advice addresses the most common flaw, {CATEGORY_NAME[top_key].lower()}. "
            "Flaws without advice are listed as limitations."
        )
    else:
        implication = (
            f"The app gives specific advice for blur and darkness only. {CATEGORY_NAME[top_key]} problems, the "
            "most common of all, get none: a limitation the evaluation plan already names and the slides should state."
        )
    findings.append(
        Finding(
            "categories",
            LABELS_SOURCE,
            "What the annotators marked",
            text,
            implication,
            ("fig02_flaw_categories.png", "category_prevalence.csv"),
        )
    )

    # 4. agreement
    agreement = tables["agreement"]
    dev_agreement = agreement[agreement["group"] == dev_name].set_index("category")
    kappa = {key: float(dev_agreement.loc[key, "fleiss_kappa"]) for key in ("BLR", "DRK", "UNR")}
    findings.append(
        Finding(
            "agreement",
            LABELS_SOURCE,
            "The annotators agree only partly",
            f"Fleiss' kappa is {kappa['BLR']:.2f} for blur, {kappa['DRK']:.2f} for darkness and "
            f"{kappa['UNR']:.2f} for unrecognizable (0 is agreement by chance, 1 is full agreement). "
            f"On blur, {pct(dev_agreement.loc['BLR', 'split_share'])} of photos split the annotators 2 to 3; "
            f"on unrecognizable, {pct(dev_agreement.loc['UNR', 'split_share'])}.",
            "Part of every label is disagreement between people, which no model can learn. Scores well "
            "below 100% are expected, and these agreement values belong beside the model results.",
            ("fig03_votes.png", "fig04_agreement.png", "agreement.csv"),
        )
    )

    # 5. the vote rule
    rule = data.label_rule("unrecognizable")
    if rule != 2:
        votes = development[LABEL_VOTES["unrecognizable"]]
        low, high = min(rule, 2), max(rule, 2)
        between = int(((votes >= low) & (votes < high)).sum())
        vote_text = "exactly 2 votes" if (low, high) == (2, 3) else f"{low} to {high - 1} votes"
        findings.append(
            Finding(
                "vote_rule",
                LABELS_SOURCE,
                "The vote rule sets the target",
                f"With the project's {rule}-vote rule {pct(share['unrecognizable'])} of {dev_name} photos are "
                f"unrecognizable; with the dataset authors' 2-vote rule it is "
                f"{pct(float(development['unrecognizable_2votes'].mean()))}. {num(between)} photos have {vote_text} "
                "and change sides between the two rules.",
                "Published scores use the 2-vote label, so they are reference points and not direct "
                "comparisons. Average Precision is reported against both labels (evaluation plan 3.3).",
                ("fig05_vote_rule.png", "vote_rule.csv"),
            )
        )

    # 6. what makes a photo unrecognizable
    by_flaw = tables["unrecognizable_by_flaw"]
    dev_flaw = by_flaw[by_flaw["group"] == dev_name].set_index("category")
    by_votes = tables["unrecognizable_by_votes"]
    base = share["unrecognizable"]
    if positives["unrecognizable"] > 0:
        rate = {key: float(dev_flaw.loc[key, "rate_with"]) for key in ("BLR", "DRK")}
        coverage = {key: float(dev_flaw.loc[key, "coverage"]) for key in ("BLR", "DRK")}
        stronger = max(rate, key=lambda key: rate[key])
        wider = max(coverage, key=lambda key: coverage[key])
        names = {"BLR": "blur", "DRK": "darkness"}
        if stronger != wider:
            lead = f"{names[stronger].capitalize()} is the stronger warning sign, {names[wider]} the more frequent one."
        else:
            lead = f"{names[stronger].capitalize()} is both the more frequent and the stronger warning sign."
        text = (
            f"{lead} {pct(rate['DRK'])} of photos with a darkness label are unrecognizable, against "
            f"{pct(rate['BLR'])} of photos with a blur label and {pct(base)} of all photos."
        )
        unanimous = {}
        for key in ("BLR", "DRK"):
            row = by_votes[
                (by_votes["group"] == dev_name) & (by_votes["category"] == key) & (by_votes["votes"] == 5)
            ]
            if len(row) and int(row["photos"].iloc[0]) > 0:
                unanimous[key] = float(row["rate"].iloc[0])
        if len(unanimous) == 2:
            text += (
                f" When all five annotators mark darkness, {pct(unanimous['DRK'], 0)} of the photos are "
                f"unrecognizable; for blur it is {pct(unanimous['BLR'], 0)}."
            )
        findings.append(
            Finding(
                "warning_signs",
                LABELS_SOURCE,
                "Blur and darkness as warning signs",
                text,
                "Both scores matter for the advice: one reaches more photos, the other is more often "
                "decisive. The rarer of the two has few examples to learn from, which is what the class "
                "weights are for.",
                (
                    "fig07_unrecognizable_by_flaw.png",
                    "fig08_unrecognizable_by_votes.png",
                    "unrecognizable_by_flaw.csv",
                ),
            )
        )

        # 7. how far the advice reaches
        advice = tables["advice_coverage"]
        dev_advice = advice[advice["group"] == dev_name].set_index("case")
        neither = dev_advice.loc["neither label (general advice only)"]
        other = tables["flaws_without_advice"]
        dev_other = other[(other["group"] == dev_name) & (other["category"] != "NON")].sort_values(
            "share", ascending=False
        )
        text = (
            f"Blur and darkness advice can reach {pct(1.0 - float(neither['share_of_unrecognizable']))} of "
            f"unrecognizable {dev_name} photos: {pct(dev_advice.loc['blur label only', 'share_of_unrecognizable'])} "
            f"have only a blur label, {pct(dev_advice.loc['darkness label only', 'share_of_unrecognizable'])} only a "
            f"darkness label and {pct(dev_advice.loc['both labels', 'share_of_unrecognizable'])} both. The other "
            f"{pct(float(neither['share_of_unrecognizable']))} ({num(neither['photos'])} photos) can only get the "
            "general retake message"
        )
        if len(dev_other) and int(neither["photos"]) > 0:
            first = dev_other.iloc[0]
            text += f"; {str(first['name']).lower()} is marked on {pct(float(first['share']), 0)} of them"
        text += "."
        uncovered = [
            key
            for key in FLAWS
            if key not in ("BLR", "DRK")
            and np.isfinite(dev_flaw.loc[key, "rate_with"])
            and dev_flaw.loc[key, "rate_with"] >= 2.0 * base
            and dev_flaw.loc[key, "coverage"] >= 0.10
        ]
        if uncovered:
            listed = _join(
                [
                    f"{CATEGORY_NAME[key].lower()} ({pct(dev_flaw.loc[key, 'rate_with'], 0)} unrecognizable, "
                    f"on {pct(dev_flaw.loc[key, 'coverage'], 0)} of unrecognizable photos)"
                    for key in uncovered
                ]
            )
            implication = (
                f"The two advice messages cover most of the problem. No specific advice exists for {listed}: "
                "a limitation to state now, and the first candidates if the advice is ever extended."
            )
        else:
            implication = (
                "The two advice messages cover most of the problem. The rest receive the general message, "
                "which is a limitation to state."
            )
        findings.append(
            Finding(
                "advice_coverage",
                LABELS_SOURCE,
                "How far the advice reaches",
                text,
                implication,
                ("fig07_unrecognizable_by_flaw.png", "advice_coverage.csv", "flaws_without_advice.csv"),
            )
        )

    # 8. development against holdout
    if len(holdout):
        comparison = tables["split_comparison"].iloc[:3]
        prevalence_column = f"{dev_name}_prevalence"
        parts = [
            f"{str(row['label']).lower()} {pct(row[prevalence_column])} against {pct(row['holdout_prevalence'])}"
            for _, row in comparison.iterrows()
        ]
        largest = comparison.loc[comparison["difference_points"].abs().idxmax()]
        text = (
            f"The holdout resembles the {dev_name} data: {_join(parts)}. The largest gap is "
            f"{abs(float(largest['difference_points'])):.1f} percentage points ({str(largest['label']).lower()})."
        )
        notable = comparison[comparison["p_value"] < 0.05]
        if len(notable):
            names = _join([str(label).lower() for label in notable["label"]])
            text += (
                f" For {names} the gap is larger than sampling alone would usually produce "
                f"(p = {float(notable['p_value'].min()):.3f}), but it is small."
            )
        findings.append(
            Finding(
                "holdout",
                LABELS_SOURCE,
                "The holdout is comparable",
                text,
                "Nothing suggests the holdout is a different population. Baselines that need a prevalence "
                "take it from the fitting partition, as planned, and the holdout stays closed until the "
                "models are frozen.",
                ("split_comparison.csv", "fig01_class_balance.png"),
            )
        )

        # 9. subgroup sizes
        sizes = tables["subgroup_sizes"].set_index("group")
        both = sizes.loc["Dark and unrecognizable (plan 9)"]
        no_blur = sizes.loc["Dark and unrecognizable, no blur label (plan 9)"]
        dark_ok = sizes.loc["Dark and recognizable (plan 8.1)"]
        if int(no_blur["photos"]) > 0:
            findings.append(
                Finding(
                    "subgroups",
                    LABELS_SOURCE,
                    "The audit subgroups are small",
                    f"The holdout has {num(both['photos'])} dark and unrecognizable photos, {num(no_blur['photos'])} "
                    f"of them without a blur label, and {num(dark_ok['photos'])} dark but recognizable photos. A "
                    f"recall of 80% measured on {num(no_blur['photos'])} photos has a 95% interval of about "
                    f"±{float(no_blur['half_width_at_80']):.0f} percentage points; on {num(both['photos'])} photos, "
                    f"±{float(both['half_width_at_80']):.0f}.",
                    "Subgroup results need their intervals beside them and cannot carry a strong claim "
                    "(evaluation plan 9 and 10.4).",
                    ("subgroup_sizes.csv",),
                )
            )
    return findings


# From the photos
def file_findings(
    data: EdaData, tables: dict[str, pd.DataFrame], limits: Limits | None = None
) -> list[Finding]:
    """Findings from the manifest: files, sizes, limits, duplicates."""
    limits = limits or Limits()
    dev_name = data.development_name
    frame = data.frame
    readable = frame["readable"].astype(bool)
    findings: list[Finding] = []

    integrity = tables["integrity"].set_index("item")["count"]
    missing = int(integrity.get("Labelled photos whose file is missing", 0))
    broken = int(integrity.get("Labelled photos whose file cannot be decoded", 0))
    text = f"{num(readable.sum())} of {num(len(frame))} labelled photos have a readable file."
    text += (
        " None is missing or damaged."
        if missing + broken == 0
        else (
            f" {num(missing)} are missing and {num(broken)} cannot be decoded (`integrity.csv` and the manifest's `error` column name them)."
        )
    )
    formats = frame.loc[readable, "format"].astype(str).value_counts()
    if len(formats) == 1:
        text += f" All are {formats.index[0]} files."
    elif len(formats) > 1:
        text += (
            " Formats: "
            + _join([f"{name} {pct(count / readable.sum())}" for name, count in formats.items()])
            + "."
        )
    rotated = int((frame.loc[readable, "exif_orientation"] != 1).sum())
    if rotated:
        text += f" {num(rotated)} photos ({pct(rotated / max(int(readable.sum()), 1))}) are stored rotated and rely on their EXIF orientation tag."
    implication = (
        "The files match the labels, so the manifest is complete."
        if missing + broken == 0
        else "Repair the download before modelling: a training photo without a readable file is excluded from fitting and tuning."
    )
    if rotated:
        implication += " The orientation tag must be applied before anything is measured, as SDD 3.2 requires and the code does."
    findings.append(
        Finding(
            "files",
            PHOTOS_SOURCE,
            "The files match the labels" if missing + broken == 0 else "Some files are missing",
            text,
            implication,
            ("integrity.csv",),
        )
    )

    dims = tables["dimensions"].set_index("measure")
    if "megapixels" in dims.index:
        sizes = tables["common_sizes"]
        orientation = tables["orientation"].set_index("orientation")
        edges = tables["long_edge"].set_index("model_long_edge")
        text = (
            f"A typical {dev_name} photo has {float(dims.loc['megapixels', 'median']):.1f} megapixels and a long "
            f"edge of {float(dims.loc['long_edge_px', 'median']):,.0f} pixels."
        )
        if len(sizes):
            text += f" The most common size is {sizes.iloc[0]['width_x_height']} ({pct(float(sizes.iloc[0]['share']), 0)} of photos)."
        shares = [
            f"{pct(float(orientation.loc[kind, 'share']), 0)} {kind}"
            for kind in ("portrait", "landscape")
            if kind in orientation.index
        ]
        if shares:
            text += f" {_join(shares).capitalize()}."
        largest = max(edges.index)
        share_shrunk = float(edges.loc[largest, "share_shrunk"])
        text += (
            f" {pct(share_shrunk)} of photos are larger than the {largest}-pixel model size; the median long edge is "
            f"{float(edges.loc[largest, 'median_shrink_factor']):.1f} times that size."
        )
        if share_shrunk >= 0.99:
            implication = (
                "Both model sizes shrink practically every photo, so fine detail such as small print is gone "
                "before a model sees it. That is what the native-resolution experiment examines (evaluation plan 7.3)."
            )
        else:
            implication = (
                f"{pct(1.0 - share_shrunk)} of photos are at or below the model size and are enlarged or left as they are. "
                "Enlarging smooths a photo, so check that the sharpness measures do not simply track photo size."
            )
        findings.append(
            Finding(
                "sizes",
                PHOTOS_SOURCE,
                "Photo sizes against the model sizes",
                text,
                implication,
                (
                    "fig09_dimensions.png",
                    "fig10_long_edge.png",
                    "dimensions.csv",
                    "common_sizes.csv",
                    "long_edge.csv",
                ),
            )
        )

    limits_table = tables["input_limits"]
    dev_limits = limits_table[limits_table["group"] == dev_name].set_index("check")
    if "refused by at least one limit" in dev_limits.index:
        refused = int(dev_limits.loc["refused by at least one limit", "photos"])
        stated = f"{limits.min_side} pixels on the shorter side, {limits.max_file_bytes / 1e6:g} MB and {limits.max_pixels / 1e6:g} million pixels"
        if refused == 0:
            text = f"No {dev_name} photo breaks the service's input limits ({stated})."
            implication = (
                "The limits of SRS IF-02 cost nothing on this dataset. Photos from current phones can still "
                "exceed the pixel limit, which stays an open decision (docs/DECISIONS.md, D-04)."
            )
        else:
            causes = [
                f"{num(row['photos'])} {check}"
                for check, row in dev_limits.iterrows()
                if check != "refused by at least one limit" and int(row["photos"]) > 0
            ]
            text = (
                f"{num(refused)} {dev_name} photos ({pct(float(dev_limits.loc['refused by at least one limit', 'share']))}) "
                f"would be refused by the service's input limits: {_join(causes)}."
            )
            implication = (
                "These photos can train a model, but the deployed service would turn the same photo away. "
                "Decide whether the limit or the training data should change (docs/DECISIONS.md, D-04)."
            )
        findings.append(
            Finding(
                "input_limits",
                PHOTOS_SOURCE,
                "The service's input limits",
                text,
                implication,
                ("input_limits.csv",),
            )
        )

    duplicates = tables["duplicates"].set_index("item")["count"]
    exact = int(duplicates.get("Duplicate pairs: exact", 0))
    near = int(duplicates.get("Duplicate pairs: near", 0))
    cross = int(duplicates.get("Pairs of one training and one holdout photo", 0))
    excluded = int(duplicates.get("Training photos excluded because they duplicate a holdout photo", 0))
    largest_group = int(duplicates.get("Largest duplicate group", 0))
    flat = next(
        (
            int(count)
            for item, count in duplicates.items()
            if str(item).startswith("Near pairs between almost uniform")
        ),
        0,
    )
    if exact + near == 0:
        text = "No duplicate photos were found."
    else:
        text = (
            f"{num(exact + near)} duplicate pairs were found: {num(exact)} with identical files and {num(near)} "
            f"re-saved or resized copies. {num(cross)} pairs join a training photo and a holdout photo"
        )
        text += (
            f"; the {num(excluded)} training photos involved are excluded from fitting and tuning."
            if excluded
            else "."
        )
    implication = (
        "A duplicate group never sits on both sides of a split (SRS DR-04). Look through "
        "`duplicate_pairs.csv` once: the matching rule was set on generated pictures and may need adjusting "
        "(docs/DECISIONS.md, D-08)."
    )
    if flat:
        implication += (
            f" {num(flat)} of the near pairs are between almost uniform photos, where two different photos can "
            "look alike to the rule: `fig16_duplicates.jpg` shows them. If they are different photos, raise "
            "`duplicates.min_texture` in the configuration and rebuild the manifest."
        )
    if largest_group > 10:
        implication += f" The largest group has {num(largest_group)} photos, which is more likely a matching artefact than a real set of copies."
    findings.append(
        Finding(
            "duplicates",
            PHOTOS_SOURCE,
            "Duplicates",
            text,
            implication,
            ("duplicates.csv", "fig16_duplicates.jpg"),
        )
    )
    return findings


def measurement_findings(
    data: EdaData, tables: dict[str, pd.DataFrame], merged: pd.DataFrame, experiment_qualities: list[int]
) -> list[Finding]:
    """Findings from the per-photo measurements."""
    findings: list[Finding] = []
    if merged.empty:
        return findings
    dev_name = data.development_name

    quality = merged["jpeg_quality"].dropna().to_numpy(dtype=np.float64)
    if quality.size:
        low, mid, high = np.percentile(quality, [5, 50, 95])
        sampling = merged["chroma_subsampling"].replace("", np.nan).dropna().value_counts()
        text = (
            f"The median estimated JPEG quality of the released photos is {mid:.0f} "
            f"(5th to 95th percentile: {low:.0f} to {high:.0f})"
        )
        if len(sampling):
            text += f", and {pct(float(sampling.iloc[0]) / float(sampling.sum()), 0)} use {sampling.index[0]} chroma subsampling"
        text += "."
        mild = [q for q in sorted(experiment_qualities, reverse=True) if q >= mid]
        strong = [q for q in sorted(experiment_qualities, reverse=True) if q < mid]
        parts = []
        if mild:
            parts.append(
                f"Re-encoding at quality {_join([str(q) for q in mild])} is no stronger than what a typical photo "
                "has already been through, so little change is expected there."
            )
        if strong:
            parts.append(f"Quality {_join([str(q) for q in strong])} adds real compression.")
        parts.append(
            "Read the compression experiment (RQ2) against this baseline, and report it with the photos' own quality."
        )
        findings.append(
            Finding(
                "jpeg",
                PHOTOS_SOURCE,
                "The photos are already compressed",
                text,
                " ".join(parts),
                ("fig11_jpeg.png", "jpeg.csv"),
            )
        )

    signal = tables["measure_signal"]

    def separation(measure: str, label: str) -> float:
        rows = signal[(signal["measure"] == measure) & (signal["label"] == label)]
        return float(rows["separation"].iloc[0]) if len(rows) else float("nan")

    by_label = tables["measures_by_label"]
    dark = by_label[by_label["label"] == "darkness"].set_index("positive")
    value = separation("luminance", "darkness")
    if np.isfinite(value) and {0, 1} <= set(dark.index):
        if value >= 0.85:
            implication = "The darkness classifier has a strong, simple signal to work with."
        elif value >= 0.70:
            implication = "A usable but imperfect signal: the darkness label reflects more than overall brightness. The example sheet shows what."
        else:
            implication = "A weak signal: annotators marked darkness on photos that are not dark on average. Look at the example sheet before trusting the feature."
        findings.append(
            Finding(
                "brightness",
                PHOTOS_SOURCE,
                "Brightness follows the darkness label",
                f"The median luminance is {float(dark.loc[1, 'luminance_median']):.2f} for photos with a darkness label and "
                f"{float(dark.loc[0, 'luminance_median']):.2f} for photos without (0 is black, 1 is white). Luminance alone "
                f"separates the two groups with an AUC of {value:.2f}.",
                implication,
                ("fig12_brightness_sharpness.png", "fig13_feature_signal.png", "measures_by_label.csv"),
            )
        )

    laplacian = separation("laplacian_variance", "blur")
    gradient = separation("gradient_strength", "blur")
    if np.isfinite(laplacian):
        values = merged["laplacian_variance"].to_numpy(dtype=np.float64)
        spread = np.log10((np.percentile(values, 99) + 1.0) / (np.percentile(values, 1) + 1.0))
        findings.append(
            Finding(
                "sharpness",
                PHOTOS_SOURCE,
                "Sharpness and the blur label",
                f"Laplacian variance alone separates blurred from other photos with an AUC of {laplacian:.2f}, "
                f"gradient strength with {gradient:.2f}. Between its 1st and 99th percentile the Laplacian variance "
                f"spans {spread:.1f} orders of magnitude.",
                "Sharpness depends on what is in the photo as well as on blur: a plain wall is never sharp. "
                "The wide range of the values is a reason to try their logarithm in the linear model "
                "(docs/DECISIONS.md, D-12).",
                ("fig12_brightness_sharpness.png", "fig13_feature_signal.png"),
            )
        )

    features = signal[(signal["label"] == "unrecognizable") & signal["model_feature"]].dropna(
        subset=["separation"]
    )
    if len(features):
        best = features.sort_values("separation", ascending=False).iloc[0]
        name = str(best["measure"]).replace("_", " ")
        if float(best["separation"]) < 0.80:
            title = "No single measure finds unrecognizable photos"
            text = f"The best of the five measures for the unrecognizable label is {name}, with an AUC of {float(best['separation']):.2f}."
            implication = (
                "Recognizability depends on content, not on one global statistic. This is the case for "
                "combining the measures in a classifier and for comparing them with CNN features (RQ1)."
            )
        else:
            title = "One measure already separates unrecognizable photos"
            text = f"{name.capitalize()} alone separates unrecognizable photos with an AUC of {float(best['separation']):.2f}."
            implication = "A strong single measure: check that the classifier improves on it, and that it is not an artefact of how the photos were collected."
        findings.append(
            Finding(
                "unrecognizable_signal",
                PHOTOS_SOURCE,
                title,
                text,
                implication,
                ("fig13_feature_signal.png", "measure_signal.csv"),
            )
        )

    bytes_blur = separation("bytes_per_pixel", "blur")
    if np.isfinite(bytes_blur) and bytes_blur >= 0.65:
        findings.append(
            Finding(
                "file_size_signal",
                PHOTOS_SOURCE,
                "File size already hints at blur",
                f"Bytes per pixel, a number read from the file without decoding it, separates blurred from other "
                f"photos with an AUC of {bytes_blur:.2f}: smooth photos compress better.",
                "A free yardstick: a blur model that does not beat this number has learned little. It also "
                "shows why re-compression can move a blur score, which RQ2 tests.",
                ("fig13_feature_signal.png", "measure_signal.csv"),
            )
        )

    matrix = tables["measure_correlation"]
    names = matrix["measure"].tolist()
    values = matrix.drop(columns=["measure"]).to_numpy(dtype=np.float64)
    pairs = [
        (abs(values[i, j]), names[i], names[j], values[i, j])
        for i in range(len(names))
        for j in range(i + 1, len(names))
        if np.isfinite(values[i, j]) and abs(values[i, j]) >= 0.8
    ]
    if pairs:
        pairs.sort(reverse=True)
        listed = _join(
            [f"{a.replace('_', ' ')} and {b.replace('_', ' ')} ({r:+.2f})" for _, a, b, r in pairs[:3]]
        )
        findings.append(
            Finding(
                "redundancy",
                PHOTOS_SOURCE,
                "Some measures repeat each other",
                f"Strong Spearman correlations in the {dev_name} data: {listed}.",
                "Correlated inputs do not hurt the predictions of a logistic regression, but they make "
                "its single weights unreliable to interpret. Do not read a weight as a feature's importance.",
                ("fig14_feature_correlation.png", "measure_correlation.csv"),
            )
        )
    return findings


def collection_findings(summary: pd.DataFrame, reference: str | None) -> list[Finding]:
    """How each extra image collection differs from the reference row, if there is one."""
    findings: list[Finding] = []
    if summary.empty:
        return findings
    rows = summary.set_index("collection")
    for name, row in rows.iterrows():
        if (
            name == reference
            or "luminance_median" not in row
            or not np.isfinite(row.get("luminance_median", np.nan))
        ):
            continue
        text = (
            f"{num(row['photos_measured'])} of {num(row['photos_found'])} photos were measured. Medians: "
            f"{float(row['megapixels_median']):.1f} megapixels, luminance {float(row['luminance_median']):.2f}, "
            f"sharpness {float(row['log_sharpness_median']):.2f} (log10 of the Laplacian variance)."
        )
        implication = "Described only: no labels were compared."
        if reference is not None and reference in rows.index:
            ref = rows.loc[reference]
            differences = []
            if abs(float(row["luminance_median"]) - float(ref["luminance_median"])) >= 0.10:
                differences.append("brightness")
            if abs(float(row["log_sharpness_median"]) - float(ref["log_sharpness_median"])) >= 0.5:
                differences.append("sharpness")
            ratio = float(row["long_edge_median"]) / max(float(ref["long_edge_median"]), 1.0)
            if ratio >= 2.0 or ratio <= 0.5:
                differences.append("photo size")
            text += (
                f" The {reference} photos: {float(ref['megapixels_median']):.1f} megapixels, luminance "
                f"{float(ref['luminance_median']):.2f}, sharpness {float(ref['log_sharpness_median']):.2f}."
            )
            if differences:
                implication = (
                    f"This collection differs from the training data in {_join(differences)}. A model trained on "
                    "VizWiz meets unfamiliar inputs there, so its scores on these photos are unverified until labelled examples are checked."
                )
            else:
                implication = "On these simple measures the collection resembles the training data. That does not show that the labels would behave the same."
        findings.append(
            Finding(
                f"collection_{name}",
                PHOTOS_SOURCE,
                f"Collection '{name}'",
                text,
                implication,
                ("collections.csv", "fig17_collections.png"),
            )
        )
    return findings
