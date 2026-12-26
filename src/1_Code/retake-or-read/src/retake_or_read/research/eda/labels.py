"""Label tables: everything the EDA can say from the annotators' votes alone.

Each official record gives, for one photo, how many of five crowd workers marked each
flaw category and how many found the content unrecognizable. No photo is opened here, so
these tables are available as soon as the two label files are.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ...constants import VOTES_PER_IMAGE
from ..stats import wilson_interval
from .data import (
    CATEGORIES,
    CATEGORY_COLUMN,
    CATEGORY_NAME,
    FLAWS,
    LABEL_NAMES,
    LABEL_VOTES,
    LABELS,
    EdaData,
)

N_VOTES = VOTES_PER_IMAGE


def _share(part: float, whole: float) -> float:
    return float(part) / float(whole) if whole else float("nan")


def _interval(successes: int, n: int, confidence: float) -> tuple[float, float]:
    interval = wilson_interval(int(successes), int(n), confidence)
    return float(interval["low"]), float(interval["high"])


# Dataset overview
def dataset_overview(data: EdaData) -> pd.DataFrame:
    frame = data.frame
    rows: list[dict[str, object]] = [
        {
            "item": "Official training photos with labels",
            "photos": int((frame["official_split"] == "train").sum()),
        },
        {
            "item": "Official validation photos with labels",
            "photos": int((frame["official_split"] == "val").sum()),
        },
    ]
    if data.test_photos is not None:
        rows.append(
            {"item": "Official test photos (labels withheld, not used)", "photos": int(data.test_photos)}
        )
    if data.from_manifest:
        for partition in data.partitions:
            rows.append({"item": f"Our {partition.name} partition", "photos": len(data.rows(partition.key))})
        excluded = data.excluded
        rows.append({"item": "Training photos excluded from fitting and tuning", "photos": len(excluded)})
        for reason, count in excluded["exclusion_reason"].value_counts().sort_index().items():
            rows.append({"item": f"  excluded: {str(reason).replace('_', ' ')}", "photos": int(count)})
    return pd.DataFrame(rows)


def label_checks(data: EdaData) -> pd.DataFrame:
    """Sanity checks on the label table itself."""
    frame = data.frame
    vote_columns = [column for _, column, _ in CATEGORIES]
    votes = frame[vote_columns]
    flaw_columns = [CATEGORY_COLUMN[key] for key in (*FLAWS, "NON")]
    per_photo = frame[flaw_columns].sum(axis=1)
    rows = [
        {"check": "Labelled photos", "value": len(frame)},
        {"check": "Photo names listed more than once", "value": int(frame["image_id"].duplicated().sum())},
        {"check": "Missing vote counts", "value": int(votes.isna().sum().sum())},
        {
            "check": f"Vote counts outside 0 to {N_VOTES}",
            "value": int(((votes < 0) | (votes > N_VOTES)).sum().sum()),
        },
        {
            "check": "Photos where no flaw category has a vote (not even 'no flaw')",
            "value": int((per_photo == 0).sum()),
        },
        {
            "check": "Mean number of flaw-category votes per photo (5 annotators, several marks each allowed)",
            "value": round(float(per_photo.mean()), 2) if len(frame) else float("nan"),
        },
    ]
    return pd.DataFrame(rows)


# Class balance
def class_balance(data: EdaData, confidence: float = 0.95) -> pd.DataFrame:
    rows = []
    for partition in data.partitions:
        subset = data.rows(partition.key)
        for label in LABELS:
            positives = int(subset[label].sum())
            low, high = _interval(positives, len(subset), confidence)
            rows.append(
                {
                    "partition": partition.name,
                    "label": label,
                    "photos": len(subset),
                    "positives": positives,
                    "prevalence": _share(positives, len(subset)),
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return pd.DataFrame(rows)


def category_prevalence(data: EdaData) -> pd.DataFrame:
    """Every category the annotators could mark, at one, two and three votes."""
    rows = []
    for group, subset in data.groups:
        n = len(subset)
        for key, column, name in CATEGORIES:
            votes = subset[column]
            rows.append(
                {
                    "group": group,
                    "category": key,
                    "name": name,
                    "photos": n,
                    "mean_votes": float(votes.mean()) if n else float("nan"),
                    "share_1plus": _share(int((votes >= 1).sum()), n),
                    "photos_2plus": int((votes >= 2).sum()),
                    "share_2plus": _share(int((votes >= 2).sum()), n),
                    "photos_3plus": int((votes >= 3).sum()),
                    "share_3plus": _share(int((votes >= 3).sum()), n),
                    "rule_votes": data.category_rule(key),
                    "share_at_rule": _share(int((votes >= data.category_rule(key)).sum()), n),
                }
            )
    return pd.DataFrame(rows)


# Votes and agreement
def vote_distribution(data: EdaData) -> pd.DataFrame:
    rows = []
    for group, subset in data.groups:
        for key, column, name in CATEGORIES:
            counts = subset[column].value_counts()
            for votes in range(N_VOTES + 1):
                photos = int(counts.get(votes, 0))
                rows.append(
                    {
                        "group": group,
                        "category": key,
                        "name": name,
                        "votes": votes,
                        "photos": photos,
                        "share": _share(photos, len(subset)),
                    }
                )
    return pd.DataFrame(rows)


def fleiss_kappa_from_votes(votes: np.ndarray, raters: int = N_VOTES) -> tuple[float, float]:
    """Fleiss' kappa and mean pairwise agreement for a yes/no mark, from yes-counts per photo.

    For a photo with ``v`` yes votes out of ``n``, the share of agreeing rater pairs is
    ``(v(v-1) + (n-v)(n-v-1)) / (n(n-1))``. Chance agreement uses the overall yes share.
    """
    v = np.asarray(votes, dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan")
    n = float(raters)
    per_photo = (v * (v - 1.0) + (n - v) * (n - v - 1.0)) / (n * (n - 1.0))
    observed = float(per_photo.mean())
    yes = float(v.sum() / (v.size * n))
    expected = yes * yes + (1.0 - yes) * (1.0 - yes)
    kappa = float("nan") if math.isclose(expected, 1.0) else (observed - expected) / (1.0 - expected)
    return kappa, observed


def agreement(data: EdaData) -> pd.DataFrame:
    """How far the five annotators agree on each category."""
    rows = []
    for group, subset in data.groups:
        n = len(subset)
        for key, column, name in CATEGORIES:
            votes = subset[column].to_numpy()
            kappa, pairwise = fleiss_kappa_from_votes(votes)
            rows.append(
                {
                    "group": group,
                    "category": key,
                    "name": name,
                    "fleiss_kappa": kappa,
                    "pairwise_agreement": pairwise,
                    "unanimous_share": _share(int(np.isin(votes, (0, N_VOTES)).sum()), n),
                    "split_share": _share(int(np.isin(votes, (2, 3)).sum()), n),
                }
            )
    return pd.DataFrame(rows)


def vote_rule(data: EdaData) -> pd.DataFrame:
    """Prevalence of each project label for every possible minimum number of votes."""
    rows = []
    for group, subset in data.groups:
        n = len(subset)
        for label in LABELS:
            votes = subset[LABEL_VOTES[label]]
            for minimum in range(1, N_VOTES + 1):
                positives = int((votes >= minimum).sum())
                rows.append(
                    {
                        "group": group,
                        "label": label,
                        "min_votes": minimum,
                        "positives": positives,
                        "prevalence": _share(positives, n),
                        "project_rule": minimum == data.label_rule(label),
                    }
                )
    return pd.DataFrame(rows)


# Overlap
def _combination_name(blur: int, darkness: int, unrecognizable: int) -> str:
    flaws = [name for name, flag in (("blur", blur), ("dark", darkness)) if flag]
    flaw_text = " + ".join(flaws) if flaws else "no blur or dark label"
    return f"{flaw_text}, {'unrecognizable' if unrecognizable else 'recognizable'}"


def label_overlap(data: EdaData) -> pd.DataFrame:
    rows = []
    for group, subset in data.groups:
        counts = subset.groupby(list(LABELS)).size()
        for blur in (0, 1):
            for darkness in (0, 1):
                for unrecognizable in (0, 1):
                    n = int(counts.get((blur, darkness, unrecognizable), 0))
                    rows.append(
                        {
                            "group": group,
                            "combination": _combination_name(blur, darkness, unrecognizable),
                            "blur": blur,
                            "darkness": darkness,
                            "unrecognizable": unrecognizable,
                            "photos": n,
                            "share": _share(n, len(subset)),
                        }
                    )
    return pd.DataFrame(rows)


# What makes a photo unrecognizable
def unrecognizable_by_flaw(data: EdaData, confidence: float = 0.95) -> pd.DataFrame:
    """For each flaw category: how often photos with it are unrecognizable, and how many
    unrecognizable photos have it.

    ``rate_with`` answers "how alarming is this flaw"; ``coverage`` answers "how much of
    the problem would advice about this flaw reach".
    """
    rows = []
    for group, subset in data.groups:
        n = len(subset)
        unrecognizable = subset["unrecognizable"].to_numpy().astype(bool)
        total_unrecognizable = int(unrecognizable.sum())
        for key in (*FLAWS, "NON"):
            flagged = (subset[CATEGORY_COLUMN[key]] >= data.category_rule(key)).to_numpy()
            with_flaw = int(flagged.sum())
            both = int((flagged & unrecognizable).sum())
            rate_with = _share(both, with_flaw)
            rate_without = _share(total_unrecognizable - both, n - with_flaw)
            low, high = _interval(both, with_flaw, confidence)
            rows.append(
                {
                    "group": group,
                    "category": key,
                    "name": CATEGORY_NAME[key],
                    "photos_with": with_flaw,
                    "share_with": _share(with_flaw, n),
                    "unrecognizable_with": both,
                    "rate_with": rate_with,
                    "rate_with_ci_low": low,
                    "rate_with_ci_high": high,
                    "rate_without": rate_without,
                    "risk_ratio": rate_with / rate_without
                    if rate_without and rate_without > 0
                    else float("nan"),
                    "coverage": _share(both, total_unrecognizable),
                }
            )
    return pd.DataFrame(rows)


def unrecognizable_by_votes(data: EdaData, confidence: float = 0.95) -> pd.DataFrame:
    """Share of unrecognizable photos for each number of votes a flaw received."""
    rows = []
    for group, subset in data.groups:
        unrecognizable = subset["unrecognizable"].to_numpy().astype(bool)
        for key in FLAWS:
            votes = subset[CATEGORY_COLUMN[key]].to_numpy()
            for count in range(N_VOTES + 1):
                mask = votes == count
                photos = int(mask.sum())
                positives = int((mask & unrecognizable).sum())
                low, high = _interval(positives, photos, confidence)
                rows.append(
                    {
                        "group": group,
                        "category": key,
                        "name": CATEGORY_NAME[key],
                        "votes": count,
                        "photos": photos,
                        "unrecognizable": positives,
                        "rate": _share(positives, photos),
                        "ci_low": low,
                        "ci_high": high,
                    }
                )
    return pd.DataFrame(rows)


ADVICE_CASES: tuple[tuple[str, int, int], ...] = (
    ("blur label only", 1, 0),
    ("darkness label only", 0, 1),
    ("both labels", 1, 1),
    ("neither label (general advice only)", 0, 0),
)


def advice_coverage(data: EdaData) -> pd.DataFrame:
    """Which retake advice could apply to each unrecognizable photo (SRS Table 5)."""
    rows = []
    for group, subset in data.groups:
        unrecognizable = subset[subset["unrecognizable"] == 1]
        for case, blur, darkness in ADVICE_CASES:
            photos = int(((unrecognizable["blur"] == blur) & (unrecognizable["darkness"] == darkness)).sum())
            rows.append(
                {
                    "group": group,
                    "case": case,
                    "photos": photos,
                    "share_of_unrecognizable": _share(photos, len(unrecognizable)),
                }
            )
    return pd.DataFrame(rows)


def flaws_without_advice(data: EdaData) -> pd.DataFrame:
    """Among unrecognizable photos with neither a blur nor a darkness label: what else was marked."""
    rows = []
    for group, subset in data.groups:
        rest = subset[(subset["unrecognizable"] == 1) & (subset["blur"] == 0) & (subset["darkness"] == 0)]
        for key in ("FRM", "BRT", "OBS", "ROT", "OTH", "NON"):
            photos = int((rest[CATEGORY_COLUMN[key]] >= data.category_rule(key)).sum())
            rows.append(
                {
                    "group": group,
                    "category": key,
                    "name": CATEGORY_NAME[key],
                    "photos": photos,
                    "share": _share(photos, len(rest)),
                    "photos_in_group": len(rest),
                }
            )
    return pd.DataFrame(rows)


def vote_correlation(data: EdaData) -> pd.DataFrame:
    """Spearman correlation between the vote counts of every pair of categories (development)."""
    columns = [column for _, column, _ in CATEGORIES]
    names = [name for _, _, name in CATEGORIES]
    votes = data.development[columns]
    if len(votes) < 3:
        matrix = pd.DataFrame(np.nan, index=names, columns=names)
    else:
        matrix = votes.corr(method="spearman")
        matrix.index, matrix.columns = names, names
    return matrix.rename_axis("category").reset_index()


# Development against holdout
def _two_proportion_p(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided p-value of the pooled two-proportion z-test."""
    if n1 == 0 or n2 == 0:
        return float("nan")
    pooled = (k1 + k2) / (n1 + n2)
    spread = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2))
    if spread == 0.0:
        return float("nan")
    from scipy.stats import norm

    z = (k2 / n2 - k1 / n1) / spread
    return float(2.0 * norm.sf(abs(z)))


def split_comparison(data: EdaData, confidence: float = 0.95) -> pd.DataFrame:
    """Label prevalence in the development data against the holdout.

    The interval of the difference is Newcombe's hybrid score interval, built from the two
    Wilson intervals. The p-value is descriptive: nothing is decided from it.
    """
    development, holdout = data.development, data.holdout
    targets: list[tuple[str, pd.Series, pd.Series]] = [
        (LABEL_NAMES[label], development[label], holdout[label]) for label in LABELS
    ]
    targets.append(
        (
            "Unrecognizable, 2-vote rule of the dataset authors",
            development["unrecognizable_2votes"],
            holdout["unrecognizable_2votes"],
        )
    )
    rows = []
    for name, dev_values, hold_values in targets:
        n1, n2 = len(dev_values), len(hold_values)
        k1, k2 = int(dev_values.sum()), int(hold_values.sum())
        p1, p2 = _share(k1, n1), _share(k2, n2)
        l1, u1 = _interval(k1, n1, confidence)
        l2, u2 = _interval(k2, n2, confidence)
        difference = p2 - p1
        if n1 and n2:
            low = difference - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
            high = difference + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
        else:
            low = high = float("nan")
        rows.append(
            {
                "label": name,
                f"{data.development_name}_photos": n1,
                f"{data.development_name}_positives": k1,
                f"{data.development_name}_prevalence": p1,
                "holdout_photos": n2,
                "holdout_positives": k2,
                "holdout_prevalence": p2,
                "difference_points": 100.0 * difference,
                "ci_low_points": 100.0 * low,
                "ci_high_points": 100.0 * high,
                "p_value": _two_proportion_p(k1, n1, k2, n2),
            }
        )
    return pd.DataFrame(rows)


def half_width_points(n: int, rate: float, confidence: float = 0.95) -> float:
    """Half the width, in percentage points, of a Wilson interval for ``rate`` measured on ``n`` photos."""
    if n <= 0:
        return float("nan")
    low, high = _interval(round(rate * n), n, confidence)
    return 100.0 * (high - low) / 2.0


def subgroup_sizes(data: EdaData, confidence: float = 0.95) -> pd.DataFrame:
    """Sizes of the groups the evaluation plan reports on, and the precision they allow.

    ``half_width_at_80`` is the half-width of the interval around a rate of 80% measured on
    the group: the plus-or-minus a recall estimate from that many photos would carry.
    """
    holdout = data.holdout
    unrecognizable = holdout["unrecognizable"] == 1
    dark = holdout["darkness"] == 1
    blur = holdout["blur"] == 1
    groups: list[tuple[str, str, int]] = [
        ("holdout", "All photos", len(holdout)),
        ("holdout", "Unrecognizable (retake recall)", int(unrecognizable.sum())),
        ("holdout", "Recognizable (unnecessary-retake rate)", int((~unrecognizable).sum())),
        ("holdout", "Dark and unrecognizable (plan 9)", int((dark & unrecognizable).sum())),
        (
            "holdout",
            "Dark and unrecognizable, no blur label (plan 9)",
            int((dark & unrecognizable & ~blur).sum()),
        ),
        ("holdout", "Dark and recognizable (plan 8.1)", int((dark & ~unrecognizable).sum())),
        ("holdout", "Recognizable, no darkness label (plan 8.1)", int((~dark & ~unrecognizable).sum())),
    ]
    if data.from_manifest:
        tune = data.rows("tune")
        groups += [
            ("tuning", "Unrecognizable (lower threshold, THR-02)", int((tune["unrecognizable"] == 1).sum())),
            ("tuning", "Recognizable (upper threshold, THR-01)", int((tune["unrecognizable"] == 0).sum())),
        ]
    rows = []
    for where, name, n in groups:
        rows.append(
            {
                "data": where,
                "group": name,
                "photos": n,
                "half_width_at_50": half_width_points(n, 0.5, confidence),
                "half_width_at_80": half_width_points(n, 0.8, confidence),
                "one_photo_in_points": 100.0 / n if n else float("nan"),
            }
        )
    return pd.DataFrame(rows)
