"""Human-review audits: compression review, lighting labels, perceived skin tone (plan 7.4, 8.1, 8.2).

Each audit has a ``sample_*`` step that draws a fixed, seeded sample of holdout photos and
writes blinded rating sheets, and an ``analyze_*`` step that reads the completed sheets.
Reviewers only ever see blinded item codes: no labels and no model predictions. The key
that maps codes back to photos is written to a separate file for the analyst.

The plan leaves parts of each protocol open. What is fixed here is listed in
docs/DECISIONS.md (D-16 to D-18) and repeated in the PROTOCOL.md written with each sample.

All samples are taken from the holdout, so sampling requires the freeze record.
VizWiz photos stay inside the project team: the sheets and copies are written locally.
"""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..constants import RETAKE
from .config import ExperimentConfig
from .envinfo import utc_now, write_json
from .freeze import log_holdout_access, require_freeze
from .jpeg_experiment import reencode_jpeg
from .manifest import HOLDOUT, split_frame
from .stats import cohen_kappa, fisher_exact, fleiss_kappa, level_text, mcnemar_exact, wilson_interval

YES = {"yes", "y", "1", "true"}
NO = {"no", "n", "0", "false"}


def _normalise(values: pd.Series, allowed: dict[str, str]) -> tuple[pd.Series, list[str]]:
    """Map free-text answers to the allowed vocabulary. Empty stays empty; anything else that
    is not understood also becomes empty and is returned so that typos are reported, not lost."""
    cleaned = values.fillna("").astype(str).str.strip().str.lower()
    mapped = cleaned.map(lambda v: allowed.get(v, ""))
    unknown = sorted({v for v in cleaned.unique().tolist() if v and v not in allowed})
    return mapped, unknown


_RECOGNIZABLE = {**dict.fromkeys(YES, "yes"), **dict.fromkeys(NO, "no"), "unsure": "unsure"}
_LIGHTING = {"dim": "dim", "dark": "dim", "adequate": "adequate", "ok": "adequate", "unsure": "unsure"}


def audit_dir(cfg: ExperimentConfig, name: str) -> Path:
    return cfg.dir("audits", name)


def _codes(rng: np.random.Generator, count: int, prefix: str) -> list[str]:
    numbers = rng.choice(np.arange(1000, 1000 + max(10 * count, 9000)), size=count, replace=False)
    return [f"{prefix}{int(n)}" for n in numbers]


def _read_sheet(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.columns = [c.strip().lower() for c in frame.columns]
    if "item" not in frame.columns:
        raise ValueError(f"{path}: no 'item' column")
    for column in frame.columns:
        frame[column] = frame[column].astype(str).str.strip()
    return frame


def _prepare(cfg: ExperimentConfig, name: str, command: str) -> tuple[Path, dict[str, Any]]:
    record = require_freeze(cfg)
    log_holdout_access(cfg, command, record)
    out_dir = audit_dir(cfg, name)
    if (out_dir / "key.csv").is_file():
        raise FileExistsError(
            f"{out_dir / 'key.csv'} exists: this audit sample was already drawn and must stay fixed"
        )
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    return out_dir, record


# 7.4 compression review
def sample_compression(
    cfg: ExperimentConfig,
    manifest: pd.DataFrame,
    *,
    n: int = 100,
    seed: int | None = None,
    quality: int = 25,
    unrecognizable_share: float | None = None,
) -> dict[str, Any]:
    """Draw the fixed review sample and write blinded released and compressed copies.

    Each photo appears once per session, in one of its two versions, so a reviewer never
    sees both versions in the same sitting. Run the two sessions on different days.
    """
    out_dir, _ = _prepare(cfg, "compression", "audit sample-compression")
    seed = cfg.seed + 71 if seed is None else seed
    rng = np.random.default_rng(seed)
    rows = split_frame(manifest, HOLDOUT)
    n = min(n, len(rows))
    if unrecognizable_share is None:
        picked = rows.iloc[np.sort(rng.choice(len(rows), size=n, replace=False))]
    else:
        positive = rows[rows["unrecognizable"] == 1]
        negative = rows[rows["unrecognizable"] == 0]
        n_positive = min(len(positive), round(n * unrecognizable_share))
        n_negative = min(len(negative), n - n_positive)
        picked = pd.concat(
            [
                positive.iloc[np.sort(rng.choice(len(positive), size=n_positive, replace=False))],
                negative.iloc[np.sort(rng.choice(len(negative), size=n_negative, replace=False))],
            ]
        ).sort_values("image_id", kind="stable")
    codes = _codes(rng, 2 * len(picked), "C")
    first_is_released = rng.permutation(len(picked)) % 2 == 0
    key_rows = []
    for index, (official, image_id) in enumerate(
        zip(picked["official_split"], picked["image_id"], strict=True)
    ):
        source = cfg.image_path(official, image_id)
        data = source.read_bytes()
        released_code, variant_code = codes[2 * index], codes[2 * index + 1]
        (out_dir / "images" / f"{released_code}.jpg").write_bytes(data)
        (out_dir / "images" / f"{variant_code}.jpg").write_bytes(reencode_jpeg(data, quality))
        key_rows.append(
            {
                "item": released_code,
                "image_id": image_id,
                "variant": "released",
                "session": 1 if first_is_released[index] else 2,
            }
        )
        key_rows.append(
            {
                "item": variant_code,
                "image_id": image_id,
                "variant": f"q{quality}",
                "session": 2 if first_is_released[index] else 1,
            }
        )
    key = pd.DataFrame(key_rows)
    key.to_csv(out_dir / "key.csv", index=False, lineterminator="\n")
    for session in (1, 2):
        items = key[key["session"] == session]["item"].to_numpy()
        order = rng.permutation(len(items))
        sheet = pd.DataFrame(
            {
                "item": items[order],
                "file": [f"images/{i}.jpg" for i in items[order]],
                "recognizable": "",
                "notes": "",
            }
        )
        sheet.to_csv(out_dir / f"rating_sheet_session{session}.csv", index=False, lineterminator="\n")
    (out_dir / "PROTOCOL.md").write_text(
        "\n".join(
            [
                "# Compression review protocol",
                "",
                f"Sample: {len(picked)} holdout photos, drawn with seed {seed} on {utc_now()} before any review.",
                f"Each photo exists as the released file and as a JPEG quality {quality} re-encoding, under blinded codes.",
                "",
                "1. Each reviewer rates session 1 and, on a later day, session 2. Each session shows one version of every photo, in random order.",
                "2. Question for every item: is the main content of the photo recognizable? Answer `yes`, `no` or `unsure` in the `recognizable` column.",
                "3. View every item at the same zoom (fit to screen) on the same display. Do not open the key file. Model predictions are not shown.",
                "4. Each reviewer saves their completed sheets as one CSV (both sessions appended) and gives it to the analyst.",
                "5. Analysis: `rr audit analyze-compression --ratings reviewer1.csv reviewer2.csv ...`",
                "",
                "Keep `key.csv` away from reviewers until all ratings are in.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "output_dir": str(out_dir),
        "photos": len(picked),
        "items": len(key),
        "seed": seed,
        "quality": quality,
    }


def analyze_compression(cfg: ExperimentConfig, rating_files: list[str | Path]) -> dict[str, Any]:
    out_dir = audit_dir(cfg, "compression")
    key = pd.read_csv(out_dir / "key.csv", dtype=str)
    variant_label = next(v for v in key["variant"].unique() if v != "released")
    reviewers: dict[str, pd.DataFrame] = {}
    unknown_answers: dict[str, list[str]] = {}
    for path in rating_files:
        sheet = _read_sheet(path)
        merged = key.merge(sheet[["item", "recognizable"]], on="item", how="left")
        merged["answer"], unknown = _normalise(merged["recognizable"], _RECOGNIZABLE)
        wide = merged.pivot(index="image_id", columns="variant", values="answer").reindex(
            columns=["released", variant_label]
        )
        reviewers[Path(path).stem] = wide
        unknown_answers[Path(path).stem] = unknown

    report: dict[str, Any] = {
        "photos": int(key["image_id"].nunique()),
        "variant": variant_label,
        "reviewers": {},
        "generated_utc": utc_now(),
    }
    disagreements = []
    for name, wide in reviewers.items():
        complete = wide[(wide["released"] != "") & (wide[variant_label] != "")]
        released_yes = (complete["released"] == "yes").to_numpy()
        variant_yes = (complete[variant_label] == "yes").to_numpy()
        test = mcnemar_exact(variant_yes, released_yes)
        report["reviewers"][name] = {
            "photos_rated_in_both_versions": len(complete),
            "photos_with_a_missing_or_unreadable_rating": int(len(wide) - len(complete)),
            "answers_not_understood": unknown_answers[name],
            "recognizable_released": int(released_yes.sum()),
            f"recognizable_{variant_label}": int(variant_yes.sum()),
            "recognizable_in_both": test["both_correct"],
            "became_not_recognizable": test["only_b_correct"],
            "became_recognizable": test["only_a_correct"],
            "recognizable_in_neither": test["both_wrong"],
            "unsure_released": int((complete["released"] == "unsure").sum()),
            f"unsure_{variant_label}": int((complete[variant_label] == "unsure").sum()),
            "mcnemar_p_value": test["p_value"],
            "test": test["test"],
        }
    if len(reviewers) >= 2:
        names = list(reviewers)
        for variant in ("released", variant_label):
            table = pd.concat([reviewers[n][variant].rename(n) for n in names], axis=1)
            complete = table[(table != "").all(axis=1)]
            report[f"agreement_{variant}"] = (
                fleiss_kappa(complete.to_numpy().tolist()) if len(complete) else {"n": 0}
            )
            for image_id, row in table.iterrows():
                if len(set(row.tolist())) > 1:
                    disagreements.append({"image_id": image_id, "variant": variant, **row.to_dict()})
    pd.DataFrame(disagreements).to_csv(out_dir / "disagreements.csv", index=False, lineterminator="\n")
    report["disagreements"] = len(disagreements)
    report["note"] = (
        "McNemar's test compares paired yes/no judgments of the same photos; 'unsure' counts as not yes."
    )
    write_json(out_dir / "analysis.json", report)
    return report


# 8.1 lighting audit
def sample_lighting(
    cfg: ExperimentConfig,
    manifest: pd.DataFrame,
    *,
    n: int = 200,
    seed: int | None = None,
    stratified: bool = False,
) -> dict[str, Any]:
    """Draw holdout photos to check darkness labels against visible lighting.

    ``stratified`` draws half from photos with a darkness label and half from the rest. The
    plan's simple random sample holds only about 12 labelled photos out of 200, too few to
    judge the label; the stratified sample is recommended and must then be reported as such.
    """
    out_dir, _ = _prepare(cfg, "lighting", "audit sample-lighting")
    seed = cfg.seed + 81 if seed is None else seed
    rng = np.random.default_rng(seed)
    rows = split_frame(manifest, HOLDOUT)
    if stratified:
        dark, other = rows[rows["darkness"] == 1], rows[rows["darkness"] == 0]
        n_dark = min(len(dark), n // 2)
        n_other = min(len(other), n - n_dark)
        picked = pd.concat(
            [
                dark.iloc[rng.choice(len(dark), size=n_dark, replace=False)],
                other.iloc[rng.choice(len(other), size=n_other, replace=False)],
            ]
        )
    else:
        picked = rows.iloc[rng.choice(len(rows), size=min(n, len(rows)), replace=False)]
    picked = picked.iloc[rng.permutation(len(picked))].reset_index(drop=True)
    codes = _codes(rng, len(picked), "L")
    for code, official, image_id in zip(codes, picked["official_split"], picked["image_id"], strict=True):
        shutil.copyfile(cfg.image_path(official, image_id), out_dir / "images" / f"{code}.jpg")
    pd.DataFrame(
        {
            "item": codes,
            "image_id": picked["image_id"],
            "darkness_label": picked["darkness"],
            "sampling": "stratified" if stratified else "simple random",
        }
    ).to_csv(out_dir / "key.csv", index=False, lineterminator="\n")
    pd.DataFrame(
        {"item": codes, "file": [f"images/{c}.jpg" for c in codes], "visible_lighting": "", "notes": ""}
    ).to_csv(out_dir / "rating_sheet.csv", index=False, lineterminator="\n")
    (out_dir / "PROTOCOL.md").write_text(
        "\n".join(
            [
                "# Lighting audit protocol",
                "",
                f"Sample: {len(picked)} holdout photos ({'stratified by darkness label' if stratified else 'simple random'}), seed {seed}, drawn {utc_now()}.",
                "",
                "For every item, judge the visible lighting and write `dim`, `adequate` or `unsure` in `visible_lighting`.",
                "Dim means the scene is clearly underexposed. Do not open the key file; labels are hidden on purpose.",
                "Analysis: `rr audit analyze-lighting --ratings reviewer1.csv ...`",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "output_dir": str(out_dir),
        "photos": len(picked),
        "seed": seed,
        "stratified": stratified,
        "darkness_labelled": int(picked["darkness"].sum()),
    }


def analyze_lighting(cfg: ExperimentConfig, rating_files: list[str | Path]) -> dict[str, Any]:
    out_dir = audit_dir(cfg, "lighting")
    key = pd.read_csv(out_dir / "key.csv", dtype=str)
    key["label"] = key["darkness_label"].map({"1": "dim", "0": "adequate"})
    report: dict[str, Any] = {
        "photos": len(key),
        "sampling": key["sampling"].iloc[0],
        "reviewers": {},
        "generated_utc": utc_now(),
    }
    ratings = {}
    for path in rating_files:
        sheet = _read_sheet(path)
        merged = key.merge(sheet[["item", "visible_lighting"]], on="item", how="left")
        merged["review"], unknown = _normalise(merged["visible_lighting"], _LIGHTING)
        ratings[Path(path).stem] = merged.set_index("item")["review"]
        judged = merged[merged["review"].isin(["dim", "adequate"])]
        table = {
            label: {
                review: int(((merged["label"] == label) & (merged["review"] == review)).sum())
                for review in ("dim", "adequate", "unsure", "")
            }
            for label in ("dim", "adequate")
        }
        agree_dim = wilson_interval(table["dim"]["dim"], table["dim"]["dim"] + table["dim"]["adequate"])
        agree_adequate = wilson_interval(
            table["adequate"]["adequate"], table["adequate"]["dim"] + table["adequate"]["adequate"]
        )
        report["reviewers"][Path(path).stem] = {
            "judged": len(judged),
            "unsure_or_missing": int(len(merged) - len(judged)),
            "answers_not_understood": unknown,
            "label_by_review": table,
            "labelled_dim_judged_dim": agree_dim,
            "labelled_adequate_judged_adequate": agree_adequate,
            "cohen_kappa_label_vs_review": cohen_kappa(judged["label"].tolist(), judged["review"].tolist()),
        }
    if len(ratings) >= 2:
        table = pd.concat(ratings, axis=1)
        complete = table[(table != "").all(axis=1)]
        report["agreement_between_reviewers"] = (
            fleiss_kappa(complete.to_numpy().tolist()) if len(complete) else {"n": 0}
        )
    report["note"] = (
        "Agreement is reported per label class. With stratified sampling the overall agreement figure does not describe the "
        "whole holdout, because dim photos are over-represented by design."
    )
    write_json(out_dir / "analysis.json", report)
    return report


# 8.2 perceived skin tone audit
def sample_skin(
    cfg: ExperimentConfig, manifest: pd.DataFrame, *, n: int = 500, seed: int | None = None
) -> dict[str, Any]:
    out_dir, _ = _prepare(cfg, "skin_tone", "audit sample-skin")
    seed = cfg.seed + 91 if seed is None else seed
    rng = np.random.default_rng(seed)
    rows = split_frame(manifest, HOLDOUT)
    picked = rows.iloc[rng.permutation(len(rows))[: min(n, len(rows))]].reset_index(drop=True)
    codes = _codes(rng, len(picked), "S")
    for code, official, image_id in zip(codes, picked["official_split"], picked["image_id"], strict=True):
        shutil.copyfile(cfg.image_path(official, image_id), out_dir / "images" / f"{code}.jpg")
    pd.DataFrame({"item": codes, "image_id": picked["image_id"]}).to_csv(
        out_dir / "key.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(
        {
            "item": codes,
            "file": [f"images/{c}.jpg" for c in codes],
            "visible_skin": "",
            "mst": "",
            "ungradable": "",
            "notes": "",
        }
    ).to_csv(out_dir / "rating_sheet.csv", index=False, lineterminator="\n")
    (out_dir / "PROTOCOL.md").write_text(
        "\n".join(
            [
                "# Perceived skin tone audit protocol (exploratory)",
                "",
                f"Screening sample: {len(picked)} holdout photos, seed {seed}, drawn {utc_now()}.",
                "",
                "Three reviewers work independently, each on their own copy of `rating_sheet.csv`.",
                "",
                "1. `visible_skin`: `yes` if skin such as a face or a hand is clearly visible, otherwise `no`.",
                "2. If yes, `mst`: the Monk Skin Tone level from 1 (lightest) to 10 (darkest) of the most prominent person.",
                "3. If skin is visible but the tone cannot be judged (lighting, colour cast, too small), write `yes` in `ungradable` and leave `mst` empty.",
                "",
                "Analysis rules: a photo is gradable with at least two MST ratings; its level is their median; levels 1 to 5 form group 1 and",
                "6 to 10 group 2; a median of 5.5 is counted as undecided and excluded. The comparison uses recognizable photos without a darkness label.",
                "Intervals are reported only when each group has at least 10 photos; otherwise the result is descriptive and inconclusive.",
                "",
                "Limits: three reviewers from one team give little annotator diversity and few ratings per photo. The result is exploratory and",
                "cannot establish fairness across regions or across blind and low-vision photographers. Confirm that this annotation is covered",
                "by the dataset's terms and any approval your course requires before starting.",
                "",
                "Analysis: `rr audit analyze-skin --ratings a.csv b.csv c.csv`",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {"output_dir": str(out_dir), "photos": len(picked), "seed": seed}


def _mst(value: str) -> float:
    try:
        level = int(float(value))
    except (TypeError, ValueError):
        return float("nan")
    return float(level) if 1 <= level <= 10 else float("nan")


def analyze_skin(
    cfg: ExperimentConfig, rating_files: list[str | Path], *, model: str | None = None, min_group: int = 10
) -> dict[str, Any]:
    from .evaluate import reports_dir

    out_dir = audit_dir(cfg, "skin_tone")
    record = require_freeze(cfg)
    model = model or record["selected"]
    predictions_file = reports_dir(cfg, "holdout") / f"predictions__{model}.csv"
    if not predictions_file.is_file():
        raise FileNotFoundError(f"{predictions_file} is missing; run `rr evaluate` first")
    predictions = pd.read_csv(predictions_file, dtype={"image_id": str})
    key = pd.read_csv(out_dir / "key.csv", dtype=str)
    confidence = float(cfg.section("evaluation")["confidence"])

    visible, levels, categories = [], [], []
    for path in rating_files:
        sheet = _read_sheet(path)
        merged = key.merge(sheet, on="item", how="left").fillna("")
        saw_skin = merged["visible_skin"].str.lower().isin(YES)
        ungradable = merged.get("ungradable", pd.Series([""] * len(merged))).str.lower().isin(YES)
        level = merged["mst"].map(_mst).where(saw_skin & ~ungradable)
        visible.append(saw_skin.to_numpy())
        levels.append(level.to_numpy(dtype=np.float64))
        categories.append(np.where(np.isnan(level), "none", np.where(level <= 5, "group 1", "group 2")))
    visible_votes = np.sum(visible, axis=0)
    level_matrix = np.vstack(levels)  # reviewers x items
    rated = np.sum(~np.isnan(level_matrix), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # photos nobody graded give an all-NaN column
        median = np.nanmedian(level_matrix, axis=0)
    frame = key.copy()
    frame["reviewers_seeing_skin"] = visible_votes
    frame["mst_ratings"] = rated
    frame["mst_median"] = np.where(rated >= 2, median, np.nan)
    frame["group"] = np.where(
        rated < 2,
        "",
        np.where(
            frame["mst_median"] <= 5,
            "group 1 (MST 1-5)",
            np.where(frame["mst_median"] >= 6, "group 2 (MST 6-10)", "undecided (median 5.5)"),
        ),
    )
    frame = frame.merge(
        predictions[["image_id", "unrecognizable", "darkness", "decision"]], on="image_id", how="left"
    )
    frame["eligible"] = (
        frame["group"].str.startswith("group") & (frame["unrecognizable"] == 0) & (frame["darkness"] == 0)
    )
    frame.to_csv(out_dir / "items_analysed.csv", index=False, lineterminator="\n")

    groups: dict[str, Any] = {}
    counts: dict[str, tuple[int, int]] = {}
    for name in ("group 1 (MST 1-5)", "group 2 (MST 6-10)"):
        subset = frame[frame["eligible"] & (frame["group"] == name)]
        events = int((subset["decision"] == RETAKE).sum())
        counts[name] = (events, len(subset))
        groups[name] = {
            "eligible_photos": len(subset),
            "unnecessary_retakes": events,
            "unnecessary_retake_rate": events / len(subset) if len(subset) else None,
        }
    conclusive = all(n >= min_group for _, n in counts.values())
    if conclusive:
        for name, (events, n) in counts.items():
            interval = wilson_interval(events, n, confidence)
            groups[name].update(
                {"ci_low": interval["low"], "ci_high": interval["high"], "ci_method": "Wilson"}
            )
    (e1, n1), (e2, n2) = counts.values()

    pairwise = []
    for a in range(len(levels)):
        for b in range(a + 1, len(levels)):
            both = ~np.isnan(levels[a]) & ~np.isnan(levels[b])
            if both.any():
                pairwise.append(float(np.mean(np.abs(levels[a][both] - levels[b][both]))))
    any_skin = visible_votes >= 1
    report = {
        "model": model,
        "reviewers": len(rating_files),
        "screened_photos": len(key),
        "screening_yield": {
            "photos_with_clearly_visible_skin_majority": int(np.sum(visible_votes * 2 > len(rating_files))),
            "photos_any_reviewer_saw_skin": int(any_skin.sum()),
            "gradable_photos_two_or_more_ratings": int(np.sum(rated >= 2)),
            "undecided_median": int((frame["group"] == "undecided (median 5.5)").sum()),
            "eligible_for_comparison": int(frame["eligible"].sum()),
        },
        "groups": groups,
        "fisher_exact": fisher_exact(e1, n1, e2, n2) if conclusive else None,
        "status": f"reported with {level_text(confidence)} intervals"
        if conclusive
        else f"inconclusive: fewer than {min_group} eligible photos in at least one group; descriptive only",
        "reviewer_agreement": {
            "fleiss_kappa_on_group": fleiss_kappa(
                [[c[i] for c in categories] for i in np.flatnonzero(any_skin)]
            )
            if len(rating_files) >= 2 and any_skin.any()
            else None,
            "mean_absolute_pairwise_mst_difference": float(np.mean(pairwise)) if pairwise else None,
        },
        "limits": "Exploratory. Three project reviewers; cannot establish fairness across regions or photographers. An inconclusive result is not evidence of equal performance.",
        "generated_utc": utc_now(),
    }
    write_json(out_dir / "analysis.json", report)
    return report
