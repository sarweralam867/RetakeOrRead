"""Official VizWiz Image Quality Issues annotations: votes and label rules (SRS DR-01, DR-05).

Each record in the official ``train.json`` and ``val.json`` looks like

    {"image": "VizWiz_train_00022585.jpg",
     "flaws": {"FRM": 1, "BLR": 5, "DRK": 0, "BRT": 3, "OBS": 0, "OTH": 0, "NON": 0, "ROT": 0},
     "unrecognizable": 4}

where every number is how many of the five crowd workers chose that label. The official
``test.json`` lists image names only; its labels are withheld, so it is not used.

Label rules of this project: blur and darkness are positive from 2 votes, unrecognizable
from 3 votes. Since SRS 1.6 framing (FRM), rotation (ROT), overexposure (BRT) and
obstruction (OBS) are labels too, positive from 2 votes. The dataset authors' own loader uses 2 votes for unrecognizable; the
``unrecognizable_2votes`` column keeps that definition for the sensitivity analysis.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import LabelRules

FLAW_KEYS: tuple[str, ...] = ("BLR", "BRT", "DRK", "FRM", "NON", "OBS", "OTH", "ROT")
VOTE_COLUMNS: tuple[str, ...] = (*(f"votes_{key}" for key in FLAW_KEYS), "votes_unrecognizable")
LABEL_COLUMNS: tuple[str, ...] = (
    "blur",
    "darkness",
    "unrecognizable",
    "framing",
    "rotation",
    "overexposure",
    "obstruction",
)


class AnnotationError(ValueError):
    pass


def _vote(value: object, where: str, votes_total: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= votes_total:
        raise AnnotationError(f"{where}: vote count {value!r} is not an integer between 0 and {votes_total}")
    return value


def apply_label_rules(frame: pd.DataFrame, rules: LabelRules) -> pd.DataFrame:
    """Add the three binary labels (and the authors' 2-vote variant) from the vote counts."""
    out = frame.copy()
    out["blur"] = (out["votes_BLR"] >= rules.blur_min_votes).astype("int8")
    out["darkness"] = (out["votes_DRK"] >= rules.darkness_min_votes).astype("int8")
    out["unrecognizable"] = (out["votes_unrecognizable"] >= rules.unrecognizable_min_votes).astype("int8")
    # Four further flaws (SRS 1.6), positive from the same two-vote rule as blur and darkness.
    for column, key in (
        ("framing", "FRM"),
        ("rotation", "ROT"),
        ("overexposure", "BRT"),
        ("obstruction", "OBS"),
    ):
        out[column] = (out[f"votes_{key}"] >= rules.flaw_min_votes).astype("int8")
    out["unrecognizable_2votes"] = (out["votes_unrecognizable"] >= 2).astype("int8")
    return out


def load_annotations(path: str | Path, official_split: str, rules: LabelRules) -> pd.DataFrame:
    """Read one official annotation file into a table sorted by image name."""
    path = Path(path)
    if not path.is_file():
        raise AnnotationError(f"annotation file not found: {path}")
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AnnotationError(f"{path} is not valid JSON: {exc}") from None
    if not isinstance(records, list) or not records:
        raise AnnotationError(f"{path}: expected a non-empty list of records")

    rows = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        where = f"{path.name} record {index}"
        if not isinstance(record, dict) or not isinstance(record.get("image"), str):
            raise AnnotationError(f"{where}: missing image name")
        image_id = record["image"]
        if image_id in seen:
            raise AnnotationError(f"{where}: image {image_id} is listed twice")
        seen.add(image_id)
        flaws = record.get("flaws")
        if not isinstance(flaws, dict) or "unrecognizable" not in record:
            raise AnnotationError(
                f"{where}: no vote counts. Files without labels, such as the official test.json, cannot be used."
            )
        missing = [key for key in FLAW_KEYS if key not in flaws]
        if missing:
            raise AnnotationError(f"{where}: flaw keys missing: {missing}")
        row = {"image_id": image_id, "official_split": official_split}
        for key in FLAW_KEYS:
            row[f"votes_{key}"] = _vote(flaws[key], f"{where} {key}", rules.votes_total)
        row["votes_unrecognizable"] = _vote(
            record["unrecognizable"], f"{where} unrecognizable", rules.votes_total
        )
        rows.append(row)

    frame = pd.DataFrame(rows).sort_values("image_id", kind="stable").reset_index(drop=True)
    return apply_label_rules(frame, rules)
