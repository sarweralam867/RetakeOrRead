"""A text-derived weak label from VizWiz-Captions (SRS 1.6 EXT-07; plan 1.2 section 14.3).

The captioners of VizWiz-Captions describe each training photo in words. When a photo cannot
be described they choose a pre-written caption ("Quality issues are too severe to recognize
visual content."), marked ``is_precanned``. The share of a photo's captions that are
pre-written is a second, independent signal of unrecognizability, from another modality
(text written by different annotators). It is used in two ways, never at runtime:

* agreement with the quality vote label (Cohen's kappa), as a check on label noise;
* weak supervision in ``rr cv --captions``: on the training folds only, the
  unrecognizability label becomes "vote label OR caption label"; validation folds keep the
  vote label, so the comparison with ``logreg_C1`` is fair.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

PRECANNED_SHARE = 0.6  # 3 of 5 captions pre-written


def load_caption_labels(files: list[str | Path], *, share: float = PRECANNED_SHARE) -> pd.DataFrame:
    """One row per photo: number of captions, number pre-written, and the weak label."""
    rows: list[dict[str, Any]] = []
    for path in files:
        content = json.loads(Path(path).read_text(encoding="utf-8"))
        names = {image["id"]: Path(str(image["file_name"])).name for image in content.get("images", [])}
        counts: dict[str, list[int]] = {}
        for note in content.get("annotations", []):
            name = names.get(note.get("image_id"))
            if name is None:
                continue
            entry = counts.setdefault(name, [0, 0])
            entry[0] += 1
            entry[1] += int(bool(note.get("is_precanned", False)))
        for name, (total, precanned) in counts.items():
            rows.append({"image_id": name, "captions": total, "precanned": precanned})
    frame = pd.DataFrame(rows, columns=["image_id", "captions", "precanned"])
    frame["caption_unrecognizable"] = (frame["precanned"] >= share * frame["captions"]).astype(int)
    return frame.drop_duplicates("image_id")
