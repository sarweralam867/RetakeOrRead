"""Contact sheets: small grids of real photos for the slides.

Numbers say how many photos carry a label; a sheet shows what such photos look like.
Examples are drawn from development photos only, with a fixed seed, and every photo is
captioned with its file name and votes so that one can be swapped for another.

The photos were taken by blind people in their homes. Look at every example before it
goes on a slide and replace any that shows a person, an address, a card or a screen.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ...imaging import to_rgb
from ..config import ExperimentConfig
from .data import EdaData

CELL = 200
PAD = 10
INK = (25, 25, 25)
INK_SECONDARY = (102, 102, 102)
CELL_BACKGROUND = (243, 243, 243)

ExampleRule = Callable[[pd.DataFrame], pd.Series]
EXAMPLE_GROUPS: tuple[tuple[str, str, str, ExampleRule], ...] = (
    (
        "no_flaw",
        "No flaw marked",
        "At least 4 of 5 'no flaw' votes and no unrecognizable vote",
        lambda f: (f["votes_NON"] >= 4) & (f["votes_unrecognizable"] == 0),
    ),
    (
        "blur",
        "Blur, still recognizable",
        "At least 4 of 5 blur votes and no unrecognizable vote",
        lambda f: (f["votes_BLR"] >= 4) & (f["votes_unrecognizable"] == 0),
    ),
    (
        "darkness",
        "Darkness",
        "At least 4 of 5 darkness votes",
        lambda f: f["votes_DRK"] >= 4,
    ),
    (
        "unrecognizable",
        "Unrecognizable",
        "At least 4 of 5 unrecognizable votes",
        lambda f: f["votes_unrecognizable"] >= 4,
    ),
    (
        "borderline",
        "Borderline",
        "Exactly 2 unrecognizable votes: positive under the dataset authors' rule, negative under ours",
        lambda f: f["votes_unrecognizable"] == 2,
    ),
    (
        "no_advice",
        "Unrecognizable without a blur or darkness label",
        "Only the general retake message can apply to these",
        lambda f: (f["unrecognizable"] == 1) & (f["blur"] == 0) & (f["darkness"] == 0),
    ),
)


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def thumbnail(path: Path, box: int = CELL) -> Image.Image | None:
    """A small RGB copy that fits in a ``box`` square, turned the way a viewer shows it."""
    try:
        img = Image.open(path)
        img.draft("RGB", (2 * box, 2 * box))  # fast reduced-size JPEG decode
        img.load()
        with contextlib.suppress(ValueError, TypeError, KeyError, AttributeError, SyntaxError):
            img = ImageOps.exif_transpose(img)
        img = to_rgb(img)
        img.thumbnail((box, box), Image.Resampling.LANCZOS)
        return img
    except MemoryError:
        raise
    except Exception:
        return None


def _fit(draw: ImageDraw.ImageDraw, text: str, font, width: int) -> str:
    """Shorten ``text`` with an ellipsis until it fits in ``width`` pixels."""
    if draw.textlength(text, font=font) <= width:
        return text
    while len(text) > 1 and draw.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


def contact_sheet(
    items: Sequence[tuple[Path, Sequence[str]]],
    heading: str,
    note: str,
    path: Path,
    *,
    columns: int = 6,
    cell: int = CELL,
) -> int:
    """Write a grid of thumbnails, each with up to two caption lines. Returns how many were drawn."""
    drawn = [(thumbnail(photo, cell), caption) for photo, caption in items]
    drawn = [(image, caption) for image, caption in drawn if image is not None]
    if not drawn:
        return 0
    title_font, note_font, caption_font = _font(20), _font(13), _font(12)
    caption_height = 2 * 16 + 4
    rows = int(np.ceil(len(drawn) / columns))
    width = PAD + columns * (cell + PAD)
    top = 66
    height = top + rows * (cell + caption_height + PAD) + PAD
    sheet = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    draw.text((PAD, 12), _fit(draw, heading, title_font, width - 2 * PAD), fill=INK, font=title_font)
    draw.text((PAD, 40), _fit(draw, note, note_font, width - 2 * PAD), fill=INK_SECONDARY, font=note_font)
    for index, (image, caption) in enumerate(drawn):
        column, row = index % columns, index // columns
        x = PAD + column * (cell + PAD)
        y = top + row * (cell + caption_height + PAD)
        draw.rectangle((x, y, x + cell - 1, y + cell - 1), fill=CELL_BACKGROUND)
        sheet.paste(image, (x + (cell - image.width) // 2, y + (cell - image.height) // 2))
        for line, text in enumerate(list(caption)[:2]):
            draw.text(
                (x, y + cell + 3 + 16 * line),
                _fit(draw, text, caption_font, cell),
                fill=INK if line == 0 else INK_SECONDARY,
                font=caption_font,
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, format="JPEG", quality=88)
    return len(drawn)


def short_name(image_id: str) -> str:
    stem = Path(image_id).stem
    return stem[len("VizWiz_") :] if stem.startswith("VizWiz_") else stem


def _votes_caption(row: pd.Series) -> str:
    return f"blur {int(row['votes_BLR'])} · dark {int(row['votes_DRK'])} · unrec. {int(row['votes_unrecognizable'])} of 5"


def example_sheets(
    cfg: ExperimentConfig,
    data: EdaData,
    out_dir: Path,
    *,
    per_group: int = 12,
    prefix: str = "fig15_examples",
) -> pd.DataFrame:
    """One sheet per example group. Returns the list of photos used."""
    development = data.development[data.development["readable"]].sort_values("image_id", kind="stable")
    rng = np.random.default_rng(cfg.seed)
    used = []
    for key, heading, rule_text, rule in EXAMPLE_GROUPS:
        candidates = development[rule(development).to_numpy()]
        if candidates.empty:
            continue
        picked = candidates.iloc[
            np.sort(rng.choice(len(candidates), size=min(per_group, len(candidates)), replace=False))
        ]
        items = [
            (
                cfg.image_path(row["official_split"], row["image_id"]),
                (short_name(row["image_id"]), _votes_caption(row)),
            )
            for _, row in picked.iterrows()
        ]
        file_name = f"{prefix}_{key}.jpg"
        drawn = contact_sheet(
            items,
            heading,
            f"{rule_text}. {len(candidates):,} such {data.development_name} photos; {len(items)} drawn at random.",
            out_dir / file_name,
        )
        if drawn:
            for _, row in picked.iterrows():
                used.append({"sheet": file_name, "group": heading, "image_id": row["image_id"]})
    return pd.DataFrame(used, columns=["sheet", "group", "image_id"])


def duplicate_sheet(
    cfg: ExperimentConfig, data: EdaData, pairs: pd.DataFrame | None, path: Path, *, max_pairs: int = 12
) -> int:
    """Confirmed duplicate pairs side by side: pairs that cross the holdout border first."""
    if pairs is None or pairs.empty:
        return 0
    pairs = pairs.copy()
    pairs["crosses"] = (pairs["split_a"] == "holdout") != (pairs["split_b"] == "holdout")
    pairs["near"] = pairs["kind"] == "near"
    pairs["texture"] = pairs[["texture_a", "texture_b"]].min(axis=1)
    # The pairs most worth a look come first: those that touch the holdout, then the
    # flattest photos, where the matching rule is least reliable.
    pairs = pairs.sort_values(
        ["crosses", "near", "texture", "image_a"], ascending=[False, False, True, True], kind="stable"
    )
    official = dict(zip(data.frame["image_id"], data.frame["official_split"], strict=True))
    items: list[tuple[Path, tuple[str, str]]] = []
    for _, pair in pairs.head(max_pairs).iterrows():
        detail = (
            "identical file"
            if pair["kind"] == "exact"
            else f"matched: RMS {float(pair['rms']):.1f}, texture {float(pair['texture']):.0f}"
        )
        if pair["image_a"] not in official or pair["image_b"] not in official:
            continue
        for side in ("a", "b"):
            image_id = pair[f"image_{side}"]
            caption = (f"{short_name(image_id)} ({pair[f'split_{side}']})", detail)
            items.append((cfg.image_path(official[image_id], image_id), caption))
    return contact_sheet(
        items,
        "Duplicate pairs",
        "Each pair sits side by side: pairs with a holdout photo first, then the flattest photos. Are the two really one photo?",
        path,
        columns=4,
    )
