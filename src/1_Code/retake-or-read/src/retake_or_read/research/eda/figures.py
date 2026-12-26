"""Every EDA figure. Each function takes tables that are also saved as CSV, so a figure
never shows a number that cannot be looked up.

Conventions come from ``research/plots.py``: one value axis, thin marks, direct labels,
text in ink colours, a legend whenever colour separates two groups. Blue marks what this
project predicts or acts on; grey marks context.

The grey is a neutral on purpose, so it fails a categorical-palette check for chroma and
nothing else: against the blue it keeps delta E 16 under protanopia and 19 for normal
vision, and 3.0:1 contrast against white. Every bar also carries its value as text.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

from ...constants import ALLOWED_LONG_EDGES, HANDCRAFTED_FEATURES
from .. import plots
from .data import CATEGORY_NAME, LABEL_NAMES, LABELS, PROJECT_CATEGORIES, EdaData

CONTEXT = "#949494"  # marks shown for context, not predicted by the project
DIVERGING_LOW, DIVERGING_MID, DIVERGING_HIGH = "#257de0", "#f1f1f1", "#f47230"

MEASURE_NAMES = {
    "luminance": "Luminance",
    "dark_pixel_fraction": "Dark-pixel fraction",
    "contrast": "Contrast",
    "laplacian_variance": "Laplacian variance",
    "gradient_strength": "Gradient strength",
    "megapixels": "Megapixels",
    "bytes_per_pixel": "File bytes per pixel",
    "jpeg_quality": "JPEG quality (estimated)",
}


def _percent(values: Sequence[float]) -> list[float]:
    return [100.0 * float(v) for v in values]


def _count_axis(ax, axis: str = "y") -> None:
    """Thousands separators on an axis that counts photos."""
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))


def _key(ax, entries: Sequence[tuple[str, str]], **kwargs) -> None:
    """A legend for bar colours: one swatch per (colour, text) entry."""
    for colour, text in entries:
        ax.plot([], [], color=colour, linewidth=6, label=text)
    plots.legend(ax, **kwargs)


def _horizontal_bars(
    ax,
    names: Sequence[str],
    values: Sequence[float],
    texts: Sequence[str],
    colours: Sequence[str],
    *,
    limit: float | None = None,
) -> None:
    """Horizontal bars, first row at the top."""
    plots.style_axis(ax, value_axis="x")
    count = len(names)
    positions = list(range(count - 1, -1, -1))
    finite = [v for v in values if np.isfinite(v)]
    top = limit if limit is not None else max(max(finite, default=0.0) * 1.18, 1e-9)
    ax.set_ylim(-0.6, count - 0.4)
    ax.set_xlim(0, top)
    for colour in dict.fromkeys(colours):
        chosen = [i for i, c in enumerate(colours) if c == colour]
        plots.draw_bars(
            ax,
            [positions[i] for i in chosen],
            [values[i] for i in chosen],
            color=colour,
            horizontal=True,
            slot=1.0,
        )
    plots.label_bars(ax, positions, [v if np.isfinite(v) else 0.0 for v in values], texts, horizontal=True)
    ax.set_yticks(positions, list(names))
    ax.tick_params(axis="y", labelsize=8.5, colors=plots.INK)


# Labels
def class_balance(balance: pd.DataFrame, data: EdaData, path: Path) -> None:
    partitions = [p.name for p in data.partitions]
    fig, (ax,) = plots.new_figure(1, panel_size=(6.8, 3.7))
    slot = min(0.26, 0.78 / len(partitions))
    ax.set_xlim(-0.6, len(LABELS) - 0.4)
    top = float(np.nanmax(balance["prevalence"])) * 100 if len(balance) else 1.0
    ax.set_ylim(0, max(top * 1.22, 1.0))
    for index, partition in enumerate(partitions):
        rows = balance[balance["partition"] == partition].set_index("label")
        values = _percent([rows.loc[label, "prevalence"] for label in LABELS])
        offset = (index - (len(partitions) - 1) / 2) * slot
        positions = [i + offset for i in range(len(LABELS))]
        colour = plots.SERIES[index % len(plots.SERIES)]
        plots.draw_bars(ax, positions, values, color=colour, slot=slot)
        plots.label_bars(ax, positions, values, [f"{v:.1f}" for v in values])
        note = " (description only)" if partition == "holdout" else ""
        ax.plot([], [], color=colour, linewidth=6, label=f"{partition}{note}")
    ax.set_xticks(range(len(LABELS)), [LABEL_NAMES[label] for label in LABELS])
    ax.tick_params(axis="x", labelsize=9, colors=plots.INK)
    ax.set_ylabel("Photos with the label (%)")
    rules = ", ".join(f"{data.label_rule(label)} of 5 for {label}" for label in LABELS)
    plots.title(ax, "Label prevalence by partition", f"Positive from votes: {rules}")
    plots.legend(ax, loc="upper right", ncols=1)
    plots.save(fig, path)


def _category_colours(keys: Sequence[str]) -> list[str]:
    return [plots.SERIES[0] if key in PROJECT_CATEGORIES else CONTEXT for key in keys]


def flaw_categories(prevalence: pd.DataFrame, data: EdaData, path: Path) -> None:
    rows = prevalence[prevalence["group"] == data.development_name].sort_values(
        "share_at_rule", ascending=False, kind="stable"
    )
    fig, (ax,) = plots.new_figure(1, panel_size=(6.8, 3.9))
    values = _percent(rows["share_at_rule"])
    _horizontal_bars(
        ax,
        rows["name"].tolist(),
        values,
        [f"{v:.1f}%" for v in values],
        _category_colours(rows["category"].tolist()),
    )
    ax.set_xlabel(f"Share of {data.development_name} photos (%)")
    plots.title(
        ax,
        "What the annotators marked",
        f"At least 2 of 5 votes (unrecognizable: at least {data.label_rule('unrecognizable')})",
        legend_row=True,
    )
    _key(
        ax,
        [(plots.SERIES[0], "predicted by this project"), (CONTEXT, "marked, not predicted")],
        loc="lower right",
        ncols=1,
    )
    plots.save(fig, path)


def votes(distribution: pd.DataFrame, data: EdaData, path: Path) -> None:
    rows = distribution[distribution["group"] == data.development_name]
    fig, axes = plots.new_figure(len(LABELS), columns=3, panel_size=(3.6, 3.4))
    for ax, label in zip(axes, LABELS, strict=True):
        category = {"blur": "BLR", "darkness": "DRK", "unrecognizable": "UNR"}[label]
        counts = [
            int(rows[(rows["category"] == category) & (rows["votes"] == v)]["photos"].iloc[0])
            for v in range(6)
        ]
        rule = data.label_rule(label)
        ax.set_xlim(-0.6, 5.6)
        ax.set_ylim(0, max(max(counts) * 1.18, 1))
        negative = [v for v in range(6) if v < rule]
        positive = [v for v in range(6) if v >= rule]
        plots.draw_bars(ax, negative, [counts[v] for v in negative], color=CONTEXT, slot=1.0)
        plots.draw_bars(ax, positive, [counts[v] for v in positive], color=plots.SERIES[0], slot=1.0)
        plots.label_bars(ax, list(range(6)), counts, [f"{c:,}" for c in counts])
        ax.set_xticks(range(6))
        ax.set_xlabel("Votes out of 5")
        _count_axis(ax)
        plots.title(ax, LABEL_NAMES[label], f"positive from {rule} votes", legend_row=False)
    axes[0].set_ylabel(f"Photos ({data.development_name})")
    _key(
        axes[-1],
        [(plots.SERIES[0], "counts as positive"), (CONTEXT, "counts as negative")],
        loc="upper right",
        ncols=1,
    )
    plots.save(fig, path)


def agreement(table: pd.DataFrame, data: EdaData, path: Path) -> None:
    rows = table[table["group"] == data.development_name].sort_values(
        "fleiss_kappa", ascending=False, kind="stable"
    )
    fig, (ax,) = plots.new_figure(1, panel_size=(6.8, 3.9))
    values = [float(v) for v in rows["fleiss_kappa"]]
    _horizontal_bars(
        ax,
        rows["name"].tolist(),
        values,
        [f"{v:.2f}" for v in values],
        _category_colours(rows["category"].tolist()),
        limit=1.0,
    )
    ax.set_xlabel("Fleiss' kappa (0 = agreement by chance, 1 = full agreement)")
    plots.title(ax, "Agreement between the five annotators", f"{data.development_name.capitalize()} photos")
    _key(
        ax,
        [(plots.SERIES[0], "predicted by this project"), (CONTEXT, "marked, not predicted")],
        loc="lower right",
        ncols=1,
    )
    plots.save(fig, path)


def vote_rule(table: pd.DataFrame, data: EdaData, path: Path) -> None:
    rows = table[table["group"] == data.development_name]
    fig, (ax,) = plots.new_figure(1, panel_size=(6.8, 3.9))
    top = float(rows["prevalence"].max()) * 100 if len(rows) else 1.0
    ax.set_xlim(0.6, 5.4)
    ax.set_ylim(0, max(top * 1.12, 1.0))
    for index, label in enumerate(LABELS):
        line = rows[rows["label"] == label].sort_values("min_votes")
        x = line["min_votes"].tolist()
        y = _percent(line["prevalence"])
        colour = plots.SERIES[index]
        plots.draw_line(ax, x, y, color=colour, label=LABEL_NAMES[label])
        chosen = line[line["project_rule"]]
        if len(chosen):
            cx, cy = float(chosen["min_votes"].iloc[0]), 100 * float(chosen["prevalence"].iloc[0])
            ax.plot(
                [cx],
                [cy],
                linestyle="none",
                marker="o",
                markersize=13,
                markerfacecolor="none",
                markeredgecolor=plots.INK,
                markeredgewidth=1.3,
                zorder=5,
            )
            ax.annotate(
                f"{cy:.1f}%",
                (cx, cy),
                xytext=(9, 7),
                textcoords="offset points",
                fontsize=8,
                color=plots.INK,
                ha="left",
                va="bottom",
            )
    ax.plot(
        [],
        [],
        linestyle="none",
        marker="o",
        markersize=9,
        markerfacecolor="none",
        markeredgecolor=plots.INK,
        markeredgewidth=1.3,
        label="rule used by this project",
    )
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Minimum number of votes (out of 5) for a positive label")
    ax.set_ylabel(f"Positive {data.development_name} photos (%)")
    plots.title(ax, "The vote rule sets how common each label is")
    plots.legend(ax, loc="upper right", ncols=1)
    plots.save(fig, path)


def label_overlap(overlap: pd.DataFrame, data: EdaData, path: Path) -> None:
    rows = overlap[overlap["group"] == data.development_name].sort_values(
        "share", ascending=False, kind="stable"
    )
    fig, (ax,) = plots.new_figure(1, panel_size=(7.4, 3.7))
    values = _percent(rows["share"])
    colours = [plots.SERIES[0] if flag else CONTEXT for flag in rows["unrecognizable"]]
    _horizontal_bars(
        ax,
        rows["combination"].tolist(),
        values,
        [f"{v:.1f}% ({n:,})" for v, n in zip(values, rows["photos"], strict=True)],
        colours,
    )
    ax.set_xlim(0, ax.get_xlim()[1] * 1.08)
    ax.set_xlabel(f"Share of {data.development_name} photos (%)")
    plots.title(ax, "Label combinations")
    _key(ax, [(plots.SERIES[0], "unrecognizable"), (CONTEXT, "recognizable")], loc="lower right", ncols=1)
    plots.save(fig, path)


def unrecognizable_by_flaw(table: pd.DataFrame, balance: pd.DataFrame, data: EdaData, path: Path) -> None:
    rows = table[table["group"] == data.development_name].sort_values(
        "coverage", ascending=False, kind="stable"
    )
    names = rows["name"].tolist()
    colours = [plots.SERIES[0] if key in ("BLR", "DRK") else CONTEXT for key in rows["category"]]
    fig, axes = plots.new_figure(2, columns=2, panel_size=(4.9, 3.9))
    coverage = _percent(rows["coverage"])
    _horizontal_bars(axes[0], names, coverage, [f"{v:.0f}%" for v in coverage], colours)
    axes[0].set_xlabel("Unrecognizable photos that have this mark (%)")
    plots.title(axes[0], "How much of the problem", "Marks overlap, so the bars do not add to 100%")

    rate = _percent(rows["rate_with"])
    _horizontal_bars(axes[1], names, rate, [f"{v:.0f}%" for v in rate], colours)
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("Photos with this mark that are unrecognizable (%)")
    partition = data.partitions[0].name if not data.from_manifest else None
    base_rows = balance[balance["label"] == "unrecognizable"]
    if partition is not None:
        base_rows = base_rows[base_rows["partition"] == partition]
    else:
        base_rows = base_rows[base_rows["partition"] != "holdout"]
    positives, photos = int(base_rows["positives"].sum()), int(base_rows["photos"].sum())
    if photos:
        base = 100.0 * positives / photos
        axes[1].axvline(base, color=plots.INK_SECONDARY, linewidth=1.0, linestyle=(0, (3, 3)), zorder=1)
        axes[1].annotate(
            f"all photos: {base:.1f}%",
            (base, -0.55),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=7.5,
            color=plots.INK_SECONDARY,
            ha="left",
            va="bottom",
        )
    plots.title(axes[1], "How alarming the mark is", f"{data.development_name.capitalize()} photos")
    _key(
        axes[0],
        [(plots.SERIES[0], "the app has advice for it"), (CONTEXT, "no specific advice")],
        loc="lower right",
        ncols=1,
    )
    plots.save(fig, path)


def unrecognizable_by_votes(table: pd.DataFrame, data: EdaData, path: Path) -> None:
    rows = table[table["group"] == data.development_name]
    fig, (ax,) = plots.new_figure(1, panel_size=(6.8, 3.9))
    top = 1.0
    for index, key in enumerate(("BLR", "DRK")):
        line = rows[(rows["category"] == key) & (rows["photos"] > 0)].sort_values("votes")
        x = line["votes"].to_numpy(dtype=float)
        y = np.array(_percent(line["rate"]))
        low = np.array(_percent(line["ci_low"]))
        high = np.array(_percent(line["ci_high"]))
        colour = plots.SERIES[index]
        ax.errorbar(
            x,
            y,
            yerr=[np.clip(y - low, 0, None), np.clip(high - y, 0, None)],
            fmt="none",
            ecolor=colour,
            elinewidth=1.2,
            capsize=3,
            zorder=2,
        )
        plots.draw_line(ax, x.tolist(), y.tolist(), color=colour, label=f"{CATEGORY_NAME[key]} votes")
        if len(y):
            ax.annotate(
                f"{y[-1]:.0f}%",
                (x[-1], y[-1]),
                xytext=(8, 0),
                textcoords="offset points",
                fontsize=8,
                color=plots.INK,
                ha="left",
                va="center",
            )
            top = max(top, float(high.max()))
    ax.set_xlim(-0.4, 5.6)
    ax.set_ylim(0, top * 1.12)
    ax.set_xticks(range(6))
    ax.set_xlabel("Annotators (out of 5) who marked the flaw")
    ax.set_ylabel("Unrecognizable photos (%)")
    plots.title(
        ax,
        "The more annotators see the flaw, the more often the photo is unrecognizable",
        f"{data.development_name.capitalize()} photos; whiskers are 95% intervals",
    )
    plots.legend(ax, loc="upper left", ncols=1)
    plots.save(fig, path)


# Photos
def _histogram(ax, values: np.ndarray, bins: np.ndarray, colour: str = plots.SERIES[0]) -> None:
    counts, edges = np.histogram(values, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    margin = 0.02 * (edges[-1] - edges[0])
    ax.set_xlim(edges[0] - margin, edges[-1] + margin)
    ax.set_ylim(0, max(counts.max() * 1.12, 1))
    _count_axis(ax)
    plots.draw_bars(
        ax,
        centres.tolist(),
        counts.tolist(),
        color=colour,
        slot=float(edges[1] - edges[0]),
        thickness_px=40.0,
    )


def dimensions(data: EdaData, path: Path) -> None:
    readable = data.development[data.development["readable"]]
    megapixels = readable["megapixels"].to_numpy(dtype=np.float64)
    aspect = (readable["oriented_width"] / readable["oriented_height"].clip(lower=1)).to_numpy(
        dtype=np.float64
    )
    fig, axes = plots.new_figure(2, columns=2, panel_size=(4.7, 3.3))
    if megapixels.size:
        hi = max(float(np.percentile(megapixels, 99.5)), 1e-3)
        _histogram(axes[0], np.clip(megapixels, 0, hi), np.linspace(0, hi, 31))
        _histogram(axes[1], np.clip(aspect, 0.4, 2.2), np.linspace(0.4, 2.2, 37))
    axes[0].set_xlabel("Megapixels (top 0.5% clipped)")
    axes[0].set_ylabel(f"Photos ({data.development_name})")
    plots.title(axes[0], "Resolution")
    axes[1].set_xlabel("Width / height after EXIF rotation (1 = square)")
    plots.title(axes[1], "Aspect ratio")
    plots.save(fig, path)


def long_edge(data: EdaData, path: Path) -> None:
    readable = data.development[data.development["readable"]]
    edge = np.maximum(readable["oriented_width"], readable["oriented_height"]).to_numpy(dtype=np.float64)
    fig, (ax,) = plots.new_figure(1, panel_size=(6.8, 3.6))
    if edge.size:
        hi = max(float(np.percentile(edge, 99.5)), float(max(ALLOWED_LONG_EDGES)) * 1.5)
        _histogram(ax, np.clip(edge, 0, hi), np.linspace(0, hi, 41))
        top = ax.get_ylim()[1]
        for size in ALLOWED_LONG_EDGES:
            ax.axvline(size, color=plots.INK, linewidth=1.1, linestyle=(0, (3, 3)), zorder=4)
            ax.annotate(
                f"{size}",
                (size, top),
                xytext=(3, -3),
                textcoords="offset points",
                fontsize=8,
                color=plots.INK,
                ha="left",
                va="top",
            )
    ax.set_xlabel("Long edge in pixels (top 0.5% clipped); dashed lines: the two model sizes")
    ax.set_ylabel(f"Photos ({data.development_name})")
    plots.title(ax, "Photo size against the model's input size")
    plots.save(fig, path)


def jpeg(measured: pd.DataFrame, experiment_qualities: Sequence[int], data: EdaData, path: Path) -> None:
    quality = measured["jpeg_quality"].dropna().to_numpy(dtype=np.float64)
    fig, axes = plots.new_figure(2, columns=2, panel_size=(4.7, 3.4))
    if quality.size:
        _histogram(axes[0], quality, np.arange(0.5, 101.5, 2.0))
        top = axes[0].get_ylim()[1]
        for q in experiment_qualities:
            axes[0].axvline(q, color=plots.INK, linewidth=1.0, linestyle=(0, (3, 3)), zorder=4)
            axes[0].annotate(
                f"Q{q}",
                (q, top),
                xytext=(2, -3),
                textcoords="offset points",
                fontsize=7.5,
                color=plots.INK,
                ha="left",
                va="top",
            )
    axes[0].set_xlabel("Estimated JPEG quality; dashed lines: the experiment's levels")
    axes[0].set_ylabel(f"Photos ({data.development_name})")
    plots.title(axes[0], "Compression of the released photos")

    sampling = measured["chroma_subsampling"].replace("", np.nan).dropna()
    counts = sampling.value_counts()
    names = counts.index.tolist()
    shares = [100.0 * c / max(int(counts.sum()), 1) for c in counts.tolist()]
    if names:
        _horizontal_bars(
            axes[1], names, shares, [f"{s:.1f}%" for s in shares], [plots.SERIES[0]] * len(names), limit=118
        )
    axes[1].set_xlabel("Share of JPEG photos (%)")
    plots.title(axes[1], "Chroma subsampling")
    plots.save(fig, path)


def _two_group_density(
    ax, values: np.ndarray, flags: np.ndarray, bins: np.ndarray, names: tuple[str, str]
) -> None:
    peak = 0.0
    for index, flag in enumerate((0, 1)):
        subset = values[flags == flag]
        if subset.size == 0:
            continue
        density, edges = np.histogram(subset, bins=bins, density=True)
        ax.stairs(
            density,
            edges,
            color=plots.SERIES[index],
            linewidth=2.0,
            label=f"{names[index]} (n = {subset.size:,})",
            zorder=3,
        )
        peak = max(peak, float(density.max()))
    margin = 0.02 * (bins[-1] - bins[0])
    ax.set_xlim(bins[0] - margin, bins[-1] + margin)
    ax.set_ylim(0, max(peak * 1.18, 1e-9))
    ax.set_yticks([])
    ax.set_ylabel("Density")
    plots.legend(ax, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncols=2)


def brightness_sharpness(merged: pd.DataFrame, path: Path) -> None:
    """``merged`` holds development photos with their labels and measurements."""
    fig, axes = plots.new_figure(2, columns=2, panel_size=(4.9, 3.4))
    if len(merged):
        _two_group_density(
            axes[0],
            merged["luminance"].to_numpy(),
            merged["darkness"].to_numpy(),
            np.linspace(0, 1, 41),
            ("no darkness label", "darkness label"),
        )
        sharpness = np.log10(merged["laplacian_variance"].to_numpy() + 1.0)
        hi = max(float(np.percentile(sharpness, 99.5)), 1.0)
        _two_group_density(
            axes[1],
            np.clip(sharpness, 0, hi),
            merged["blur"].to_numpy(),
            np.linspace(0, hi, 41),
            ("no blur label", "blur label"),
        )
    axes[0].set_xlabel("Mean luminance (0 = black, 1 = white)")
    plots.title(axes[0], "Brightness by darkness label", legend_row=True)
    axes[1].set_xlabel("log10(1 + Laplacian variance)")
    plots.title(axes[1], "Sharpness by blur label", legend_row=True)
    plots.save(fig, path)


def measure_signal(signal: pd.DataFrame, data: EdaData, path: Path) -> None:
    """A dot per measure: how well it alone ranks positive above negative photos."""
    fig, axes = plots.new_figure(len(LABELS), columns=3, panel_size=(3.7, 3.6))
    order = [m for m in MEASURE_NAMES if m in set(signal["measure"])]
    for panel, (ax, label) in enumerate(zip(axes, LABELS, strict=True)):
        plots.style_axis(ax, value_axis="x")
        rows = signal[signal["label"] == label].set_index("measure")
        positions = list(range(len(order) - 1, -1, -1))
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlim(0.5, 1.0)
        for position, measure in zip(positions, order, strict=True):
            if measure not in rows.index or not np.isfinite(rows.loc[measure, "separation"]):
                continue
            value = float(rows.loc[measure, "separation"])
            colour = plots.SERIES[0] if measure in HANDCRAFTED_FEATURES else CONTEXT
            ax.plot([0.5, value], [position, position], color=colour, linewidth=2.0, zorder=2)
            ax.plot(
                [value],
                [position],
                linestyle="none",
                marker="o",
                markersize=7.5,
                markerfacecolor=colour,
                markeredgecolor=plots.SURFACE,
                markeredgewidth=1.4,
                zorder=3,
            )
            direction = "↑" if rows.loc[measure, "direction"] == "higher" else "↓"
            ax.annotate(
                f"{value:.2f} {direction}",
                (value, position),
                xytext=(7, 0),
                textcoords="offset points",
                fontsize=7.5,
                color=plots.INK,
                ha="left",
                va="center",
            )
        ax.set_yticks(positions, [MEASURE_NAMES[m] for m in order] if panel == 0 else [""] * len(order))
        ax.tick_params(axis="y", labelsize=8.5, colors=plots.INK)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_xlabel("AUC of the measure alone (0.5 = chance)")
        # every panel gets a subtitle line so that the three titles sit at one height
        plots.title(ax, LABEL_NAMES[label], "↑ higher when positive, ↓ lower" if panel == 0 else " ")
    _key(
        axes[-1],
        [(plots.SERIES[0], "model feature"), (CONTEXT, "file fact, not a feature")],
        loc="lower right",
        ncols=1,
    )
    plots.save(fig, path)


def _diverging(value: float) -> tuple[float, float, float]:
    """Blue for -1, light grey for 0, orange for +1."""
    low, mid, high = (np.array(to_rgb(c)) for c in (DIVERGING_LOW, DIVERGING_MID, DIVERGING_HIGH))
    t = float(np.clip(value, -1.0, 1.0))
    mixed = mid + (high - mid) * t if t >= 0 else mid + (low - mid) * (-t)
    return float(mixed[0]), float(mixed[1]), float(mixed[2])


def correlation(matrix: pd.DataFrame, names: dict[str, str], heading: str, subtitle: str, path: Path) -> None:
    """A square of Spearman correlations. ``matrix`` has a first column of row keys."""
    key_column = matrix.columns[0]
    keys = matrix[key_column].tolist()
    values = matrix.drop(columns=[key_column]).to_numpy(dtype=np.float64)
    count = len(keys)
    side = max(3.2, 0.5 * count + 1.7)
    fig, (ax,) = plots.new_figure(1, panel_size=(side + 1.0, side))
    ax.grid(False)
    for side_name in ("top", "right", "left", "bottom"):
        ax.spines[side_name].set_visible(False)
    for row in range(count):
        for column in range(count):
            value = values[row, column]
            if row == column or not np.isfinite(value):
                continue  # the diagonal is always 1 and would only draw the eye
            ax.add_patch(
                Rectangle(
                    (column - 0.5 + 0.02, row - 0.5 + 0.02),
                    0.96,
                    0.96,
                    facecolor=_diverging(value),
                    edgecolor="none",
                    zorder=2,
                )
            )
            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color=plots.INK,
                zorder=3,
            )
    labels = [names.get(key, key) for key in keys]
    ax.set_xlim(-0.5, count - 0.5)
    ax.set_ylim(count - 0.5, -0.5)
    ax.set_xticks(range(count), labels, rotation=35, ha="right")
    ax.set_yticks(range(count), labels)
    ax.tick_params(axis="both", labelsize=8, colors=plots.INK)
    ax.set_aspect("equal")
    ax.set_title(heading, loc="left", color=plots.INK, fontsize=10, fontweight="bold", pad=22)
    ax.annotate(  # placed in points, because the panel's height varies with the number of rows
        subtitle,
        (0.0, 1.0),
        xycoords="axes fraction",
        xytext=(0, 7),
        textcoords="offset points",
        fontsize=8,
        color=plots.INK_SECONDARY,
        ha="left",
        va="bottom",
    )
    plots.save(fig, path)


def collections(summary: pd.DataFrame, path: Path) -> None:
    """Median and middle half of brightness and sharpness for each image collection."""
    fig, axes = plots.new_figure(2, columns=2, panel_size=(4.9, max(2.6, 0.5 * len(summary) + 1.6)))
    panels = (
        ("luminance", "Mean luminance (0 = black, 1 = white)", "Brightness"),
        ("log_sharpness", "log10(1 + Laplacian variance)", "Sharpness"),
    )
    names = summary["collection"].tolist()
    positions = list(range(len(names) - 1, -1, -1))
    for panel, (ax, (stem, xlabel, heading)) in enumerate(zip(axes, panels, strict=True)):
        plots.style_axis(ax, value_axis="x")
        ax.set_ylim(-0.6, len(names) - 0.4)
        low = summary[f"{stem}_p25"].to_numpy(dtype=float)
        mid = summary[f"{stem}_median"].to_numpy(dtype=float)
        high = summary[f"{stem}_p75"].to_numpy(dtype=float)
        finite = np.concatenate([low[np.isfinite(low)], high[np.isfinite(high)]])
        if finite.size:
            span = max(float(finite.max() - finite.min()), 1e-6)
            ax.set_xlim(max(0.0, float(finite.min()) - 0.25 * span), float(finite.max()) + 0.25 * span)
        for index, position in enumerate(positions):
            if not np.isfinite(mid[index]):
                continue
            colour = plots.SERIES[0] if index == 0 else plots.SERIES[1]
            ax.plot([low[index], high[index]], [position, position], color=colour, linewidth=2.0, zorder=2)
            ax.plot(
                [mid[index]],
                [position],
                linestyle="none",
                marker="o",
                markersize=7.5,
                markerfacecolor=colour,
                markeredgecolor=plots.SURFACE,
                markeredgewidth=1.4,
                zorder=3,
            )
            ax.annotate(
                f"{mid[index]:.2f}",
                (mid[index], position),
                xytext=(0, 7),
                textcoords="offset points",
                fontsize=7.5,
                color=plots.INK,
                ha="center",
                va="bottom",
            )
        ax.set_yticks(positions, names if panel == 0 else [""] * len(names))
        ax.tick_params(axis="y", labelsize=8.5, colors=plots.INK)
        ax.set_xlabel(xlabel)
        plots.title(ax, heading, "Dot: median. Line: middle half of the photos" if panel == 0 else " ")
    plots.save(fig, path)
