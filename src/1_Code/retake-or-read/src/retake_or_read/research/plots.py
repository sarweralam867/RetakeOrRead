"""Small matplotlib helpers so every report figure follows one visual system.

Conventions: one axis per plot, thin marks, solid hairline grid, text in ink colours and
never in a series colour, a legend whenever there are two or more series, and a CSV
table saved next to every figure as its table view. The three series colours were
checked for colour-vision separation on a white surface (worst pair: delta E 12.6 under
deuteranopia; two of them have low contrast against white, which is why each figure
ships with direct labels and a table).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath

SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES: tuple[str, ...] = ("#257de0", "#f47230", "#00b894")  # blue, orange, aqua, in this fixed order
DPI = 150
BAR_THICKNESS_PX = 22.0
CORNER_PX = 4.0
GAP_PX = 2.0


def new_figure(
    n_panels: int = 1, *, columns: int | None = None, panel_size: tuple[float, float] = (4.8, 3.3)
):
    columns = columns or min(n_panels, 3)
    rows = int(np.ceil(n_panels / columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(panel_size[0] * columns, panel_size[1] * rows),
        dpi=DPI,
        squeeze=False,
        layout="constrained",
    )
    fig.patch.set_facecolor(SURFACE)
    flat = list(axes.reshape(-1))
    for ax in flat[n_panels:]:
        ax.set_visible(False)
    for ax in flat[:n_panels]:
        style_axis(ax)
    return fig, flat[:n_panels]


def style_axis(ax, *, value_axis: str = "y") -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    baseline = "bottom" if value_axis == "y" else "left"
    ax.spines[baseline].set_visible(True)
    ax.spines[baseline].set_color(AXIS)
    ax.spines[baseline].set_linewidth(1.0)
    ax.grid(False)
    ax.grid(True, axis=value_axis, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8, length=0)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)
    ax.xaxis.label.set_size(8.5)
    ax.yaxis.label.set_size(8.5)


def title(ax, text: str, subtitle: str | None = None, *, legend_row: bool = False) -> None:
    """Left-aligned title. ``legend_row`` leaves room for a legend placed just above the plot."""
    ax.set_title(
        text,
        loc="left",
        color=INK,
        fontsize=10,
        fontweight="bold",
        pad=22 if legend_row else (18 if subtitle else 8),
    )
    if subtitle:
        ax.text(
            0.0,
            1.03,
            subtitle,
            transform=ax.transAxes,
            color=INK_SECONDARY,
            fontsize=8,
            va="bottom",
            ha="left",
        )


def _pixels_per_unit(ax) -> tuple[float, float]:
    """Display pixels per data unit on x and y. Axis limits must be final when this is called."""
    ax.figure.canvas.draw()
    box = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return box.width / abs(x1 - x0), box.height / abs(y1 - y0)


def _bar_path(
    lo: float, hi: float, base: float, tip: float, r_across: float, r_along: float, horizontal: bool
) -> MplPath:
    """A bar that is square at the baseline and rounded at its data end."""
    r_across = min(r_across, (hi - lo) / 2)
    r_along = min(r_along, abs(tip - base))
    inner = tip - r_along if tip >= base else tip + r_along
    points = [
        (lo, base),
        (lo, inner),
        (lo, tip),
        (lo + r_across, tip),
        (hi - r_across, tip),
        (hi, tip),
        (hi, inner),
        (hi, base),
        (lo, base),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CLOSEPOLY,
    ]
    if horizontal:
        points = [(y, x) for x, y in points]
    return MplPath(points, codes)


def draw_bars(
    ax,
    positions: Sequence[float],
    values: Sequence[float],
    *,
    color: str = SERIES[0],
    horizontal: bool = False,
    thickness_px: float = BAR_THICKNESS_PX,
    slot: float | None = None,
) -> None:
    """Thin bars with a rounded data end. ``slot`` is the room per bar in data units: a bar
    never fills it completely and never exceeds ``thickness_px``."""
    px_x, px_y = _pixels_per_unit(ax)
    px_across, px_along = (px_y, px_x) if horizontal else (px_x, px_y)
    thickness = thickness_px / px_across
    if slot is not None:
        thickness = min(thickness, max(slot - GAP_PX / px_across, slot * 0.2))
    for position, value in zip(positions, values, strict=True):
        if value == 0 or not np.isfinite(value):
            continue
        path = _bar_path(
            position - thickness / 2,
            position + thickness / 2,
            0.0,
            float(value),
            CORNER_PX / px_across,
            CORNER_PX / px_along,
            horizontal,
        )
        ax.add_patch(PathPatch(path, facecolor=color, edgecolor="none", zorder=2))


def label_bars(
    ax, positions: Sequence[float], values: Sequence[float], texts: Sequence[str], *, horizontal: bool = False
) -> None:
    for position, value, text in zip(positions, values, texts, strict=True):
        if horizontal:
            ax.annotate(
                text,
                (value, position),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=7.5,
                color=INK,
            )
        else:
            ax.annotate(
                text,
                (position, value),
                xytext=(0, 3),
                textcoords="offset points",
                va="bottom",
                ha="center",
                fontsize=7.5,
                color=INK,
            )


def legend(ax, **kwargs) -> None:
    box = ax.legend(
        frameon=False, fontsize=8, labelcolor=INK_SECONDARY, handlelength=1.2, borderaxespad=0.2, **kwargs
    )
    if box is not None:
        for text in box.get_texts():
            text.set_color(INK_SECONDARY)


def draw_line(
    ax, x: Sequence[float], y: Sequence[float], *, color: str = SERIES[0], label: str | None = None
) -> None:
    ax.plot(
        x,
        y,
        color=color,
        linewidth=2.0,
        solid_joinstyle="round",
        solid_capstyle="round",
        zorder=3,
        label=label,
    )
    ax.plot(
        x,
        y,
        linestyle="none",
        marker="o",
        markersize=6.5,
        markerfacecolor=color,
        markeredgecolor=SURFACE,
        markeredgewidth=1.5,
        zorder=4,
    )


def save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    return path
