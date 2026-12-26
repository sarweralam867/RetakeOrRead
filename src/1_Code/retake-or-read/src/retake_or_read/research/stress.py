"""`rr stress`: dose-response of the frozen model to controlled synthetic flaws (plan 1.2 section 13.2).

Clear tuning photos (no flaw label at all) are degraded at severities 0, 0.1, ..., 1 with
each function of ``augment.DEGRADATIONS`` and assessed through the runtime path of the
deployed bundle. For each flaw the report gives:

* the mean of the matching score at each severity and Spearman's rho between severity
  and that score over all photo-severity pairs (a robust model gives rho > 0);
* the share of photos flagged with that issue, and the share with a Retake decision, at
  each severity; the "flip severity" is the first one at which half are flagged;
* the mean of the other scores, to show cross-talk (for example, darkening raising blur).

The holdout is not read. Nothing is tuned on these results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..constants import FLAWS, LABEL_COLUMN, RETAKE, TARGETS
from ..imaging import decode_rgb, resize_long_edge
from ..pipeline import AssessmentPipeline
from .augment import DEGRADATIONS, SEVERITIES
from .config import ExperimentConfig
from .envinfo import environment_record, write_json
from .manifest import TUNE, split_frame


def _bundle_dir(cfg: ExperimentConfig, bundle: str | None) -> Path:
    if bundle:
        return Path(bundle)
    from .freeze import require_freeze

    record = require_freeze(cfg)
    return Path(record["bundles"][record["selected"]]["path"])


def run_stress_test(
    cfg: ExperimentConfig,
    manifest: pd.DataFrame,
    *,
    photos: int = 200,
    bundle: str | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    pipeline = AssessmentPipeline.from_dir(_bundle_dir(cfg, bundle))
    rows = split_frame(manifest, TUNE)
    clear = rows[(rows[[LABEL_COLUMN[t] for t in TARGETS]] == 0).all(axis=1)]
    if len(clear) > photos:
        clear = clear.sample(n=photos, random_state=cfg.seed)
    edge = max(pipeline.bundle.spec.long_edges)
    rng = np.random.default_rng(cfg.seed + 29)
    records = []
    iterator = list(clear.itertuples())
    if progress:
        from tqdm import tqdm

        iterator = tqdm(iterator, desc="stress test", unit="photo")
    for row in iterator:
        rgb = resize_long_edge(
            decode_rgb(cfg.image_path(row.official_split, row.image_id).read_bytes()), edge
        )
        for flaw, degrade in DEGRADATIONS.items():
            seed = int(rng.integers(0, 2**31))
            for severity in SEVERITIES:
                result = pipeline.assess_rgb(degrade(rgb, severity, np.random.default_rng(seed)))
                records.append(
                    {
                        "image_id": row.image_id,
                        "flaw": flaw,
                        "severity": severity,
                        "decision": result.decision,
                        "flagged": flaw in result.issues,
                        **{f"score_{t}": result.scores[t] for t in TARGETS},
                    }
                )
    table = pd.DataFrame(records)
    out_dir = cfg.dir("reports", "stress")
    table.to_csv(out_dir / "scores.csv", index=False, lineterminator="\n")
    report = {
        "synthetic_data": cfg.synthetic_data,
        "photos": len(clear),
        "severities": list(SEVERITIES),
        "flaws": summarise(table),
        "environment": environment_record(),
    }
    write_json(out_dir / "metrics.json", report)
    figure = plot_flagged(table, out_dir / "stress_flagged_share.png")
    (out_dir / "summary.md").write_text(
        cfg.with_data_notice(summary_markdown(report, figure.name)), encoding="utf-8"
    )
    return report


def summarise(table: pd.DataFrame) -> dict[str, Any]:
    from scipy.stats import spearmanr

    out: dict[str, Any] = {}
    for flaw in FLAWS:
        part = table[table["flaw"] == flaw]
        if part.empty:
            continue
        by = part.groupby("severity")
        flagged = by["flagged"].mean()
        flip = next((float(s) for s, share in flagged.items() if share >= 0.5), None)
        rho = spearmanr(part["severity"], part[f"score_{flaw}"])
        out[flaw] = {
            "mean_score": {str(k): float(v) for k, v in by[f"score_{flaw}"].mean().items()},
            "flagged_share": {str(k): float(v) for k, v in flagged.items()},
            "retake_share": {
                str(k): float(v) for k, v in by["decision"].apply(lambda d: (d == RETAKE).mean()).items()
            },
            "spearman_rho": float(rho.statistic),
            "spearman_p": float(rho.pvalue),
            "flip_severity": flip,
            "cross_talk_at_1": {
                t: float(
                    part.loc[part["severity"] == 1.0, f"score_{t}"].mean()
                    - part.loc[part["severity"] == 0.0, f"score_{t}"].mean()
                )
                for t in TARGETS
                if t != flaw
            },
        }
    return out


def plot_flagged(table: pd.DataFrame, path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = ["#2F5D8C", "#B5652B", "#4C8C5A", "#8C3F6E", "#7A7A2E", "#3F8C8C"]
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=150)
    ends = []
    for colour, flaw in zip(colours, FLAWS, strict=True):
        share = table[table["flaw"] == flaw].groupby("severity")["flagged"].mean() * 100
        if share.empty:
            continue
        ax.plot(share.index, share.values, marker="o", ms=4, lw=2, color=colour)
        ends.append([float(share.values[-1]), flaw, colour])
    # End labels name each line; they are spread apart so that equal values do not overlap.
    ends.sort(key=lambda e: e[0])
    placed: list[float] = []
    for value, _flaw, _colour in ends:
        y = max(value, placed[-1] + 6.5) if placed else value
        placed.append(y)
    shift = max(0.0, placed[-1] - 104) if placed else 0.0
    for (value, flaw, colour), y in zip(ends, placed, strict=True):
        ax.annotate(
            f"{flaw} {value:.0f}%",
            (1.0, value),
            xytext=(1.04, y - shift),
            textcoords="data",
            va="center",
            fontsize=8,
            color=colour,
            arrowprops={"arrowstyle": "-", "color": colour, "lw": 0.6},
        )
    ax.set_xlabel("Severity of the synthetic flaw (0 = unchanged photo, 1 = strongest)")
    ax.set_ylabel("Photos flagged with that issue (%)")
    ax.set_ylim(-3, 108)
    ax.set_xlim(-0.02, 1.32)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.axhline(50, color="#9AA3AD", lw=1, ls="--")
    ax.text(0.0, 51.5, "half flagged", fontsize=7, color="#6B7580")
    ax.set_title("Stress test: does each issue score respond to its own flaw?", fontsize=10, loc="left")
    ax.grid(color="#E3E6EA", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def summary_markdown(report: dict[str, Any], figure: str) -> str:
    lines = [
        f"# Stress test on {report['photos']:,} clear tuning photos",
        "",
        f"![Share flagged by severity]({figure})",
        "",
        "| Flaw | Spearman rho (p) | Flagged at 0 | at 0.5 | at 1 | Retake at 1 | Half flagged from |",
        "|---|---|---|---|---|---|---|",
    ]
    for flaw, m in report["flaws"].items():
        fs = m["flagged_share"]
        flip = "never" if m["flip_severity"] is None else f"{m['flip_severity']:.1f}"
        lines.append(
            f"| {flaw} | {m['spearman_rho']:.2f} ({m['spearman_p']:.1g}) | {100 * fs['0.0']:.0f}% | "
            f"{100 * fs['0.5']:.0f}% | {100 * fs['1.0']:.0f}% | {100 * m['retake_share']['1.0']:.0f}% | {flip} |"
        )
    lines += [
        "",
        "Synthetic flaws test robustness and explain behaviour; they do not measure accuracy, "
        "which comes from the human labels on the holdout.",
    ]
    return "\n".join(lines)
