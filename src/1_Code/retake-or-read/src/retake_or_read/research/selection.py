"""Choose one long-edge size per pipeline and then one pipeline, on tuning data only (SDD 3.5).

Rule, applied first to the sizes of each pipeline and then to the two pipeline winners:

1. the candidate with the higher tuning-set Average Precision for unrecognizability wins;
2. if the AP values differ by no more than the tolerance (0.005), the candidate that is
   faster on CPU at the 95th percentile wins.

The SDD states the rule for two candidates. With more than two it is applied as: every
candidate within the tolerance of the best AP is a contender, and the fastest contender
wins (docs/DECISIONS.md, D-11). Latency is measured on this machine, on at least 100
tuning images after warm-up, through decode, resize, features and scoring; the machine
is recorded with the result. The holdout is never read here.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from ..constants import TARGETS, UNRECOGNIZABILITY
from ..features import FeatureComputer
from ..imaging import decode_rgb
from .config import Candidate, ExperimentConfig
from .envinfo import environment_record, write_json
from .manifest import TUNE, split_frame
from .metrics import average_precision
from .train import labels_of, load_scorer, load_scores, scores_file


def tuning_average_precision(
    cfg: ExperimentConfig, manifest: pd.DataFrame, candidate: Candidate
) -> dict[str, float]:
    rows = split_frame(manifest, TUNE)
    ids, scores = load_scores(scores_file(cfg, candidate.name, TUNE))
    if ids != rows["image_id"].tolist():
        raise RuntimeError(f"tuning scores of {candidate.name} do not match the manifest; re-run `rr train`")
    labels = labels_of(rows)
    return {
        target: average_precision(labels[target], scores[:, index]) for index, target in enumerate(TARGETS)
    }


def measure_latency(
    cfg: ExperimentConfig,
    manifest: pd.DataFrame,
    candidate: Candidate,
    *,
    n_images: int,
    warmup: int,
    torch_threads: int | None = None,
) -> dict[str, Any]:
    """Per-image time from encoded bytes to scores, after warm-up, on tuning images."""
    rows = split_frame(manifest, TUNE)
    if rows.empty:
        raise RuntimeError("the tuning partition is empty")
    rng = np.random.default_rng(cfg.seed)
    wanted = min(len(rows), n_images + warmup)
    picked = rows.iloc[np.sort(rng.choice(len(rows), size=wanted, replace=False))]
    payloads = [
        cfg.image_path(s, i).read_bytes()
        for s, i in zip(picked["official_split"], picked["image_id"], strict=True)
    ]
    computer = FeatureComputer(candidate.spec, torch_threads=torch_threads)
    scorer = load_scorer(cfg, candidate.name)

    def run(data: bytes) -> None:
        scorer.scores(computer.compute(decode_rgb(data)))

    n_warm = min(warmup, max(0, len(payloads) - 1))
    for data in payloads[:n_warm]:
        run(data)
    timed = payloads[n_warm:]
    durations = np.empty(len(timed), dtype=np.float64)
    for index, data in enumerate(timed):
        start = time.perf_counter()
        run(data)
        durations[index] = time.perf_counter() - start
    return {
        "images": len(timed),
        "warmup_images": n_warm,
        "p50_ms": float(np.percentile(durations, 50) * 1000),
        "p95_ms": float(np.percentile(durations, 95) * 1000),
        "max_ms": float(durations.max() * 1000),
        "meets_minimum_of_100_images": len(timed) >= 100,
    }


def apply_rule(entries: list[dict[str, Any]], tolerance: float) -> dict[str, Any]:
    """Pick a winner among ``entries`` (each with ``name``, ``ap`` and optional ``p95_ms``)."""
    if not entries:
        raise ValueError("nothing to choose from")
    ranked = sorted(entries, key=lambda e: (-e["ap"], e["name"]))
    best = ranked[0]
    contenders = [e for e in ranked if best["ap"] - e["ap"] <= tolerance + 1e-12]
    if len(contenders) == 1:
        reason = "only candidate" if len(entries) == 1 else f"higher tuning AP by more than {tolerance}"
        return {"winner": best["name"], "reason": reason, "contenders": [best["name"]]}
    if all(e.get("p95_ms") is not None for e in contenders):
        fastest = min(contenders, key=lambda e: (e["p95_ms"], -e["ap"], e["name"]))
        reason = f"tuning AP within {tolerance} of the best; fastest at the 95th percentile"
        return {"winner": fastest["name"], "reason": reason, "contenders": [e["name"] for e in contenders]}
    return {
        "winner": best["name"],
        "reason": f"tuning AP within {tolerance} but latency was not measured, so the highest AP was kept; "
        "re-run without --skip-latency on the reference CPU before freezing",
        "contenders": [e["name"] for e in contenders],
        "latency_missing": True,
    }


def run_selection(
    cfg: ExperimentConfig,
    manifest: pd.DataFrame,
    *,
    skip_latency: bool = False,
    torch_threads: int | None = None,
) -> dict[str, Any]:
    settings = cfg.section("selection")
    tolerance = float(settings["ap_tolerance"])
    table: dict[str, dict[str, Any]] = {}
    for candidate in cfg.candidates:
        ap = tuning_average_precision(cfg, manifest, candidate)
        entry: dict[str, Any] = {
            "name": candidate.name,
            "family": candidate.family,
            "extension": candidate.extension,
            "long_edges": list(candidate.spec.long_edges),
            "feature_dim": candidate.spec.dim,
            "tuning_ap": ap,
            "ap": ap[UNRECOGNIZABILITY],
            "latency": None,
            "p95_ms": None,
        }
        if not skip_latency:
            latency = measure_latency(
                cfg,
                manifest,
                candidate,
                n_images=int(settings["latency_images"]),
                warmup=int(settings["latency_warmup"]),
                torch_threads=torch_threads,
            )
            entry["latency"] = latency
            entry["p95_ms"] = latency["p95_ms"]
        table[candidate.name] = entry

    core = [e for e in table.values() if not e["extension"]]
    if not core:
        raise RuntimeError("no core candidates are configured")
    families: dict[str, Any] = {}
    for family in sorted({e["family"] for e in core}):
        families[family] = apply_rule([e for e in core if e["family"] == family], tolerance)
    finalists = [table[decision["winner"]] for decision in families.values()]
    overall = apply_rule(finalists, tolerance)

    result = {
        "rule": {
            "metric": "tuning-set average precision for unrecognizability",
            "ap_tolerance": tolerance,
            "tie_break": "lower 95th-percentile CPU latency",
            "order": "long-edge size within each pipeline, then pipeline",
            "data": "tuning partition only",
        },
        "candidates": table,
        "family_winners": families,
        "selected": overall["winner"],
        "selected_reason": overall["reason"],
        "pipeline_contenders": overall["contenders"],
        "latency_measured": not skip_latency,
        "extension_candidates": [e["name"] for e in table.values() if e["extension"]],
        "environment": environment_record(),
    }
    out_dir = cfg.dir("selection")
    write_json(out_dir / "selection.json", result)
    (out_dir / "selection.md").write_text(cfg.with_data_notice(_markdown(result)), encoding="utf-8")
    return result


def _markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Model selection on tuning data",
        "",
        f"Selected pipeline: **{result['selected']}** ({result['selected_reason']}).",
        "",
        "| Candidate | Pipeline | Long edge | AP unrecognizability | AP blur | AP darkness | p95 latency (ms) | Role |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    winners = {d["winner"] for d in result["family_winners"].values()}
    for entry in result["candidates"].values():
        ap = entry["tuning_ap"]
        role = (
            "extension"
            if entry["extension"]
            else (
                "selected"
                if entry["name"] == result["selected"]
                else ("pipeline winner" if entry["name"] in winners else "")
            )
        )
        p95 = "not measured" if entry["p95_ms"] is None else f"{entry['p95_ms']:.1f}"
        edges = "+".join(str(e) for e in entry["long_edges"])
        lines.append(
            f"| {entry['name']} | {entry['family']} | {edges} | {ap['unrecognizability']:.4f} | {ap['blur']:.4f} | {ap['darkness']:.4f} | {p95} | {role} |"
        )
    lines += ["", "Within each pipeline:", ""]
    for family, decision in result["family_winners"].items():
        lines.append(f"- {family}: {decision['winner']} ({decision['reason']})")
    machine = result["environment"]["machine"]
    lines += [
        "",
        f"Latency machine: {machine.get('cpu_model')}, {machine.get('logical_cpus')} logical CPUs, {machine.get('ram_gb', '?')} GB RAM, {machine.get('os')}.",
        "",
    ]
    return "\n".join(lines)


def load_selection(cfg: ExperimentConfig) -> dict[str, Any]:
    import json

    path = cfg.dir("selection", create=False) / "selection.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run `rr select` first")
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_names(cfg: ExperimentConfig, selection: dict[str, Any]) -> list[str]:
    """Candidates that get thresholds and a bundle: both pipeline winners (needed for RQ1,
    which compares them on the holdout) and every extension candidate."""
    names = [decision["winner"] for decision in selection["family_winners"].values()]
    names += [c.name for c in cfg.candidates if c.extension]
    return sorted(dict.fromkeys(names))
