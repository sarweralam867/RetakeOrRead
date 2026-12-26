"""`rr cv`: stratified group k-fold cross-validation and model comparison (evaluation plan 1.2 section 14).

Runs on the fitting and tuning partitions pooled; the holdout is never read. Folds are
stratified by the label combination and keep every duplicate group (``group_id``) inside
one fold, so near-copies of a photo never sit on both sides of a split.

Compared, per feature candidate (both pipelines and both sizes):

* ``logreg_C0.1``, ``logreg_C1`` (the shipped setting), ``logreg_C10`` - the C sweep;
* ``random_forest`` and ``hist_gb`` - two non-linear models on the same features;
* ``hybrid`` - logistic regression on handcrafted and CNN features joined (same size);
* ``ensemble`` - the mean of the handcrafted and CNN ``logreg_C1`` scores (same size);
* ``logreg_C1+captions`` (with ``--captions``) - ``logreg_C1`` whose unrecognizability model
  is trained on "vote label OR caption label" (``captions.py``), a weak label from the
  VizWiz-Captions text; validation folds keep the vote label;
* ``logreg_C1+synthetic`` (with ``--augment``) - ``logreg_C1`` trained with synthetic-flaw
  copies of the clear photos of the training folds added (``augment.py``). Validation folds
  stay real photos only, and the unrecognizability model never sees a copy.

Per fold and target: AP, ROC-AUC and F1 at 0.5 (the classifiers are class-weighted, so 0.5
is their natural cut). The summary gives the mean and SD over folds, and for each model the
difference from ``logreg_C1`` on the same candidate with the corrected resampled t-test of
Nadeau and Bengio (2003), which allows for the overlap of training folds.

The deployed model is still chosen by the SDD 3.5 rule on the tuning partition; this
command is evidence about the choice, not a second selection.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..constants import FLAWS, LABEL_COLUMN, TARGETS, UNRECOGNIZABILITY
from ..features import FeatureComputer
from ..imaging import decode_rgb, resize_long_edge
from .augment import augmented_copies
from .config import Candidate, ExperimentConfig
from .envinfo import environment_record, write_json
from .extract import load_matrix
from .manifest import FIT, TUNE, split_frame
from .metrics import average_precision, f1_score, roc_auc

REFERENCE = "logreg_C1"
BASE_MODELS = ("logreg_C0.1", "logreg_C1", "logreg_C10", "random_forest", "hist_gb")


def corrected_t_test(differences: np.ndarray, n_train: int, n_test: int) -> dict[str, Any]:
    """Nadeau and Bengio's corrected resampled t-test on per-fold differences."""
    from scipy.stats import t as student_t

    d = np.asarray(differences, float)
    d = d[np.isfinite(d)]
    k = d.size
    if k < 2:
        return {"mean": float("nan"), "t": float("nan"), "p_value": float("nan"), "folds": int(k)}
    variance = float(np.var(d, ddof=1))
    denominator = math.sqrt((1.0 / k + n_test / n_train) * variance) if variance > 0 else 0.0
    if denominator == 0.0:
        t_value = 0.0 if d.mean() == 0 else math.copysign(math.inf, d.mean())
    else:
        t_value = float(d.mean() / denominator)
    p_value = float(2 * student_t.sf(abs(t_value), df=k - 1)) if math.isfinite(t_value) else 0.0
    return {"mean": float(d.mean()), "t": t_value, "p_value": p_value, "folds": int(k)}


def make_model(name: str, seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if name.startswith("logreg_C"):
        c = float(name.removeprefix("logreg_C").split("+")[0])
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c, solver="lbfgs", max_iter=2000, class_weight="balanced", random_state=seed
            ),
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
    if name == "hist_gb":
        return HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=seed)
    raise ValueError(f"unknown model {name!r}")


def fold_ids(rows: pd.DataFrame, folds: int, seed: int) -> np.ndarray:
    """Fold number per row: stratified by label combination, duplicate groups kept together."""
    from sklearn.model_selection import StratifiedGroupKFold

    strata = rows[[LABEL_COLUMN[t] for t in TARGETS]].astype(int).astype(str).agg("".join, axis=1)
    counts = strata.map(strata.value_counts())
    strata = strata.where(counts >= folds, "rare")  # combinations too rare to spread over the folds
    groups = rows["group_id"].astype(str).to_numpy()
    out = np.full(len(rows), -1, int)
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (_, test) in enumerate(splitter.split(np.zeros(len(rows)), strata, groups)):
        out[test] = fold
    return out


def _labels(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    return {t: rows[LABEL_COLUMN[t]].to_numpy().astype(int) for t in TARGETS}


def _features(
    cfg: ExperimentConfig, candidate: Candidate, fit: pd.DataFrame, tune: pd.DataFrame
) -> np.ndarray:
    return np.vstack(
        [
            load_matrix(cfg, candidate.spec, FIT, fit["image_id"].tolist()),
            load_matrix(cfg, candidate.spec, TUNE, tune["image_id"].tolist()),
        ]
    )


def synthetic_features(
    cfg: ExperimentConfig,
    candidate: Candidate,
    rows: pd.DataFrame,
    clear_positions: np.ndarray,
    *,
    progress: bool,
) -> dict[str, Any]:
    """Features of one synthetic-flaw copy per flaw for each clear photo, cached per candidate."""
    path = cfg.dir("cv") / f"synthetic__{candidate.name}.npz"
    ids = rows["image_id"].to_numpy()[clear_positions].astype(str)
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            if np.array_equal(data["source_ids"], np.repeat(ids, len(FLAWS))):
                return {k: data[k] for k in data.files}
    computer = FeatureComputer(candidate.spec)
    edge = max(candidate.spec.long_edges)
    rng = np.random.default_rng(cfg.seed + 17)
    vectors, flaws, severities, sources, positions = [], [], [], [], []
    iterator = clear_positions
    if progress:
        from tqdm import tqdm

        iterator = tqdm(clear_positions, desc=f"synthetic copies {candidate.name}", unit="photo")
    for position in iterator:
        row = rows.iloc[int(position)]
        rgb = resize_long_edge(
            decode_rgb(cfg.image_path(row["official_split"], row["image_id"]).read_bytes()), edge
        )
        for flaw, severity, copy in augmented_copies(rgb, rng):
            vectors.append(computer.compute(copy))
            flaws.append(flaw)
            severities.append(severity)
            sources.append(row["image_id"])
            positions.append(int(position))
    data = {
        "X": np.asarray(vectors, np.float64),
        "flaw": np.asarray(flaws),
        "severity": np.asarray(severities),
        "source_ids": np.asarray(sources),
        "source_position": np.asarray(positions),
    }
    np.savez_compressed(path, **data)
    return data


def _fit_predict(name: str, x_train, y_train, x_test, seed: int) -> np.ndarray:
    model = make_model(name, seed)
    model.fit(x_train, y_train)
    return model.predict_proba(x_test)[:, 1]


def run_cross_validation(
    cfg: ExperimentConfig,
    manifest: pd.DataFrame,
    *,
    folds: int = 5,
    candidates: list[str] | None = None,
    models: list[str] | None = None,
    augment: bool = False,
    augment_max: int = 1500,
    captions: list[str] | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    fit, tune = split_frame(manifest, FIT), split_frame(manifest, TUNE)
    rows = pd.concat([fit, tune], ignore_index=True)
    labels = _labels(rows)
    fold_of = fold_ids(rows, folds, cfg.seed)
    chosen = [c for c in cfg.candidates if candidates is None or c.name in candidates]
    model_names = list(models or BASE_MODELS)
    if REFERENCE not in model_names:
        model_names.insert(0, REFERENCE)
    features = {c.name: _features(cfg, c, fit, tune) for c in chosen}

    clear = np.flatnonzero(np.all(np.column_stack([labels[t] for t in TARGETS]) == 0, axis=1))
    if augment and clear.size > augment_max:
        clear = np.sort(np.random.default_rng(cfg.seed).choice(clear, size=augment_max, replace=False))
    synthetic = (
        {c.name: synthetic_features(cfg, c, rows, clear, progress=progress) for c in chosen}
        if augment
        else {}
    )

    caption_report: dict[str, Any] | None = None
    weak = None
    if captions:
        from .captions import load_caption_labels
        from .stats import cohen_kappa

        table = load_caption_labels(captions)
        merged = rows[["image_id"]].merge(table, on="image_id", how="left")
        covered = merged["caption_unrecognizable"].notna().to_numpy()
        weak = merged["caption_unrecognizable"].fillna(0).to_numpy().astype(int)
        votes = labels[UNRECOGNIZABILITY]
        caption_report = {
            "photos_with_captions": int(covered.sum()),
            "caption_positives": int(weak[covered].sum()),
            "vote_positives_among_them": int(votes[covered].sum()),
            "agreement_with_votes": cohen_kappa(votes[covered].tolist(), weak[covered].tolist()),
            "rule": "at least 60% of a photo's captions are pre-written (is_precanned)",
        }

    records: list[dict[str, Any]] = []
    oof: dict[tuple[str, str], np.ndarray] = {}  # (candidate, model) -> out-of-fold scores (N, T)

    def score(candidate: str, model: str, scores: np.ndarray, fold: int, test: np.ndarray) -> None:
        for j, target in enumerate(TARGETS):
            y = labels[target][test]
            s = scores[:, j]
            records.append(
                {
                    "candidate": candidate,
                    "model": model,
                    "fold": fold,
                    "target": target,
                    "n_test": int(test.size),
                    "positives": int(y.sum()),
                    "average_precision": average_precision(y, s) if 0 < y.sum() < y.size else float("nan"),
                    "roc_auc": roc_auc(y, s),
                    "f1_at_0.5": f1_score(y, s >= 0.5),
                }
            )

    for candidate in chosen:
        x = features[candidate.name]
        for model in model_names:
            oof[(candidate.name, model)] = np.zeros((len(rows), len(TARGETS)))
        if augment:
            oof[(candidate.name, f"{REFERENCE}+synthetic")] = np.zeros((len(rows), len(TARGETS)))
        if weak is not None:
            oof[(candidate.name, f"{REFERENCE}+captions")] = np.zeros((len(rows), len(TARGETS)))
        for fold in range(folds):
            train, test = np.flatnonzero(fold_of != fold), np.flatnonzero(fold_of == fold)
            for model in model_names:
                scores = np.column_stack(
                    [_fit_predict(model, x[train], labels[t][train], x[test], cfg.seed) for t in TARGETS]
                )
                oof[(candidate.name, model)][test] = scores
                score(candidate.name, model, scores, fold, test)
            if augment:
                syn = synthetic[candidate.name]
                in_train = np.isin(syn["source_position"], train)
                columns = []
                for target in TARGETS:
                    if target == UNRECOGNIZABILITY:  # never trained on synthetic copies
                        x_aug, y_aug = x[train], labels[target][train]
                    else:
                        x_aug = np.vstack([x[train], syn["X"][in_train]])
                        y_aug = np.concatenate(
                            [labels[target][train], (syn["flaw"][in_train] == target).astype(int)]
                        )
                    columns.append(_fit_predict(REFERENCE, x_aug, y_aug, x[test], cfg.seed))
                scores = np.column_stack(columns)
                oof[(candidate.name, f"{REFERENCE}+synthetic")][test] = scores
                score(candidate.name, f"{REFERENCE}+synthetic", scores, fold, test)
            if weak is not None:
                scores = oof[(candidate.name, REFERENCE)][test].copy()  # the other targets are unchanged
                j = TARGETS.index(UNRECOGNIZABILITY)
                y_weak = np.maximum(labels[UNRECOGNIZABILITY][train], weak[train])
                scores[:, j] = _fit_predict(REFERENCE, x[train], y_weak, x[test], cfg.seed)
                oof[(candidate.name, f"{REFERENCE}+captions")][test] = scores
                score(candidate.name, f"{REFERENCE}+captions", scores, fold, test)

    # Hybrid and ensemble: one handcrafted and one CNN candidate at the same long edges.
    for hand in [c for c in chosen if c.spec.extractor == "handcrafted"]:
        for deep in [c for c in chosen if c.spec.is_deep and c.spec.long_edges == hand.spec.long_edges]:
            label = f"{hand.name}+{deep.name}"
            joined = np.hstack([features[hand.name], features[deep.name]])
            for fold in range(folds):
                train, test = np.flatnonzero(fold_of != fold), np.flatnonzero(fold_of == fold)
                hybrid = np.column_stack(
                    [
                        _fit_predict(REFERENCE, joined[train], labels[t][train], joined[test], cfg.seed)
                        for t in TARGETS
                    ]
                )
                score(label, "hybrid", hybrid, fold, test)
                ensemble = (oof[(hand.name, REFERENCE)][test] + oof[(deep.name, REFERENCE)][test]) / 2
                score(label, "ensemble", ensemble, fold, test)

    table = pd.DataFrame(records)
    out_dir = cfg.dir("reports", "cv")
    table.to_csv(out_dir / "fold_metrics.csv", index=False, lineterminator="\n")
    summary = summarise(table, n_rows=len(rows), folds=folds)
    report = {
        "synthetic_data": cfg.synthetic_data,
        "folds": folds,
        "photos": len(rows),
        "fold_sizes": np.bincount(fold_of, minlength=folds).tolist(),
        "clear_photos_used_for_synthetic_copies": int(clear.size) if augment else 0,
        "models": model_names
        + ([f"{REFERENCE}+synthetic"] if augment else [])
        + ([f"{REFERENCE}+captions"] if weak is not None else []),
        "captions": caption_report,
        "summary": summary,
        "environment": environment_record(),
    }
    write_json(out_dir / "metrics.json", report)
    figure = plot_cv(table, out_dir / "cv_unrecognizability_ap.png")
    (out_dir / "summary.md").write_text(
        cfg.with_data_notice(summary_markdown(report, figure.name)), encoding="utf-8"
    )
    return report


def summarise(table: pd.DataFrame, *, n_rows: int, folds: int) -> list[dict[str, Any]]:
    out = []
    n_test = n_rows / folds
    for (candidate, model, target), group in table.groupby(["candidate", "model", "target"], sort=False):
        entry: dict[str, Any] = {"candidate": candidate, "model": model, "target": target}
        for metric in ("average_precision", "roc_auc", "f1_at_0.5"):
            entry[f"{metric}_mean"] = float(group[metric].mean())
            entry[f"{metric}_sd"] = float(group[metric].std(ddof=1))
        base_candidate = candidate.split("+")[0] if model in ("hybrid", "ensemble") else candidate
        reference = table[
            (table["candidate"] == base_candidate)
            & (table["model"] == REFERENCE)
            & (table["target"] == target)
        ].sort_values("fold")
        if not (candidate == base_candidate and model == REFERENCE) and len(reference) == len(group):
            diff = (
                group.sort_values("fold")["average_precision"].to_numpy()
                - reference["average_precision"].to_numpy()
            )
            entry["ap_minus_reference"] = corrected_t_test(diff, int(n_rows - n_test), int(n_test))
            entry["reference"] = f"{base_candidate} {REFERENCE}"
        out.append(entry)
    return out


def plot_cv(table: pd.DataFrame, path: Path) -> Path:
    """Unrecognizability AP per fold for every model, with the mean written beside each row."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = table[table["target"] == UNRECOGNIZABILITY].copy()
    data["label"] = data["candidate"] + " / " + data["model"]
    order = data.groupby("label")["average_precision"].mean().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(order) + 1.6), dpi=150)
    for i, label in enumerate(order):
        values = data.loc[data["label"] == label, "average_precision"].to_numpy()
        ax.scatter(values, np.full(values.size, i), s=18, color="#5B7FA6", alpha=0.7, zorder=2)
        mean = float(np.nanmean(values))
        ax.plot([mean, mean], [i - 0.3, i + 0.3], color="#1F2F45", lw=2, zorder=3)
        ax.text(mean, i + 0.32, f"{mean:.3f}", ha="center", va="bottom", fontsize=7, color="#1F2F45")
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.set_xlabel("Average precision, unrecognizability (each dot is one fold; bar is the mean)")
    ax.set_ylabel("Candidate / model")
    ax.set_title("Cross-validation on the fitting and tuning photos", fontsize=10, loc="left")
    ax.grid(axis="x", color="#E3E6EA", lw=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def summary_markdown(report: dict[str, Any], figure: str) -> str:
    def f(v: float) -> str:
        return "n/a" if v != v else f"{v:.3f}"

    lines = [
        f"# {report['folds']}-fold cross-validation ({report['photos']:,} fitting and tuning photos; holdout not used)",
        "",
        f"Fold sizes: {', '.join(str(n) for n in report['fold_sizes'])}. Duplicate groups stay inside one fold.",
        "",
        f"![Unrecognizability AP per fold]({figure})",
        "",
        "| Candidate | Model | Target | AP mean (SD) | ROC-AUC mean (SD) | F1 at 0.5 | AP minus logreg_C1 | p (corrected t) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for e in report["summary"]:
        test = e.get("ap_minus_reference")
        lines.append(
            f"| {e['candidate']} | {e['model']} | {e['target']} | {f(e['average_precision_mean'])} "
            f"({f(e['average_precision_sd'])}) | {f(e['roc_auc_mean'])} ({f(e['roc_auc_sd'])}) | "
            f"{f(e['f1_at_0.5_mean'])} | {f(test['mean']) if test else ''} | {f(test['p_value']) if test else ''} |"
        )
    if report["clear_photos_used_for_synthetic_copies"]:
        lines += [
            "",
            f"`logreg_C1+synthetic`: {report['clear_photos_used_for_synthetic_copies']:,} clear photos, one copy "
            "per flaw, added to the training folds only. Validation folds are real photos; the "
            "unrecognizability model is trained on real photos only.",
        ]
    if report.get("captions"):
        c = report["captions"]
        k = c["agreement_with_votes"]
        lines += [
            "",
            f"`logreg_C1+captions`: weak label from VizWiz-Captions ({c['rule']}). {c['photos_with_captions']:,} "
            f"photos have captions; {c['caption_positives']:,} are caption-positive and "
            f"{c['vote_positives_among_them']:,} vote-positive. Agreement with the vote label: "
            f"{100 * k['agreement']:.1f}%, Cohen's kappa {k['kappa']:.3f}.",
        ]
    lines += [
        "",
        "The p-value is from the corrected resampled t-test (Nadeau and Bengio 2003). With 5 folds it "
        "has little power: a large p-value is inconclusive, not evidence of equal performance.",
    ]
    return "\n".join(lines)
