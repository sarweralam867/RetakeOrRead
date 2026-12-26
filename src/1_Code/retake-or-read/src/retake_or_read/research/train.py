"""Fit the scaler and the three class-weighted logistic regressions per candidate (SRS MR-03, SDD 3.5).

* ``StandardScaler`` is fitted on the fitting partition only and reused unchanged.
* Three independent ``LogisticRegression`` models: L2 penalty, ``C=1.0``, ``lbfgs``,
  ``max_iter=1000``, ``class_weight='balanced'``.
* The fitted arrays are exported to a ``LinearScorer`` straight away; tuning scores are
  produced by that scorer, the same code the service runs.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..constants import LABEL_COLUMN, TARGETS
from ..model import LinearScorer
from .config import Candidate, ExperimentConfig
from .envinfo import library_versions, utc_now, write_json
from .extract import load_matrix
from .manifest import FIT, TUNE, split_frame

LABEL_OF_TARGET = {target: LABEL_COLUMN[target] for target in TARGETS}


def labels_of(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    """Binary labels per target from manifest rows."""
    return {target: rows[column].to_numpy(dtype=np.int8) for target, column in LABEL_OF_TARGET.items()}


def fit_scorer(
    x_fit: np.ndarray, y_fit: dict[str, np.ndarray], classifier: dict[str, Any], seed: int
) -> tuple[LinearScorer, dict[str, Any]]:
    """Fit on the fitting partition and return the exported scorer with a training record."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(x_fit)
    z_fit = scaler.transform(x_fit)
    models: dict[str, Any] = {}
    record: dict[str, Any] = {}
    max_iter = int(classifier["max_iter"])
    for target in TARGETS:
        y = np.asarray(y_fit[target]).astype(int)
        positives = int(y.sum())
        if positives == 0 or positives == y.size:
            raise ValueError(f"the fitting partition has only one class for {target}")
        # The L2 penalty is scikit-learn's default; it is not passed by name because the
        # ``penalty`` argument is deprecated in recent releases.
        model = LogisticRegression(
            C=float(classifier["C"]),
            solver=str(classifier["solver"]),
            max_iter=max_iter,
            class_weight=classifier["class_weight"],
            random_state=seed,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(z_fit, y)
        iterations = int(np.max(model.n_iter_))
        models[target] = model
        record[target] = {
            "n": int(y.size),
            "positives": positives,
            "prevalence": positives / y.size,
            "iterations": iterations,
            "converged": iterations < max_iter
            and not any(issubclass(w.category, ConvergenceWarning) for w in caught),
        }
    return LinearScorer.from_sklearn(scaler, models), record


def model_dir(cfg: ExperimentConfig, name: str) -> Path:
    return cfg.dir("models", name)


def scores_file(cfg: ExperimentConfig, name: str, split: str, source: str = "original") -> Path:
    suffix = "" if source == "original" else f"__{source}"
    return cfg.dir("scores", name) / f"{split}{suffix}.npz"


def save_scores(path: Path, ids: list[str], scores: np.ndarray) -> None:
    np.savez(
        path, image_ids=np.array(ids), scores=np.asarray(scores, dtype=np.float64), targets=np.array(TARGETS)
    )


def load_scores(path: Path) -> tuple[list[str], np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run the earlier pipeline step first")
    with np.load(path, allow_pickle=False) as data:
        if tuple(data["targets"].tolist()) != TARGETS:
            raise RuntimeError(f"{path} was written with a different target order")
        return data["image_ids"].astype(str).tolist(), data["scores"].astype(np.float64)


def load_scorer(cfg: ExperimentConfig, name: str) -> LinearScorer:
    return LinearScorer.load(model_dir(cfg, name) / "classifiers.npz")


def train_candidate(cfg: ExperimentConfig, manifest: pd.DataFrame, candidate: Candidate) -> dict[str, Any]:
    fit_rows = split_frame(manifest, FIT)
    tune_rows = split_frame(manifest, TUNE)
    fit_ids, tune_ids = fit_rows["image_id"].tolist(), tune_rows["image_id"].tolist()
    x_fit = load_matrix(cfg, candidate.spec, FIT, fit_ids)
    x_tune = load_matrix(cfg, candidate.spec, TUNE, tune_ids)

    scorer, per_target = fit_scorer(x_fit, labels_of(fit_rows), cfg.section("classifier"), cfg.seed)
    out_dir = model_dir(cfg, candidate.name)
    scorer.save(out_dir / "classifiers.npz")
    save_scores(scores_file(cfg, candidate.name, TUNE), tune_ids, scorer.scores(x_tune))
    record = {
        "candidate": candidate.name,
        "extractor": candidate.spec.to_dict(),
        "extension": candidate.extension,
        "seed": cfg.seed,
        "classifier": dict(cfg.section("classifier")),
        "scaler_fitted_on": FIT,
        "n_fit": len(fit_ids),
        "n_tune": len(tune_ids),
        "targets": per_target,
        "trained_utc": utc_now(),
        "libraries": library_versions(),
    }
    write_json(out_dir / "train_record.json", record)
    return record


def train_all(cfg: ExperimentConfig, manifest: pd.DataFrame) -> list[dict[str, Any]]:
    return [train_candidate(cfg, manifest, candidate) for candidate in cfg.candidates]
