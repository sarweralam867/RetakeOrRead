"""Tune thresholds, write the model bundles and freeze everything before the holdout (SRS THR-01 to THR-04).

``run_thresholds`` selects TL, TU, TB and TD on tuning data for both pipeline winners and
any extension candidates, and saves every candidate table for audit.

``run_freeze`` writes one checksummed bundle per frozen candidate, copies the selected
one to ``<bundles_dir>/deployed`` and writes ``freeze_record.json`` with the hashes of the
manifest, the modelling configuration and each bundle.

``require_freeze`` is called by everything that reads the holdout. It refuses to continue
when the record is missing or when the manifest, configuration or a bundle no longer
matches it. Each holdout run is appended to ``holdout_access_log.jsonl``. A second freeze
is refused. The only way to tune again is ``start_new_experiment``, which needs a written
reason and archives the old record, access log, thresholds and reports. This is how
"never retune on the holdout" is enforced and how any exception stays visible.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from ..bundle import MANIFEST_FILE, load_bundle, sha256_file, write_bundle
from ..features import FeatureComputer
from .config import ExperimentConfig
from .envinfo import environment_record, utc_now, write_json
from .manifest import TUNE, manifest_sha256, split_frame
from .selection import frozen_names, load_selection
from .thresholds import tune_thresholds
from .train import labels_of, load_scorer, load_scores, model_dir, scores_file

DEPLOYED = "deployed"


class FreezeError(RuntimeError):
    pass


def freeze_dir(cfg: ExperimentConfig) -> Path:
    return cfg.dir("freeze")


def record_path(cfg: ExperimentConfig) -> Path:
    return freeze_dir(cfg) / "freeze_record.json"


def access_log_path(cfg: ExperimentConfig) -> Path:
    return freeze_dir(cfg) / "holdout_access_log.jsonl"


def thresholds_path(cfg: ExperimentConfig, name: str) -> Path:
    return cfg.dir("thresholds", name) / "thresholds.json"


# Thresholds
def run_thresholds(cfg: ExperimentConfig, manifest: pd.DataFrame) -> dict[str, Any]:
    if record_path(cfg).is_file():
        raise FreezeError(
            "a freeze record exists, so thresholds cannot be tuned again. See `rr new-experiment --help`."
        )
    selection = load_selection(cfg)
    rows = split_frame(manifest, TUNE)
    labels = labels_of(rows)
    policy = dict(cfg.section("thresholds"))
    policy["confidence"] = float(cfg.section("evaluation")["confidence"])
    results: dict[str, Any] = {}
    for name in frozen_names(cfg, selection):
        ids, scores = load_scores(scores_file(cfg, name, TUNE))
        if ids != rows["image_id"].tolist():
            raise FreezeError(f"tuning scores of {name} do not match the manifest; re-run `rr train`")
        tuned = tune_thresholds(scores, labels, policy)
        out_dir = thresholds_path(cfg, name).parent
        for key, table in tuned["tables"].items():
            table.to_csv(out_dir / f"candidates_{key}.csv", index=False, lineterminator="\n")
        payload = {
            "candidate": name,
            "tuned_on": TUNE,
            "n_tuning_images": len(ids),
            "policy": policy,
            "thresholds": tuned["thresholds"].to_dict(),
            "analysis_cutoffs": tuned["analysis_cutoffs"],
            "summary": tuned["summary"],
            "tuned_utc": utc_now(),
        }
        write_json(thresholds_path(cfg, name), payload)
        results[name] = payload
    return results


def load_thresholds(cfg: ExperimentConfig, name: str) -> dict[str, Any]:
    path = thresholds_path(cfg, name)
    if not path.is_file():
        raise FreezeError(f"thresholds for {name} are missing; run `rr thresholds` first")
    return json.loads(path.read_text(encoding="utf-8"))


# Freeze
def run_freeze(cfg: ExperimentConfig, manifest: pd.DataFrame) -> dict[str, Any]:
    path = record_path(cfg)
    if path.is_file():
        raise FreezeError(
            f"{path} already exists. The frozen configuration must not change before or after holdout testing. "
            "See `rr new-experiment --help`."
        )

    from ..decision import Thresholds

    selection = load_selection(cfg)
    names = frozen_names(cfg, selection)
    selected = selection["selected"]
    bundles: dict[str, Any] = {}
    environment = environment_record()
    for name in names:
        candidate = cfg.candidate(name)
        tuned = load_thresholds(cfg, name)
        train_record = json.loads((model_dir(cfg, name) / "train_record.json").read_text(encoding="utf-8"))
        deep = FeatureComputer(candidate.spec).deep_extractor if candidate.spec.is_deep else None
        target_dir = cfg.bundles_dir / name
        if target_dir.exists():
            shutil.rmtree(target_dir)
        metadata = {
            "candidate": name,
            "role": "selected"
            if name == selected
            else ("extension" if candidate.extension else "comparison"),
            "seed": cfg.seed,
            "label_rules": dict(cfg.section("labels")),
            "classifier_settings": dict(cfg.section("classifier")),
            "threshold_policy": tuned["policy"],
            "analysis_cutoffs": tuned["analysis_cutoffs"],
            "tuning_summary": tuned["summary"],
            "training": {
                "n_fit": train_record["n_fit"],
                "n_tune": train_record["n_tune"],
                "targets": train_record["targets"],
                "scaler_fitted_on": train_record["scaler_fitted_on"],
            },
            "tuning_ap": selection["candidates"][name]["tuning_ap"],
            "manifest_sha256": manifest_sha256(cfg),
            "modelling_config_sha256": cfg.modelling_sha256(),
            "libraries": environment["libraries"],
        }
        manifest_hash = write_bundle(
            target_dir,
            spec=candidate.spec,
            scorer=load_scorer(cfg, name),
            thresholds=Thresholds.from_dict(tuned["thresholds"]),
            model_version=cfg.model_version,
            metadata=metadata,
            deep_extractor=deep,
            synthetic=cfg.synthetic_data,
        )
        load_bundle(target_dir, manifest_hash)  # prove that the bundle loads before recording it
        bundles[name] = {
            "path": str(target_dir),
            "manifest_sha256": manifest_hash,
            "thresholds": tuned["thresholds"],
            "analysis_cutoffs": tuned["analysis_cutoffs"],
            "family": candidate.family,
            "extension": candidate.extension,
        }

    deployed = cfg.bundles_dir / DEPLOYED
    if deployed.exists():
        shutil.rmtree(deployed)
    shutil.copytree(cfg.bundles_dir / selected, deployed)
    load_bundle(deployed, bundles[selected]["manifest_sha256"])

    record = {
        "frozen_utc": utc_now(),
        "statement": "Model, long-edge size, classifiers and all thresholds were fixed on fitting and tuning data before any holdout evaluation.",
        "seed": cfg.seed,
        "model_version": cfg.model_version,
        "synthetic_data": cfg.synthetic_data,
        "selected": selected,
        "selected_reason": selection["selected_reason"],
        "deployed_bundle": str(deployed),
        "deployed_manifest_sha256": bundles[selected]["manifest_sha256"],
        "bundles": bundles,
        "manifest_sha256": manifest_sha256(cfg),
        "modelling_config_sha256": cfg.modelling_sha256(),
        "tuning_images": len(split_frame(manifest, TUNE)),
        "environment": environment,
    }
    write_json(path, record)
    return record


def start_new_experiment(cfg: ExperimentConfig, reason: str) -> Path:
    """Archive the current freeze so that selection and thresholds can be redone.

    This is a deliberate, recorded step. If the holdout was already evaluated, results of
    the new experiment are no longer a clean holdout test and must be reported as such
    (SRS THR-04).
    """
    reason = (reason or "").strip()
    if len(reason) < 10:
        raise FreezeError("give a reason of at least 10 characters; it is stored with the archived record")
    if not record_path(cfg).is_file():
        raise FreezeError("there is no freeze record to archive")
    holdout_was_read = access_log_path(cfg).is_file()
    stamp = utc_now().replace(":", "").replace("-", "")
    target = freeze_dir(cfg) / "archive" / stamp
    target.mkdir(parents=True, exist_ok=True)
    for source in (record_path(cfg), access_log_path(cfg)):
        if source.is_file():
            shutil.move(str(source), str(target / source.name))
    for folder in ("thresholds", "reports"):
        source_dir = cfg.work_dir / folder
        if source_dir.is_dir():
            shutil.move(str(source_dir), str(target / folder))
    write_json(
        target / "ARCHIVE_NOTE.json",
        {
            "archived_utc": utc_now(),
            "reason": reason,
            "holdout_was_read_before_archiving": holdout_was_read,
            "consequence": (
                "The holdout had already been evaluated. Any later result on it is not an untouched holdout test."
                if holdout_was_read
                else "The holdout had not been evaluated under this freeze."
            ),
        },
    )
    return target


def require_freeze(cfg: ExperimentConfig) -> dict[str, Any]:
    """Return the freeze record after checking that nothing changed since it was written."""
    path = record_path(cfg)
    if not path.is_file():
        raise FreezeError("no freeze record: run `rr freeze` before any step that reads the holdout")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("modelling_config_sha256") != cfg.modelling_sha256():
        raise FreezeError(
            "the modelling configuration changed after the freeze; holdout evaluation is blocked"
        )
    if record.get("manifest_sha256") != manifest_sha256(cfg):
        raise FreezeError("the manifest changed after the freeze; holdout evaluation is blocked")
    for name, entry in record["bundles"].items():
        bundle_dir = Path(entry["path"])
        try:
            load_bundle(bundle_dir, entry["manifest_sha256"])
        except Exception as exc:
            raise FreezeError(f"frozen bundle {name} no longer matches the freeze record: {exc}") from None
    return record


def log_holdout_access(
    cfg: ExperimentConfig, command: str, record: dict[str, Any], details: dict[str, Any] | None = None
) -> None:
    entry = {
        "utc": utc_now(),
        "command": command,
        "freeze_record_sha256": sha256_file(record_path(cfg)),
        "selected": record["selected"],
    }
    entry.update(details or {})
    with open(access_log_path(cfg), "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def frozen_bundle_dirs(record: dict[str, Any]) -> dict[str, Path]:
    return {name: Path(entry["path"]) for name, entry in record["bundles"].items()}


__all__ = [
    "DEPLOYED",
    "MANIFEST_FILE",
    "FreezeError",
    "frozen_bundle_dirs",
    "load_thresholds",
    "log_holdout_access",
    "require_freeze",
    "run_freeze",
    "run_thresholds",
    "start_new_experiment",
]
