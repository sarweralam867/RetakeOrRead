"""The frozen model bundle: one directory holding everything the runtime loads (SDD 2.1, 7.2).

    model_config.json   extractor, long-edge size, thresholds, model version, provenance
    classifiers.npz     scaler and three classifiers as plain arrays (no pickle)
    backbone.pth        frozen CNN weights, only for a deep extractor
    MANIFEST.json       SHA-256 and size of each file above

Loading verifies every checksum first and refuses the bundle on any mismatch, missing
file or rule violation; the worker then never becomes ready and the API answers 503
(SDD 4.1, 7.1). The manifest lives next to the files, so by itself it detects
corruption. To detect tampering as well, pin the manifest's own SHA-256 in deployment
configuration (``RR_BUNDLE_MANIFEST_SHA256``).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .constants import TARGETS
from .decision import Thresholds
from .errors import BundleError
from .features import FeatureSpec
from .model import LinearScorer

SCHEMA_VERSION = 2  # 2: seven targets and eight thresholds (SRS 1.6)
CONFIG_FILE = "model_config.json"
CLASSIFIER_FILE = "classifiers.npz"
BACKBONE_FILE = "backbone.pth"
MANIFEST_FILE = "MANIFEST.json"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class LoadedBundle:
    path: Path
    config: dict[str, Any]
    spec: FeatureSpec
    scorer: LinearScorer
    thresholds: Thresholds
    model_version: str
    synthetic: bool
    manifest_sha256: str
    backbone_path: Path | None

    def public_info(self) -> dict[str, Any]:
        """What the service may expose: no file paths, no training data."""
        return {
            "model_version": self.model_version,
            "synthetic": self.synthetic,
            "extractor": self.spec.extractor,
            "long_edges": list(self.spec.long_edges),
            "thresholds": self.thresholds.to_dict(),
            "manifest_sha256": self.manifest_sha256,
        }


def _write_manifest(bundle_dir: Path, names: list[str]) -> str:
    files = {
        name: {"sha256": sha256_file(bundle_dir / name), "bytes": (bundle_dir / name).stat().st_size}
        for name in sorted(names)
    }
    manifest = {"algorithm": "sha256", "files": files}
    path = bundle_dir / MANIFEST_FILE
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sha256_file(path)


def write_bundle(
    bundle_dir: str | Path,
    *,
    spec: FeatureSpec,
    scorer: LinearScorer,
    thresholds: Thresholds,
    model_version: str,
    metadata: dict[str, Any] | None = None,
    deep_extractor: Any | None = None,
    synthetic: bool = False,
    overwrite: bool = False,
) -> str:
    """Write a complete bundle and return the SHA-256 of its manifest."""
    bundle_dir = Path(bundle_dir)
    if bundle_dir.exists() and any(bundle_dir.iterdir()):
        if not overwrite:
            raise BundleError(f"bundle directory {bundle_dir} is not empty")
        for name in (CONFIG_FILE, CLASSIFIER_FILE, BACKBONE_FILE, MANIFEST_FILE):
            (bundle_dir / name).unlink(missing_ok=True)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    if scorer.dim != spec.dim:
        raise BundleError(f"classifier expects {scorer.dim} features but the extractor produces {spec.dim}")

    names = [CONFIG_FILE, CLASSIFIER_FILE]
    scorer.save(bundle_dir / CLASSIFIER_FILE)

    extractor = spec.to_dict()
    if spec.is_deep:
        if deep_extractor is None:
            raise BundleError("a deep extractor bundle needs the backbone weights")
        deep_extractor.save_state_dict(bundle_dir / BACKBONE_FILE)
        extractor["backbone"]["file"] = BACKBONE_FILE
        names.append(BACKBONE_FILE)

    config: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_version": str(model_version),
        "synthetic": bool(synthetic),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "extractor": extractor,
        "preprocessing": {
            "exif_orientation": True,
            "alpha_background_rgb": [255, 255, 255],
            "downscale_interpolation": "area",
            "upscale_interpolation": "linear",
            "center_crop": False,
            "padding": False,
        },
        "classifier": {
            "type": "logistic_regression",
            "targets": list(TARGETS),
            "file": CLASSIFIER_FILE,
        },
        "thresholds": thresholds.to_dict(),
    }
    for key, value in (metadata or {}).items():
        if key in config:
            raise BundleError(f"metadata key {key!r} would overwrite a reserved field")
        config[key] = value
    (bundle_dir / CONFIG_FILE).write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return _write_manifest(bundle_dir, names)


def verify_bundle(bundle_dir: str | Path, expected_manifest_sha256: str | None = None) -> tuple[dict, str]:
    """Check every file against the manifest. Returns (manifest, manifest SHA-256)."""
    bundle_dir = Path(bundle_dir)
    manifest_path = bundle_dir / MANIFEST_FILE
    if not bundle_dir.is_dir() or not manifest_path.is_file():
        raise BundleError("model bundle or its manifest is missing")
    manifest_sha = sha256_file(manifest_path)
    if expected_manifest_sha256 and manifest_sha != expected_manifest_sha256.strip().lower():
        raise BundleError("model manifest does not match the pinned deployment checksum")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest["files"]
        if manifest.get("algorithm") != "sha256" or not isinstance(files, dict):
            raise ValueError("unsupported manifest")
    except Exception:
        raise BundleError("model manifest is corrupted") from None

    for required in (CONFIG_FILE, CLASSIFIER_FILE):
        if required not in files:
            raise BundleError(f"model manifest does not list {required}")
    for name, entry in files.items():
        if not isinstance(name, str) or name != os.path.basename(name) or name.startswith("."):
            raise BundleError("model manifest lists an invalid file name")
        path = bundle_dir / name
        if path.is_symlink() or not path.is_file():
            raise BundleError(f"model file {name} is missing")
        try:
            expected_hash = str(entry["sha256"]).lower()
            expected_size = int(entry["bytes"])
        except Exception:
            raise BundleError("model manifest is corrupted") from None
        if path.stat().st_size != expected_size or sha256_file(path) != expected_hash:
            raise BundleError(f"checksum mismatch for model file {name}")
    return manifest, manifest_sha


def load_bundle(bundle_dir: str | Path, expected_manifest_sha256: str | None = None) -> LoadedBundle:
    """Verify, parse and validate a bundle. Raises ``BundleError`` on any problem."""
    bundle_dir = Path(bundle_dir)
    manifest, manifest_sha = verify_bundle(bundle_dir, expected_manifest_sha256)
    try:
        config = json.loads((bundle_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    except Exception:
        raise BundleError("model configuration is corrupted") from None
    if not isinstance(config, dict) or config.get("schema_version") != SCHEMA_VERSION:
        raise BundleError("model configuration has an unsupported schema version")
    model_version = config.get("model_version")
    if not isinstance(model_version, str) or not model_version.strip():
        raise BundleError("model configuration has no model version")
    try:
        spec = FeatureSpec.from_dict(config["extractor"])
    except BundleError:
        raise
    except Exception as exc:
        raise BundleError(f"invalid extractor configuration: {exc}") from None
    thresholds = Thresholds.from_dict(config.get("thresholds"))

    classifier = config.get("classifier") or {}
    if tuple(classifier.get("targets", ())) != TARGETS or classifier.get("file") != CLASSIFIER_FILE:
        raise BundleError("classifier configuration does not match this software version")
    scorer = LinearScorer.load(bundle_dir / CLASSIFIER_FILE)
    if scorer.targets != TARGETS or scorer.dim != spec.dim:
        raise BundleError("classifier arrays do not match the extractor configuration")

    backbone_path: Path | None = None
    if spec.is_deep:
        backbone_name = (config["extractor"].get("backbone") or {}).get("file")
        if backbone_name != BACKBONE_FILE or BACKBONE_FILE not in manifest["files"]:
            raise BundleError("backbone weights are not part of the verified bundle")
        backbone_path = bundle_dir / BACKBONE_FILE

    return LoadedBundle(
        path=bundle_dir,
        config=config,
        spec=spec,
        scorer=scorer,
        thresholds=thresholds,
        model_version=model_version.strip(),
        synthetic=bool(config.get("synthetic", False)),
        manifest_sha256=manifest_sha,
        backbone_path=backbone_path,
    )
