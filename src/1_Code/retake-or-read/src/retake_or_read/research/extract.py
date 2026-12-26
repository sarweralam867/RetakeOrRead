"""Feature extraction and caching for every candidate pipeline (SRS MR-01, MR-02, MR-04).

Features are cached per "base" feature set: one extractor at one long-edge size, for one
split. A candidate with two sizes (EXT-04) is the concatenation of two base sets, so
nothing is computed twice.

Each image is decoded once with the shared ``imaging`` code, resized to every size that
is needed, and passed through each extractor one image at a time, exactly as at runtime.
Extraction saves a checkpoint regularly and resumes from it after an interruption.

Holdout features can only be extracted after ``rr freeze`` (SRS DR-03, THR-03).
"""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..features import FeatureComputer, FeatureSpec
from ..imaging import decode_rgb, resize_long_edge
from .config import Candidate, ExperimentConfig
from .envinfo import library_versions, utc_now
from .manifest import HOLDOUT, split_frame

ORIGINAL = "original"


def single_scale_spec(spec: FeatureSpec, long_edge: int) -> FeatureSpec:
    return FeatureSpec(
        extractor=spec.extractor,
        long_edges=(long_edge,),
        dark_pixel_cutoff=spec.dark_pixel_cutoff,
        log1p_sharpness=spec.log1p_sharpness,
        weights=spec.weights,
        random_seed=spec.random_seed,
    )


def base_specs(specs: list[FeatureSpec]) -> dict[str, FeatureSpec]:
    """All single-size feature sets needed by the given specs, keyed by ``base_key``."""
    out: dict[str, FeatureSpec] = {}
    for spec in specs:
        for edge in spec.long_edges:
            out.setdefault(spec.base_key(edge), single_scale_spec(spec, edge))
    return out


def feature_file(cfg: ExperimentConfig, base_key: str, split: str, source: str = ORIGINAL) -> Path:
    name = split if source == ORIGINAL else f"{split}__{source}"
    return cfg.dir("features", base_key.replace("@", "_at_")) / f"{name}.npz"


class ComputerPool:
    """Builds one ``FeatureComputer`` per base key and shares each CNN between its sizes."""

    def __init__(self, torch_threads: int | None = None) -> None:
        self._deep: dict[tuple[str, str, int], Any] = {}
        self._computers: dict[str, FeatureComputer] = {}
        self._torch_threads = torch_threads

    def get(self, key: str, spec: FeatureSpec) -> FeatureComputer:
        if key not in self._computers:
            deep = None
            if spec.is_deep:
                deep_key = (spec.extractor, spec.weights, spec.random_seed)
                if deep_key not in self._deep:
                    self._deep[deep_key] = FeatureComputer(
                        spec, torch_threads=self._torch_threads
                    ).deep_extractor
                deep = self._deep[deep_key]
            self._computers[key] = FeatureComputer(spec, deep_extractor=deep)
        return self._computers[key]


def _progress(iterable, total: int, description: str, enabled: bool):
    if not enabled:
        return iterable
    try:
        from tqdm import tqdm

        return tqdm(iterable, total=total, desc=description, unit="img")
    except ImportError:
        return iterable


def extract_split(
    cfg: ExperimentConfig,
    manifest: pd.DataFrame,
    split: str,
    specs: dict[str, FeatureSpec],
    *,
    pool: ComputerPool | None = None,
    source: str = ORIGINAL,
    transform: Callable[[bytes], bytes] | None = None,
    workers: int = 4,
    progress: bool = True,
    allow_holdout: bool = False,
    force: bool = False,
    checkpoint_every: int = 2000,
) -> dict[str, Path]:
    """Compute and cache the given base feature sets for one split. Returns the cache files.

    ``transform`` changes the encoded bytes before decoding (the JPEG experiment passes a
    re-encoder); ``source`` names the transformed variant in the cache.
    """
    if split == HOLDOUT and not allow_holdout:
        from .freeze import require_freeze

        require_freeze(cfg)
    rows = split_frame(manifest, split)
    ids = rows["image_id"].tolist()
    paths = [cfg.image_path(s, i) for s, i in zip(rows["official_split"], rows["image_id"], strict=True)]
    files = {key: feature_file(cfg, key, split, source) for key in specs}
    todo = {key: spec for key, spec in specs.items() if force or not _cache_is_valid(files[key], ids)}
    if not todo or not ids:
        return files

    pool = pool or ComputerPool()
    computers = {key: pool.get(key, spec) for key, spec in todo.items()}
    edges = sorted({spec.long_edges[0] for spec in todo.values()})
    shallow = [key for key, spec in todo.items() if not spec.is_deep]
    deep = [key for key, spec in todo.items() if spec.is_deep]

    job_id = hashlib.sha256("|".join([split, source, *sorted(todo), str(len(ids))]).encode()).hexdigest()[:16]
    partial = cfg.dir("features", "_partial") / f"{job_id}.npz"
    done, arrays = _load_partial(partial, ids, todo)

    def prepare(index: int):
        try:
            data = paths[index].read_bytes()
            if transform is not None:
                data = transform(data)
            rgb = decode_rgb(data)
        except Exception as exc:
            raise RuntimeError(f"cannot read {ids[index]} ({paths[index]}): {exc}") from exc
        resized = {edge: resize_long_edge(rgb, edge) for edge in edges}
        fast = {key: computers[key].from_resized(resized[todo[key].long_edges[0]]) for key in shallow}
        return (resized if deep else None), fast

    chunk = max(8, 4 * workers)
    positions = range(done, len(ids))
    bar = _progress(positions, len(ids) - done, f"features {split}/{source}", progress)
    iterator = iter(bar)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        while True:
            batch = list(itertools.islice(iterator, chunk))
            if not batch:
                break
            for index, (resized, fast) in zip(batch, executor.map(prepare, batch), strict=True):
                for key in shallow:
                    arrays[key][index] = fast[key]
                for key in deep:
                    arrays[key][index] = computers[key].from_resized(resized[todo[key].long_edges[0]])
            completed = batch[-1] + 1
            if completed // checkpoint_every != (batch[0]) // checkpoint_every and completed < len(ids):
                _save_partial(partial, ids, completed, arrays)

    versions = library_versions()
    for key, spec in todo.items():
        matrix = arrays[key]
        if not np.all(np.isfinite(matrix)):
            raise RuntimeError(f"non-finite feature values in {key} for split {split}")
        path = files[key]
        np.savez(path, image_ids=np.array(ids), X=matrix)
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "base_key": key,
                    "split": split,
                    "source": source,
                    "n": len(ids),
                    "dim": int(matrix.shape[1]),
                    "extractor": spec.to_dict(),
                    "created_utc": utc_now(),
                    "libraries": versions,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    partial.unlink(missing_ok=True)
    return files


def _cache_is_valid(path: Path, ids: list[str]) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            cached = data["image_ids"]
            return cached.shape[0] == len(ids) and bool(np.all(cached == np.array(ids)))
    except Exception:
        return False


def _load_partial(
    path: Path, ids: list[str], todo: dict[str, FeatureSpec]
) -> tuple[int, dict[str, np.ndarray]]:
    arrays = {key: np.full((len(ids), spec.dim), np.nan, dtype=np.float64) for key, spec in todo.items()}
    if not path.is_file():
        return 0, arrays
    try:
        with np.load(path, allow_pickle=False) as data:
            done = int(data["done"])
            if not bool(np.all(data["image_ids"] == np.array(ids[:done]))):
                return 0, arrays
            for key in todo:
                arrays[key][:done] = data[f"X__{key}"]
        return done, arrays
    except Exception:
        return 0, {key: np.full((len(ids), spec.dim), np.nan, dtype=np.float64) for key, spec in todo.items()}


def _save_partial(path: Path, ids: list[str], done: int, arrays: dict[str, np.ndarray]) -> None:
    temporary = path.with_suffix(".tmp.npz")
    np.savez(
        temporary,
        done=np.array(done),
        image_ids=np.array(ids[:done]),
        **{f"X__{k}": v[:done] for k, v in arrays.items()},
    )
    temporary.replace(path)


def load_base(
    cfg: ExperimentConfig, base_key: str, split: str, source: str = ORIGINAL
) -> tuple[np.ndarray, np.ndarray]:
    path = feature_file(cfg, base_key, split, source)
    if not path.is_file():
        raise FileNotFoundError(
            f"features {base_key} for {split}/{source} are missing; run `rr extract` first"
        )
    with np.load(path, allow_pickle=False) as data:
        return data["image_ids"].astype(str), data["X"].astype(np.float64)


def load_matrix(
    cfg: ExperimentConfig, spec: FeatureSpec, split: str, ids: list[str], source: str = ORIGINAL
) -> np.ndarray:
    """Feature matrix of a (possibly multi-size) spec, in the order of ``ids``."""
    parts = []
    for edge in spec.long_edges:
        cached_ids, matrix = load_base(cfg, spec.base_key(edge), split, source)
        if cached_ids.shape[0] != len(ids) or not bool(np.all(cached_ids == np.array(ids))):
            raise RuntimeError(
                f"cached features {spec.base_key(edge)} for {split}/{source} do not match the manifest; re-run extraction"
            )
        parts.append(matrix)
    return parts[0] if len(parts) == 1 else np.hstack(parts)


def extract_for_candidates(
    cfg: ExperimentConfig,
    manifest: pd.DataFrame,
    candidates: tuple[Candidate, ...],
    splits: tuple[str, ...],
    *,
    workers: int = 4,
    progress: bool = True,
    torch_threads: int | None = None,
    force: bool = False,
) -> None:
    specs = base_specs([candidate.spec for candidate in candidates])
    pool = ComputerPool(torch_threads)
    for split in splits:
        extract_split(cfg, manifest, split, specs, pool=pool, workers=workers, progress=progress, force=force)
