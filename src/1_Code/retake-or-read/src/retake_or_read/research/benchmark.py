"""CPU latency, memory and size measurements on a named reference device (SRS NFR-03, NFR-04, EXT-02).

* NFR-04 aims for at most 2 s at the 95th percentile over at least 100 images after
  warm-up. What is timed here is server processing for one image: validation, decoding,
  orientation, resizing, features, scoring and the decision. It excludes upload time and
  queueing. With ``url`` the complete HTTP request is timed as well and reported separately.
* EXT-02 (provisional): model size at most 50 MB and peak inference memory at most 512 MB.
* NFR-03: the CPU, RAM, operating system and library versions are stored with the result.
  No GPU is used.
"""

from __future__ import annotations

import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from ..imaging import Limits
from ..pipeline import AssessmentPipeline
from .envinfo import environment_record, write_json

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
LATENCY_TARGET_SECONDS = 2.0
SIZE_TARGET_BYTES = 50_000_000
MEMORY_TARGET_BYTES = 512 * 1024 * 1024


def peak_memory_bytes() -> int | None:
    """Peak resident memory of this process, or None where the platform does not report it."""
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak) if sys.platform == "darwin" else int(peak) * 1024
    except ImportError:
        try:
            import psutil

            return int(getattr(psutil.Process().memory_info(), "peak_wset", 0)) or None
        except ImportError:
            return None


def collect_images(folder: str | Path, count: int) -> list[Path]:
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
    if not files:
        raise FileNotFoundError(f"no JPEG or PNG files under {folder}")
    return files[:count]


def _percentiles(durations: np.ndarray) -> dict[str, float]:
    return {
        "p50_ms": float(np.percentile(durations, 50) * 1000),
        "p95_ms": float(np.percentile(durations, 95) * 1000),
        "max_ms": float(durations.max() * 1000),
        "mean_ms": float(durations.mean() * 1000),
    }


def _post_image(url: str, data: bytes, timeout: float) -> int:
    boundary = uuid.uuid4().hex
    body = b"".join(
        [
            f"--{boundary}\r\n".encode(),
            b'Content-Disposition: form-data; name="image"; filename="photo.jpg"\r\n',
            b"Content-Type: application/octet-stream\r\n\r\n",
            data,
            f"\r\n--{boundary}--\r\n".encode(),
        ]
    )
    request = urllib.request.Request(
        url, data=body, method="POST", headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
            return int(response.status)
    except urllib.error.HTTPError as exc:
        exc.read()
        return int(exc.code)


def run_benchmark(
    bundle_dir: str | Path,
    image_dir: str | Path,
    *,
    n_images: int = 100,
    warmup: int = 10,
    out_dir: str | Path | None = None,
    url: str | None = None,
    torch_threads: int | None = None,
) -> dict[str, Any]:
    files = collect_images(image_dir, n_images + warmup)
    payloads = [p.read_bytes() for p in files]
    pipeline = AssessmentPipeline.from_dir(bundle_dir, limits=Limits(), torch_threads=torch_threads)
    pipeline.warm_up()

    n_warm = min(warmup, max(0, len(payloads) - 1))
    for data in payloads[:n_warm]:
        _safe(pipeline, data)
    timed = payloads[n_warm:]
    durations, rejected = [], 0
    stage_times: dict[str, list[float]] = {stage: [] for stage in STAGES}
    wall_start = time.perf_counter()
    for data in timed:
        start = time.perf_counter()
        stages = _staged(pipeline, data)
        elapsed = time.perf_counter() - start
        if stages is not None:
            durations.append(elapsed)
            for stage, seconds in stages.items():
                stage_times[stage].append(seconds)
        else:
            rejected += 1
    wall_seconds = time.perf_counter() - wall_start
    if not durations:
        raise RuntimeError(
            "no image could be assessed; check that the folder holds valid photos within the upload limits"
        )
    processing = _percentiles(np.asarray(durations))
    enough = len(durations) >= 100
    p95_seconds = processing["p95_ms"] / 1000

    bundle_bytes = sum(p.stat().st_size for p in Path(bundle_dir).iterdir() if p.is_file())
    peak = peak_memory_bytes()
    result: dict[str, Any] = {
        "bundle": {**pipeline.public_info(), "size_bytes": bundle_bytes},
        "what_is_timed": "server processing per image: validation, decode, orientation, resize, features, scores, decision",
        "images_timed": len(durations),
        "images_rejected_by_validation": rejected,
        "warmup_images": n_warm,
        "processing": processing,
        "throughput_images_per_second": len(durations) / wall_seconds if wall_seconds > 0 else float("nan"),
        "error_rate": {"value": rejected / len(timed), "numerator": rejected, "denominator": len(timed)},
        "stages": {
            stage: _percentiles(np.asarray(values)) for stage, values in stage_times.items() if values
        },
        "nfr_04": {
            "target": "p95 <= 2 s on >= 100 images after warm-up",
            "p95_seconds": p95_seconds,
            "status": ("met" if p95_seconds <= LATENCY_TARGET_SECONDS else "unmet")
            if enough
            else "not assessed: fewer than 100 images",
        },
        "ext_02": {
            "model_size": {
                "bytes": bundle_bytes,
                "target_bytes": SIZE_TARGET_BYTES,
                "status": "met" if bundle_bytes <= SIZE_TARGET_BYTES else "unmet",
            },
            "peak_memory": {
                "bytes": peak,
                "target_bytes": MEMORY_TARGET_BYTES,
                "status": "not measured"
                if peak is None
                else ("met" if peak <= MEMORY_TARGET_BYTES else "unmet"),
                "note": "Peak resident memory of the benchmark process, including Python and the libraries.",
            },
            "provisional": True,
        },
        "environment": environment_record(),
    }

    if url:
        http_durations, statuses = [], {}
        for data in timed:
            start = time.perf_counter()
            status = _post_image(url, data, timeout=30.0)
            http_durations.append(time.perf_counter() - start)
            statuses[str(status)] = statuses.get(str(status), 0) + 1
        errors = sum(n for code, n in statuses.items() if code != "200")
        result["http_end_to_end"] = {
            "url": url,
            "requests": len(http_durations),
            "status_counts": statuses,
            "error_rate": errors / len(http_durations) if http_durations else float("nan"),
            **_percentiles(np.asarray(http_durations)),
        }

    if out_dir is not None:
        out_dir = Path(out_dir)
        write_json(out_dir / "benchmark.json", result)
        (out_dir / "benchmark.md").write_text(_markdown(result), encoding="utf-8")
    return result


STAGES = ("validate_and_decode", "resize_and_features", "scores_and_decision")


def _staged(pipeline: AssessmentPipeline, data: bytes) -> dict[str, float] | None:
    """The runtime path of ``assess_bytes``, timed per component; None if validation rejects the photo."""
    from ..errors import AssessmentError
    from ..imaging import decode_rgb, inspect_image

    try:
        t0 = time.perf_counter()
        inspect_image(data, pipeline.limits)
        rgb = decode_rgb(data)
        t1 = time.perf_counter()
        features = pipeline.features.compute(rgb)
        t2 = time.perf_counter()
        pipeline.assess_scores(pipeline.scores_from_features(features))
        t3 = time.perf_counter()
    except AssessmentError:
        return None
    return {"validate_and_decode": t1 - t0, "resize_and_features": t2 - t1, "scores_and_decision": t3 - t2}


def _safe(pipeline: AssessmentPipeline, data: bytes) -> bool:
    from ..errors import AssessmentError

    try:
        pipeline.assess_bytes(data)
        return True
    except AssessmentError:
        return False


def _markdown(result: dict[str, Any]) -> str:
    machine = result["environment"]["machine"]
    processing = result["processing"]
    memory = result["ext_02"]["peak_memory"]
    memory_text = "n/a" if memory["bytes"] is None else f"{memory['bytes'] / 1024**2:.0f} MiB"
    size = result["bundle"]["size_bytes"]
    size_text = f"{size / 1e6:.1f} MB" if size >= 1_000_000 else f"{size / 1e3:.1f} kB"
    lines = [
        "# Benchmark",
        "",
    ]
    if result["bundle"].get("synthetic"):
        lines += [
            "> **Stand-in model.** This bundle was trained on computer-drawn pictures. "
            "Its timings show that the benchmark runs; they are not the NFR-04 measurement.",
            "",
        ]
    lines += [
        f"Bundle: {result['bundle']['extractor']} at {result['bundle']['long_edges']} px, model version {result['bundle']['model_version']}.",
        f"Device: {machine.get('cpu_model')}, {machine.get('logical_cpus')} logical CPUs, {machine.get('ram_gb', '?')} GB RAM, {machine.get('os')}. No GPU.",
        "",
        "| Measure | Value | Target | Status |",
        "| --- | --- | --- | --- |",
        f"| Processing time, 95th percentile ({result['images_timed']} images) | {processing['p95_ms']:.1f} ms | 2000 ms | {result['nfr_04']['status']} |",
        f"| Processing time, median | {processing['p50_ms']:.1f} ms | | |",
        *[
            f"| Component: {stage.replace('_', ' ')}, median / 95th percentile | {v['p50_ms']:.1f} / {v['p95_ms']:.1f} ms | | |"
            for stage, v in result["stages"].items()
        ],
        f"| Throughput, one worker | {result['throughput_images_per_second']:.1f} photos/s | | |",
        f"| Error rate (photos rejected by validation) | {100 * result['error_rate']['value']:.1f}% ({result['error_rate']['numerator']} of {result['error_rate']['denominator']}) | | |",
        f"| Model bundle size | {size_text} | 50 MB (provisional) | {result['ext_02']['model_size']['status']} |",
        f"| Peak process memory | {memory_text} | 512 MiB (provisional) | {memory['status']} |",
    ]
    if "http_end_to_end" in result:
        http = result["http_end_to_end"]
        lines.append(
            f"| HTTP request, 95th percentile ({http['requests']} requests) | {http['p95_ms']:.1f} ms | | status codes {http['status_counts']} |"
        )
    lines += [
        "",
        result["what_is_timed"].capitalize()
        + ". Upload time and queueing are not included in processing time.",
        "",
    ]
    return "\n".join(lines)
