"""SRS IF-02 to IF-04, FR-01, FR-06, NFR-05; SDD 5 and 7.2: the HTTP contract over a real server."""

from __future__ import annotations

import io
import json
import logging
import re
import threading
import time

import numpy as np
import pytest
from PIL import Image

from retake_or_read.bundle import CONFIG_FILE
from retake_or_read.constants import (
    FLAWS,
    MAX_ADVICE_MESSAGES,
    MSG_CONTINUE,
    MSG_RETAKE_BLUR,
    MSG_RETAKE_DARK,
    MSG_RETAKE_GENERAL,
    MSG_UNSURE,
    TARGETS,
)
from retake_or_read.decision import ADVICE
from retake_or_read.service import logs, spool
from retake_or_read.service.app import create_app
from retake_or_read.service.settings import Settings
from retake_or_read.service.supervisor import InferenceSupervisor

from .conftest import LiveServer, encode, jpeg_bytes, make_rgb, multipart, png_bytes
from .fake_workers import scripted_worker

ADVICE_BY_DECISION = {
    "Continue": [[MSG_CONTINUE]],
    "Unsure": [[MSG_UNSURE]],
    "Retake": [
        [MSG_RETAKE_BLUR],
        [MSG_RETAKE_DARK],
        [MSG_RETAKE_BLUR, MSG_RETAKE_DARK],
        [MSG_RETAKE_GENERAL],
    ],
}


def assert_advice_matches(body: dict) -> None:
    """Advice is Table 5 text: one message, or with Retake up to two messages in flaw priority order."""
    if body["decision"] != "Retake":
        assert body["advice"] in ADVICE_BY_DECISION[body["decision"]]
        return
    flagged = [flaw for flaw in FLAWS if flaw in body["issues"]]
    expected = [ADVICE[flaw] for flaw in flagged][:MAX_ADVICE_MESSAGES] or [MSG_RETAKE_GENERAL]
    assert body["advice"] == expected


def assert_error(reply, status: int, code: str) -> dict:
    """Every failure uses one envelope and never carries a decision or scores (IF-04, FR-06)."""
    assert reply.status == status, reply.body
    body = reply.json()
    assert set(body) == {"request_id", "error"} and set(body["error"]) == {"code", "message"}
    assert body["error"]["code"] == code and body["error"]["message"]
    assert "decision" not in body and "scores" not in body and "advice" not in body
    assert reply.headers["x-request-id"] == body["request_id"]
    assert reply.headers["cache-control"] == "no-store"
    return body


# Success
@pytest.mark.parametrize(
    "data",
    [jpeg_bytes(640, 480), png_bytes(320, 240), jpeg_bytes(64, 64)],
    ids=["jpeg", "png", "minimum-size"],
)
def test_if03_valid_image_returns_200_with_scores_decision_and_advice(live, data):
    reply = live.post_image(data)
    assert reply.status == 200, reply.body
    body = reply.json()
    assert set(body) == {
        "request_id",
        "decision",
        "scores",
        "issues",
        "advice",
        "model_version",
        "conditions",
        "detected_conditions",
    }  # the conditions of EXT-09 are on by default
    assert set(body["scores"]) == set(TARGETS)
    assert all(isinstance(v, float) and 0.0 <= v <= 1.0 for v in body["scores"].values())
    assert set(body["issues"]) <= set(FLAWS)
    assert_advice_matches(body)  # exact SRS Table 5 wording
    assert (
        re.fullmatch(r"req_[0-9a-f]{32}", body["request_id"])
        and reply.headers["x-request-id"] == body["request_id"]
    )
    assert body["model_version"] == "0.0.0-synthetic-demo"
    assert reply.headers["cache-control"] == "no-store"


def test_each_request_gets_its_own_request_id_and_no_session_is_needed(live):
    first, second = live.post_image(jpeg_bytes()).json(), live.post_image(jpeg_bytes()).json()
    assert first["request_id"] != second["request_id"]
    assert (
        first["scores"] == second["scores"] and first["decision"] == second["decision"]
    )  # stateless and deterministic


def test_response_agrees_with_the_frozen_thresholds_and_scores_are_not_rounded(live, demo_bundle):
    thresholds = json.loads((demo_bundle / CONFIG_FILE).read_text())["thresholds"]
    for seed in range(6):
        body = live.post_image(jpeg_bytes(400, 300, seed=seed, quality=60 + 5 * seed)).json()
        su = body["scores"]["unrecognizability"]
        expected = "Continue" if su < thresholds["TL"] else ("Unsure" if su < thresholds["TU"] else "Retake")
        assert body["decision"] == expected
        assert len(repr(su)) > 8  # full precision: a client comparing with TB sees what the server saw


def test_config_gives_the_browser_limits_thresholds_and_timeouts(live, demo_bundle):
    reply = live.get("/api/v1/config")
    body = reply.json()
    assert reply.status == 200 and body["ready"] is True and body["synthetic_model"] is True
    assert body["limits"] == {
        "max_file_bytes": 10_000_000,
        "min_side_pixels": 64,
        "max_pixels": 20_000_000,
        "accepted_types": ["image/jpeg", "image/png"],
    }
    assert body["thresholds"] == json.loads((demo_bundle / CONFIG_FILE).read_text())["thresholds"]
    assert body["timeouts"]["response_seconds"] == 20 and body["timeouts"]["server_deadline_seconds"] == 15
    assert body["session"] == {"inactivity_seconds": 900, "warning_seconds": 60}
    assert (
        body["repeated_blur"]["count"] == 3
        and "damage" not in body["repeated_blur"]["message"].lower()
        and "broken" not in body["repeated_blur"]["message"].lower()
    )


def test_health_reports_ready(live):
    body = live.get("/api/v1/health").json()
    assert body["ready"] is True and body["status"] == "ready" and body["queue"]["capacity"] == 4


# Failures: IF-04 and the SDD status table
def test_400_missing_image_field(live):
    body, kind = multipart({"picture": ("photo.jpg", jpeg_bytes(), "image/jpeg")})
    assert_error(
        live.request("POST", "/api/v1/assess", body=body, headers={"Content-Type": kind}),
        400,
        "MISSING_IMAGE",
    )
    assert_error(
        live.request("POST", "/api/v1/assess", body=b"{}", headers={"Content-Type": "application/json"}),
        400,
        "MISSING_IMAGE",
    )
    text_field, kind = multipart({"image": (None, b"hello", "text/plain")})
    assert_error(
        live.request("POST", "/api/v1/assess", body=text_field, headers={"Content-Type": kind}),
        400,
        "MISSING_IMAGE",
    )
    assert_error(live.post_image(b"", filename=""), 400, "MISSING_IMAGE")


def test_400_malformed_multipart(live):
    reply = live.request(
        "POST",
        "/api/v1/assess",
        body=b"--x\r\nbroken",
        headers={"Content-Type": "multipart/form-data; boundary=x"},
    )
    assert reply.status == 400 and reply.json()["error"]["code"] in ("INVALID_REQUEST", "MISSING_IMAGE")


def test_413_file_over_10_mb_and_boundary(live):
    exactly = b"\xff\xd8\xff" + b"0" * (10_000_000 - 3)
    assert_error(live.post_image(exactly), 422, "INVALID_IMAGE")  # allowed by size, then rejected as an image
    assert_error(live.post_image(exactly + b"0"), 413, "FILE_TOO_LARGE")
    assert_error(
        live.post_image(b"\xff\xd8\xff" + b"0" * 12_500_000), 413, "FILE_TOO_LARGE"
    )  # stopped at the body limit


@pytest.mark.parametrize("fmt", ["GIF", "BMP", "WEBP"])
def test_415_unsupported_format_whatever_the_name_says(live, fmt):
    assert_error(
        live.post_image(encode(make_rgb(), fmt), filename="photo.jpg", content_type="image/jpeg"),
        415,
        "UNSUPPORTED_FORMAT",
    )


def test_422_corrupted_too_small_and_animated(live):
    assert_error(live.post_image(jpeg_bytes(640, 480)[:2500]), 422, "INVALID_IMAGE")
    assert_error(live.post_image(jpeg_bytes(63, 200)), 422, "IMAGE_TOO_SMALL")
    frames = [Image.fromarray(make_rgb(seed=s)).convert("RGBA") for s in (0, 1)]
    buffer = io.BytesIO()
    frames[0].save(buffer, format="PNG", save_all=True, append_images=frames[1:], duration=80)
    assert_error(
        live.post_image(buffer.getvalue(), filename="a.png", content_type="image/png"), 422, "ANIMATED_IMAGE"
    )


def test_422_pixel_count_limit(demo_bundle, tmp_path):
    from retake_or_read.imaging import Limits

    app = create_app(
        Settings(bundle_dir=demo_bundle, spool_dir=tmp_path / "spool", limits=Limits(max_pixels=200 * 200))
    )
    with LiveServer(app) as client:
        client.wait_until_ready()
        assert client.post_image(png_bytes(200, 200)).status == 200
        assert_error(client.post_image(png_bytes(201, 200)), 422, "IMAGE_TOO_MANY_PIXELS")


def test_403_cross_site_origin_and_allowed_origins(live, demo_bundle, tmp_path):
    assert_error(
        live.post_image(jpeg_bytes(), headers={"Origin": "https://elsewhere.example"}),
        403,
        "FORBIDDEN_ORIGIN",
    )
    assert live.post_image(jpeg_bytes(), headers={"Origin": live.base_url}).status == 200  # same origin
    app = create_app(
        Settings(
            bundle_dir=demo_bundle, spool_dir=tmp_path / "spool", allowed_origins=("https://app.example",)
        )
    )
    with LiveServer(app) as client:
        client.wait_until_ready()
        reply = client.post_image(jpeg_bytes(), headers={"Origin": "https://app.example"})
        assert reply.status == 200 and reply.headers["access-control-allow-origin"] == "https://app.example"
        assert "access-control-allow-credentials" not in reply.headers
        other = client.post_image(jpeg_bytes(), headers={"Origin": "https://other.example"})
        assert other.status == 403 and "access-control-allow-origin" not in other.headers


def test_wildcard_origin_is_refused_in_configuration():
    with pytest.raises(ValueError, match="wildcard"):
        Settings.from_env({"RR_ALLOWED_ORIGINS": "*"})


def test_404_and_405_use_the_same_envelope(live):
    assert_error(live.get("/api/v1/unknown"), 404, "NOT_FOUND")
    reply = live.get("/api/v1/assess")
    assert_error(reply, 405, "METHOD_NOT_ALLOWED")
    assert reply.headers["allow"] == "POST"


# Readiness: SDD 4.1 and 7.1
def _corrupt(bundle, tmp_path, change):
    import shutil

    target = tmp_path / "bundle"
    shutil.copytree(bundle, target)
    change(target)
    return target


@pytest.mark.parametrize(
    "change",
    [
        lambda d: (d / "classifiers.npz").unlink(),
        lambda d: (d / CONFIG_FILE).write_text((d / CONFIG_FILE).read_text().replace('"TU"', '"TU" ')),
        lambda d: (d / "MANIFEST.json").unlink(),
    ],
    ids=["missing-model", "failed-checksum", "missing-manifest"],
)
def test_503_when_the_model_bundle_is_missing_or_corrupted(demo_bundle, tmp_path, change):
    app = create_app(
        Settings(bundle_dir=_corrupt(demo_bundle, tmp_path, change), spool_dir=tmp_path / "spool")
    )
    with LiveServer(app) as client:
        deadline = time.monotonic() + 20
        while client.get("/api/v1/health").json()["status"] != "failed" and time.monotonic() < deadline:
            time.sleep(0.1)
        health = client.get("/api/v1/health")
        assert (
            health.status == 503 and health.json()["ready"] is False and health.json()["status"] == "failed"
        )
        reply = client.post_image(jpeg_bytes())
        assert_error(reply, 503, "MODEL_NOT_READY")
        assert "retry-after" in reply.headers
        assert client.get("/api/v1/config").json()["thresholds"] is None


def test_503_pinned_manifest_mismatch_keeps_the_service_unavailable(demo_bundle, tmp_path):
    app = create_app(
        Settings(bundle_dir=demo_bundle, spool_dir=tmp_path / "spool", bundle_manifest_sha256="0" * 64)
    )
    with LiveServer(app) as client:
        time.sleep(1.0)
        assert_error(client.post_image(jpeg_bytes()), 503, "MODEL_NOT_READY")


# Queue, deadline and worker replacement through the API (SDD 7.1)
def _scripted_app(tmp_path, **overrides):
    settings = Settings(bundle_dir=tmp_path, spool_dir=tmp_path / "spool", **overrides)
    return create_app(
        settings, InferenceSupervisor(settings, worker_target=scripted_worker, worker_config={})
    )


def test_503_when_the_queue_is_full_and_504_then_recovery_after_a_timeout(tmp_path):
    app = _scripted_app(tmp_path, queue_size=1, deadline_seconds=1.2, job_timeout_seconds=1.2)
    photo = jpeg_bytes()
    with LiveServer(app) as client:
        client.wait_until_ready()
        replies: dict[str, object] = {}

        def send(name: str, payload: bytes) -> None:
            replies[name] = client.post_image(payload)

        running = threading.Thread(target=send, args=("running", photo + b"#hang"))
        running.start()
        time.sleep(0.3)
        waiting = threading.Thread(target=send, args=("waiting", photo))
        waiting.start()
        time.sleep(0.2)
        refused = client.post_image(photo)  # one running, one waiting: the queue is full
        assert_error(refused, 503, "QUEUE_FULL")
        assert int(refused.headers["retry-after"]) >= 1
        running.join(10)
        waiting.join(10)
        assert_error(replies["running"], 504, "DEADLINE_EXCEEDED")  # the hung job is stopped at its deadline
        assert replies["waiting"].status in (200, 504)  # its deadline includes the time it spent waiting
        client.wait_until_ready(20)  # a replacement worker was started and loaded the model again
        assert client.post_image(photo).status == 200
        assert app.state.supervisor.counters["worker_restarts"] >= 1


def test_worker_errors_and_crashes_never_return_a_decision(tmp_path):
    app = _scripted_app(tmp_path)
    with LiveServer(app) as client:
        client.wait_until_ready()
        assert_error(client.post_image(jpeg_bytes() + b"#error"), 422, "INVALID_IMAGE")
        assert_error(client.post_image(jpeg_bytes() + b"#crash"), 500, "INFERENCE_FAILED")
        client.wait_until_ready(20)
        assert client.post_image(jpeg_bytes()).status == 200


# Privacy and headers (NFR-05, SDD 6.3 and 7.2)
class _Collect(logging.Handler):
    """Collects the service's log lines exactly as they are written."""

    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(logs.JsonFormatter().format(record))


def test_nfr05_no_temporary_files_remain_and_logs_hold_no_image_bytes(demo_bundle, tmp_path):
    spool_dir = tmp_path / "private-spool"
    app = create_app(Settings(bundle_dir=demo_bundle, spool_dir=spool_dir))
    collector = _Collect()
    logging.getLogger(logs.LOGGER_NAME).addHandler(collector)
    marker = b"UNIQUE-IMAGE-MARKER-7f3a"
    noise = np.random.default_rng(0).integers(0, 256, size=(1200, 1600, 3), dtype=np.uint8)
    big = (
        encode(noise, "JPEG", quality=95) + marker
    )  # larger than the 1 MB in-memory spool, so it rolls to disk
    assert len(big) > 1_100_000
    with LiveServer(app) as client:
        client.wait_until_ready()
        assert client.post_image(big, filename="my private holiday.jpg").status == 200
        assert client.post_image(jpeg_bytes()[:900] + marker, filename="secret-name.jpg").status == 422
        assert spool.count_files(spool_dir) == 0  # nothing left after a success or an error
        if spool_dir.stat().st_mode & 0o777 != 0o700:
            pytest.fail("the spool directory must be private to the service account")
    logging.getLogger(logs.LOGGER_NAME).removeHandler(collector)
    text = "\n".join(collector.lines)
    assert '"event":"assessment"' in text and '"event":"request"' in text
    assert "UNIQUE-IMAGE-MARKER" not in text and "holiday" not in text and "secret-name" not in text


def test_large_uploads_spool_into_the_private_directory_and_the_environment_is_left_alone(
    demo_bundle, tmp_path, monkeypatch
):
    import os
    import tempfile

    created: list[str | None] = []
    real = tempfile.TemporaryFile

    def recording(*args, **kwargs):  # the multipart parser rolls large uploads over to a temporary file
        created.append(kwargs.get("dir") or tempfile.gettempdir())
        return real(*args, **kwargs)

    monkeypatch.setattr(tempfile, "TemporaryFile", recording)
    environment_before = {name: os.environ.get(name) for name in ("TMPDIR", "TEMP", "TMP")}
    tempdir_before = tempfile.tempdir
    spool_dir = tmp_path / "spool"
    noise = np.random.default_rng(1).integers(0, 256, size=(1200, 1600, 3), dtype=np.uint8)
    with LiveServer(create_app(Settings(bundle_dir=demo_bundle, spool_dir=spool_dir))) as client:
        client.wait_until_ready()
        assert client.post_image(encode(noise, "JPEG", quality=95)).status == 200
        assert tempfile.tempdir == str(spool_dir.resolve())
        assert {name: os.environ.get(name) for name in ("TMPDIR", "TEMP", "TMP")} == environment_before
    assert created and set(created) == {str(spool_dir.resolve())}
    assert tempfile.tempdir == tempdir_before  # restored when the service stops


def test_worker_process_sends_all_its_temporary_files_to_the_private_directory(tmp_path, monkeypatch):
    import os
    import tempfile

    for name in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(name, os.environ.get(name, "/tmp"))  # put back after the test
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    settings = Settings(bundle_dir=tmp_path, spool_dir=tmp_path / "worker-spool")
    assert InferenceSupervisor(settings)._config["spool_dir"] == str(
        settings.spool_dir
    )  # the worker is told where it is
    spool.isolate_process(settings.spool_dir)  # what the worker does first
    resolved = str(settings.spool_dir.resolve())
    assert tempfile.gettempdir() == resolved and {os.environ[name] for name in ("TMPDIR", "TEMP", "TMP")} == {
        resolved
    }
    assert settings.spool_dir.stat().st_mode & 0o777 == 0o700


def test_orphaned_temp_files_are_removed_at_startup_and_by_the_sweeper(demo_bundle, tmp_path):
    import os

    spool_dir = tmp_path / "spool"
    spool_dir.mkdir()
    (spool_dir / "leftover.tmp").write_bytes(b"x" * 10)
    app = create_app(Settings(bundle_dir=demo_bundle, spool_dir=spool_dir))
    with LiveServer(app) as client:
        client.wait_until_ready()
        assert spool.count_files(spool_dir) == 0  # startup cleanup after an abnormal stop
    fresh, old = spool_dir / "fresh.tmp", spool_dir / "old.tmp"
    fresh.write_bytes(b"1")
    old.write_bytes(b"1")
    os.utime(old, (time.time() - 120, time.time() - 120))
    assert spool.cleanup(spool_dir, 30.0) == 1 and fresh.exists() and not old.exists()


def test_logging_refuses_binary_data():
    with pytest.raises(TypeError):
        logs.event("oops", payload=b"\xff\xd8\xff")


def test_security_headers_and_static_client(live):
    page = live.get("/")
    assert page.status == 200 and "text/html" in page.headers["content-type"]
    csp = page.headers["content-security-policy"]
    assert "default-src 'none'" in csp and "script-src 'self'" in csp and "unsafe" not in csp
    assert page.headers["x-content-type-options"] == "nosniff" and page.headers["x-frame-options"] == "DENY"
    assert "camera=(self)" in page.headers["permissions-policy"]
    assert page.headers["cache-control"] == "no-cache"
    for asset in (
        "/app.js",
        "/styles.css",
        "/favicon.svg",
        "/fonts/atkinson-hyperlegible-next-latin-wght-normal.woff2",
    ):
        assert live.get(asset).status == 200, asset


def test_openapi_document_describes_the_contract(live):
    spec = live.get("/api/v1/openapi.json").json()
    operation = spec["paths"]["/api/v1/assess"]["post"]
    assert "multipart/form-data" in operation["requestBody"]["content"]
    assert {"200", "400", "413", "415", "422", "500", "503", "504"} <= set(operation["responses"])


def test_settings_reject_unsafe_values():
    with pytest.raises(ValueError):
        Settings.from_env({"RR_SESSION_WARNING_S": "5"})  # less than the 20 seconds WCAG 2.2.1 requires
    with pytest.raises(ValueError):
        Settings.from_env({"RR_DEADLINE_S": "abc"})
    with pytest.raises(ValueError, match="RR_MAX_PIXELS"):
        Settings.from_env({"RR_MAX_PIXELS": "100000000"})  # the image library would refuse such files first
    assert Image.MAX_IMAGE_PIXELS >= 89_000_000  # the ceiling in settings.py is within Pillow's own limit
    assert Settings.from_env({"RR_MAX_PIXELS": "50000000"}).limits.max_pixels == 50_000_000
    settings = Settings.from_env(
        {"RR_MAX_PIXELS": "25000000", "RR_QUEUE_SIZE": "2", "RR_FEATURE_REPEATED_BLUR": "0"}
    )
    assert (
        settings.limits.max_pixels == 25_000_000
        and settings.queue_size == 2
        and settings.feature_repeated_blur is False
    )
