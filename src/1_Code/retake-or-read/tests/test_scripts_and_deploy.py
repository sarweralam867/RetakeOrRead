"""The dataset download script and the deployment files.

The script is exercised against a local web server and zip files made here, never the
real host. The Docker and Caddy files cannot be run in a test; what is checked is that
they agree with each other and with the settings the service actually reads.
"""

from __future__ import annotations

import http.server
import importlib.util
import json
import re
import socket
import threading
import typing
import zipfile
from pathlib import Path

import pytest

from retake_or_read.service.settings import Settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "download_vizwiz", PROJECT_ROOT / "scripts" / "download_vizwiz.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()


def _labels(split: str, n: int) -> list[dict]:
    flaws = {"FRM": 1, "BLR": 5, "DRK": 0, "BRT": 3, "OBS": 0, "OTH": 0, "NON": 0, "ROT": 0}
    return [
        {"image": f"VizWiz_{split}_{i:08d}.jpg", "flaws": flaws, "unrecognizable": i % 6} for i in range(n)
    ]


def _zip(path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as bundle:
        for name, data in members.items():
            bundle.writestr(name, data)
    return path


# Extraction
def test_label_files_are_found_wherever_they_are_in_the_zip(tmp_path):
    archive = _zip(
        tmp_path / "annotations.zip",
        {
            "other_task/train.json": json.dumps(
                [{"image": "VizWiz_train_00000000.jpg", "question": "What is this?"}]
            ).encode(),
            "annotations/train.json": json.dumps(_labels("train", 7)).encode(),
            "annotations/val.json": json.dumps(_labels("val", 3)).encode(),
            "annotations/test.json": json.dumps([{"image": "VizWiz_test_00000000.jpg"}]).encode(),
        },
    )
    counts = script.extract_annotations(archive, tmp_path / "out")
    assert counts == {"train": 7, "val": 3}
    assert json.loads((tmp_path / "out" / "train.json").read_text())[0]["flaws"]["BLR"] == 5
    assert not (tmp_path / "out" / "test.json").exists()  # the unlabelled test split is not used

    with pytest.raises(SystemExit, match=r"no val\.json"):
        script.extract_annotations(
            _zip(tmp_path / "bad.zip", {"train.json": json.dumps(_labels("train", 2)).encode()}),
            tmp_path / "out2",
        )


def test_photos_are_extracted_flat_and_nothing_can_leave_the_folder(tmp_path):
    archive = _zip(
        tmp_path / "train.zip",
        {
            "train/VizWiz_train_00000001.jpg": b"one",
            "../../outside/VizWiz_train_00000002.jpg": b"two",  # a hostile path: only its base name is used
            "train/notes.txt": b"ignored",
            "train/VizWiz_val_00000001.jpg": b"other split, ignored",
            "train/VizWiz_train_1.jpg": b"wrong name, ignored",
        },
    )
    out = tmp_path / "data" / "train"
    assert script.extract_images(archive, out, "train") == 2
    assert sorted(p.name for p in out.iterdir()) == ["VizWiz_train_00000001.jpg", "VizWiz_train_00000002.jpg"]
    assert not (tmp_path / "outside").exists() and not (tmp_path.parent / "outside").exists()
    assert script.extract_images(archive, out, "train") == 2  # running again rewrites nothing
    assert (out / "VizWiz_train_00000002.jpg").read_bytes() == b"two"


def test_verify_compares_files_with_labels_and_with_the_documented_counts(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(script, "EXPECTED_IMAGES", {"train": 3, "val": 2})
    (tmp_path / "annotations").mkdir()
    for split, n in (("train", 3), ("val", 2)):
        (tmp_path / "annotations" / f"{split}.json").write_text(json.dumps(_labels(split, n)))
        (tmp_path / split).mkdir()
        for i in range(n):
            (tmp_path / split / f"VizWiz_{split}_{i:08d}.jpg").write_bytes(b"x")
    assert script.verify(tmp_path) is True
    (tmp_path / "val" / "VizWiz_val_00000001.jpg").unlink()
    assert script.verify(tmp_path) is False
    assert "1 labelled photos have no file" in capsys.readouterr().out


def test_the_script_checks_against_the_counts_in_the_srs():
    assert _load_script().EXPECTED_IMAGES == {"train": 23_431, "val": 7_750}


# Download with resume
class _FlakyServer(http.server.BaseHTTPRequestHandler):
    payload = b""
    drops_left = 0
    ranges: typing.ClassVar[list[str | None]] = []
    honour_range = True

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()

    def do_GET(self):
        cls = type(self)
        requested = self.headers.get("Range")
        cls.ranges.append(requested)
        start = int(requested.split("=")[1].rstrip("-")) if requested and cls.honour_range else 0
        body = cls.payload[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if cls.drops_left > 0:
            cls.drops_left -= 1
            self.wfile.write(body[: len(body) // 2])
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)  # the connection is lost half way
            return
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture()
def flaky(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    _FlakyServer.payload = bytes(range(256)) * 12_000  # about 3 MB, several read blocks
    _FlakyServer.ranges = []
    _FlakyServer.drops_left = 0
    _FlakyServer.honour_range = True
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FlakyServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/train.zip"
    server.shutdown()
    server.server_close()


def test_download_resumes_after_lost_connections(flaky, tmp_path):
    _FlakyServer.drops_left = 2
    target = script.download(flaky, tmp_path / "zips" / "train.zip", retry_wait=0.01)
    assert target.read_bytes() == _FlakyServer.payload and not (tmp_path / "zips" / "train.zip.part").exists()
    assert _FlakyServer.ranges[0] is None and all(
        r and r.startswith("bytes=") for r in _FlakyServer.ranges[1:]
    )
    assert len(_FlakyServer.ranges) == 3  # one start and two resumes
    before = list(_FlakyServer.ranges)
    script.download(flaky, target)  # a complete file is not fetched again
    assert _FlakyServer.ranges == before


def test_download_starts_again_when_the_server_ignores_the_range(flaky, tmp_path):
    _FlakyServer.drops_left, _FlakyServer.honour_range = 1, False
    target = script.download(flaky, tmp_path / "val.zip", retry_wait=0.01)
    assert target.read_bytes() == _FlakyServer.payload  # not the half file followed by the whole file


def test_download_gives_up_with_instructions_when_the_host_cannot_be_reached(tmp_path, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]  # nothing listens here once the socket is closed
    with pytest.raises(SystemExit, match="Download it another way and put it at"):
        script.download(
            f"http://127.0.0.1:{port}/train.zip",
            tmp_path / "train.zip",
            retries=2,
            retry_wait=0.01,
            timeout=2,
        )


def test_only_the_documented_sources_are_used():
    assert script.SOURCES == {
        "annotations": "https://vizwiz.cs.colorado.edu/VizWiz_final/image_quality/annotations.zip",
        "train": "https://vizwiz.cs.colorado.edu/VizWiz_final/images/train.zip",
        "val": "https://vizwiz.cs.colorado.edu/VizWiz_final/images/val.zip",
    }


# Deployment files
def _env_file(path: Path) -> tuple[dict[str, str], set[str]]:
    """Values set in an env file, and every variable it names (commented-out ones too)."""
    values, named = {}, set()
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"\s*(#\s*)?([A-Z][A-Z0-9_]*)=(.*)", line)
        if match:
            named.add(match.group(2))
            if not match.group(1):
                values[match.group(2)] = match.group(3)
    return values, named


def test_example_settings_file_gives_exactly_the_documented_defaults():
    values, named = _env_file(PROJECT_ROOT / ".env.example")
    for name, value in values.items():
        assert "#" not in value, (
            f"{name}: a comment after a value is read as part of the value by Docker Compose"
        )
    settings = Settings.from_env(values)
    default = Settings()
    for field in (
        "limits",
        "queue_size",
        "deadline_seconds",
        "job_timeout_seconds",
        "allowed_origins",
        "feature_repeated_blur",
        "session_inactivity_seconds",
        "session_warning_seconds",
        "bundle_manifest_sha256",
        "torch_threads",
    ):
        assert getattr(settings, field) == getattr(default, field), field

    read_by_the_service = set(
        re.findall(
            r'"(RR_[A-Z0-9_]+)"', (PROJECT_ROOT / "src/retake_or_read/service/settings.py").read_text()
        )
    )
    compose_only = {"RR_DOMAIN", "RR_BUNDLE_HOST_DIR", "RR_WITH_DEEP"}
    assert named - compose_only <= read_by_the_service, sorted(named - compose_only - read_by_the_service)
    assert read_by_the_service - named <= {"RR_WEB_DIR"}  # every setting is documented in the example


def test_compose_file_keeps_the_bundle_read_only_and_uploads_off_the_disk():
    yaml = pytest.importorskip("yaml")
    compose = yaml.safe_load((PROJECT_ROOT / "deploy/docker-compose.yml").read_text())
    app, proxy = compose["services"]["app"], compose["services"]["proxy"]
    assert any(
        str(volume).endswith(":/bundle:ro") for volume in app["volumes"]
    )  # SDD 7.2: read-only model files
    assert any(
        str(mount).startswith("/run/rr-spool:") and "mode=0700" in str(mount) for mount in app["tmpfs"]
    )  # NFR-05
    assert (
        app["read_only"] is True and app["cap_drop"] == ["ALL"] and "ports" not in app
    )  # reachable only through the proxy
    assert set(proxy["ports"]) == {"80:80", "443:443"}

    read_by_the_service = set(
        re.findall(
            r'"(RR_[A-Z0-9_]+)"', (PROJECT_ROOT / "src/retake_or_read/service/settings.py").read_text()
        )
    )
    assert set(app["environment"]) <= read_by_the_service

    dockerfile = (PROJECT_ROOT / "deploy/Dockerfile").read_text()
    assert (
        "USER rr" in dockerfile
        and "RR_SPOOL_DIR=/run/rr-spool" in dockerfile
        and "RR_BUNDLE_DIR=/bundle" in dockerfile
    )
    assert '"--port", "8000"' in dockerfile and "/api/v1/health" in dockerfile
    assert "--workers" not in dockerfile  # one process owns the queue and the worker

    caddyfile = (PROJECT_ROOT / "deploy/Caddyfile").read_text()
    assert (
        "reverse_proxy app:8000" in caddyfile
        and "Strict-Transport-Security" in caddyfile
        and "request_body" in caddyfile
    )


def test_wheel_would_contain_the_browser_client():
    """The page, script, styles, icon and font, and the condition model, are declared as package data."""
    pyproject = (PROJECT_ROOT / "pyproject.toml").read_text()
    assert 'retake_or_read = ["web/*", "web/fonts/*", "conditions_model.json"]' in pyproject
    assert (PROJECT_ROOT / "src/retake_or_read/conditions_model.json").is_file()
    web = PROJECT_ROOT / "src/retake_or_read/web"
    assert {p.name for p in web.iterdir() if p.is_file()} == {
        "index.html",
        "app.js",
        "styles.css",
        "favicon.svg",
    }
    assert {p.name for p in (web / "fonts").iterdir()} == {
        "atkinson-hyperlegible-next-latin-wght-normal.woff2",
        "OFL.txt",
    }
