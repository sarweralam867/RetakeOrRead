"""Shared fixtures.

The API tests run the real application in a real uvicorn server on a local port and talk
to it with the standard library, so they exercise the same HTTP path as a browser and do
not depend on any test-client package.
"""

from __future__ import annotations

import http.client
import io
import json
import socket
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from retake_or_read.service.settings import Settings


# Image builders
def make_rgb(width: int = 320, height: int = 240, seed: int = 0) -> np.ndarray:
    """A structured test picture: smooth gradient, blocks and some fine detail."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    image = np.stack(
        [(x * 255 // max(width - 1, 1)), (y * 255 // max(height - 1, 1)), ((x + y) % 256)], axis=2
    ).astype(np.uint8)
    for _ in range(6):
        x0, y0 = int(rng.integers(0, max(1, width - 20))), int(rng.integers(0, max(1, height - 20)))
        image[y0 : y0 + 18, x0 : x0 + 18] = rng.integers(0, 256, size=3)
    return image


def encode(image: np.ndarray, fmt: str = "JPEG", **options) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format=fmt, **options)
    return buffer.getvalue()


def jpeg_bytes(width: int = 320, height: int = 240, seed: int = 0, quality: int = 90) -> bytes:
    return encode(make_rgb(width, height, seed), "JPEG", quality=quality)


def png_bytes(width: int = 320, height: int = 240, seed: int = 0) -> bytes:
    return encode(make_rgb(width, height, seed), "PNG")


# HTTP test client
class Reply:
    def __init__(self, status: int, headers: dict[str, str], body: bytes) -> None:
        self.status = status
        self.headers = headers
        self.body = body

    def json(self):
        return json.loads(self.body.decode("utf-8"))


def multipart(fields: dict[str, tuple[str | None, bytes, str]]) -> tuple[bytes, str]:
    """Encode ``{field: (filename or None, content, content_type)}`` as multipart/form-data."""
    boundary = uuid.uuid4().hex
    parts = []
    for name, (filename, content, content_type) in fields.items():
        disposition = f'form-data; name="{name}"' + (
            f'; filename="{filename}"' if filename is not None else ""
        )
        parts.append(
            f"--{boundary}\r\nContent-Disposition: {disposition}\r\nContent-Type: {content_type}\r\n\r\n".encode()
            + content
            + b"\r\n"
        )
    return b"".join(parts) + f"--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


class Client:
    def __init__(self, host: str, port: int) -> None:
        self.host, self.port = host, port

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> Reply:
        connection = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            return Reply(response.status, {k.lower(): v for k, v in response.getheaders()}, response.read())
        finally:
            connection.close()

    def get(self, path: str, **kwargs) -> Reply:
        return self.request("GET", path, **kwargs)

    def post_image(
        self,
        data: bytes,
        *,
        field: str = "image",
        filename: str | None = "photo.jpg",
        content_type: str = "image/jpeg",
        headers: dict[str, str] | None = None,
        path: str = "/api/v1/assess",
        timeout: float = 30.0,
    ) -> Reply:
        body, kind = multipart({field: (filename, data, content_type)})
        return self.request(
            "POST", path, body=body, headers={"Content-Type": kind, **(headers or {})}, timeout=timeout
        )

    def wait_until_ready(self, seconds: float = 60.0) -> None:
        deadline = time.monotonic() + seconds
        last = None
        while time.monotonic() < deadline:
            try:
                last = self.get("/api/v1/health")
                if last.status == 200:
                    return
            except OSError:
                pass
            time.sleep(0.1)
        raise AssertionError(
            f"service did not become ready: {last.status if last else 'no answer'} {last.body[:200] if last else ''}"
        )


# Live test server
def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LiveServer:
    """Runs an ASGI app with uvicorn in a background thread."""

    def __init__(self, app) -> None:
        import uvicorn

        self.port = free_port()
        self._server = uvicorn.Server(
            uvicorn.Config(
                app, host="127.0.0.1", port=self.port, log_level="warning", access_log=False, lifespan="on"
            )
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self) -> Client:
        self._thread.start()
        deadline = time.monotonic() + 30
        while not self._server.started:
            if time.monotonic() > deadline or not self._thread.is_alive():
                raise RuntimeError("the test server did not start")
            time.sleep(0.02)
        return Client("127.0.0.1", self.port)

    def __exit__(self, *exc_info) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=30)


# Fixtures
@pytest.fixture(scope="session")
def demo_bundle(tmp_path_factory) -> Path:
    """A small handcrafted-feature bundle trained on synthetic photos (takes a few seconds, once)."""
    from retake_or_read.research.synthetic import make_demo_bundle

    out = tmp_path_factory.mktemp("bundle") / "demo"
    make_demo_bundle(out, seed=11, n_train=320, n_val=40, long_edge=320)
    return out


@pytest.fixture()
def settings(demo_bundle, tmp_path) -> Settings:
    return Settings(bundle_dir=demo_bundle, spool_dir=tmp_path / "spool")


@pytest.fixture(scope="session")
def live(demo_bundle, tmp_path_factory):
    """One running service shared by the read-only API tests."""
    from retake_or_read.service.app import create_app

    app = create_app(Settings(bundle_dir=demo_bundle, spool_dir=tmp_path_factory.mktemp("spool")))
    with LiveServer(app) as client:
        client.wait_until_ready()
        client.app = app
        yield client
