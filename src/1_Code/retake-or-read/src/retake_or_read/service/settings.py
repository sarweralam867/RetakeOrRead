"""Service configuration from environment variables (all prefixed ``RR_``).

Defaults are the values fixed in the SRS and SDD. They are configurable so that a
decision changed in the documents needs no code change.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from ..constants import (
    BROWSER_TIMEOUT_SECONDS,
    MAX_DECODED_PIXELS,
    MAX_FILE_BYTES,
    MIN_SIDE_PIXELS,
    QUEUE_WAITING_SLOTS,
    SERVER_DEADLINE_SECONDS,
    SESSION_INACTIVITY_SECONDS,
    SESSION_WARNING_SECONDS,
)
from ..imaging import Limits

PACKAGE_WEB_DIR = Path(__file__).resolve().parent.parent / "web"
# Pillow warns about a possible decompression bomb above this many pixels, and
# imaging.py treats that warning as a refusal. A higher limit could never take effect.
MAX_PIXELS_CEILING = 89_000_000


def _flag(value: str | None, default: bool) -> bool:
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _default_spool_dir() -> Path:
    user = os.getuid() if hasattr(os, "getuid") else "user"
    return Path(tempfile.gettempdir()) / f"retake-or-read-spool-{user}"


@dataclass(frozen=True)
class Settings:
    bundle_dir: Path = Path("artifacts/bundles/deployed")
    bundle_manifest_sha256: str | None = None  # pin of MANIFEST.json; detects tampering (SDD 7.2)
    spool_dir: Path = field(default_factory=_default_spool_dir)  # private upload spool (SDD 6.3)
    web_dir: Path = PACKAGE_WEB_DIR
    limits: Limits = field(default_factory=Limits)
    queue_size: int = QUEUE_WAITING_SLOTS  # requests that may wait while one runs (SDD 7.1)
    deadline_seconds: float = SERVER_DEADLINE_SECONDS  # includes queue wait
    job_timeout_seconds: float = (
        SERVER_DEADLINE_SECONDS  # compute time of one job; lower it to protect the queue
    )
    startup_timeout_seconds: float = 180.0
    allowed_origins: tuple[str, ...] = ()  # extra origins allowed by CORS; same origin always works
    torch_threads: int | None = None
    feature_repeated_blur: bool = True  # EXT-06 three-capture feedback in the browser
    feature_conditions: bool = True  # EXT-09 rain, dust, water, old, blurry and degraded with every result
    conditions_model: Path | None = None  # another condition model JSON (default: the packaged one)
    body_overhead_bytes: int = 64 * 1024  # multipart framing allowed on top of the file limit
    browser_timeout_seconds: float = BROWSER_TIMEOUT_SECONDS
    upload_timeout_seconds: float = 120.0
    session_inactivity_seconds: int = SESSION_INACTIVITY_SECONDS
    session_warning_seconds: int = SESSION_WARNING_SECONDS
    log_level: str = "INFO"

    @property
    def max_body_bytes(self) -> int:
        return self.limits.max_file_bytes + self.body_overhead_bytes

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        base = cls()

        def text(name: str) -> str | None:
            value = env.get(name)
            return value.strip() if value and value.strip() else None

        def number(name: str, default: float, kind=float):
            value = text(name)
            if value is None:
                return default
            try:
                return kind(value)
            except ValueError:
                raise ValueError(f"{name} must be a number, got {value!r}") from None

        limits = Limits(
            max_file_bytes=number("RR_MAX_FILE_BYTES", MAX_FILE_BYTES, int),
            min_side=number("RR_MIN_SIDE", MIN_SIDE_PIXELS, int),
            max_pixels=number("RR_MAX_PIXELS", MAX_DECODED_PIXELS, int),
        )
        deadline = number("RR_DEADLINE_S", base.deadline_seconds)
        origins = tuple(
            o.strip().rstrip("/") for o in (text("RR_ALLOWED_ORIGINS") or "").split(",") if o.strip()
        )
        if "*" in origins:
            raise ValueError(
                "RR_ALLOWED_ORIGINS must list explicit origins; a wildcard is not allowed (SDD 7.2)"
            )
        threads = text("RR_TORCH_THREADS")
        settings = cls(
            bundle_dir=Path(text("RR_BUNDLE_DIR") or base.bundle_dir),
            bundle_manifest_sha256=text("RR_BUNDLE_MANIFEST_SHA256"),
            spool_dir=Path(text("RR_SPOOL_DIR") or base.spool_dir),
            web_dir=Path(text("RR_WEB_DIR") or base.web_dir),
            limits=limits,
            queue_size=number("RR_QUEUE_SIZE", base.queue_size, int),
            deadline_seconds=deadline,
            job_timeout_seconds=min(deadline, number("RR_JOB_TIMEOUT_S", deadline)),
            startup_timeout_seconds=number("RR_STARTUP_TIMEOUT_S", base.startup_timeout_seconds),
            allowed_origins=origins,
            torch_threads=int(threads) if threads else None,
            feature_repeated_blur=_flag(env.get("RR_FEATURE_REPEATED_BLUR"), True),
            feature_conditions=_flag(env.get("RR_FEATURE_CONDITIONS"), True),
            conditions_model=Path(text("RR_CONDITIONS_MODEL")) if text("RR_CONDITIONS_MODEL") else None,
            session_inactivity_seconds=number(
                "RR_SESSION_INACTIVITY_S", base.session_inactivity_seconds, int
            ),
            session_warning_seconds=number("RR_SESSION_WARNING_S", base.session_warning_seconds, int),
            log_level=(text("RR_LOG_LEVEL") or base.log_level).upper(),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.queue_size < 0:
            raise ValueError("RR_QUEUE_SIZE cannot be negative")
        if self.deadline_seconds <= 0 or self.job_timeout_seconds <= 0:
            raise ValueError("deadlines must be positive")
        if self.limits.max_file_bytes <= 0 or self.limits.min_side <= 0 or self.limits.max_pixels <= 0:
            raise ValueError("input limits must be positive")
        if self.limits.max_pixels > MAX_PIXELS_CEILING:
            raise ValueError(
                f"RR_MAX_PIXELS cannot exceed {MAX_PIXELS_CEILING:,}: above that the image library's own "
                "safety limit refuses the file first"
            )
        if not 0 < self.session_warning_seconds < self.session_inactivity_seconds:
            raise ValueError("the session warning must come before the inactivity limit")
        if self.session_warning_seconds < 20:
            raise ValueError(
                "the session warning must give at least 20 seconds to respond (WCAG 2.2 SC 2.2.1)"
            )
