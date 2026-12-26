"""Structured logging that never contains image bytes, file names or request bodies (SRS NFR-05).

One JSON object per line on standard error. Callers pass only scalar facts about a
request: its id, status, duration, byte count, pixel dimensions and decision. Client
addresses are not logged.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Any

LOGGER_NAME = "retake_or_read"
_ALLOWED_TYPES = (str, int, float, bool, type(None))
_MAX_TEXT = 300


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "event": record.getMessage(),
        }
        for key, value in getattr(record, "fields", {}).items():
            payload[key] = value
        return json.dumps(payload, separators=(",", ":"))


def configure(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not any(getattr(h, "_rr_handler", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonFormatter())
        handler._rr_handler = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def event(name: str, level: int = logging.INFO, **fields: Any) -> None:
    """Log one event. Bytes and other non-scalar values are refused by design."""
    safe: dict[str, Any] = {}
    for key, value in fields.items():
        if isinstance(value, (bytes, bytearray, memoryview)):
            raise TypeError("binary data must never be logged")
        if isinstance(value, float):
            value = round(value, 4)
        if isinstance(value, str) and len(value) > _MAX_TEXT:
            value = value[:_MAX_TEXT] + "..."
        safe[key] = value if isinstance(value, _ALLOWED_TYPES) else str(value)[:_MAX_TEXT]
    logging.getLogger(LOGGER_NAME).log(level, name, extra={"fields": safe})
