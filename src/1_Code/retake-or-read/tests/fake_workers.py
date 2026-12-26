"""Stand-in inference workers for supervisor and API tests.

They speak the real worker protocol but take their behaviour from bytes appended to the
image after a ``#`` (JPEG decoders ignore trailing bytes), for example ``...#sleep=0.4``.
"""

from __future__ import annotations

import os
import time

RESULT = {
    "decision": "Unsure",
    "scores": {
        "blur": 0.25,
        "darkness": 0.125,
        "unrecognizability": 0.5,
        "framing": 0.25,
        "rotation": 0.0625,
        "overexposure": 0.0625,
        "obstruction": 0.125,
    },
    "issues": [],
    "advice": [
        "The photo quality is uncertain. The existing photo can be used or another photo can be captured."
    ],
}
INFO = {
    "model_version": "fake-1",
    "synthetic": True,
    "extractor": "fake",
    "long_edges": [320],
    "thresholds": {"TL": 0.25, "TU": 0.75, "TB": 0.5, "TD": 0.5, "TF": 0.5, "TR": 0.5, "TE": 0.5, "TO": 0.5},
}


def _command(data: bytes) -> str:
    return data.rsplit(b"#", 1)[-1].decode("ascii", "replace") if b"#" in data[-40:] else ""


def scripted_worker(connection, config) -> None:
    time.sleep(float(config.get("startup_delay", 0.0)))
    if config.get("fatal"):
        connection.send(("fatal", str(config["fatal"])))
        return
    connection.send(("ready", dict(INFO)))
    while True:
        try:
            message = connection.recv()
        except (EOFError, OSError):
            return
        if message[0] == "stop":
            return
        _, job_id, data = message
        command = _command(data)
        if command.startswith("sleep="):
            time.sleep(float(command.split("=", 1)[1]))
        elif command == "hang":
            time.sleep(3600)
        elif command == "crash":
            os._exit(3)
        elif command == "error":
            connection.send(
                ("error", job_id, ("INVALID_IMAGE", 422, "The selected image could not be processed.", None))
            )
            continue
        connection.send(("ok", job_id, dict(RESULT)))
