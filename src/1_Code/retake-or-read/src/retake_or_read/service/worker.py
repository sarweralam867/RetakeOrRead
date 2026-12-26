"""The inference worker: a separate process that owns the model (SDD 7.1).

It loads and verifies the bundle once, proves the model works with one warm-up image,
reports ready, and then handles one job at a time. Because it is a separate process the
supervisor can stop a calculation that exceeds its deadline by terminating it.

Messages over the pipe:

    worker -> supervisor   ("ready", info) | ("fatal", reason)
    supervisor -> worker   ("job", job_id, image_bytes) | ("stop",)
    worker -> supervisor   ("ok", job_id, result) | ("error", job_id, (code, status, message, retry_after))

Image bytes exist only in memory here and are dropped as soon as the job is answered.

With ``config["conditions"]`` the worker also loads the condition model (EXT-09); a model
that cannot be read is fatal, like a broken bundle.
"""

from __future__ import annotations

import contextlib
import signal
import sys
from pathlib import Path
from typing import Any

from .. import errors
from ..errors import AssessmentError, BundleError


def worker_main(connection: Any, config: dict[str, Any]) -> None:
    # Ctrl-C reaches the whole process group; shutdown is the supervisor's job.
    with contextlib.suppress(ValueError, OSError):
        signal.signal(signal.SIGINT, signal.SIG_IGN)

    try:
        from ..conditions import ConditionAnalyzer, ConditionModelError
        from ..imaging import Limits
        from ..pipeline import AssessmentPipeline

        if config.get("spool_dir"):
            from . import spool

            spool.isolate_process(Path(config["spool_dir"]))
        analyzer = None
        if config.get("conditions"):
            try:
                analyzer = ConditionAnalyzer.from_path(config.get("conditions_model"))
            except (ConditionModelError, OSError) as exc:
                _send(connection, ("fatal", f"condition model could not be loaded: {exc}"))
                return
        pipeline = AssessmentPipeline.from_dir(
            config["bundle_dir"],
            expected_manifest_sha256=config.get("manifest_sha256"),
            limits=Limits.from_dict(config["limits"]),
            torch_threads=config.get("torch_threads"),
            conditions=analyzer,
        )
        pipeline.warm_up()
    except BundleError as exc:
        _send(connection, ("fatal", str(exc)))
        return
    except Exception as exc:
        _send(connection, ("fatal", f"model could not be loaded ({type(exc).__name__})"))
        return

    info = pipeline.public_info()
    info["conditions"] = {
        "enabled": analyzer is not None,
        "model": (analyzer.model.provenance.get("clear_photos") if analyzer is not None else None),
    }
    if not _send(connection, ("ready", info)):
        return

    while True:
        try:
            message = connection.recv()
        except (EOFError, OSError):
            break
        if not isinstance(message, tuple) or not message or message[0] == "stop":
            break
        if message[0] != "job" or len(message) != 3:
            continue
        _, job_id, data = message
        try:
            reply: tuple = ("ok", job_id, pipeline.assess_bytes(data).to_response())
        except AssessmentError as exc:
            reply = ("error", job_id, exc.to_tuple())
        except Exception as exc:
            # Only the exception type is written; never the image or a file name.
            print(f"inference failure: {type(exc).__name__}", file=sys.stderr, flush=True)
            reply = ("error", job_id, errors.inference_failed().to_tuple())
        del data, message
        if not _send(connection, reply):
            break


def _send(connection: Any, message: tuple) -> bool:
    try:
        connection.send(message)
        return True
    except (BrokenPipeError, EOFError, OSError):
        return False
