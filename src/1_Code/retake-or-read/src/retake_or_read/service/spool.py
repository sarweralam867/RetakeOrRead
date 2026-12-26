"""The private temporary directory for uploads (SDD 6.3, SRS NFR-05).

Uploads up to 1 MB stay in memory. Larger ones roll over to a spooled temporary file,
which this module directs to a directory that only the service account can read and
that is outside the web root. The file is closed, and thereby deleted, in the request's
``finally`` path. Two further safeguards make the 60-second limit hold even after a
crash: everything in the directory is removed at startup, and a sweeper removes any file
older than 60 seconds while the service runs.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import stat
import tempfile
import time
from pathlib import Path

from . import logs


def prepare(directory: Path) -> Path:
    """Create the spool directory, private to the service account (mode 0700 on POSIX).

    On Windows restrict it with an access-control list for the service identity.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        os.chmod(directory, stat.S_IRWXU)
        mode = stat.S_IMODE(directory.stat().st_mode)
        if mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise PermissionError(f"spool directory {directory} is accessible to other users")
    return directory.resolve()


def configure(directory: Path) -> str | None:
    """Make the private spool directory Python's temporary directory for this process.

    Must run before the first upload is parsed: the multipart parser spools large uploads
    with ``tempfile``. Returns the previous setting for ``restore``. The environment is
    left alone, so other programs started from this process are not affected.
    """
    resolved = prepare(directory)
    previous = tempfile.tempdir
    tempfile.tempdir = str(resolved)
    return previous


def restore(previous: str | None) -> None:
    """Undo ``configure`` when the service stops."""
    tempfile.tempdir = previous


def isolate_process(directory: Path) -> None:
    """For the inference worker, which is a process of its own: send every temporary file
    of that process, including those of native libraries, to the private directory."""
    resolved = str(prepare(directory))
    tempfile.tempdir = resolved
    for name in ("TMPDIR", "TEMP", "TMP"):
        os.environ[name] = resolved


def cleanup(directory: Path, max_age_seconds: float = 0.0) -> int:
    """Delete regular files in the spool that are older than ``max_age_seconds``."""
    removed = 0
    now = time.time()
    try:
        entries = list(os.scandir(directory))
    except FileNotFoundError:
        return 0
    for entry in entries:
        try:
            if (
                entry.is_file(follow_symlinks=False)
                and now - entry.stat(follow_symlinks=False).st_mtime >= max_age_seconds
            ):
                os.unlink(entry.path)
                removed += 1
        except FileNotFoundError:
            continue
        except OSError as exc:
            logs.event("spool_cleanup_failed", level=30, reason=type(exc).__name__)
    return removed


def count_files(directory: Path) -> int:
    try:
        return sum(1 for entry in os.scandir(directory) if entry.is_file(follow_symlinks=False))
    except FileNotFoundError:
        return 0


async def sweep_forever(directory: Path, max_age_seconds: float, interval_seconds: float = 15.0) -> None:
    """Background task: remove leftover temporary files before they reach the age limit."""
    margin = max(1.0, max_age_seconds - 2 * interval_seconds)
    with contextlib.suppress(asyncio.CancelledError):
        while True:
            await asyncio.sleep(interval_seconds)
            removed = await asyncio.to_thread(cleanup, directory, margin)
            if removed:
                logs.event("spool_swept", removed=removed)
