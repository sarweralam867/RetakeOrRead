"""Bounded queue and supervision of the single inference worker (SDD 7.1).

* One job runs at a time; up to ``queue_size`` (four) more may wait. A further request is
  refused at once with 503 and a short retry instruction.
* Every request has a deadline that includes its time in the queue (15 s). A waiting
  request that reaches its deadline, or whose client has gone, is removed from the queue.
* If the running job reaches its deadline, the worker process is terminated, the
  incomplete result is discarded, a replacement process is started and the verified model
  is loaded again. The request gets 504.
* If a client disconnects after its job has started, the job runs to completion and the
  result is discarded.
* Until the worker has loaded and verified the model the service is not ready and answers
  503. A bundle that fails verification keeps it unavailable.

The supervisor lives in the API process, so the service must run as one process
(``uvicorn --workers 1``). Several server processes would each start their own queue and
their own model worker.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import itertools
import multiprocessing
import time
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .. import errors
from ..errors import AssessmentError
from . import logs
from .settings import Settings
from .worker import worker_main

STARTING, READY, FAILED, STOPPED = "starting", "ready", "failed", "stopped"
QUEUED, RUNNING, ABANDONED, DONE = "queued", "running", "abandoned", "done"
MAX_START_ATTEMPTS = 5


class ClientGone(Exception):
    """The client disconnected before its result was ready."""


class Job:
    __slots__ = ("data", "deadline", "future", "id", "state")

    def __init__(self, job_id: int, data: bytes, deadline: float, future: asyncio.Future) -> None:
        self.id = job_id
        self.data: bytes | None = data
        self.deadline = deadline
        self.future = future
        self.state = QUEUED


class InferenceSupervisor:
    def __init__(
        self,
        settings: Settings,
        *,
        worker_target: Callable[[Any, dict[str, Any]], None] = worker_main,
        worker_config: dict[str, Any] | None = None,
    ) -> None:
        self.settings = settings
        self._target = worker_target
        self._config = worker_config or {
            "bundle_dir": str(settings.bundle_dir),
            "manifest_sha256": settings.bundle_manifest_sha256,
            "limits": settings.limits.to_dict(),
            "torch_threads": settings.torch_threads,
            "spool_dir": str(settings.spool_dir),
            "conditions": settings.feature_conditions,
            "conditions_model": str(settings.conditions_model) if settings.conditions_model else None,
        }
        self._context = multiprocessing.get_context("spawn")
        self._io = ThreadPoolExecutor(max_workers=2, thread_name_prefix="rr-worker-io")
        self._waiting: collections.deque[Job] = collections.deque()
        self._active: Job | None = None
        self._ids = itertools.count(1)
        self._state = STARTING
        self._info: dict[str, Any] | None = None
        self._failure: str | None = None
        self._process: Any = None
        self._connection: Any = None
        self._task: asyncio.Task | None = None
        self._wakeup: asyncio.Event | None = None
        self._stopping = False
        self._start_attempts = 0
        self.counters = {
            "completed": 0,
            "timeouts": 0,
            "worker_restarts": 0,
            "rejected_queue_full": 0,
            "abandoned": 0,
        }

    # -- public state --------------------------------------------------------------------
    @property
    def state(self) -> str:
        return self._state

    @property
    def ready(self) -> bool:
        return self._state == READY

    @property
    def info(self) -> dict[str, Any] | None:
        return self._info

    @property
    def failure(self) -> str | None:
        return self._failure

    def queue_status(self) -> dict[str, Any]:
        return {
            "waiting": len(self._waiting),
            "capacity": self.settings.queue_size,
            "busy": self._active is not None,
        }

    # -- lifecycle -----------------------------------------------------------------------
    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return  # already running: a second dispatcher would start a second worker
        self._wakeup = asyncio.Event()
        self._stopping = False
        self._task = asyncio.create_task(self._run(), name="rr-inference-supervisor")

    async def stop(self) -> None:
        self._stopping = True
        self._state = STOPPED
        if self._wakeup is not None:
            self._wakeup.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
        if self._connection is not None:
            with contextlib.suppress(Exception):
                self._connection.send(("stop",))
        await self._kill_worker(graceful_seconds=2.0)
        for job in [self._active, *self._waiting]:
            if job is not None:
                self._fail(job, errors.model_not_ready())
        self._waiting.clear()
        self._active = None
        self._io.shutdown(wait=False, cancel_futures=True)

    # -- request side --------------------------------------------------------------------
    def enqueue(self, data: bytes, deadline: float) -> Job:
        """Accept a job or refuse it immediately (503)."""
        if self._state != READY:
            raise errors.model_not_ready()
        in_system = len(self._waiting) + (1 if self._active is not None else 0)
        if in_system >= 1 + self.settings.queue_size:
            self.counters["rejected_queue_full"] += 1
            raise errors.queue_full()
        job = Job(next(self._ids), data, deadline, asyncio.get_running_loop().create_future())
        self._waiting.append(job)
        assert self._wakeup is not None
        self._wakeup.set()
        return job

    async def wait(
        self,
        job: Job,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
        poll_seconds: float = 0.2,
    ) -> dict[str, Any]:
        """Wait for a job's result. Raises ``AssessmentError`` or ``ClientGone``."""
        while True:
            timeout = poll_seconds
            if job.state == QUEUED:
                timeout = min(poll_seconds, max(0.0, job.deadline - time.monotonic()))
            done, _ = await asyncio.wait({job.future}, timeout=timeout)
            if done:
                return job.future.result()
            if job.state == QUEUED and time.monotonic() >= job.deadline:
                self.abandon(job)
                self.counters["timeouts"] += 1
                raise errors.deadline_exceeded()
            if is_disconnected is not None and await is_disconnected():
                self.abandon(job)
                raise ClientGone()

    async def assess(
        self, data: bytes, deadline: float, is_disconnected: Callable[[], Awaitable[bool]] | None = None
    ) -> dict[str, Any]:
        return await self.wait(self.enqueue(data, deadline), is_disconnected)

    def abandon(self, job: Job) -> None:
        """A waiting job leaves the queue; a running job finishes and its result is discarded."""
        if job.state == QUEUED:
            with contextlib.suppress(ValueError):
                self._waiting.remove(job)
            job.data = None
        if job.state in (QUEUED, RUNNING):
            job.state = ABANDONED
            self.counters["abandoned"] += 1
        if not job.future.done():
            job.future.cancel()

    # -- dispatcher ----------------------------------------------------------------------
    async def _run(self) -> None:
        while not self._stopping:
            if not self._worker_alive() and not await self._start_worker():
                if self._state == FAILED:
                    self._fail_all_waiting(errors.model_not_ready())
                    return
                await asyncio.sleep(min(30.0, 2.0**self._start_attempts))
                continue
            job = await self._next_job()
            if job is None:
                continue
            if not self._worker_alive():
                self._waiting.appendleft(job)  # the worker died while idle: restart it first
                self._state = STARTING
                continue
            await self._run_job(job)

    def _worker_alive(self) -> bool:
        return self._process is not None and self._process.is_alive() and self._state == READY

    async def _next_job(self) -> Job | None:
        assert self._wakeup is not None
        while not self._stopping:
            while self._waiting:
                job = self._waiting.popleft()
                if job.state != QUEUED:
                    continue
                if time.monotonic() >= job.deadline:
                    self.counters["timeouts"] += 1
                    self._fail(job, errors.deadline_exceeded())
                    continue
                return job
            self._wakeup.clear()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._wakeup.wait(), timeout=1.0)
            if self._process is None or not self._process.is_alive():
                logs.event("worker_exited_while_idle", level=30)
                self._state = STARTING
                return None
        return None

    async def _run_job(self, job: Job) -> None:
        loop = asyncio.get_running_loop()
        job.state = RUNNING
        self._active = job
        started = time.monotonic()
        try:
            data, job.data = job.data, None  # the supervisor keeps no copy once the worker has it
            try:
                await loop.run_in_executor(self._io, self._connection.send, ("job", job.id, data))
            except (BrokenPipeError, EOFError, OSError):
                self._fail(job, errors.inference_failed())
                await self._replace_worker("worker pipe closed")
                return
            finally:
                del data
            limit = min(job.deadline, started + self.settings.job_timeout_seconds) - time.monotonic()
            try:
                message = await self._receive(max(0.0, limit))
            except TimeoutError:
                self.counters["timeouts"] += 1
                self._fail(job, errors.deadline_exceeded())
                await self._replace_worker("deadline exceeded")
                return
            except (EOFError, OSError):
                self._fail(job, errors.inference_failed())
                await self._replace_worker("worker exited during a job")
                return
            if not (
                isinstance(message, tuple)
                and len(message) == 3
                and message[1] == job.id
                and message[0] in ("ok", "error")
            ):
                self._fail(job, errors.inference_failed())
                await self._replace_worker("unexpected worker message")
                return
            if message[0] == "ok":
                self._resolve(job, message[2])
            else:
                code, status, text, retry_after = message[2]
                self._fail(job, AssessmentError(code, status, text, retry_after=retry_after))
        finally:
            self._active = None

    # -- worker process ------------------------------------------------------------------
    async def _start_worker(self) -> bool:
        self._state = STARTING
        self._start_attempts += 1
        parent, child = self._context.Pipe(duplex=True)
        process = self._context.Process(
            target=self._target, args=(child, self._config), name="rr-inference-worker", daemon=True
        )
        try:
            process.start()
        except Exception as exc:
            parent.close()
            child.close()
            return self._startup_failed(f"worker could not be started ({type(exc).__name__})", fatal=False)
        child.close()
        self._process, self._connection = process, parent
        try:
            message = await self._receive(self.settings.startup_timeout_seconds)
        except TimeoutError:
            await self._kill_worker()
            return self._startup_failed("model loading timed out", fatal=False)
        except (EOFError, OSError):
            await self._kill_worker()
            return self._startup_failed("worker exited while loading the model", fatal=False)
        if isinstance(message, tuple) and len(message) == 2 and message[0] == "ready":
            self._info = message[1]
            self._failure = None
            self._start_attempts = 0
            self._state = READY
            logs.event(
                "worker_ready",
                model_version=str(self._info.get("model_version")),
                extractor=str(self._info.get("extractor")),
            )
            return True
        reason = (
            message[1] if isinstance(message, tuple) and len(message) == 2 else "unexpected worker message"
        )
        await self._kill_worker()
        return self._startup_failed(str(reason), fatal=True)

    def _startup_failed(self, reason: str, *, fatal: bool) -> bool:
        self._failure = reason
        if fatal or self._start_attempts >= MAX_START_ATTEMPTS:
            self._state = FAILED
        logs.event(
            "worker_not_ready",
            level=40,
            reason=reason,
            attempts=self._start_attempts,
            final=self._state == FAILED,
        )
        return False

    async def _replace_worker(self, reason: str) -> None:
        """Terminate the worker. The dispatcher loop then starts a replacement and reloads the model."""
        self.counters["worker_restarts"] += 1
        self._state = STARTING
        logs.event("worker_terminated", level=30, reason=reason)
        await self._kill_worker()

    async def _kill_worker(self, graceful_seconds: float = 0.0) -> None:
        process, connection = self._process, self._connection
        self._process, self._connection = None, None
        if process is not None:
            loop = asyncio.get_running_loop()
            with contextlib.suppress(Exception):
                if graceful_seconds > 0:
                    await loop.run_in_executor(None, process.join, graceful_seconds)
                if process.is_alive():
                    process.terminate()
                    await loop.run_in_executor(None, process.join, 2.0)
                if process.is_alive():
                    process.kill()
                    await loop.run_in_executor(None, process.join, 2.0)
        if connection is not None:
            with contextlib.suppress(Exception):
                connection.close()

    async def _receive(self, timeout: float) -> Any:
        connection = self._connection
        if connection is None:
            raise EOFError
        return await asyncio.get_running_loop().run_in_executor(
            self._io, _blocking_receive, connection, timeout
        )

    # -- results -------------------------------------------------------------------------
    def _resolve(self, job: Job, result: dict[str, Any]) -> None:
        if job.state == RUNNING and not job.future.done():
            job.state = DONE
            self.counters["completed"] += 1
            job.future.set_result(result)

    def _fail(self, job: Job, error: AssessmentError) -> None:
        job.data = None
        if job.state in (QUEUED, RUNNING) and not job.future.done():
            job.state = DONE
            job.future.set_exception(error)

    def _fail_all_waiting(self, error: AssessmentError) -> None:
        while self._waiting:
            self._fail(self._waiting.popleft(), error)


def _blocking_receive(connection: Any, timeout: float) -> Any:
    """Runs in a helper thread: wait for one message, or raise TimeoutError / EOFError."""
    if not connection.poll(timeout):
        raise TimeoutError
    return connection.recv()
