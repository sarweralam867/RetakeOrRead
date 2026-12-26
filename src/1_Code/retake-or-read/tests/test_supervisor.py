"""SDD 7.1: bounded queue, deadlines, client disconnects and worker replacement."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from retake_or_read.errors import AssessmentError
from retake_or_read.service.settings import Settings
from retake_or_read.service.supervisor import FAILED, READY, ClientGone, InferenceSupervisor

from .fake_workers import RESULT, scripted_worker


def make(tmp_path: Path, config: dict | None = None, **settings) -> InferenceSupervisor:
    base = Settings(bundle_dir=tmp_path, spool_dir=tmp_path / "spool", **settings)
    return InferenceSupervisor(base, worker_target=scripted_worker, worker_config=config or {})


async def settled(supervisor: InferenceSupervisor, seconds: float = 20.0) -> InferenceSupervisor:
    """Wait until the worker is ready or has failed for good."""
    deadline = time.monotonic() + seconds
    while supervisor.state not in (READY, FAILED) and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    return supervisor


async def started(supervisor: InferenceSupervisor, seconds: float = 20.0) -> InferenceSupervisor:
    await supervisor.start()
    return await settled(supervisor, seconds)


def soon(seconds: float) -> float:
    return time.monotonic() + seconds


def test_not_ready_until_the_model_is_loaded_then_jobs_complete(tmp_path):
    async def scenario():
        supervisor = make(tmp_path, {"startup_delay": 0.6})
        await supervisor.start()
        assert not supervisor.ready
        with pytest.raises(AssessmentError) as refused:
            supervisor.enqueue(b"x", soon(5))
        assert (refused.value.status, refused.value.code) == (503, "MODEL_NOT_READY")
        await settled(supervisor)
        try:
            assert supervisor.ready and supervisor.info["model_version"] == "fake-1"
            assert await supervisor.assess(b"photo", soon(5)) == RESULT
            assert supervisor.counters["completed"] == 1
        finally:
            await supervisor.stop()

    asyncio.run(scenario())


def test_starting_twice_keeps_one_dispatcher_and_one_worker(tmp_path):
    async def scenario():
        supervisor = make(tmp_path, {"startup_delay": 0.2})
        await supervisor.start()
        dispatcher = supervisor._task
        await supervisor.start()  # for example a second lifespan event
        await settled(supervisor)
        try:
            assert supervisor._task is dispatcher and supervisor.ready
            first_worker = supervisor._process.pid
            assert [await supervisor.assess(b"photo", soon(5)) for _ in range(3)] == [RESULT] * 3
            assert supervisor._process.pid == first_worker and supervisor.counters["worker_restarts"] == 0
        finally:
            await supervisor.stop()

    asyncio.run(scenario())


def test_invalid_bundle_keeps_the_worker_unavailable(tmp_path):
    async def scenario():
        supervisor = await started(
            make(tmp_path, {"fatal": "checksum mismatch for model file classifiers.npz"})
        )
        try:
            assert supervisor.state == FAILED and "checksum" in supervisor.failure
            with pytest.raises(AssessmentError) as refused:
                supervisor.enqueue(b"x", soon(5))
            assert refused.value.status == 503
        finally:
            await supervisor.stop()

    asyncio.run(scenario())


def test_one_job_runs_four_wait_and_the_sixth_is_refused(tmp_path):
    async def scenario():
        supervisor = await started(make(tmp_path))
        try:
            jobs = [supervisor.enqueue(b"photo#sleep=0.25", soon(10)) for _ in range(5)]
            await asyncio.sleep(0.1)
            status = supervisor.queue_status()
            assert status == {"waiting": 4, "capacity": 4, "busy": True}
            with pytest.raises(AssessmentError) as refused:
                supervisor.enqueue(b"photo", soon(10))
            assert (refused.value.status, refused.value.code, refused.value.retry_after is not None) == (
                503,
                "QUEUE_FULL",
                True,
            )
            results = await asyncio.gather(*(supervisor.wait(job) for job in jobs))
            assert results == [RESULT] * 5  # all five finish, in order, one at a time
            assert supervisor.counters["rejected_queue_full"] == 1
            supervisor.enqueue(b"photo", soon(5))  # capacity is free again
        finally:
            await supervisor.stop()

    asyncio.run(scenario())


def test_running_job_past_its_deadline_gets_504_and_the_worker_is_replaced(tmp_path):
    async def scenario():
        supervisor = await started(make(tmp_path))
        try:
            first_pid = supervisor._process.pid
            began = time.monotonic()
            with pytest.raises(AssessmentError) as timed_out:
                await supervisor.assess(b"photo#hang", soon(0.6))
            assert (timed_out.value.status, timed_out.value.code) == (504, "DEADLINE_EXCEEDED")
            assert 0.5 <= time.monotonic() - began < 4.0
            deadline = time.monotonic() + 20
            while not supervisor.ready and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert (
                supervisor.ready and supervisor._process.pid != first_pid
            )  # a replacement process loaded the model again
            assert supervisor.counters["worker_restarts"] == 1
            assert await supervisor.assess(b"photo", soon(5)) == RESULT
        finally:
            await supervisor.stop()

    asyncio.run(scenario())


def test_deadline_includes_queue_wait(tmp_path):
    async def scenario():
        supervisor = await started(make(tmp_path))
        try:
            slow = supervisor.enqueue(b"photo#sleep=1.0", soon(10))
            waiting = supervisor.enqueue(b"photo", soon(0.3))  # expires while still waiting
            began = time.monotonic()
            with pytest.raises(AssessmentError) as timed_out:
                await supervisor.wait(waiting)
            assert timed_out.value.status == 504 and time.monotonic() - began < 0.8
            assert (
                supervisor.queue_status()["waiting"] == 0
            )  # removed from the queue, the worker was not disturbed
            assert await supervisor.wait(slow) == RESULT
            assert supervisor.counters["worker_restarts"] == 0
        finally:
            await supervisor.stop()

    asyncio.run(scenario())


def test_job_timeout_can_be_shorter_than_the_request_deadline(tmp_path):
    async def scenario():
        supervisor = await started(make(tmp_path, job_timeout_seconds=0.4))
        try:
            began = time.monotonic()
            with pytest.raises(AssessmentError) as timed_out:
                await supervisor.assess(b"photo#hang", soon(10))
            assert timed_out.value.status == 504 and time.monotonic() - began < 4.0
        finally:
            await supervisor.stop()

    asyncio.run(scenario())


def test_client_gone_while_waiting_removes_the_job(tmp_path):
    async def scenario():
        supervisor = await started(make(tmp_path))
        try:
            slow = supervisor.enqueue(b"photo#sleep=0.6", soon(10))
            gone = False

            async def is_disconnected() -> bool:
                return gone

            waiter = asyncio.create_task(supervisor.assess(b"photo#sleep=5", soon(10), is_disconnected))
            await asyncio.sleep(0.1)
            assert supervisor.queue_status()["waiting"] == 1
            gone = True
            with pytest.raises(ClientGone):
                await waiter
            assert supervisor.queue_status()["waiting"] == 0
            assert await supervisor.wait(slow) == RESULT
            assert supervisor.counters["completed"] == 1 and supervisor.counters["abandoned"] == 1
        finally:
            await supervisor.stop()

    asyncio.run(scenario())


def test_client_gone_after_start_lets_the_job_finish_and_discards_the_result(tmp_path):
    async def scenario():
        supervisor = await started(make(tmp_path))
        try:
            gone = False

            async def is_disconnected() -> bool:
                return gone

            waiter = asyncio.create_task(supervisor.assess(b"photo#sleep=0.5", soon(10), is_disconnected))
            await asyncio.sleep(0.15)
            assert supervisor.queue_status()["busy"]
            gone = True
            with pytest.raises(ClientGone):
                await waiter
            assert supervisor.queue_status()["busy"]  # still running: it is not interrupted
            assert await supervisor.assess(b"photo", soon(5)) == RESULT  # the next job runs after it
            assert supervisor.counters["worker_restarts"] == 0 and supervisor.counters["completed"] == 1
        finally:
            await supervisor.stop()

    asyncio.run(scenario())


def test_worker_crash_fails_only_that_job_and_the_worker_is_replaced(tmp_path):
    async def scenario():
        supervisor = await started(make(tmp_path))
        try:
            with pytest.raises(AssessmentError) as crashed:
                await supervisor.assess(b"photo#crash", soon(5))
            assert (crashed.value.status, crashed.value.code) == (500, "INFERENCE_FAILED")
            deadline = time.monotonic() + 20
            while not supervisor.ready and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert await supervisor.assess(b"photo", soon(5)) == RESULT
        finally:
            await supervisor.stop()

    asyncio.run(scenario())


def test_worker_reported_error_is_passed_through_without_a_restart(tmp_path):
    async def scenario():
        supervisor = await started(make(tmp_path))
        try:
            with pytest.raises(AssessmentError) as invalid:
                await supervisor.assess(b"photo#error", soon(5))
            assert (invalid.value.status, invalid.value.code) == (422, "INVALID_IMAGE")
            assert supervisor.ready and supervisor.counters["worker_restarts"] == 0
        finally:
            await supervisor.stop()

    asyncio.run(scenario())


def test_stop_ends_the_worker_process(tmp_path):
    async def scenario():
        supervisor = await started(make(tmp_path))
        process = supervisor._process
        await supervisor.stop()
        process.join(5)
        assert not process.is_alive() and not supervisor.ready

    asyncio.run(scenario())
