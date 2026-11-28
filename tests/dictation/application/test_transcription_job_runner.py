from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from dictation.application.app_state import AppState
from dictation.application.segment_accumulator import SegmentAccumulator
from dictation.application.transcription_job_runner import TranscriptionJobRunner
from dictation.domain.events import (
    RecognizedEvent,
    SegmentRetryingEvent,
    SttEvent,
    TranscriptionStalledEvent,
)
from dictation.domain.models import RecordingSession, TranscriptionJob
from dictation.domain.ports import SttCapabilities, SttEnginePort
from dictation.infrastructure.messaging.sse_broadcaster import SSEBroadcaster
from tests.fakes import NoOpSessionFinalizationHook

_STALLED = TranscriptionStalledEvent(
    chunk_index=0, error_kind="network", status_code=None, message="eof"
)


def _make_job(
    session_id: str = "session-1",
    *,
    post_processing: bool = True,
    stalled: bool = False,
    timed_out: bool = False,
) -> tuple[TranscriptionJob, MagicMock]:
    stt = MagicMock(spec=SttEnginePort)
    stt.stop = AsyncMock()
    stt.resume = AsyncMock()
    stt.is_stalled = stalled
    stt.capabilities = SttCapabilities(
        streaming=not post_processing, post_processing=post_processing
    )
    session = RecordingSession(
        id=session_id, segments=[], started_at=datetime.now(tz=UTC)
    )
    job = TranscriptionJob(
        session=session,
        stt_client=stt,
        event_queue=asyncio.Queue(),
        timed_out=timed_out,
    )
    return job, stt


def _make_runner(
    *, retained: int = 4
) -> tuple[
    TranscriptionJobRunner,
    NoOpSessionFinalizationHook,
    asyncio.Queue[dict[str, Any]],
    dict[str, int],
]:
    app_state = AppState(broadcaster=SSEBroadcaster())
    accumulator = SegmentAccumulator(app_state.broadcaster)
    hook = NoOpSessionFinalizationHook()
    retained_holder = {"value": retained}
    runner = TranscriptionJobRunner(
        app_state,
        accumulator,
        hook,
        retained_sessions_fn=lambda: retained_holder["value"],
    )
    return runner, hook, app_state.broadcaster.subscribe(), retained_holder


def _messages(sub: asyncio.Queue[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    result = []
    while not sub.empty():
        msg = sub.get_nowait()
        result.append((msg["event"], json.loads(msg["data"])))
    return result


def _stall_on(stt: MagicMock, queue: asyncio.Queue[SttEvent], method: str) -> None:
    """`stop()` / `resume()` の中で止まったことにする。"""

    async def stall() -> None:
        queue.put_nowait(_STALLED)
        stt.is_stalled = True

    setattr(stt, method, AsyncMock(side_effect=stall))


def _succeed_on(
    stt: MagicMock, queue: asyncio.Queue[SttEvent], method: str, text: str
) -> None:
    async def succeed() -> None:
        queue.put_nowait(RecognizedEvent(text=text, chunk_index=0))
        stt.is_stalled = False

    setattr(stt, method, AsyncMock(side_effect=succeed))


class TestSubmit:
    async def test_finalizes_and_broadcasts_session_end(self) -> None:
        runner, hook, sub, _ = _make_runner()
        job, _stt = _make_job("s1", timed_out=True)
        job.event_queue.put_nowait(RecognizedEvent(text="ドレイン", chunk_index=0))

        await runner.submit(job)
        await runner.shutdown(timeout=1)

        ((session, _ended_at, timed_out),) = hook.calls
        assert session.full_text == "ドレイン"
        assert timed_out is True
        assert _messages(sub)[-1] == (
            "session_end",
            {"session_id": "s1", "stalled": False, "retried_manually": False},
        )

    async def test_post_processing_engine_emits_processing_events(self) -> None:
        runner, _hook, sub, _ = _make_runner()
        job, _ = _make_job(post_processing=True)

        await runner.submit(job)
        await runner.shutdown(timeout=1)

        events = [name for name, _ in _messages(sub)]
        assert events == ["processing", "processing_done", "session_end"]

    async def test_streaming_engine_does_not_emit_processing_events(self) -> None:
        runner, _hook, sub, _ = _make_runner()
        job, _ = _make_job(post_processing=False)

        await runner.submit(job)
        await runner.shutdown(timeout=1)

        assert [name for name, _ in _messages(sub)] == ["session_end"]

    async def test_submit_returns_before_stop_completes(self) -> None:
        runner, hook, _sub, _ = _make_runner()
        job, stt = _make_job()
        release = asyncio.Event()

        async def slow_stop() -> None:
            await release.wait()

        stt.stop = slow_stop

        await asyncio.wait_for(runner.submit(job), timeout=0.1)
        assert hook.calls == []

        release.set()
        await runner.shutdown(timeout=1)
        assert len(hook.calls) == 1

    async def test_events_during_stop_are_broadcast_before_it_returns(self) -> None:
        """リトライ中の通知は、送信の決着を待たずにリアルタイムに流れる。"""
        runner, _hook, sub, _ = _make_runner()
        job, stt = _make_job("s1")
        release = asyncio.Event()

        async def retrying_stop() -> None:
            job.event_queue.put_nowait(
                SegmentRetryingEvent(
                    chunk_index=0,
                    attempt=1,
                    max_retries=3,
                    wait_sec=2.0,
                    error_kind="timeout",
                    status_code=None,
                )
            )
            await release.wait()

        stt.stop = retrying_stop

        await runner.submit(job)
        await asyncio.sleep(0.05)

        events = [name for name, _ in _messages(sub)]
        assert events == ["processing", "segment_retrying"]
        release.set()
        await runner.shutdown(timeout=1)

    async def test_finalization_hook_failure_does_not_block_session_end(self) -> None:
        app_state = AppState(broadcaster=SSEBroadcaster())
        hook = MagicMock()
        hook.on_session_finalized = AsyncMock(side_effect=RuntimeError("boom"))
        runner = TranscriptionJobRunner(
            app_state,
            SegmentAccumulator(app_state.broadcaster),
            hook,
            retained_sessions_fn=lambda: 4,
        )
        sub = app_state.broadcaster.subscribe()
        job, _ = _make_job()

        await runner.submit(job)
        await runner.shutdown(timeout=1)

        assert "session_end" in [name for name, _ in _messages(sub)]

    async def test_exception_in_one_job_does_not_affect_others(self) -> None:
        runner, hook, _sub, _ = _make_runner()
        failing, failing_stt = _make_job("failing")
        failing_stt.stop = AsyncMock(side_effect=RuntimeError("boom"))
        succeeding, _ = _make_job("succeeding")

        await runner.submit(failing)
        await runner.submit(succeeding)
        await runner.shutdown(timeout=1)

        assert [session.id for session, _, _ in hook.calls] == ["succeeding"]


class TestParallel:
    async def test_second_card_completes_while_first_is_retrying(self) -> None:
        runner, hook, _sub, _ = _make_runner()
        first, first_stt = _make_job("first")
        second, _ = _make_job("second")
        first.event_queue.put_nowait(RecognizedEvent(text="1枚目", chunk_index=0))
        second.event_queue.put_nowait(RecognizedEvent(text="2枚目", chunk_index=0))
        release = asyncio.Event()

        async def slow_stop() -> None:
            await release.wait()

        first_stt.stop = slow_stop

        await runner.submit(first)
        await runner.submit(second)
        await asyncio.sleep(0.05)

        assert [session.id for session, _, _ in hook.calls] == ["second"]

        release.set()
        await runner.shutdown(timeout=1)

        texts = {session.id: session.full_text for session, _, _ in hook.calls}
        assert texts == {"first": "1枚目", "second": "2枚目"}


class TestStalled:
    async def test_stalled_card_is_not_finalized(self) -> None:
        runner, hook, sub, _ = _make_runner()
        job, stt = _make_job("s1")
        _stall_on(stt, job.event_queue, "stop")

        await runner.submit(job)
        await runner.shutdown(timeout=1)

        assert hook.calls == []
        messages = _messages(sub)
        assert (
            "transcription_stalled",
            {
                "session_id": "s1",
                "error_kind": "network",
                "status_code": None,
                "message": "eof",
            },
        ) in messages
        assert messages[-1] == ("session_end", {"session_id": "s1", "stalled": True})

    async def test_retry_success_finalizes_with_retried_manually(self) -> None:
        runner, hook, sub, _ = _make_runner()
        job, stt = _make_job("s1")
        _stall_on(stt, job.event_queue, "stop")
        await runner.submit(job)
        await runner.shutdown(timeout=1)
        retried_at = datetime.now(tz=UTC)
        _succeed_on(stt, job.event_queue, "resume", "救った")
        _messages(sub)

        assert runner.retry("s1") is True
        await runner.shutdown(timeout=1)

        stt.resume.assert_awaited_once()
        ((session, ended_at, _),) = hook.calls
        assert session.full_text == "救った"
        assert ended_at < retried_at, "ended_at は初回の停止時刻"
        messages = _messages(sub)
        assert messages[0][0] == "processing"
        assert messages[-1] == (
            "session_end",
            {"session_id": "s1", "stalled": False, "retried_manually": True},
        )
        assert runner.retry("s1") is False, "確定したジョブはもう保持しない"

    async def test_retry_that_stalls_again_can_be_retried(self) -> None:
        runner, hook, sub, _ = _make_runner()
        job, stt = _make_job("s1")
        _stall_on(stt, job.event_queue, "stop")
        _stall_on(stt, job.event_queue, "resume")
        await runner.submit(job)
        await runner.shutdown(timeout=1)

        assert runner.retry("s1") is True
        await runner.shutdown(timeout=1)

        assert hook.calls == []
        assert _messages(sub)[-1] == (
            "session_end",
            {"session_id": "s1", "stalled": True},
        )
        assert runner.retry("s1") is True
        await runner.shutdown(timeout=1)


class TestRetryRejected:
    async def test_unknown_session(self) -> None:
        runner, _hook, _sub, _ = _make_runner()

        assert runner.retry("missing") is False

    async def test_finalized_session(self) -> None:
        runner, _hook, _sub, _ = _make_runner()
        job, _ = _make_job("s1")
        await runner.submit(job)
        await runner.shutdown(timeout=1)

        assert runner.retry("s1") is False

    async def test_running_session_is_retried_only_once(self) -> None:
        """同時押し・複数ウィンドウからの重複は1回に絞る。"""
        runner, _hook, _sub, _ = _make_runner()
        job, stt = _make_job("s1")
        _stall_on(stt, job.event_queue, "stop")
        await runner.submit(job)
        await runner.shutdown(timeout=1)
        release = asyncio.Event()

        async def slow_resume() -> None:
            await release.wait()

        stt.resume = AsyncMock(side_effect=slow_resume)

        assert runner.retry("s1") is True
        assert runner.retry("s1") is False

        release.set()
        await runner.shutdown(timeout=1)
        stt.resume.assert_awaited_once()

    async def test_session_still_in_first_run(self) -> None:
        runner, _hook, _sub, _ = _make_runner()
        job, stt = _make_job("s1")
        release = asyncio.Event()

        async def slow_stop() -> None:
            await release.wait()

        stt.stop = slow_stop
        await runner.submit(job)

        assert runner.retry("s1") is False

        release.set()
        await runner.shutdown(timeout=1)


class TestRetention:
    async def test_stalled_job_outside_recent_sessions_expires(self) -> None:
        runner, _hook, sub, _ = _make_runner(retained=2)
        old, old_stt = _make_job("old")
        _stall_on(old_stt, old.event_queue, "stop")
        await runner.submit(old)
        await runner.shutdown(timeout=1)

        await runner.submit(_make_job("s2")[0])
        await runner.shutdown(timeout=1)
        assert "retry_expired" not in [name for name, _ in _messages(sub)]

        await runner.submit(_make_job("s3")[0])
        await runner.shutdown(timeout=1)

        assert ("retry_expired", {"session_id": "old"}) in _messages(sub)
        assert runner.retry("old") is False

    async def test_job_that_stalls_after_falling_out_expires_immediately(
        self,
    ) -> None:
        runner, _hook, sub, _ = _make_runner(retained=1)
        old, old_stt = _make_job("old")
        release = asyncio.Event()

        async def slow_stall() -> None:
            await release.wait()
            old.event_queue.put_nowait(_STALLED)
            old_stt.is_stalled = True

        old_stt.stop = slow_stall
        await runner.submit(old)
        await runner.submit(_make_job("new")[0])
        await asyncio.sleep(0.05)

        release.set()
        await runner.shutdown(timeout=1)

        messages = _messages(sub)
        assert ("session_end", {"session_id": "old", "stalled": True}) in messages
        assert messages[-1] == ("retry_expired", {"session_id": "old"})
        assert runner.retry("old") is False

    async def test_running_retry_is_not_expired_until_it_ends(self) -> None:
        runner, hook, sub, _ = _make_runner(retained=1)
        old, old_stt = _make_job("old")
        _stall_on(old_stt, old.event_queue, "stop")
        await runner.submit(old)
        await runner.shutdown(timeout=1)
        release = asyncio.Event()

        async def slow_success() -> None:
            await release.wait()
            old_stt.is_stalled = False

        old_stt.resume = AsyncMock(side_effect=slow_success)
        assert runner.retry("old") is True
        await runner.submit(_make_job("new")[0])
        await asyncio.sleep(0.05)
        assert "retry_expired" not in [name for name, _ in _messages(sub)]

        release.set()
        await runner.shutdown(timeout=1)

        assert {session.id for session, _, _ in hook.calls} == {"old", "new"}

    async def test_retained_count_is_read_on_each_submit(self) -> None:
        runner, _hook, sub, retained = _make_runner(retained=4)
        old, old_stt = _make_job("old")
        _stall_on(old_stt, old.event_queue, "stop")
        await runner.submit(old)
        await runner.shutdown(timeout=1)
        retained["value"] = 1

        await runner.submit(_make_job("new")[0])
        await runner.shutdown(timeout=1)

        assert ("retry_expired", {"session_id": "old"}) in _messages(sub)


class TestShutdown:
    async def test_waits_for_running_jobs(self) -> None:
        runner, hook, _sub, _ = _make_runner()
        job, stt = _make_job()
        release = asyncio.Event()

        async def delayed_stop() -> None:
            await release.wait()

        stt.stop = delayed_stop
        await runner.submit(job)

        shutdown_task = asyncio.create_task(runner.shutdown(timeout=1))
        await asyncio.sleep(0.05)
        assert not shutdown_task.done()

        release.set()
        await shutdown_task
        assert len(hook.calls) == 1

    async def test_cancels_jobs_still_running_after_timeout(self) -> None:
        runner, hook, _sub, _ = _make_runner()
        job, stt = _make_job()

        async def never_returns() -> None:
            await asyncio.sleep(10)

        stt.stop = never_returns
        await runner.submit(job)

        await asyncio.wait_for(runner.shutdown(timeout=0.05), timeout=1)

        assert hook.calls == []

    async def test_shutdown_without_jobs_returns(self) -> None:
        runner, _hook, _sub, _ = _make_runner()

        await runner.shutdown(timeout=1)
