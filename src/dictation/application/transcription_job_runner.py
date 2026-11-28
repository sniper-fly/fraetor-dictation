from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from dictation.application.app_state import AppState
    from dictation.application.segment_accumulator import SegmentAccumulator
    from dictation.domain.models import TranscriptionJob
    from dictation.domain.ports import SessionFinalizationHookPort

logger = logging.getLogger(__name__)


class TranscriptionJobRunner:
    """録音停止後の文字起こしジョブを、ジョブごとに並列に処理する。

    `RecordingSessionService.stop_session()` がジョブを `submit` するだけで
    即座に返り、ジョブごとのタスクがエンジンの `stop()` (送信待ちリストが
    空になるか止まるまで) を待つ。1枚のカードのリトライが他のカードの
    文字起こしを止めないよう、ジョブ同士は待ち合わせない。

    自動リトライを打ち切って止まったジョブは、手動再試行 (`retry`) に備えて
    エンジン (失敗した区間の音声) ごと保持する。保持するのは投入順で直近
    `retained_sessions_fn()` 件に含まれるジョブだけで、外れたものは捨てて
    `retry_expired` を配信する。
    """

    def __init__(
        self,
        app_state: AppState,
        accumulator: SegmentAccumulator,
        finalization_hook: SessionFinalizationHookPort,
        *,
        retained_sessions_fn: Callable[[], int],
    ) -> None:
        self._app_state = app_state
        self._accumulator = accumulator
        self._finalization_hook = finalization_hook
        self._retained_sessions_fn = retained_sessions_fn
        # 投入順のセッションID。直近の保持件数より古いものは捨てる
        self._order: list[str] = []
        self._stopped_at: dict[str, datetime] = {}
        self._stalled: dict[str, TranscriptionJob] = {}
        self._running: set[str] = set()
        self._tasks: set[asyncio.Task[None]] = set()

    async def submit(self, job: TranscriptionJob) -> None:
        """ジョブの処理タスクを起動して返る (文字起こしの完了は待たない)。"""
        session_id = job.session.id
        self._order.append(session_id)
        self._stopped_at[session_id] = datetime.now(tz=UTC)
        self._start(job, manual=False)
        await self._evict_expired()

    def retry(self, session_id: str) -> bool:
        """止まったジョブを止まった区間から送り直す。受け付けたら `True`。

        保持していない (止まっていない・捨てた) ジョブと、実行中のジョブは
        受け付けない (同時押しや複数ウィンドウからの重複を1回に絞る)。
        """
        job = self._stalled.get(session_id)
        if job is None or session_id in self._running:
            return False
        self._start(job, manual=True)
        return True

    def _start(self, job: TranscriptionJob, *, manual: bool) -> None:
        self._running.add(job.session.id)
        task = asyncio.create_task(self._run(job, manual=manual))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _run(self, job: TranscriptionJob, *, manual: bool) -> None:
        session_id = job.session.id
        try:
            await self._process(job, manual=manual)
        except Exception:
            logger.exception("Transcription job failed: session=%s", session_id)
        finally:
            self._running.discard(session_id)
        # 止まった後に保持件数から外れていれば、ここで捨てる
        await self._evict_expired()

    async def _process(self, job: TranscriptionJob, *, manual: bool) -> None:
        session_id = job.session.id
        broadcaster = self._app_state.broadcaster
        post_processing = job.stt_client.capabilities.post_processing
        if post_processing:
            await broadcaster.broadcast(
                "processing", {"session_id": session_id, "message": "文字起こし中..."}
            )

        # リトライ中・止まった通知を送信の決着前に流すため、キューを読み続ける
        consumer_done = asyncio.Event()
        consumer = asyncio.create_task(self._consume(job, consumer_done))
        try:
            if manual:
                await job.stt_client.resume()
            else:
                await job.stt_client.stop()
        finally:
            consumer_done.set()
            await consumer
        await self._accumulator.drain(job.session, job.event_queue)

        if post_processing:
            await broadcaster.broadcast("processing_done", {"session_id": session_id})

        if job.stt_client.is_stalled:
            self._stalled[session_id] = job
            await broadcaster.broadcast(
                "session_end", {"session_id": session_id, "stalled": True}
            )
            logger.info("Session stalled: %s (manual=%s)", session_id, manual)
            return

        self._stalled.pop(session_id, None)
        ended_at = self._stopped_at.pop(session_id, datetime.now(tz=UTC))
        try:
            await self._finalization_hook.on_session_finalized(
                job.session, ended_at=ended_at, timed_out=job.timed_out
            )
        except Exception:
            logger.exception(
                "SessionFinalizationHookPort failed: session=%s", session_id
            )

        await broadcaster.broadcast(
            "session_end",
            {"session_id": session_id, "stalled": False, "retried_manually": manual},
        )
        logger.info(
            "Session transcribed: %s (timed_out=%s, segments=%d, manual=%s)",
            session_id,
            job.timed_out,
            len(job.session.segments),
            manual,
        )

    async def _consume(self, job: TranscriptionJob, done: asyncio.Event) -> None:
        """`done` が立つまでイベントを1件ずつ処理する。

        処理中のイベントを取りこぼさないよう、キャンセルではなく `done` で
        止める (残りは呼び出し側が `drain` する)。
        """
        stopper = asyncio.ensure_future(done.wait())
        try:
            while True:
                getter = asyncio.ensure_future(job.event_queue.get())
                await asyncio.wait(
                    {getter, stopper}, return_when=asyncio.FIRST_COMPLETED
                )
                if getter.done():
                    await self._accumulator.handle_event(job.session, getter.result())
                    continue
                getter.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await getter
                return
        finally:
            stopper.cancel()

    async def _evict_expired(self) -> None:
        """直近の保持件数に含まれない、止まったジョブを捨てる。

        実行中 (手動再試行中) のジョブは、その処理の終わりに判定する。
        """
        retained_count = max(self._retained_sessions_fn(), 0)
        self._order = self._order[-retained_count:] if retained_count else []
        for session_id in list(self._stalled):
            if session_id in self._order or session_id in self._running:
                continue
            del self._stalled[session_id]
            self._stopped_at.pop(session_id, None)
            logger.info("Stalled session expired: %s", session_id)
            await self._app_state.broadcaster.broadcast(
                "retry_expired", {"session_id": session_id}
            )

    async def shutdown(self, timeout: float) -> None:
        """実行中のジョブの完了を `timeout` 秒まで待ち、残りはキャンセルする。"""
        if not self._tasks:
            return
        _, pending = await asyncio.wait(set(self._tasks), timeout=timeout)
        if pending:
            logger.warning(
                "TranscriptionJobRunner shutdown timed out with %d jobs running",
                len(pending),
            )
        for task in pending:
            task.cancel()
        for task in pending:
            with contextlib.suppress(asyncio.CancelledError):
                await task
