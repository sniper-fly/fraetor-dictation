from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING

from dictation.application.chunk_queue import ChunkQueue
from dictation.application.segment_cutter import SegmentCutter
from dictation.application.transcriber import Transcriber
from dictation.domain.events import (
    RecognizedEvent,
    SegmentRetryingEvent,
    TranscriptionStalledEvent,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from dictation.domain.events import SttEvent
    from dictation.domain.models import RecordingSession, TranscriberConfig
    from dictation.domain.ports import (
        EventBroadcasterPort,
        RecognizedTextTransformPort,
        SessionFinalizationHookPort,
        SpeechActivityDetectorPort,
        SttLatencyHookPort,
    )

logger = logging.getLogger(__name__)

_PROCESSING_MESSAGE = "文字起こし中..."
_RETRY_BASE_WAIT_SEC = 2.0

type CardCallback = Callable[[Card], Awaitable[None]]


class CardState(StrEnum):
    RECORDING = "recording"
    TRANSCRIBING = "transcribing"
    STALLED = "stalled"
    DONE = "done"


class Card:
    """1回の録音。区切り係・区間キュー・文字起こし係・結果キュー・受け取り係を束ねる。

    状態は `RECORDING` → (終了) → `TRANSCRIBING` → `DONE` / `STALLED`。
    `RECORDING` / `TRANSCRIBING` は中止で `STALLED`、`STALLED` は再試行で
    `TRANSCRIBING` に戻る。ユーザーの指示 (`finish` / `cancel` / `retry`) は
    録音中か停止後かに関係なくこのカードに届く。

    文字起こし係は録音中から動き、区切り係が積んだ区間を順に送る。
    `finish()` / `cancel()` / `retry()` は受け付けの処理だけをして返り、
    `DONE` / `STALLED` への確定 (確定フック・`session_end` の配信・コールバック)
    はカード内のタスクが行う。確定を待つには `wait_settled()` を使う。

    設定 (`TranscriberConfig`) はカード作成時の写しを使い、手動再試行のときだけ
    押した時点の写しに差し替える。

    文字起こし係の結果は結果キューを経て受け取り係が配信する。受け取り係
    (変換フック・配信) が遅くても例外を投げても、送信は待たず止まらない。
    """

    def __init__(
        self,
        *,
        session: RecordingSession,
        vad: SpeechActivityDetectorPort,
        sample_rate: int,
        segment_silence_sec: float,
        config: TranscriberConfig,
        broadcaster: EventBroadcasterPort,
        finalization_hook: SessionFinalizationHookPort,
        text_transform: RecognizedTextTransformPort | None = None,
        latency_hook: SttLatencyHookPort | None = None,
        on_done: CardCallback | None = None,
        on_stalled: CardCallback | None = None,
        retry_base_wait_sec: float = _RETRY_BASE_WAIT_SEC,
    ) -> None:
        self._session = session
        self._config = config
        self._broadcaster = broadcaster
        self._finalization_hook = finalization_hook
        self._text_transform = text_transform
        self._latency_hook = latency_hook
        self._on_done = on_done
        self._on_stalled = on_stalled
        self._retry_base_wait_sec = retry_base_wait_sec

        self._chunk_queue = ChunkQueue()
        self._cutter = SegmentCutter(
            chunk_queue=self._chunk_queue,
            vad=vad,
            sample_rate=sample_rate,
            segment_silence_sec=segment_silence_sec,
        )
        self._results: asyncio.Queue[SttEvent] = asyncio.Queue()

        self._state: CardState | None = None
        self._recording_ended = asyncio.Event()
        self._ended_at: datetime | None = None
        self._timed_out = False
        self._cancel_requested = False
        # 中止の受け付け (区間の切り出し・中止の通知) が済むまで確定を待たせる。
        self._cancel_handled = asyncio.Event()
        self._processing_announced = False
        self._discarded = False
        self._transcriber_task: asyncio.Task[bool] | None = None
        self._run_task: asyncio.Task[None] | None = None

    @property
    def session(self) -> RecordingSession:
        return self._session

    @property
    def session_id(self) -> str:
        return self._session.id

    @property
    def state(self) -> CardState | None:
        """`start()` 前は `None`。"""
        return self._state

    @property
    def pending_chunk_count(self) -> int:
        """まだ送れていない区間の数。"""
        return len(self._chunk_queue)

    def feed(self, pcm: bytes) -> None:
        """マイクの PCM を区切り係に渡す (マイクのコールバックのスレッドから呼ぶ)。"""
        self._cutter.feed(pcm)

    def last_speech_time(self) -> float:
        return self._cutter.last_speech_time()

    def start(self) -> None:
        """録音を始める (`RECORDING`)。区切りの監視と文字起こし係を動かす。"""
        if self._state is not None:
            msg = "Card already started"
            raise RuntimeError(msg)
        self._state = CardState.RECORDING
        self._cutter.start()
        self._start_run(manual=False)

    async def finish(self, *, timed_out: bool = False) -> bool:
        """録音を終える (いつもの停止)。`RECORDING` のときだけ受ける。

        区切り係に残りを切らせて区間キューを閉じ、`processing` を配信する。
        文字起こし係は区間キューが空になるまでリトライ込みで送る (待たずに返る)。
        """
        if self._state is not CardState.RECORDING or self._cancel_requested:
            return False
        self._state = CardState.TRANSCRIBING
        self._timed_out = timed_out
        self._ended_at = datetime.now(tz=UTC)
        await self._cutter.cut_final()
        self._chunk_queue.close()
        await self._announce_processing()
        self._recording_ended.set()
        return True

    async def cancel(self) -> bool:
        """中止する。`RECORDING` / `TRANSCRIBING` のときだけ受ける。

        文字起こし係を止め (応答待ちの通信は見捨てて結果を捨てる)、録音中なら
        区切り係に残りを切らせて区間キューを閉じる。送れていない区間はキューに
        残り、`transcription_stalled {error_kind: "cancelled"}` を出して `STALLED`
        になる。送り終えて確定を待つだけのカードは受け付けない。
        """
        if self._cancel_requested or self._state not in (
            CardState.RECORDING,
            CardState.TRANSCRIBING,
        ):
            return False
        was_recording = self._state is CardState.RECORDING
        transcriber = self._transcriber_task
        sending = transcriber is not None and not transcriber.done()
        if not was_recording and not sending:
            return False
        self._cancel_requested = True
        if transcriber is not None and sending:
            transcriber.cancel()
            await asyncio.wait({transcriber})
        if was_recording:
            self._state = CardState.TRANSCRIBING
            self._ended_at = datetime.now(tz=UTC)
            await self._cutter.cut_final()
            self._chunk_queue.close()
            self._recording_ended.set()
        if sending:
            head = self._chunk_queue.head
            self._results.put_nowait(
                TranscriptionStalledEvent(
                    chunk_index=(
                        head.chunk_index
                        if head is not None
                        else self._cutter.next_chunk_index
                    ),
                    error_kind="cancelled",
                    status_code=None,
                    message="cancelled",
                )
            )
        self._cancel_handled.set()
        logger.info("Card cancelled: %s (recording=%s)", self.session_id, was_recording)
        return True

    async def retry(self, config: TranscriberConfig) -> bool:
        """止まったカードを `config` (押した時点の設定の写し) で先頭の区間から送り直す。

        `STALLED` のときだけ受ける (確定の処理中・破棄後・二重の再試行は拒否)。
        """
        if (
            self._state is not CardState.STALLED
            or self._discarded
            or (self._run_task is not None and not self._run_task.done())
        ):
            return False
        self._state = CardState.TRANSCRIBING
        self._config = config
        self._cancel_requested = False
        self._cancel_handled = asyncio.Event()
        await self._announce_processing()
        self._start_run(manual=True)
        return True

    async def wait_settled(self) -> None:
        """動いている送信が `DONE` / `STALLED` に確定するまで待つ。"""
        task = self._run_task
        if task is not None and not task.done():
            await asyncio.wait({task})

    def discard(self) -> None:
        """止まったカードの声を捨てる (保持係が外すとき)。以後は再試行を受けない。"""
        self._discarded = True
        self._chunk_queue.discard()

    async def close(self) -> None:
        """配信せずに動いているタスクをすべて止める (shutdown で待ちきれないとき)。"""
        for task in (self._run_task, self._transcriber_task):
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await self._cutter.cut_final()

    def _start_run(self, *, manual: bool) -> None:
        transcriber = Transcriber(
            chunk_queue=self._chunk_queue,
            config=self._config,
            results=self._results,
            latency_hook=self._latency_hook,
            retry_base_wait_sec=self._retry_base_wait_sec,
        )
        self._transcriber_task = asyncio.create_task(transcriber.run())
        self._run_task = asyncio.create_task(self._run(manual=manual))

    async def _run(self, *, manual: bool) -> None:
        """文字起こし係と受け取り係を動かし、終わったら `DONE` / `STALLED` にする。"""
        transcriber = self._transcriber_task
        if transcriber is None:  # pragma: no cover - _start_run が必ず設定する
            return
        receiver = asyncio.create_task(self._receive())
        try:
            # 送信が止まっても、録音中なら終了・中止まで確定しない。
            await asyncio.wait({transcriber})
            await self._recording_ended.wait()
            if self._cancel_requested:
                await self._cancel_handled.wait()
            drained = not transcriber.cancelled() and transcriber.result()
            await self._results.join()
        finally:
            receiver.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await receiver
        if self._processing_announced:
            self._processing_announced = False
            await self._broadcast_safely(
                "processing_done", {"session_id": self.session_id}
            )
        if drained:
            await self._settle_done(manual=manual)
        else:
            await self._settle_stalled(manual=manual)

    async def _announce_processing(self) -> None:
        self._processing_announced = True
        await self._broadcast_safely(
            "processing",
            {"session_id": self.session_id, "message": _PROCESSING_MESSAGE},
        )

    async def _settle_done(self, *, manual: bool) -> None:
        self._state = CardState.DONE
        ended_at = self._ended_at or datetime.now(tz=UTC)
        try:
            await self._finalization_hook.on_session_finalized(
                self._session, ended_at=ended_at, timed_out=self._timed_out
            )
        except Exception:
            logger.exception(
                "SessionFinalizationHookPort failed: session=%s", self.session_id
            )
        await self._broadcast_safely(
            "session_end",
            {
                "session_id": self.session_id,
                "stalled": False,
                "retried_manually": manual,
            },
        )
        logger.info("Card done: %s (manual=%s)", self.session_id, manual)
        await self._notify(self._on_done)

    async def _settle_stalled(self, *, manual: bool) -> None:
        self._state = CardState.STALLED
        await self._broadcast_safely(
            "session_end", {"session_id": self.session_id, "stalled": True}
        )
        logger.info(
            "Card stalled: %s (manual=%s, pending=%d)",
            self.session_id,
            manual,
            len(self._chunk_queue),
        )
        await self._notify(self._on_stalled)

    async def _notify(self, callback: CardCallback | None) -> None:
        if callback is None:
            return
        try:
            await callback(self)
        except Exception:
            logger.exception("Card callback failed: session=%s", self.session_id)

    async def _receive(self) -> None:
        """結果キューを1件ずつ配信する (受け取り係)。例外は受け止めて続ける。"""
        while True:
            event = await self._results.get()
            try:
                await self._handle(event)
            except Exception:
                logger.exception("Card result handling failed: %r", event)
            finally:
                self._results.task_done()

    async def _handle(self, event: SttEvent) -> None:
        if isinstance(event, RecognizedEvent):
            text = event.text
            if self._text_transform is not None:
                try:
                    text = await self._text_transform.transform(
                        self.session_id, text, event.chunk_index
                    )
                except Exception:
                    logger.exception(
                        "RecognizedTextTransformPort failed: session=%s chunk=%d",
                        self.session_id,
                        event.chunk_index,
                    )
            await self._broadcaster.broadcast(
                "recognized",
                {
                    "session_id": self.session_id,
                    "chunk_index": event.chunk_index,
                    "text": text,
                },
            )
        elif isinstance(event, SegmentRetryingEvent):
            await self._broadcaster.broadcast(
                "segment_retrying",
                {
                    "session_id": self.session_id,
                    "attempt": event.attempt,
                    "max_retries": event.max_retries,
                    "wait_sec": event.wait_sec,
                    "error_kind": event.error_kind,
                    "status_code": event.status_code,
                },
            )
        elif isinstance(event, TranscriptionStalledEvent):
            await self._broadcaster.broadcast(
                "transcription_stalled",
                {
                    "session_id": self.session_id,
                    "error_kind": event.error_kind,
                    "status_code": event.status_code,
                    "message": event.message,
                },
            )

    async def _broadcast_safely(self, event: str, data: dict[str, object]) -> None:
        try:
            await self._broadcaster.broadcast(event, data)
        except Exception:
            logger.exception("Broadcast failed: event=%s", event)
