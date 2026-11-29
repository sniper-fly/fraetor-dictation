from __future__ import annotations

import asyncio
import io
import logging
import time
import wave
from typing import TYPE_CHECKING

from dictation.domain.events import (
    RecognizedEvent,
    SegmentRetryingEvent,
    TranscriptionStalledEvent,
)

if TYPE_CHECKING:
    from dictation.application.chunk_queue import ChunkQueue
    from dictation.domain.events import SttErrorKind, SttEvent
    from dictation.domain.models import Chunk, TranscriberConfig
    from dictation.domain.ports import SttLatencyHookPort

logger = logging.getLogger(__name__)

_RETRY_BASE_WAIT_SEC = 2.0
_STALLED_MESSAGE_MAX_CHARS = 200
_HTTP_CLIENT_ERROR_MIN = 400
_HTTP_SERVER_ERROR_MIN = 500
_RETRYABLE_CLIENT_STATUS = frozenset({408, 429})


class Transcriber:
    """区間キューの先頭を1件ずつ STT クライアントで文字にする (文字起こし係)。

    前の区間が成功するまで後ろの区間は送らない。成功した区間だけを
    キューから取り除き、結果 (`RecognizedEvent` / `SegmentRetryingEvent` /
    `TranscriptionStalledEvent`) を結果キューに入れる。結果キューの受け手が
    遅くても送信は待たない。

    設定 (クライアント・タイムアウト・リトライ) は生成時に受け取った写し
    `TranscriberConfig` だけを読む。手動再試行では新しい写しで別の
    `Transcriber` を作り、同じ区間キューの先頭から送り直す。

    リトライの判定は v0.5.1 と同じ。再送しても無駄な HTTP 4xx (408/429 以外)
    はすぐ止まる。待ち時間は `2 * 2^n` 秒。1回の送信の待ち時間は
    `min(タイムアウト, 上限の残り)` で、上限は区間の初回送信の直前から数える。

    `run()` のタスクをキャンセルすると、応答待ち (`wait_for`) でもリトライ待ち
    (`sleep`) でもすぐ止まる。応答待ちだった区間はキューに残り、遅れて届いた
    応答は捨てられる (別スレッドの送信そのものは止められないが、結果は使わない)。
    """

    def __init__(
        self,
        *,
        chunk_queue: ChunkQueue,
        config: TranscriberConfig,
        results: asyncio.Queue[SttEvent],
        latency_hook: SttLatencyHookPort | None = None,
        retry_base_wait_sec: float = _RETRY_BASE_WAIT_SEC,
    ) -> None:
        self._chunk_queue = chunk_queue
        self._config = config
        self._results = results
        self._latency_hook = latency_hook
        self._retry_base_wait_sec = retry_base_wait_sec

    async def run(self) -> bool:
        """キューが閉じて空になるか、止まるまで送る。

        戻り値は、全区間を送り終えたら `True`、リトライを打ち切って止まったら
        `False` (止まった区間はキューの先頭に残る)。
        """
        engine = self._config.client.engine_name
        while True:
            chunk = await self._chunk_queue.wait_head()
            if chunk is None:
                return True
            text = await self._send_with_retry(chunk)
            if text is None:
                return False
            self._chunk_queue.remove_head(chunk)
            logger.info(
                "%s chunk %d %s (chars=%d)",
                engine,
                chunk.chunk_index,
                chunk.phase,
                len(text),
            )
            if text:
                self._results.put_nowait(
                    RecognizedEvent(text=text, chunk_index=chunk.chunk_index)
                )

    async def _send_with_retry(self, chunk: Chunk) -> str | None:
        """1区間を送る。成功ならテキスト (空文字列可)、打ち切ったら `None`。"""
        client = self._config.client
        policy = self._config.retry
        deadline = time.monotonic() + policy.segment_deadline_sec
        retries = 0
        while True:
            attempt_timeout = min(self._config.timeout_sec, deadline - time.monotonic())
            started = time.monotonic()
            try:
                if attempt_timeout <= 0:
                    raise TimeoutError
                text = await asyncio.wait_for(
                    asyncio.to_thread(client.transcribe, chunk.wav),
                    timeout=attempt_timeout,
                )
            except Exception as exc:
                self._notify_latency(
                    chunk, duration_sec=time.monotonic() - started, succeeded=False
                )
                error_kind, status_code = self._classify(exc)
                logger.warning(
                    "%s chunk %d %s failed (kind=%s, status=%s, retries=%d): %r",
                    client.engine_name,
                    chunk.chunk_index,
                    chunk.phase,
                    error_kind,
                    status_code,
                    retries,
                    exc,
                )
                wait_sec = self._retry_base_wait_sec * 2**retries
                if (
                    not self._is_retryable(error_kind, status_code)
                    or retries >= policy.max_retries
                    or time.monotonic() + wait_sec > deadline
                ):
                    self._results.put_nowait(
                        TranscriptionStalledEvent(
                            chunk_index=chunk.chunk_index,
                            error_kind=error_kind,
                            status_code=status_code,
                            message=self._error_message(exc, attempt_timeout),
                        )
                    )
                    return None
                retries += 1
                self._results.put_nowait(
                    SegmentRetryingEvent(
                        chunk_index=chunk.chunk_index,
                        attempt=retries,
                        max_retries=policy.max_retries,
                        wait_sec=wait_sec,
                        error_kind=error_kind,
                        status_code=status_code,
                    )
                )
                await asyncio.sleep(wait_sec)
                continue
            self._notify_latency(
                chunk, duration_sec=time.monotonic() - started, succeeded=True
            )
            return text or ""

    def _classify(self, exc: BaseException) -> tuple[SttErrorKind, int | None]:
        """待ち時間切れ (`wait_for` の `TimeoutError`) はクライアントに聞かずに判定。"""
        if isinstance(exc, TimeoutError):
            return "timeout", None
        return self._config.client.classify_error(exc)

    @staticmethod
    def _is_retryable(error_kind: SttErrorKind, status_code: int | None) -> bool:
        """再送しても無駄な HTTP 4xx (408/429 以外) だけを除外する。"""
        if error_kind != "http" or status_code is None:
            return True
        if status_code in _RETRYABLE_CLIENT_STATUS:
            return True
        return not _HTTP_CLIENT_ERROR_MIN <= status_code < _HTTP_SERVER_ERROR_MIN

    @staticmethod
    def _error_message(exc: BaseException, attempt_timeout: float) -> str:
        if isinstance(exc, TimeoutError):
            return f"timeout after {max(attempt_timeout, 0):g}s"
        return str(exc)[:_STALLED_MESSAGE_MAX_CHARS]

    def _notify_latency(
        self, chunk: Chunk, *, duration_sec: float, succeeded: bool
    ) -> None:
        if self._latency_hook is None:
            return
        try:
            self._latency_hook.on_stt_completed(
                engine=self._config.client.engine_name,
                phase=chunk.phase,
                duration_sec=duration_sec,
                audio_duration_sec=_wav_duration_sec(chunk.wav),
                succeeded=succeeded,
            )
        except Exception:
            logger.exception("STT latency hook failed")


def _wav_duration_sec(wav: bytes) -> float:
    with wave.open(io.BytesIO(wav), "rb") as wf:
        return wf.getnframes() / wf.getframerate()
