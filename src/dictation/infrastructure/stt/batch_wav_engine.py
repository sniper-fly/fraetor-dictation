"""バッチ型STTエンジンの共通基底。

バッファ・送信済みオフセット・区間の切り出しと WAV 化・送信待ちリスト・
直列送信・自動リトライ・キュー投入・応答時間の通知が共通で、SDK 呼び出し
(`_transcribe_sync`) と SDK 例外の分類 (`_classify_error`) だけがエンジン固有になる。
"""

from __future__ import annotations

import asyncio
import io
import logging
import threading
import time
import wave
from abc import abstractmethod
from collections import deque
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from dictation.domain.events import (
    RecognizedEvent,
    SegmentRetryingEvent,
    TranscriptionStalledEvent,
)
from dictation.domain.ports import SttCapabilities, SttEnginePort

if TYPE_CHECKING:
    from collections.abc import Callable

    from dictation.domain.events import SttErrorKind, SttEvent
    from dictation.domain.ports import SttLatencyHookPort
    from dictation.domain.stt_settings import SttRetryPolicy

logger = logging.getLogger(__name__)

_CAPABILITIES = SttCapabilities(streaming=False, post_processing=True)
_PCM_SAMPLE_WIDTH_BYTES = 2  # 16-bit
_PCM_CHANNELS = 1
_WAV_HEADER_BYTES = 44
_RETRY_BASE_WAIT_SEC = 2.0
_STALLED_MESSAGE_MAX_CHARS = 200
_HTTP_CLIENT_ERROR_MIN = 400
_HTTP_SERVER_ERROR_MIN = 500
_RETRYABLE_CLIENT_STATUS = frozenset({408, 429})


class _PendingChunk(BaseModel):
    """送信待ちの1区間。送信が成功するまで WAV を持ち続ける。"""

    model_config = ConfigDict(frozen=True)

    chunk_index: int
    wav: bytes
    phase: str


class BatchWavSttEngine(SttEnginePort):
    """WAV を1リクエストで送るバッチ型エンジンの共通実装。

    feed_audio で蓄積した PCM を、`flush()` のたびに1区間として切り出して
    WAV 化し、送信待ちリスト `_chunks` に積む。送信は `_drain()` タスクが
    区間番号の順に1つずつ行う (前の区間が成功するまで後ろは送らない)。
    切り出しは送信を待たないので、録音・停止は HTTP の応答に左右されない。

    送信に失敗した区間は `SttRetryPolicy` に従って自動で再送する。再送を
    打ち切ったら止まり (`is_stalled`)、その区間以降を持ち続けて `resume()`
    を待つ。区間の WAV は送信が成功した時点で手放す。

    セッション全体の生 PCM を `_buffer` に保持し続け、どこまで切り出したかを
    `_sent_offset_bytes` で覚える方式を採る。「切り出し済みの分を捨てる」形に
    しないのは、無音区切りの直前で語頭が欠けた場合に前の区間へさかのぼって
    切り出せる余地を残すため。バッファは `stop()` で必ず解放され、1セッション
    上限 (10分/16kHz/16bit/mono ≒ 19MB) を超えて増えることはない。
    """

    def __init__(
        self,
        stt_event_queue: asyncio.Queue[SttEvent],
        *,
        timeout_sec_fn: Callable[[], float],
        retry_policy_fn: Callable[[], SttRetryPolicy],
        sample_rate: int,
        latency_hook: SttLatencyHookPort | None = None,
    ) -> None:
        super().__init__(stt_event_queue)
        self._buffer = bytearray()
        self._sent_offset_bytes = 0
        # feed_audio は sounddevice のコールバックスレッドから、flush/stop は
        # イベントループから呼ばれる。バッファとオフセットの整合を守るために
        # メモリ操作だけを排他する (WAV化・HTTP送信はロックの外)。
        self._lock = threading.Lock()
        self._timeout_sec_fn = timeout_sec_fn
        self._retry_policy_fn = retry_policy_fn
        self._sample_rate = sample_rate
        self._latency_hook = latency_hook
        self._chunks: deque[_PendingChunk] = deque()
        self._next_chunk_index = 0
        self._drain_task: asyncio.Task[None] | None = None
        self._stalled = False
        self._retry_base_wait_sec = _RETRY_BASE_WAIT_SEC

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """ログと応答時間の通知に使うエンジン名。"""

    @abstractmethod
    def _transcribe_sync(self, wav_bytes: bytes) -> str:
        """WAV を送信して認識結果テキストを返す (別スレッドで呼ばれる)。"""

    def _classify_error(self, exc: BaseException) -> tuple[SttErrorKind, int | None]:
        """送信失敗の例外を (種別, HTTP ステータス) に分類する。

        基底ではタイムアウトだけを判定する。SDK 固有の例外はエンジンが
        上書きして分類し、分類できないものは `super()` に委ねる。
        """
        if isinstance(exc, TimeoutError):
            return "timeout", None
        return "other", None

    @property
    def capabilities(self) -> SttCapabilities:
        return _CAPABILITIES

    @property
    def is_stalled(self) -> bool:
        return self._stalled

    async def start(self) -> None:
        with self._lock:
            self._buffer.clear()
            self._sent_offset_bytes = 0
        self._chunks.clear()
        self._next_chunk_index = 0
        self._stalled = False
        logger.info("%s started (buffering)", self.engine_name)

    def feed_audio(self, buffer: bytes) -> None:
        with self._lock:
            self._buffer.extend(buffer)

    async def flush(
        self, *, trim_before_sample: int | None, final: bool = False
    ) -> int | None:
        wav_bytes = self._extract_pending_wav(trim_before_sample)
        if not wav_bytes:
            return None
        chunk_index = self._next_chunk_index
        self._next_chunk_index += 1
        self._chunks.append(
            _PendingChunk(
                chunk_index=chunk_index,
                wav=wav_bytes,
                phase="stop" if final else "flush",
            )
        )
        logger.info("%s cut chunk %d (final=%s)", self.engine_name, chunk_index, final)
        self._ensure_draining()
        return chunk_index

    async def stop(self) -> None:
        with self._lock:
            self._buffer.clear()
            self._sent_offset_bytes = 0
        await self._wait_drained()
        logger.info(
            "%s stopped (stalled=%s, pending=%d)",
            self.engine_name,
            self._stalled,
            len(self._chunks),
        )

    async def resume(self) -> None:
        self._stalled = False
        await self._wait_drained()
        logger.info(
            "%s resumed (stalled=%s, pending=%d)",
            self.engine_name,
            self._stalled,
            len(self._chunks),
        )

    async def _wait_drained(self) -> None:
        self._ensure_draining()
        if self._drain_task is not None:
            await self._drain_task

    def _ensure_draining(self) -> None:
        """止まっておらず、送る区間があり、送信タスクが無いときだけ起動する。"""
        if self._stalled or not self._chunks:
            return
        if self._drain_task is None or self._drain_task.done():
            self._drain_task = asyncio.create_task(self._drain())

    async def _drain(self) -> None:
        """送信待ちリストの先頭から1区間ずつ送る。止まったら抜ける。"""
        while self._chunks:
            chunk = self._chunks[0]
            text = await self._send_with_retry(chunk)
            if text is None:
                self._stalled = True
                return
            self._chunks.popleft()
            logger.info(
                "%s chunk %d %s (chars=%d)",
                self.engine_name,
                chunk.chunk_index,
                chunk.phase,
                len(text),
            )
            if text:
                self._queue.put_nowait(
                    RecognizedEvent(text=text, chunk_index=chunk.chunk_index)
                )

    async def _send_with_retry(self, chunk: _PendingChunk) -> str | None:
        """1区間を送る。成功ならテキスト (空文字列可)、打ち切ったら `None`。

        上限時間は初回送信の直前から数える。1回の送信の待ち時間は
        `min(タイムアウト, 上限の残り)` で、タイムアウトは試行ごとに読む。
        """
        policy = self._retry_policy_fn()
        deadline = time.monotonic() + policy.segment_deadline_sec
        retries = 0
        while True:
            attempt_timeout = min(self._timeout_sec_fn(), deadline - time.monotonic())
            started = time.monotonic()
            try:
                if attempt_timeout <= 0:
                    raise TimeoutError
                text = await asyncio.wait_for(
                    asyncio.to_thread(self._transcribe_sync, chunk.wav),
                    timeout=attempt_timeout,
                )
            except Exception as exc:
                self._notify_latency(
                    phase=chunk.phase,
                    duration_sec=time.monotonic() - started,
                    wav_bytes=chunk.wav,
                    succeeded=False,
                )
                error_kind, status_code = self._classify_error(exc)
                logger.warning(
                    "%s chunk %d %s failed (kind=%s, status=%s, retries=%d): %r",
                    self.engine_name,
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
                    self._queue.put_nowait(
                        TranscriptionStalledEvent(
                            chunk_index=chunk.chunk_index,
                            error_kind=error_kind,
                            status_code=status_code,
                            message=self._error_message(exc, attempt_timeout),
                        )
                    )
                    return None
                retries += 1
                self._queue.put_nowait(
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
                phase=chunk.phase,
                duration_sec=time.monotonic() - started,
                wav_bytes=chunk.wav,
                succeeded=True,
            )
            return text or ""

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
        self,
        *,
        phase: str,
        duration_sec: float,
        wav_bytes: bytes,
        succeeded: bool,
    ) -> None:
        if self._latency_hook is None:
            return
        pcm_bytes = max(len(wav_bytes) - _WAV_HEADER_BYTES, 0)
        audio_duration_sec = pcm_bytes / _PCM_SAMPLE_WIDTH_BYTES / self._sample_rate
        try:
            self._latency_hook.on_stt_completed(
                engine=self.engine_name,
                phase=phase,
                duration_sec=duration_sec,
                audio_duration_sec=audio_duration_sec,
                succeeded=succeeded,
            )
        except Exception:
            logger.exception("STT latency hook failed")

    def _extract_pending_wav(self, trim_before_sample: int | None) -> bytes:
        """未送信区間を切り出して WAV 化し、切り出し済みオフセットを進める。

        `trim_before_sample` が未送信区間の途中を指す場合はそこまでの無音を
        捨てる。既に送信済みの位置より前を指す場合 (発話が前の区間で始まって
        いた場合) は再送しないよう送信済み位置を優先する。
        """
        with self._lock:
            start = self._sent_offset_bytes
            if trim_before_sample is not None:
                start = max(start, trim_before_sample * _PCM_SAMPLE_WIDTH_BYTES)
            pending = bytes(self._buffer[start:])
            self._sent_offset_bytes = len(self._buffer)
        if not pending:
            return b""
        return self._build_wav(pending)

    def _build_wav(self, pcm_bytes: bytes) -> bytes:
        bio = io.BytesIO()
        with wave.open(bio, "wb") as wf:
            wf.setnchannels(_PCM_CHANNELS)
            wf.setsampwidth(_PCM_SAMPLE_WIDTH_BYTES)
            wf.setframerate(self._sample_rate)
            wf.writeframes(pcm_bytes)
        return bio.getvalue()
