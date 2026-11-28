"""`BatchWavSttEngine` の送信待ちリスト・直列送信・自動リトライ・手動再開。

SDK を差し替えた偽エンジン (`_transcribe_sync` が台本どおりに返す/投げる) で
検証する。SDK 例外の分類は各エンジンのテストで実際の例外クラスを使って行う。
"""

from __future__ import annotations

import asyncio
import io
import threading
import time
import wave
from typing import TYPE_CHECKING, cast
from unittest.mock import MagicMock

import pytest

from dictation.domain.events import (
    RecognizedEvent,
    SegmentRetryingEvent,
    TranscriptionStalledEvent,
)
from dictation.domain.stt_settings import SttRetryPolicy
from dictation.infrastructure.stt.batch_wav_engine import BatchWavSttEngine

if TYPE_CHECKING:
    from collections.abc import Callable

    from dictation.domain.events import SttErrorKind, SttEvent
    from dictation.domain.ports import SttLatencyHookPort

_SAMPLE_RATE = 16000

# 台本の1要素: 返すテキスト / 投げる例外 / 呼ばれたら実行する関数
type _Step = str | BaseException | Callable[[], str]


class _HttpError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status


class _FakeEngine(BatchWavSttEngine):
    def __init__(
        self,
        script: list[_Step],
        *,
        timeout_sec: float = 10.0,
        policy: SttRetryPolicy | None = None,
        base_wait_sec: float = 0.0,
        latency_hook: SttLatencyHookPort | None = None,
    ) -> None:
        self.queue: asyncio.Queue[SttEvent] = asyncio.Queue()
        self.timeout_sec = timeout_sec
        self.policy = policy or SttRetryPolicy()
        super().__init__(
            self.queue,
            timeout_sec_fn=lambda: self.timeout_sec,
            retry_policy_fn=lambda: self.policy,
            sample_rate=_SAMPLE_RATE,
            latency_hook=latency_hook,
        )
        self._retry_base_wait_sec = base_wait_sec
        self.script = script
        self.sent: list[bytes] = []

    @property
    def engine_name(self) -> str:
        return "fake"

    def _transcribe_sync(self, wav_bytes: bytes) -> str:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.sent.append(wf.readframes(wf.getnframes()))
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        if callable(step):
            return step()
        return step

    def _classify_error(self, exc: BaseException) -> tuple[SttErrorKind, int | None]:
        if isinstance(exc, _HttpError):
            return "http", exc.status
        if isinstance(exc, ConnectionError):
            return "network", None
        return super()._classify_error(exc)

    def events(self) -> list[SttEvent]:
        result: list[SttEvent] = []
        while not self.queue.empty():
            result.append(self.queue.get_nowait())
        return result


def _slow(sec: float, text: str = "遅い結果") -> Callable[[], str]:
    def run() -> str:
        time.sleep(sec)
        return text

    return run


async def _cut(engine: _FakeEngine, pcm: bytes, *, final: bool = False) -> int | None:
    engine.feed_audio(pcm)
    return await engine.flush(trim_before_sample=None, final=final)


class TestAutoRetry:
    async def test_transient_error_then_success(self) -> None:
        engine = _FakeEngine([ConnectionError("SSL: UNEXPECTED_EOF"), "テキスト"])
        await engine.start()
        await _cut(engine, b"\x01\x02")

        await engine.stop()

        assert engine.events() == [
            SegmentRetryingEvent(
                chunk_index=0,
                attempt=1,
                max_retries=3,
                wait_sec=0.0,
                error_kind="network",
                status_code=None,
            ),
            RecognizedEvent(text="テキスト", chunk_index=0),
        ]
        assert not engine.is_stalled

    async def test_exhausted_retries_stall_and_later_chunks_are_not_sent(
        self,
    ) -> None:
        """区間 A が止まると、後ろの区間 B は送られない (厳密に直列)。"""
        engine = _FakeEngine(
            [ConnectionError("a"), ConnectionError("b"), ConnectionError("c")],
            policy=SttRetryPolicy(max_retries=2),
        )
        await engine.start()
        await _cut(engine, b"\x0a\x0a")
        await _cut(engine, b"\x0b\x0b")

        await engine.stop()

        events = engine.events()
        assert [type(e) for e in events] == [
            SegmentRetryingEvent,
            SegmentRetryingEvent,
            TranscriptionStalledEvent,
        ]
        assert events[-1] == TranscriptionStalledEvent(
            chunk_index=0, error_kind="network", status_code=None, message="c"
        )
        assert engine.is_stalled
        assert engine.sent == [b"\x0a\x0a"] * 3

    async def test_non_retryable_4xx_stalls_without_retry(self) -> None:
        engine = _FakeEngine([_HttpError(401)])
        await engine.start()
        await _cut(engine, b"\x01\x02")

        await engine.stop()

        assert engine.events() == [
            TranscriptionStalledEvent(
                chunk_index=0, error_kind="http", status_code=401, message="HTTP 401"
            )
        ]
        assert len(engine.sent) == 1

    @pytest.mark.parametrize(
        ("error", "kind", "status"),
        [
            (_HttpError(408), "http", 408),
            (_HttpError(429), "http", 429),
            (_HttpError(503), "http", 503),
            (ConnectionError("reset"), "network", None),
            (RuntimeError("unknown"), "other", None),
        ],
    )
    async def test_retryable_errors_are_resent(
        self, error: BaseException, kind: str, status: int | None
    ) -> None:
        engine = _FakeEngine([error, "成功"])
        await engine.start()
        await _cut(engine, b"\x01\x02")

        await engine.stop()

        retrying, recognized = engine.events()
        assert isinstance(retrying, SegmentRetryingEvent)
        assert (retrying.error_kind, retrying.status_code) == (kind, status)
        assert recognized == RecognizedEvent(text="成功", chunk_index=0)

    async def test_timeout_is_resent_and_reported_as_timeout(self) -> None:
        engine = _FakeEngine(
            [_slow(0.3), "成功"], timeout_sec=0.05, policy=SttRetryPolicy()
        )
        await engine.start()
        await _cut(engine, b"\x01\x02")

        await engine.stop()

        retrying, recognized = engine.events()
        assert isinstance(retrying, SegmentRetryingEvent)
        assert retrying.error_kind == "timeout"
        assert recognized == RecognizedEvent(text="成功", chunk_index=0)

    async def test_backoff_doubles_from_base_wait(self) -> None:
        engine = _FakeEngine(
            [ConnectionError(), ConnectionError(), ConnectionError(), "成功"],
            base_wait_sec=0.01,
        )
        await engine.start()
        await _cut(engine, b"\x01\x02")

        await engine.stop()

        waits = [
            e.wait_sec for e in engine.events() if isinstance(e, SegmentRetryingEvent)
        ]
        assert waits == [0.01, 0.02, 0.04]

    async def test_stalled_message_is_truncated_to_200_chars(self) -> None:
        engine = _FakeEngine(
            [RuntimeError("x" * 500)], policy=SttRetryPolicy(max_retries=0)
        )
        await engine.start()
        await _cut(engine, b"\x01\x02")

        await engine.stop()

        (stalled,) = engine.events()
        assert isinstance(stalled, TranscriptionStalledEvent)
        assert stalled.message == "x" * 200


class TestDeadline:
    async def test_attempt_wait_is_capped_by_remaining_deadline(self) -> None:
        """1回の待ち時間は min(タイムアウト, 上限の残り)。"""
        engine = _FakeEngine(
            [_slow(0.5)],
            timeout_sec=10,
            policy=SttRetryPolicy(segment_deadline_sec=0.1),
        )
        await engine.start()
        await _cut(engine, b"\x01\x02")

        started = time.monotonic()
        await engine.stop()

        assert time.monotonic() - started < 0.4
        (stalled,) = engine.events()
        assert isinstance(stalled, TranscriptionStalledEvent)
        assert stalled.error_kind == "timeout"

    async def test_timeout_message_uses_attempt_timeout(self) -> None:
        engine = _FakeEngine(
            [_slow(0.3)], timeout_sec=0.05, policy=SttRetryPolicy(max_retries=0)
        )
        await engine.start()
        await _cut(engine, b"\x01\x02")

        await engine.stop()

        (stalled,) = engine.events()
        assert isinstance(stalled, TranscriptionStalledEvent)
        assert stalled.message == "timeout after 0.05s"

    async def test_stalls_when_next_wait_exceeds_remaining_deadline(self) -> None:
        """回数が残っていても、次の待ち時間が上限の残りを超えるなら打ち切る。"""
        engine = _FakeEngine(
            [ConnectionError("eof")],
            policy=SttRetryPolicy(max_retries=3, segment_deadline_sec=0.5),
            base_wait_sec=1.0,
        )
        await engine.start()
        await _cut(engine, b"\x01\x02")

        await engine.stop()

        (stalled,) = engine.events()
        assert isinstance(stalled, TranscriptionStalledEvent)
        assert len(engine.sent) == 1


class TestResume:
    async def test_resume_sends_from_stalled_chunk_in_order(self) -> None:
        engine = _FakeEngine(
            [ConnectionError("eof"), "A", "B"], policy=SttRetryPolicy(max_retries=0)
        )
        await engine.start()
        await _cut(engine, b"\x0a\x0a")
        await _cut(engine, b"\x0b\x0b", final=True)
        await engine.stop()
        engine.events()

        await engine.resume()

        assert engine.events() == [
            RecognizedEvent(text="A", chunk_index=0),
            RecognizedEvent(text="B", chunk_index=1),
        ]
        assert not engine.is_stalled
        assert engine.sent == [b"\x0a\x0a", b"\x0a\x0a", b"\x0b\x0b"]

    async def test_resume_resets_retry_count(self) -> None:
        engine = _FakeEngine(
            [ConnectionError(), ConnectionError()], policy=SttRetryPolicy(max_retries=1)
        )
        await engine.start()
        await _cut(engine, b"\x01\x02")
        await engine.stop()
        engine.events()
        engine.script = [ConnectionError(), "成功"]

        await engine.resume()

        retrying, recognized = engine.events()
        assert isinstance(retrying, SegmentRetryingEvent)
        assert retrying.attempt == 1
        assert recognized == RecognizedEvent(text="成功", chunk_index=0)

    async def test_resume_resets_deadline(self) -> None:
        engine = _FakeEngine(
            [_slow(0.3)],
            timeout_sec=10,
            policy=SttRetryPolicy(max_retries=0, segment_deadline_sec=0.1),
        )
        await engine.start()
        await _cut(engine, b"\x01\x02")
        await engine.stop()
        engine.events()
        engine.script = ["成功"]

        await engine.resume()

        assert engine.events() == [RecognizedEvent(text="成功", chunk_index=0)]

    async def test_timeout_is_read_at_each_attempt(self) -> None:
        """設定のタイムアウトを直してから再開すれば、新しい値が効く。"""
        engine = _FakeEngine(
            [_slow(0.2, "1回目")],
            timeout_sec=0.05,
            policy=SttRetryPolicy(max_retries=0),
        )
        await engine.start()
        await _cut(engine, b"\x01\x02")
        await engine.stop()
        engine.events()
        engine.script = [_slow(0.2, "2回目")]
        engine.timeout_sec = 5

        await engine.resume()

        assert engine.events() == [RecognizedEvent(text="2回目", chunk_index=0)]

    async def test_stop_on_stalled_engine_does_not_send(self) -> None:
        engine = _FakeEngine([ConnectionError()], policy=SttRetryPolicy(max_retries=0))
        await engine.start()
        await _cut(engine, b"\x01\x02")
        await engine.stop()

        await engine.stop()

        assert len(engine.sent) == 1
        assert engine.is_stalled


class TestNonBlockingFlush:
    async def test_flush_returns_while_previous_chunk_is_sending(self) -> None:
        release = threading.Event()

        def blocked() -> str:
            release.wait(timeout=5)
            return "A"

        engine = _FakeEngine([blocked, "B"])
        await engine.start()

        first = await _cut(engine, b"\x0a\x0a")
        await asyncio.sleep(0.05)  # A の送信が始まるまで進める
        second = await _cut(engine, b"\x0b\x0b", final=True)

        assert (first, second) == (0, 1)
        assert len(engine.sent) == 1, "B は A が成功するまで送らない"
        release.set()
        await engine.stop()
        assert engine.events() == [
            RecognizedEvent(text="A", chunk_index=0),
            RecognizedEvent(text="B", chunk_index=1),
        ]

    async def test_flush_without_audio_returns_none(self) -> None:
        engine = _FakeEngine([])
        await engine.start()

        assert await engine.flush(trim_before_sample=None) is None

    async def test_stop_does_not_send_uncut_audio(self) -> None:
        """切り出していない音声は stop() で送らない。

        最後の区間はコーディネーターが final=True で切り出す。
        """
        engine = _FakeEngine([])
        await engine.start()
        engine.feed_audio(b"\x01\x02")

        await engine.stop()

        assert engine.sent == []

    async def test_empty_text_is_not_queued(self) -> None:
        engine = _FakeEngine(["", "後"])
        await engine.start()
        await _cut(engine, b"\x01\x02")
        await _cut(engine, b"\x03\x04")

        await engine.stop()

        assert engine.events() == [RecognizedEvent(text="後", chunk_index=1)]


class TestLatencyHook:
    async def test_each_attempt_is_notified_with_chunk_phase(self) -> None:
        hook = MagicMock()
        engine = _FakeEngine([ConnectionError(), "成功"], latency_hook=hook)
        await engine.start()
        await _cut(engine, b"\x01\x02", final=True)

        await engine.stop()

        calls = [
            c.kwargs for c in cast("MagicMock", hook.on_stt_completed).call_args_list
        ]
        assert [(c["phase"], c["succeeded"]) for c in calls] == [
            ("stop", False),
            ("stop", True),
        ]
