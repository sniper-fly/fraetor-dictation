"""`Transcriber` の直列送信・自動リトライ・キャンセル・設定の写し。

v0.5.1 の `test_batch_wav_engine_retry.py` のリトライ系テストを移したもの。
SDK を差し替えた偽クライアント (`transcribe` が台本どおりに返す/投げる) で
検証する。SDK 例外の分類は各クライアントのテストで実際の例外クラスを使って行う。
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import threading
import time
import wave
from typing import TYPE_CHECKING, Literal, cast
from unittest.mock import MagicMock

import pytest

from dictation.application.chunk_queue import ChunkQueue
from dictation.application.transcriber import Transcriber
from dictation.domain.events import (
    RecognizedEvent,
    SegmentRetryingEvent,
    TranscriptionStalledEvent,
)
from dictation.domain.models import Chunk, TranscriberConfig
from dictation.domain.ports import SttClientPort
from dictation.domain.stt_settings import SttRetryPolicy

if TYPE_CHECKING:
    from collections.abc import Callable

    from dictation.domain.events import SttErrorKind, SttEvent
    from dictation.domain.ports import SttLatencyHookPort

_SAMPLE_RATE = 16000

type _Step = str | BaseException | Callable[[], str]


class _HttpError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status


class _FakeClient(SttClientPort):
    def __init__(self, script: list[_Step], *, name: str = "fake") -> None:
        self.script = script
        self.sent: list[bytes] = []
        self._name = name

    @property
    def engine_name(self) -> str:
        return self._name

    def transcribe(self, wav: bytes) -> str:
        with wave.open(io.BytesIO(wav), "rb") as wf:
            self.sent.append(wf.readframes(wf.getnframes()))
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        if callable(step):
            return step()
        return step

    def classify_error(self, exc: BaseException) -> tuple[SttErrorKind, int | None]:
        if isinstance(exc, _HttpError):
            return "http", exc.status
        if isinstance(exc, ConnectionError):
            return "network", None
        return "other", None


def _slow(sec: float, text: str = "遅い結果") -> Callable[[], str]:
    def run() -> str:
        time.sleep(sec)
        return text

    return run


def _wav(pcm: bytes) -> bytes:
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(_SAMPLE_RATE)
        wf.writeframes(pcm)
    return bio.getvalue()


class _Harness:
    def __init__(self) -> None:
        self.queue = ChunkQueue()
        self.results: asyncio.Queue[SttEvent] = asyncio.Queue()
        self._next_index = 0

    def cut(self, pcm: bytes, *, phase: Literal["flush", "stop"] = "flush") -> None:
        self.queue.put(Chunk(chunk_index=self._next_index, wav=_wav(pcm), phase=phase))
        self._next_index += 1

    def transcriber(
        self,
        client: SttClientPort,
        *,
        timeout_sec: float = 10.0,
        policy: SttRetryPolicy | None = None,
        base_wait_sec: float = 0.0,
        latency_hook: SttLatencyHookPort | None = None,
    ) -> Transcriber:
        return Transcriber(
            chunk_queue=self.queue,
            config=TranscriberConfig(
                client=client, timeout_sec=timeout_sec, retry=policy or SttRetryPolicy()
            ),
            results=self.results,
            latency_hook=latency_hook,
            retry_base_wait_sec=base_wait_sec,
        )

    def events(self) -> list[SttEvent]:
        result: list[SttEvent] = []
        while not self.results.empty():
            result.append(self.results.get_nowait())
        return result


async def _run_closed(h: _Harness, transcriber: Transcriber) -> bool:
    h.queue.close()
    return await transcriber.run()


class TestAutoRetry:
    async def test_transient_error_then_success(self) -> None:
        h = _Harness()
        h.cut(b"\x01\x02")

        drained = await _run_closed(
            h, h.transcriber(_FakeClient([ConnectionError("SSL: EOF"), "テキスト"]))
        )

        assert drained
        assert h.events() == [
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
        assert len(h.queue) == 0

    async def test_exhausted_retries_stall_and_later_chunks_are_not_sent(
        self,
    ) -> None:
        h = _Harness()
        h.cut(b"\x0a\x0a")
        h.cut(b"\x0b\x0b")
        client = _FakeClient(
            [ConnectionError("a"), ConnectionError("b"), ConnectionError("c")]
        )

        drained = await _run_closed(
            h, h.transcriber(client, policy=SttRetryPolicy(max_retries=2))
        )

        assert not drained
        events = h.events()
        assert [type(e) for e in events] == [
            SegmentRetryingEvent,
            SegmentRetryingEvent,
            TranscriptionStalledEvent,
        ]
        assert events[-1] == TranscriptionStalledEvent(
            chunk_index=0, error_kind="network", status_code=None, message="c"
        )
        assert client.sent == [b"\x0a\x0a"] * 3
        assert len(h.queue) == 2, "止まった区間とその後ろはキューに残る"

    async def test_non_retryable_4xx_stalls_without_retry(self) -> None:
        h = _Harness()
        h.cut(b"\x01\x02")
        client = _FakeClient([_HttpError(401)])

        await _run_closed(h, h.transcriber(client))

        assert h.events() == [
            TranscriptionStalledEvent(
                chunk_index=0, error_kind="http", status_code=401, message="HTTP 401"
            )
        ]
        assert len(client.sent) == 1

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
        h = _Harness()
        h.cut(b"\x01\x02")

        await _run_closed(h, h.transcriber(_FakeClient([error, "成功"])))

        retrying, recognized = h.events()
        assert isinstance(retrying, SegmentRetryingEvent)
        assert (retrying.error_kind, retrying.status_code) == (kind, status)
        assert recognized == RecognizedEvent(text="成功", chunk_index=0)

    async def test_timeout_is_resent_and_reported_as_timeout(self) -> None:
        h = _Harness()
        h.cut(b"\x01\x02")

        await _run_closed(
            h, h.transcriber(_FakeClient([_slow(0.3), "成功"]), timeout_sec=0.05)
        )

        retrying, recognized = h.events()
        assert isinstance(retrying, SegmentRetryingEvent)
        assert retrying.error_kind == "timeout"
        assert recognized == RecognizedEvent(text="成功", chunk_index=0)

    async def test_backoff_doubles_from_base_wait(self) -> None:
        h = _Harness()
        h.cut(b"\x01\x02")
        client = _FakeClient(
            [ConnectionError(), ConnectionError(), ConnectionError(), "成功"]
        )

        await _run_closed(h, h.transcriber(client, base_wait_sec=0.01))

        waits = [e.wait_sec for e in h.events() if isinstance(e, SegmentRetryingEvent)]
        assert waits == [0.01, 0.02, 0.04]

    async def test_stalled_message_is_truncated_to_200_chars(self) -> None:
        h = _Harness()
        h.cut(b"\x01\x02")

        await _run_closed(
            h,
            h.transcriber(
                _FakeClient([RuntimeError("x" * 500)]),
                policy=SttRetryPolicy(max_retries=0),
            ),
        )

        (stalled,) = h.events()
        assert isinstance(stalled, TranscriptionStalledEvent)
        assert stalled.message == "x" * 200


class TestDeadline:
    async def test_attempt_wait_is_capped_by_remaining_deadline(self) -> None:
        """1回の待ち時間は min(タイムアウト, 上限の残り)。"""
        h = _Harness()
        h.cut(b"\x01\x02")
        transcriber = h.transcriber(
            _FakeClient([_slow(0.5)]),
            timeout_sec=10,
            policy=SttRetryPolicy(segment_deadline_sec=0.1),
        )

        started = time.monotonic()
        await _run_closed(h, transcriber)

        assert time.monotonic() - started < 0.4
        (stalled,) = h.events()
        assert isinstance(stalled, TranscriptionStalledEvent)
        assert stalled.error_kind == "timeout"

    async def test_timeout_message_uses_attempt_timeout(self) -> None:
        h = _Harness()
        h.cut(b"\x01\x02")

        await _run_closed(
            h,
            h.transcriber(
                _FakeClient([_slow(0.3)]),
                timeout_sec=0.05,
                policy=SttRetryPolicy(max_retries=0),
            ),
        )

        (stalled,) = h.events()
        assert isinstance(stalled, TranscriptionStalledEvent)
        assert stalled.message == "timeout after 0.05s"

    async def test_stalls_when_next_wait_exceeds_remaining_deadline(self) -> None:
        """回数が残っていても、次の待ち時間が上限の残りを超えるなら打ち切る。"""
        h = _Harness()
        h.cut(b"\x01\x02")
        client = _FakeClient([ConnectionError("eof")])

        await _run_closed(
            h,
            h.transcriber(
                client,
                policy=SttRetryPolicy(max_retries=3, segment_deadline_sec=0.5),
                base_wait_sec=1.0,
            ),
        )

        (stalled,) = h.events()
        assert isinstance(stalled, TranscriptionStalledEvent)
        assert len(client.sent) == 1


class TestRetryWithNewConfig:
    """止まったあと、新しい写しで作った文字起こし係が先頭の区間から送り直す。"""

    async def test_new_transcriber_sends_from_stalled_chunk_with_other_client(
        self,
    ) -> None:
        h = _Harness()
        h.cut(b"\x0a\x0a")
        h.cut(b"\x0b\x0b", phase="stop")
        slow_engine = _FakeClient([ConnectionError("eof")], name="mai")
        await _run_closed(
            h, h.transcriber(slow_engine, policy=SttRetryPolicy(max_retries=0))
        )
        h.events()

        other_engine = _FakeClient(["A", "B"], name="gemini")
        drained = await h.transcriber(other_engine).run()

        assert drained
        assert h.events() == [
            RecognizedEvent(text="A", chunk_index=0),
            RecognizedEvent(text="B", chunk_index=1),
        ]
        assert slow_engine.sent == [b"\x0a\x0a"]
        assert other_engine.sent == [b"\x0a\x0a", b"\x0b\x0b"]

    async def test_new_transcriber_resets_retry_count_and_deadline(self) -> None:
        h = _Harness()
        h.cut(b"\x01\x02")
        await _run_closed(
            h,
            h.transcriber(
                _FakeClient([_slow(0.3)]),
                policy=SttRetryPolicy(max_retries=0, segment_deadline_sec=0.1),
            ),
        )
        h.events()

        await h.transcriber(_FakeClient([ConnectionError(), "成功"])).run()

        retrying, recognized = h.events()
        assert isinstance(retrying, SegmentRetryingEvent)
        assert retrying.attempt == 1
        assert recognized == RecognizedEvent(text="成功", chunk_index=0)

    async def test_running_transcriber_keeps_its_own_config(self) -> None:
        """後から別の写しを作っても、動いている文字起こし係の値は変わらない。

        タイムアウトは送信の試行ごとに読み直さない (v0.5.1 では試行ごとに
        設定を読んでいたため、送信中のカードに途中で変えた設定が効いていた)。
        """
        h = _Harness()
        h.cut(b"\x01\x02")
        config = TranscriberConfig(
            client=_FakeClient([_slow(0.2), _slow(0.2)]),
            timeout_sec=0.05,
            retry=SttRetryPolicy(max_retries=1),
        )
        transcriber = Transcriber(
            chunk_queue=h.queue,
            config=config,
            results=h.results,
            retry_base_wait_sec=0.1,
        )
        h.queue.close()
        running = asyncio.create_task(transcriber.run())
        await asyncio.sleep(0.08)  # 1回目がタイムアウトしてリトライ待ちに入る
        replaced = config.model_copy(update={"timeout_sec": 10.0})

        assert not await running
        assert replaced.timeout_sec == 10.0
        retrying, stalled = h.events()
        assert isinstance(retrying, SegmentRetryingEvent)
        assert stalled == TranscriptionStalledEvent(
            chunk_index=0,
            error_kind="timeout",
            status_code=None,
            message="timeout after 0.05s",
        )


class TestCancel:
    async def test_cancel_while_waiting_for_response_keeps_chunk(self) -> None:
        release = threading.Event()

        def blocked() -> str:
            release.wait(timeout=5)
            return "遅い応答"

        h = _Harness()
        h.cut(b"\x01\x02")
        h.queue.close()
        running = asyncio.create_task(h.transcriber(_FakeClient([blocked])).run())
        await asyncio.sleep(0.05)  # 送信が始まるまで進める

        running.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running
        release.set()
        await asyncio.sleep(0.05)  # 遅い応答が届くまで進める

        assert running.cancelled()
        assert len(h.queue) == 1, "応答待ちだった区間はキューに残る"
        assert h.events() == [], "遅れて届いた応答は捨てられる"

    async def test_cancel_while_waiting_for_retry_stops_immediately(self) -> None:
        h = _Harness()
        h.cut(b"\x01\x02")
        h.queue.close()
        client = _FakeClient([ConnectionError(), "成功"])
        running = asyncio.create_task(h.transcriber(client, base_wait_sec=10.0).run())
        await asyncio.sleep(0.05)  # 1回目が失敗してリトライ待ちに入る

        started = time.monotonic()
        running.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running

        assert time.monotonic() - started < 0.5
        assert len(client.sent) == 1
        assert len(h.queue) == 1
        assert [type(e) for e in h.events()] == [SegmentRetryingEvent]

    async def test_cancel_while_waiting_for_next_chunk(self) -> None:
        h = _Harness()
        running = asyncio.create_task(h.transcriber(_FakeClient([])).run())
        await asyncio.sleep(0)

        running.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running

        assert running.cancelled()


class TestSerialSending:
    async def test_waits_for_next_chunk_until_queue_is_closed(self) -> None:
        release = threading.Event()

        def blocked() -> str:
            release.wait(timeout=5)
            return "A"

        h = _Harness()
        client = _FakeClient([blocked, "B"])
        running = asyncio.create_task(h.transcriber(client).run())
        h.cut(b"\x0a\x0a")
        await asyncio.sleep(0.05)  # A の送信が始まるまで進める
        h.cut(b"\x0b\x0b", phase="stop")

        assert len(client.sent) == 1, "B は A が成功するまで送らない"
        release.set()
        await asyncio.sleep(0.05)
        assert not running.done(), "閉じるまでは次の区間を待つ"
        h.queue.close()

        assert await running
        assert h.events() == [
            RecognizedEvent(text="A", chunk_index=0),
            RecognizedEvent(text="B", chunk_index=1),
        ]

    async def test_empty_text_is_not_queued(self) -> None:
        h = _Harness()
        h.cut(b"\x01\x02")
        h.cut(b"\x03\x04")

        await _run_closed(h, h.transcriber(_FakeClient(["", "後"])))

        assert h.events() == [RecognizedEvent(text="後", chunk_index=1)]
        assert len(h.queue) == 0


class TestLatencyHook:
    async def test_each_attempt_is_notified_with_chunk_phase(self) -> None:
        hook = MagicMock()
        h = _Harness()
        h.cut(b"\x01\x02" * _SAMPLE_RATE, phase="stop")  # 1秒分

        await _run_closed(
            h,
            h.transcriber(
                _FakeClient([ConnectionError(), "成功"], name="mai"), latency_hook=hook
            ),
        )

        calls = [
            c.kwargs for c in cast("MagicMock", hook.on_stt_completed).call_args_list
        ]
        assert [(c["engine"], c["phase"], c["succeeded"]) for c in calls] == [
            ("mai", "stop", False),
            ("mai", "stop", True),
        ]
        assert calls[0]["audio_duration_sec"] == pytest.approx(1.0)

    async def test_hook_exception_does_not_break_sending(self) -> None:
        hook = MagicMock()
        hook.on_stt_completed.side_effect = RuntimeError("hook")
        h = _Harness()
        h.cut(b"\x01\x02")

        await _run_closed(h, h.transcriber(_FakeClient(["成功"]), latency_hook=hook))

        assert h.events() == [RecognizedEvent(text="成功", chunk_index=0)]
