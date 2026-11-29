"""`Card` の終了・中止・再試行と、結果の受け取り係。"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest

from dictation.application.card import CardState
from dictation.domain.ports import RecognizedTextTransformPort
from tests.dictation.application.card_fakes import (
    CardKit,
    FakeClient,
    blocked_until,
    config,
)

if TYPE_CHECKING:
    from dictation.application.card import Card

_SETTLE_TIMEOUT_SEC = 2.0


async def _settled(kit: CardKit) -> None:
    await asyncio.wait_for(kit.card.wait_settled(), timeout=_SETTLE_TIMEOUT_SEC)


async def _until(predicate: object, *, timeout: float = 1.0) -> None:
    assert callable(predicate)
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "条件を満たさないまま時間切れ"
        await asyncio.sleep(0.005)


class _Callbacks:
    def __init__(self) -> None:
        self.done: list[str] = []
        self.stalled: list[str] = []

    async def on_done(self, card: Card) -> None:
        self.done.append(card.session_id)

    async def on_stalled(self, card: Card) -> None:
        self.stalled.append(card.session_id)


class TestFinish:
    async def test_sends_all_chunks_and_becomes_done(self) -> None:
        callbacks = _Callbacks()
        client = FakeClient(["A", "B"])
        kit = CardKit(client, on_done=callbacks.on_done)
        kit.card.start()
        await kit.speak_and_cut(b"\x0a\x0a")
        await _until(lambda: kit.broadcaster.of("recognized"))
        kit.speak(b"\x0b\x0b")

        assert await kit.card.finish(timed_out=True)
        await _settled(kit)

        assert kit.card.state is CardState.DONE
        assert client.sent == [b"\x0a\x0a", b"\x0b\x0b"]
        assert kit.broadcaster.names() == [
            "recognized",
            "processing",
            "recognized",
            "processing_done",
            "session_end",
        ]
        assert kit.broadcaster.of("recognized") == [
            {"session_id": "s1", "chunk_index": 0, "text": "A"},
            {"session_id": "s1", "chunk_index": 1, "text": "B"},
        ]
        assert kit.broadcaster.of("session_end") == [
            {"session_id": "s1", "stalled": False, "retried_manually": False}
        ]
        ((session, _ended_at, timed_out),) = kit.hook.calls
        assert session.id == "s1"
        assert timed_out is True
        assert callbacks.done == ["s1"]

    async def test_chunks_are_sent_while_recording(self) -> None:
        client = FakeClient(["A"])
        kit = CardKit(client)
        kit.card.start()

        await kit.speak_and_cut(b"\x0a\x0a")
        await _until(lambda: kit.broadcaster.of("recognized"))

        assert kit.card.state is CardState.RECORDING
        assert client.sent == [b"\x0a\x0a"]

    async def test_without_speech_becomes_done_with_nothing_sent(self) -> None:
        client = FakeClient([])
        kit = CardKit(client)
        kit.card.start()

        await kit.card.finish()
        await _settled(kit)

        assert kit.card.state is CardState.DONE
        assert client.sent == []

    async def test_finish_is_accepted_only_while_recording(self) -> None:
        kit = CardKit(FakeClient([]))
        kit.card.start()

        assert await kit.card.finish()
        assert not await kit.card.finish()
        await _settled(kit)
        assert not await kit.card.finish()

    async def test_exhausted_retries_stall_and_keep_chunks(self) -> None:
        callbacks = _Callbacks()
        kit = CardKit(
            FakeClient([ConnectionError("eof")]), on_stalled=callbacks.on_stalled
        )
        kit.card.start()
        kit.speak(b"\x0a\x0a")

        await kit.card.finish()
        await _settled(kit)

        assert kit.card.state is CardState.STALLED
        assert kit.card.pending_chunk_count == 1
        assert kit.broadcaster.of("transcription_stalled") == [
            {
                "session_id": "s1",
                "error_kind": "network",
                "status_code": None,
                "message": "eof",
            }
        ]
        assert kit.broadcaster.names()[-2:] == ["processing_done", "session_end"]
        assert kit.broadcaster.of("session_end") == [
            {"session_id": "s1", "stalled": True}
        ]
        assert kit.hook.calls == []
        assert callbacks.stalled == ["s1"]

    async def test_stall_while_recording_settles_after_finish(self) -> None:
        """録音中に止まっても、録音は続き、終了してから `STALLED` に確定する。"""
        kit = CardKit(FakeClient([ConnectionError("eof")]))
        kit.card.start()
        await kit.speak_and_cut(b"\x0a\x0a")
        await _until(lambda: kit.broadcaster.of("transcription_stalled"))

        recording_state = kit.card.state
        assert recording_state is CardState.RECORDING
        kit.speak(b"\x0b\x0b")
        await kit.card.finish()
        await _settled(kit)

        assert kit.card.state is CardState.STALLED
        assert kit.card.pending_chunk_count == 2

    async def test_retrying_events_are_broadcast(self) -> None:
        kit = CardKit(FakeClient([ConnectionError("eof"), "A"]), max_retries=1)
        kit.card.start()
        kit.speak(b"\x0a\x0a")

        await kit.card.finish()
        await _settled(kit)

        assert kit.broadcaster.of("segment_retrying") == [
            {
                "session_id": "s1",
                "attempt": 1,
                "max_retries": 1,
                "wait_sec": 0.0,
                "error_kind": "network",
                "status_code": None,
            }
        ]
        assert kit.card.state is CardState.DONE


class TestCancel:
    async def test_cancel_while_recording_cuts_rest_and_stalls(self) -> None:
        release = threading.Event()
        client = FakeClient([blocked_until(release)])
        kit = CardKit(client)
        kit.card.start()
        await kit.speak_and_cut(b"\x0a\x0a")
        await _until(lambda: client.sent)
        kit.speak(b"\x0b\x0b")

        assert await kit.card.cancel()
        await _settled(kit)
        release.set()

        assert kit.card.state is CardState.STALLED
        assert kit.card.pending_chunk_count == 2, "最後の区間も切ってキューに残す"
        assert kit.broadcaster.of("transcription_stalled") == [
            {
                "session_id": "s1",
                "error_kind": "cancelled",
                "status_code": None,
                "message": "cancelled",
            }
        ]
        assert kit.broadcaster.names() == ["transcription_stalled", "session_end"]

    async def test_cancel_while_recording_without_sending_stalls(self) -> None:
        kit = CardKit(FakeClient([]))
        kit.card.start()
        kit.speak(b"\x0a\x0a")

        assert await kit.card.cancel()
        await _settled(kit)

        assert kit.card.state is CardState.STALLED
        assert kit.card.pending_chunk_count == 1
        (stalled,) = kit.broadcaster.of("transcription_stalled")
        assert stalled["error_kind"] == "cancelled"

    async def test_cancel_while_waiting_for_response_discards_late_result(
        self,
    ) -> None:
        release = threading.Event()
        client = FakeClient([blocked_until(release)])
        kit = CardKit(client)
        kit.card.start()
        kit.speak(b"\x0a\x0a")
        await kit.card.finish()
        await _until(lambda: client.sent)

        started = time.monotonic()
        assert await kit.card.cancel()
        await _settled(kit)
        elapsed = time.monotonic() - started
        release.set()
        await asyncio.sleep(0.05)  # 遅い応答が届くまで進める

        assert elapsed < 0.5
        assert kit.card.state is CardState.STALLED
        assert kit.card.pending_chunk_count == 1, "応答待ちだった区間はキューに残る"
        assert kit.broadcaster.of("recognized") == [], "遅れて届いた応答は捨てる"
        assert kit.broadcaster.names() == [
            "processing",
            "transcription_stalled",
            "processing_done",
            "session_end",
        ]

    async def test_cancel_while_waiting_for_retry_stops_immediately(self) -> None:
        client = FakeClient([ConnectionError("eof"), "A"])
        kit = CardKit(client, max_retries=3, retry_base_wait_sec=10.0)
        kit.card.start()
        kit.speak(b"\x0a\x0a")
        await kit.card.finish()
        await _until(lambda: kit.broadcaster.of("segment_retrying"))

        started = time.monotonic()
        assert await kit.card.cancel()
        await _settled(kit)

        assert time.monotonic() - started < 0.5
        assert kit.card.state is CardState.STALLED
        assert len(client.sent) == 1
        assert kit.card.pending_chunk_count == 1

    async def test_cancel_after_done_is_rejected(self) -> None:
        kit = CardKit(FakeClient(["A"]))
        kit.card.start()
        kit.speak(b"\x0a\x0a")
        await kit.card.finish()
        await _settled(kit)

        assert not await kit.card.cancel()
        assert kit.card.state is CardState.DONE

    async def test_cancel_after_stalled_is_rejected(self) -> None:
        kit = CardKit(FakeClient([ConnectionError("eof")]))
        kit.card.start()
        kit.speak(b"\x0a\x0a")
        await kit.card.finish()
        await _settled(kit)

        assert not await kit.card.cancel()

    async def test_cancel_twice_is_accepted_once(self) -> None:
        kit = CardKit(FakeClient([]))
        kit.card.start()

        first, second = await asyncio.gather(kit.card.cancel(), kit.card.cancel())

        assert [first, second] == [True, False]

    async def test_finish_after_cancel_is_rejected(self) -> None:
        kit = CardKit(FakeClient([]))
        kit.card.start()

        assert await kit.card.cancel()
        assert not await kit.card.finish()


class TestRetry:
    async def _stalled_kit(self, **kwargs: object) -> tuple[CardKit, FakeClient]:
        first = FakeClient([ConnectionError("eof")], name="mai")
        kit = CardKit(first, **kwargs)  # type: ignore[arg-type]
        kit.card.start()
        await kit.speak_and_cut(b"\x0a\x0a")
        kit.speak(b"\x0b\x0b")
        await kit.card.finish()
        await _settled(kit)
        assert kit.card.state is CardState.STALLED
        kit.broadcaster.messages.clear()
        return kit, first

    async def test_retry_sends_remaining_chunks_with_new_client(self) -> None:
        callbacks = _Callbacks()
        kit, first = await self._stalled_kit(on_done=callbacks.on_done)
        other = FakeClient(["A", "B"], name="gemini")

        assert await kit.card.retry(config(other))
        await _settled(kit)

        assert kit.card.state is CardState.DONE
        assert first.sent == [b"\x0a\x0a"]
        assert other.sent == [b"\x0a\x0a", b"\x0b\x0b"]
        assert kit.broadcaster.names() == [
            "processing",
            "recognized",
            "recognized",
            "processing_done",
            "session_end",
        ]
        assert kit.broadcaster.of("session_end") == [
            {"session_id": "s1", "stalled": False, "retried_manually": True}
        ]
        assert len(kit.hook.calls) == 1
        assert callbacks.done == ["s1"]

    async def test_retry_can_stall_again(self) -> None:
        callbacks = _Callbacks()
        kit, _ = await self._stalled_kit(on_stalled=callbacks.on_stalled)

        assert await kit.card.retry(config(FakeClient([ConnectionError("again")])))
        await _settled(kit)

        assert kit.card.state is CardState.STALLED
        assert kit.card.pending_chunk_count == 2
        assert callbacks.stalled == ["s1", "s1"]

    async def test_double_retry_is_accepted_once(self) -> None:
        kit, _ = await self._stalled_kit()
        release = threading.Event()
        other = FakeClient([blocked_until(release, "A"), "B"])

        first = await kit.card.retry(config(other))
        second = await kit.card.retry(config(FakeClient(["X", "Y"])))
        release.set()
        await _settled(kit)

        assert (first, second) == (True, False)
        assert kit.card.state is CardState.DONE

    async def test_retry_is_rejected_unless_stalled(self) -> None:
        kit = CardKit(FakeClient(["A"]))
        kit.card.start()

        assert not await kit.card.retry(config(FakeClient([])))
        await kit.card.finish()
        await _settled(kit)
        assert not await kit.card.retry(config(FakeClient([])))

    async def test_retry_is_rejected_after_discard(self) -> None:
        kit, _ = await self._stalled_kit()

        kit.card.discard()

        assert kit.card.pending_chunk_count == 0
        assert not await kit.card.retry(config(FakeClient(["A", "B"])))

    async def test_cancel_during_retry_stalls_again(self) -> None:
        kit, _ = await self._stalled_kit()
        release = threading.Event()
        other = FakeClient([blocked_until(release)])
        await kit.card.retry(config(other))
        await _until(lambda: other.sent)

        assert await kit.card.cancel()
        await _settled(kit)
        release.set()

        assert kit.card.state is CardState.STALLED
        assert kit.card.pending_chunk_count == 2
        (stalled,) = kit.broadcaster.of("transcription_stalled")
        assert stalled["error_kind"] == "cancelled"


class _GatedTransform(RecognizedTextTransformPort):
    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.calls: list[tuple[str, str, int]] = []

    async def transform(self, session_id: str, text: str, chunk_index: int) -> str:
        self.calls.append((session_id, text, chunk_index))
        await self.release.wait()
        return f"[{text}]"


class TestReceiver:
    async def test_transform_is_applied_to_recognized_text(self) -> None:
        transform = _GatedTransform()
        transform.release.set()
        kit = CardKit(FakeClient(["A"]), text_transform=transform)
        kit.card.start()
        kit.speak(b"\x0a\x0a")

        await kit.card.finish()
        await _settled(kit)

        assert transform.calls == [("s1", "A", 0)]
        assert kit.broadcaster.of("recognized") == [
            {"session_id": "s1", "chunk_index": 0, "text": "[A]"}
        ]

    async def test_slow_transform_does_not_delay_sending(self) -> None:
        transform = _GatedTransform()
        client = FakeClient(["A", "B"])
        kit = CardKit(client, text_transform=transform)
        kit.card.start()
        await kit.speak_and_cut(b"\x0a\x0a")
        kit.speak(b"\x0b\x0b")
        await kit.card.finish()

        await _until(lambda: len(client.sent) == 2)
        assert kit.card.state is CardState.TRANSCRIBING, "配信が終わるまで確定しない"
        assert kit.broadcaster.of("recognized") == []

        transform.release.set()
        await _settled(kit)
        assert [r["text"] for r in kit.broadcaster.of("recognized")] == [
            "[A]",
            "[B]",
        ]
        assert kit.broadcaster.names()[-1] == "session_end"

    async def test_transform_exception_falls_back_to_original_text(self) -> None:
        transform = MagicMock(spec=RecognizedTextTransformPort)
        transform.transform = AsyncMock(side_effect=RuntimeError("boom"))
        kit = CardKit(FakeClient(["A", "B"]), text_transform=transform)
        kit.card.start()
        await kit.speak_and_cut(b"\x0a\x0a")
        kit.speak(b"\x0b\x0b")

        await kit.card.finish()
        await _settled(kit)

        assert kit.card.state is CardState.DONE
        assert [r["text"] for r in kit.broadcaster.of("recognized")] == ["A", "B"]

    async def test_broadcast_exception_does_not_stop_sending(self) -> None:
        broadcaster = MagicMock()
        broadcaster.broadcast = AsyncMock(side_effect=RuntimeError("closed"))
        client = FakeClient(["A", "B"])
        kit = CardKit(client)
        kit.card._broadcaster = broadcaster
        kit.card.start()
        await kit.speak_and_cut(b"\x0a\x0a")
        kit.speak(b"\x0b\x0b")

        await kit.card.finish()
        await _settled(kit)

        assert kit.card.state is CardState.DONE
        assert len(client.sent) == 2

    async def test_finalization_hook_failure_still_ends_session(self) -> None:
        hook = MagicMock()
        hook.on_session_finalized = AsyncMock(side_effect=RuntimeError("boom"))
        kit = CardKit(FakeClient([]), finalization_hook=hook)
        kit.card.start()

        await kit.card.finish()
        await _settled(kit)

        assert kit.card.state is CardState.DONE
        assert kit.broadcaster.names()[-1] == "session_end"


class TestLifecycle:
    async def test_start_twice_is_rejected(self) -> None:
        kit = CardKit(FakeClient([]))
        kit.card.start()

        with pytest.raises(RuntimeError):
            kit.card.start()
        await kit.card.close()

    async def test_close_stops_running_tasks_without_broadcasting(self) -> None:
        release = threading.Event()
        client = FakeClient([blocked_until(release)])
        kit = CardKit(client)
        kit.card.start()
        kit.speak(b"\x0a\x0a")
        await kit.card.finish()
        await _until(lambda: client.sent)
        kit.broadcaster.messages.clear()

        await kit.card.close()
        await asyncio.wait_for(kit.card.wait_settled(), timeout=0.5)
        release.set()

        assert kit.broadcaster.messages == []
