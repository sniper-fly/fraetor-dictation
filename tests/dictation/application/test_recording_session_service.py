"""`RecordingSessionService`: 開始・終了・中止・再試行の窓口とカードの組み立て。"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import TYPE_CHECKING, Any

from dictation.application.app_state import AppState
from dictation.application.card import CardState
from dictation.application.recording_session_service import (
    RecordingSessionService,
)
from dictation.domain.ports import AudioCapturePort
from tests.dictation.application.card_fakes import (
    FakeClient,
    FakeVad,
    RecordingBroadcaster,
    blocked_until,
    config,
)
from tests.fakes import NoOpSessionFinalizationHook

if TYPE_CHECKING:
    from collections.abc import Callable

    from dictation.domain.models import TranscriberConfig

_SETTLE_TIMEOUT_SEC = 2.0
_PCM = b"\x0a\x0a"


class _FakeAudioCapture(AudioCapturePort):
    def __init__(self, *, start_error: Exception | None = None) -> None:
        self.sink: Callable[[bytes], object] | None = None
        self.start_error = start_error
        self.started = 0
        self.stopped = 0

    async def start_recording(self, sink: Callable[[bytes], object]) -> None:
        if self.start_error is not None:
            raise self.start_error
        self.started += 1
        self.sink = sink

    async def stop_recording(self) -> None:
        self.stopped += 1
        self.sink = None


class _Kit:
    """録音サービスと、その偽の部品一式。

    `clients` は `transcriber_config_fn` が呼ばれるたびに先頭から1つずつ使う。
    """

    def __init__(
        self,
        clients: list[FakeClient],
        *,
        retained_count: int = 5,
        max_duration_sec: float = 600,
        silence_timeout_sec: float = 120,
        audio_capture: _FakeAudioCapture | None = None,
        config_error: Exception | None = None,
    ) -> None:
        self.clients = clients
        self.config_calls = 0
        self.config_error = config_error
        self.retained_count = retained_count
        self.max_duration_sec = max_duration_sec
        self.silence_timeout_sec = silence_timeout_sec
        self.broadcaster = RecordingBroadcaster()
        self.hook = NoOpSessionFinalizationHook()
        self.audio = audio_capture or _FakeAudioCapture()
        self.app_state = AppState(broadcaster=self.broadcaster)
        self.vads: list[FakeVad] = []
        self._samples = 0
        self.service = RecordingSessionService(
            app_state=self.app_state,
            audio_capture=self.audio,
            vad_factory=self._new_vad,
            broadcaster=self.broadcaster,
            finalization_hook=self.hook,
            transcriber_config_fn=self._config,
            retained_count_fn=lambda: self.retained_count,
            # 無音区切りはここでの検証対象ではないため、発火しない閾値にする
            segment_silence_sec_fn=lambda: 3600.0,
            max_session_duration_sec_fn=lambda: self.max_duration_sec,
            silence_timeout_sec_fn=lambda: self.silence_timeout_sec,
        )

    def _new_vad(self) -> FakeVad:
        self.vads.append(FakeVad())
        self._samples = 0
        return self.vads[-1]

    def _config(self) -> TranscriberConfig:
        self.config_calls += 1
        if self.config_error is not None:
            raise self.config_error
        return config(self.clients.pop(0))

    def speak(self, pcm: bytes = _PCM) -> None:
        """マイクから発話の PCM を流す。"""
        assert self.audio.sink is not None, "マイクがつながっていない"
        self.vads[-1].speech_start_sample = self._samples
        self.audio.sink(pcm)
        self._samples += len(pcm) // 2

    @property
    def session_id(self) -> str:
        session = self.app_state.current_session
        assert session is not None
        return session.id

    def card_state(self, session_id: str) -> CardState | None:
        card = self.service._registry.get(session_id)
        return None if card is None else card.state

    async def settled(self, session_id: str) -> None:
        card = self.service._registry.get(session_id)
        if card is not None:
            await asyncio.wait_for(card.wait_settled(), timeout=_SETTLE_TIMEOUT_SEC)

    def statuses(self) -> list[dict[str, Any]]:
        return list(self.broadcaster.of("status"))


async def _until(predicate: Callable[[], object], *, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "条件を満たさないまま時間切れ"
        await asyncio.sleep(0.005)


async def _record_and_stall(kit: _Kit) -> str:
    """1枚録音して終え、送信が止まったカードの session_id を返す。"""
    await kit.service.start_session()
    session_id = kit.session_id
    kit.speak()
    await kit.service.stop_session()
    await kit.settled(session_id)
    assert kit.card_state(session_id) is CardState.STALLED
    return session_id


class TestStartSession:
    async def test_creates_card_and_connects_microphone(self) -> None:
        kit = _Kit([FakeClient([])])

        await kit.service.start_session(target_pane_id="w1:p1")

        assert kit.app_state.recording is True
        session = kit.app_state.current_session
        assert session is not None
        assert session.target_pane_id == "w1:p1"
        assert kit.audio.started == 1
        assert kit.card_state(session.id) is CardState.RECORDING
        await kit.service.shutdown(timeout=1)

    async def test_broadcasts_recording_started(self) -> None:
        kit = _Kit([FakeClient([])])

        await kit.service.start_session(
            target_pane_id="w1:p1",
            target_pane_label="Claude Code",
            herdr_requested=True,
        )

        assert kit.statuses() == [
            {
                "recording": True,
                "session_id": kit.session_id,
                "target_pane_id": "w1:p1",
                "target_pane_label": "Claude Code",
                "herdr_requested": True,
            }
        ]
        await kit.service.shutdown(timeout=1)

    async def test_plain_start_has_no_target(self) -> None:
        kit = _Kit([FakeClient([])])

        await kit.service.start_session()

        (status,) = kit.statuses()
        assert status["target_pane_id"] is None
        assert status["target_pane_label"] is None
        assert status["herdr_requested"] is False
        await kit.service.shutdown(timeout=1)

    async def test_ignores_start_while_recording(self) -> None:
        kit = _Kit([FakeClient([]), FakeClient([])])
        await kit.service.start_session()
        first = kit.session_id

        await kit.service.start_session()

        assert kit.session_id == first
        assert kit.config_calls == 1
        assert kit.audio.started == 1
        await kit.service.shutdown(timeout=1)

    async def test_reads_config_once_per_card_at_start(self) -> None:
        """設定の写しは開始時に1回だけ読み、録音中・送信中には読み直さない。"""
        release = threading.Event()
        first = FakeClient([blocked_until(release, "A")], name="mai")
        second = FakeClient(["B"], name="gemini")
        kit = _Kit([first, second])

        await kit.service.start_session()
        first_id = kit.session_id
        kit.speak()
        await kit.service.stop_session()
        await _until(lambda: first.sent)
        # 送信中に設定 (次に返すクライアント) が変わっても、既存のカードは元のまま
        await kit.service.start_session()
        second_id = kit.session_id
        kit.speak()
        await kit.service.stop_session()
        await kit.settled(second_id)
        release.set()
        await kit.settled(first_id)

        assert kit.config_calls == 2
        assert len(first.sent) == 1
        assert len(second.sent) == 1
        assert [r["text"] for r in kit.broadcaster.of("recognized")] == ["B", "A"]

    async def test_config_failure_broadcasts_error(self) -> None:
        kit = _Kit([], config_error=ValueError("未設定"))

        await kit.service.start_session()

        assert kit.app_state.recording is False
        assert kit.app_state.current_session is None
        assert kit.audio.started == 0
        assert kit.broadcaster.of("error") == [
            {"message": "セッション開始に失敗しました。"}
        ]
        assert len(kit.service._registry) == 0

    async def test_microphone_failure_broadcasts_error(self) -> None:
        """マイクを開けないとき。実デバイスを壊す E2E は Linux 専用のため、
        経路はここで偽のキャプチャを使って確かめる。"""
        kit = _Kit(
            [FakeClient([])],
            audio_capture=_FakeAudioCapture(start_error=RuntimeError("No device")),
        )

        await kit.service.start_session()

        assert kit.app_state.recording is False
        assert kit.app_state.current_session is None
        assert kit.broadcaster.names() == ["error"]
        assert len(kit.service._registry) == 0

    async def test_can_start_again_after_failure(self) -> None:
        audio = _FakeAudioCapture(start_error=RuntimeError("No device"))
        kit = _Kit([FakeClient([]), FakeClient([])], audio_capture=audio)
        await kit.service.start_session()

        audio.start_error = None
        await kit.service.start_session()

        assert kit.app_state.recording is True
        await kit.service.shutdown(timeout=1)


class TestStopSession:
    async def test_finishes_card_and_broadcasts_stopped_status(self) -> None:
        kit = _Kit([FakeClient(["A"])])
        await kit.service.start_session()
        session_id = kit.session_id
        kit.speak()

        await kit.service.stop_session(herdr_send_confirmed=True)
        await kit.settled(session_id)

        assert kit.app_state.recording is False
        assert kit.app_state.current_session is None
        assert kit.audio.stopped == 1
        assert kit.statuses()[-1] == {
            "recording": False,
            "session_id": session_id,
            "herdr_send_confirmed": True,
        }
        assert kit.broadcaster.of("recognized") == [
            {"session_id": session_id, "chunk_index": 0, "text": "A"}
        ]
        assert kit.broadcaster.of("session_end")[-1] == {
            "session_id": session_id,
            "stalled": False,
            "retried_manually": False,
        }
        assert session_id not in kit.service._registry, "DONE は台帳から外す"

    async def test_does_not_wait_for_sending(self) -> None:
        release = threading.Event()
        client = FakeClient([blocked_until(release)])
        kit = _Kit([client])
        await kit.service.start_session()
        session_id = kit.session_id
        kit.speak()

        await asyncio.wait_for(kit.service.stop_session(), timeout=0.2)

        assert kit.app_state.recording is False
        assert kit.card_state(session_id) is CardState.TRANSCRIBING
        release.set()
        await kit.settled(session_id)

    async def test_timed_out_flag_reaches_finalization_hook(self) -> None:
        kit = _Kit([FakeClient([])])
        await kit.service.start_session()
        session_id = kit.session_id

        await kit.service.stop_session(timed_out=True)
        await kit.settled(session_id)

        ((session, _ended_at, timed_out),) = kit.hook.calls
        assert session.id == session_id
        assert timed_out is True

    async def test_stop_when_not_recording_is_noop(self) -> None:
        kit = _Kit([])

        await kit.service.stop_session()

        assert kit.broadcaster.messages == []
        assert kit.audio.stopped == 0

    async def test_next_start_does_not_wait_for_previous_card(self) -> None:
        release = threading.Event()
        kit = _Kit([FakeClient([blocked_until(release)]), FakeClient([])])
        await kit.service.start_session()
        first_id = kit.session_id
        kit.speak()
        await kit.service.stop_session()

        await asyncio.wait_for(kit.service.start_session(), timeout=0.2)

        assert kit.session_id != first_id
        release.set()
        await kit.service.shutdown(timeout=1)

    async def test_cards_finish_independently(self) -> None:
        """前のカードのリトライ・応答待ちを、後ろのカードは待たない。"""
        release = threading.Event()
        kit = _Kit(
            [
                FakeClient([blocked_until(release, "1枚目")]),
                FakeClient(["2枚目"]),
                FakeClient(["3枚目"]),
            ]
        )
        ids: list[str] = []
        for _ in range(3):
            await kit.service.start_session()
            ids.append(kit.session_id)
            kit.speak()
            await kit.service.stop_session()
        await kit.settled(ids[1])
        await kit.settled(ids[2])

        assert [s.id for s, _, _ in kit.hook.calls] == [ids[1], ids[2]]
        release.set()
        await kit.settled(ids[0])
        assert [s.id for s, _, _ in kit.hook.calls] == [ids[1], ids[2], ids[0]]


class TestCancelSession:
    async def test_cancel_while_recording_detaches_microphone(self) -> None:
        release = threading.Event()
        client = FakeClient([blocked_until(release)])
        kit = _Kit([client])
        await kit.service.start_session()
        session_id = kit.session_id
        kit.speak()

        assert await kit.service.cancel_session(session_id)
        await kit.settled(session_id)
        release.set()

        assert kit.audio.stopped == 1
        assert kit.audio.sink is None
        assert kit.app_state.recording is False
        assert kit.app_state.current_session is None
        assert kit.statuses()[-1] == {
            "recording": False,
            "session_id": session_id,
            "herdr_send_confirmed": False,
        }
        assert kit.card_state(session_id) is CardState.STALLED
        (stalled,) = kit.broadcaster.of("transcription_stalled")
        assert stalled["error_kind"] == "cancelled"
        assert kit.broadcaster.of("session_end") == [
            {"session_id": session_id, "stalled": True}
        ]

    async def test_can_start_next_recording_after_cancel(self) -> None:
        kit = _Kit([FakeClient([]), FakeClient([])])
        await kit.service.start_session()
        first_id = kit.session_id

        await kit.service.cancel_session(first_id)
        await kit.service.start_session()

        assert kit.app_state.recording is True
        assert kit.session_id != first_id
        await kit.service.shutdown(timeout=1)

    async def test_cancel_while_waiting_for_response(self) -> None:
        release = threading.Event()
        client = FakeClient([blocked_until(release)])
        kit = _Kit([client])
        await kit.service.start_session()
        session_id = kit.session_id
        kit.speak()
        await kit.service.stop_session()
        await _until(lambda: client.sent)
        statuses_before = len(kit.statuses())

        assert await kit.service.cancel_session(session_id)
        await kit.settled(session_id)
        release.set()

        assert kit.card_state(session_id) is CardState.STALLED
        assert len(kit.statuses()) == statuses_before, (
            "停止後の中止は status を出さない"
        )
        assert kit.audio.stopped == 1

    async def test_cancel_does_not_stop_another_recording(self) -> None:
        release = threading.Event()
        kit = _Kit([FakeClient([blocked_until(release)]), FakeClient([])])
        await kit.service.start_session()
        first_id = kit.session_id
        kit.speak()
        await kit.service.stop_session()
        await kit.service.start_session()

        assert await kit.service.cancel_session(first_id)

        assert kit.app_state.recording is True
        assert kit.audio.sink is not None
        release.set()
        await kit.service.shutdown(timeout=1)

    async def test_cancel_unknown_or_done_card_is_rejected(self) -> None:
        kit = _Kit([FakeClient(["A"])])
        await kit.service.start_session()
        session_id = kit.session_id
        kit.speak()
        await kit.service.stop_session()
        await kit.settled(session_id)

        assert not await kit.service.cancel_session(session_id)
        assert not await kit.service.cancel_session("unknown")

    async def test_cancel_stalled_card_is_rejected(self) -> None:
        kit = _Kit([FakeClient([ConnectionError("eof")])])
        session_id = await _record_and_stall(kit)

        assert not await kit.service.cancel_session(session_id)


class TestRetrySession:
    async def test_retry_uses_config_at_press_time(self) -> None:
        other = FakeClient(["A"], name="gemini")
        kit = _Kit([FakeClient([ConnectionError("eof")], name="mai"), other])
        session_id = await _record_and_stall(kit)

        assert await kit.service.retry_session(session_id)
        await kit.settled(session_id)

        assert kit.config_calls == 2
        assert other.sent == [_PCM]
        assert kit.broadcaster.of("session_end")[-1] == {
            "session_id": session_id,
            "stalled": False,
            "retried_manually": True,
        }
        assert session_id not in kit.service._registry

    async def test_retry_is_rejected_unless_stalled(self) -> None:
        kit = _Kit([FakeClient(["A"])])
        await kit.service.start_session()
        session_id = kit.session_id

        assert not await kit.service.retry_session(session_id), "録音中"
        await kit.service.stop_session()
        await kit.settled(session_id)
        assert not await kit.service.retry_session(session_id), "確定後"
        assert not await kit.service.retry_session("unknown")
        assert kit.config_calls == 1, "受け付けないときは設定を読まない"

    async def test_double_retry_is_accepted_once(self) -> None:
        release = threading.Event()
        kit = _Kit(
            [
                FakeClient([ConnectionError("eof")]),
                FakeClient([blocked_until(release, "A")]),
                FakeClient(["X"]),
            ]
        )
        session_id = await _record_and_stall(kit)

        first = await kit.service.retry_session(session_id)
        second = await kit.service.retry_session(session_id)
        release.set()
        await kit.settled(session_id)

        assert (first, second) == (True, False)

    async def test_retry_is_rejected_when_config_fails(self) -> None:
        kit = _Kit([FakeClient([ConnectionError("eof")])])
        session_id = await _record_and_stall(kit)
        kit.config_error = ValueError("未設定")

        assert not await kit.service.retry_session(session_id)
        assert kit.card_state(session_id) is CardState.STALLED

    async def test_retry_after_cancel_while_recording(self) -> None:
        kit = _Kit([FakeClient([]), FakeClient(["A"])])
        await kit.service.start_session()
        session_id = kit.session_id
        kit.speak()
        await kit.service.cancel_session(session_id)
        await kit.settled(session_id)

        assert await kit.service.retry_session(session_id)
        await kit.settled(session_id)

        assert [r["text"] for r in kit.broadcaster.of("recognized")] == ["A"]
        assert len(kit.hook.calls) == 1


class TestStalledCardRetention:
    async def test_only_recent_stalled_cards_are_retained(self) -> None:
        kit = _Kit(
            [FakeClient([ConnectionError("eof")]) for _ in range(3)],
            retained_count=2,
        )
        ids = [await _record_and_stall(kit) for _ in range(3)]

        assert kit.broadcaster.of("retry_expired") == [{"session_id": ids[0]}]
        assert ids[0] not in kit.service._registry
        assert not await kit.service.retry_session(ids[0])
        assert kit.card_state(ids[1]) is CardState.STALLED
        assert kit.card_state(ids[2]) is CardState.STALLED

    async def test_lowered_count_trims_at_next_stall(self) -> None:
        kit = _Kit(
            [FakeClient([ConnectionError("eof")]) for _ in range(3)],
            retained_count=5,
        )
        ids = [await _record_and_stall(kit) for _ in range(2)]

        kit.retained_count = 1
        ids.append(await _record_and_stall(kit))

        assert kit.broadcaster.of("retry_expired") == [
            {"session_id": ids[0]},
            {"session_id": ids[1]},
        ]


class TestSessionTimeout:
    """実時間消費を抑えるため 0.05 秒のような小さい値を使う。"""

    async def test_auto_stops_after_max_duration(self) -> None:
        kit = _Kit([FakeClient([])], max_duration_sec=0.05, silence_timeout_sec=10)
        await kit.service.start_session()
        session_id = kit.session_id

        await _until(lambda: not kit.app_state.recording)
        await kit.settled(session_id)

        assert kit.audio.stopped == 1
        ((_, _, timed_out),) = kit.hook.calls
        assert timed_out is True

    async def test_auto_stops_after_silence_timeout(self) -> None:
        kit = _Kit([FakeClient([])], max_duration_sec=10, silence_timeout_sec=0.05)
        await kit.service.start_session()

        # 録音中フラグは停止の status を配信する前に下りるため、status の到着を待つ
        await _until(lambda: kit.statuses()[-1]["recording"] is False)

        assert not kit.app_state.recording
        await kit.service.shutdown(timeout=1)

    async def test_next_session_uses_updated_timeout(self) -> None:
        """設定変更は次の `start_session()` から反映される。"""
        kit = _Kit([FakeClient([]), FakeClient([])])
        await kit.service.start_session()

        kit.max_duration_sec = 0.05
        await asyncio.sleep(0.15)
        assert kit.app_state.recording is True, "録音中のカードには効かない"

        await kit.service.stop_session()
        await kit.service.start_session()
        await _until(lambda: not kit.app_state.recording)
        await kit.service.shutdown(timeout=1)


class TestShutdown:
    async def test_stops_recording_and_waits_for_cards(self) -> None:
        kit = _Kit([FakeClient(["A"])])
        await kit.service.start_session()
        session_id = kit.session_id
        kit.speak()

        await kit.service.shutdown(timeout=1)

        assert kit.app_state.recording is False
        assert kit.broadcaster.of("recognized") == [
            {"session_id": session_id, "chunk_index": 0, "text": "A"}
        ]
        assert len(kit.hook.calls) == 1
