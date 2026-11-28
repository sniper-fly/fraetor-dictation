from __future__ import annotations

import asyncio
import json
import time
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, MagicMock

from dictation.application.app_state import AppState
from dictation.application.audio_pipeline_coordinator import (
    AudioPipelineCoordinator,
)
from dictation.application.recording_session_service import (
    RecordingSessionService,
)
from dictation.application.segment_accumulator import SegmentAccumulator
from dictation.application.stt_event_relay import SttEventRelay
from dictation.application.transcription_job_runner import TranscriptionJobRunner
from dictation.domain.events import RecognizedEvent
from dictation.domain.ports import SttCapabilities, SttEnginePort
from dictation.domain.stt_settings import SttRetryPolicy
from dictation.infrastructure.messaging.sse_broadcaster import SSEBroadcaster
from dictation.infrastructure.stt.batch_wav_engine import BatchWavSttEngine
from tests.fakes import NoOpSessionFinalizationHook

if TYPE_CHECKING:
    from collections.abc import Callable

    from dictation.domain.events import SttEvent

_MAX_DURATION_SEC = 600
_SILENCE_TIMEOUT_SEC = 120


def _make_service(
    *,
    max_duration_sec: float = _MAX_DURATION_SEC,
    silence_timeout_sec: float = _SILENCE_TIMEOUT_SEC,
    post_processing: bool = False,
    stt_start_side_effect: Exception | None = None,
    audio_start_side_effect: Exception | None = None,
    engine_factory: Callable[[asyncio.Queue[SttEvent]], SttEnginePort] | None = None,
) -> tuple[
    RecordingSessionService,
    AppState,
    MagicMock,
    TranscriptionJobRunner,
    NoOpSessionFinalizationHook,
]:
    app_state = AppState(broadcaster=SSEBroadcaster())

    mock_stt = MagicMock(spec=SttEnginePort)
    mock_stt.start = AsyncMock(side_effect=stt_start_side_effect)
    mock_stt.stop = AsyncMock()
    mock_stt.is_stalled = False
    mock_stt.feed_audio = MagicMock()
    mock_stt.capabilities = SttCapabilities(
        streaming=not post_processing, post_processing=post_processing
    )
    mock_vad = MagicMock()
    mock_vad.last_speech_time = time.monotonic()
    mock_vad.last_speech_start_sample = None
    mock_audio = MagicMock()
    mock_audio.start_recording = AsyncMock(side_effect=audio_start_side_effect)
    mock_audio.stop_recording = AsyncMock()

    # 無音区切りの逐次 flush はここでの検証対象ではないため、テスト中に
    # 発火しない閾値を渡して切り離す (検証は
    # tests/dictation/application/test_audio_pipeline_coordinator.py)。
    audio_pipeline = AudioPipelineCoordinator(
        mock_audio,
        engine_factory or (lambda _q: mock_stt),
        lambda: mock_vad,
        lambda: 3600.0,
    )
    accumulator = SegmentAccumulator(app_state.broadcaster)
    event_relay = SttEventRelay(app_state, accumulator)
    hook = NoOpSessionFinalizationHook()
    transcription_runner = TranscriptionJobRunner(
        app_state, accumulator, hook, retained_sessions_fn=lambda: 4
    )
    silence_sec_holder = {"value": silence_timeout_sec}
    duration_sec_holder = {"value": max_duration_sec}
    service = RecordingSessionService(
        app_state,
        audio_pipeline,
        event_relay,
        transcription_runner,
        max_session_duration_sec_fn=lambda: duration_sec_holder["value"],
        silence_timeout_sec_fn=lambda: silence_sec_holder["value"],
    )
    service._duration_sec_holder = duration_sec_holder  # type: ignore[attr-defined]
    service._silence_sec_holder = silence_sec_holder  # type: ignore[attr-defined]
    return service, app_state, mock_stt, transcription_runner, hook


class TestStartSession:
    async def test_creates_session_with_correct_fields(self) -> None:
        """セッション開始 → RecordingSession 作成"""
        service, app_state, _, runner, _hook = _make_service()

        await service.start_session()

        assert app_state.recording is True
        session = app_state.current_session
        assert session is not None
        assert session.segments == []

        await service.stop_session()
        await runner.shutdown(timeout=1)

    async def test_broadcasts_recording_started(self) -> None:
        service, app_state, _, runner, _hook = _make_service()
        sub = app_state.broadcaster.subscribe()

        await service.start_session()

        msg = sub.get_nowait()
        assert msg["event"] == "status"
        assert json.loads(msg["data"])["recording"] is True

        await service.stop_session()
        await runner.shutdown(timeout=1)

    async def test_ignores_start_when_already_recording(self) -> None:
        service, _, mock_stt, runner, _hook = _make_service()
        await service.start_session()
        mock_stt.start.reset_mock()

        await service.start_session()

        mock_stt.start.assert_not_called()

        await service.stop_session()
        await runner.shutdown(timeout=1)

    async def test_records_target_pane_id_when_herdr_requested(self) -> None:
        service, app_state, _, runner, _hook = _make_service()

        await service.start_session(target_pane_id="w1:p1", herdr_requested=True)

        session = app_state.current_session
        assert session is not None
        assert session.target_pane_id == "w1:p1"

        await service.stop_session()
        await runner.shutdown(timeout=1)

    async def test_broadcasts_target_pane_id_and_herdr_requested(self) -> None:
        service, app_state, _, runner, _hook = _make_service()
        sub = app_state.broadcaster.subscribe()

        await service.start_session(
            target_pane_id="w1:p1",
            target_pane_label="Claude Code",
            herdr_requested=True,
        )

        msg = sub.get_nowait()
        data = json.loads(msg["data"])
        assert data["target_pane_id"] == "w1:p1"
        assert data["target_pane_label"] == "Claude Code"
        assert data["herdr_requested"] is True

        await service.stop_session()
        await runner.shutdown(timeout=1)

    async def test_broadcasts_no_target_pane_id_for_plain_start(self) -> None:
        """既存の引数なし呼び出しの回帰確認。

        target_pane_id/herdr_requestedは既定値のままになる。
        """
        service, app_state, _, runner, _hook = _make_service()
        sub = app_state.broadcaster.subscribe()

        await service.start_session()

        msg = sub.get_nowait()
        data = json.loads(msg["data"])
        assert data["target_pane_id"] is None
        assert data["target_pane_label"] is None
        assert data["herdr_requested"] is False

        await service.stop_session()
        await runner.shutdown(timeout=1)


class TestStopSession:
    async def test_stops_recording_immediately_without_waiting_for_stt(self) -> None:
        """stop_sessionはSTT完了を待たず即座に返る"""
        service, app_state, mock_stt, runner, _hook = _make_service(
            post_processing=True
        )
        await service.start_session()
        stt_stop_proceed = asyncio.Event()

        async def slow_stt_stop() -> None:
            await stt_stop_proceed.wait()

        mock_stt.stop = slow_stt_stop

        await asyncio.wait_for(service.stop_session(), timeout=0.1)

        assert app_state.recording is False
        assert app_state.current_session is None

        stt_stop_proceed.set()
        await runner.shutdown(timeout=1)

    async def test_stop_when_not_recording_is_noop(self) -> None:
        service, app_state, _, runner, _hook = _make_service()

        await service.stop_session()

        assert app_state.recording is False
        await runner.shutdown(timeout=1)

    async def test_broadcasts_status_recording_false(self) -> None:
        service, app_state, _, runner, _hook = _make_service()
        await service.start_session()
        sub = app_state.broadcaster.subscribe()

        await service.stop_session()

        messages = []
        while not sub.empty():
            messages.append(sub.get_nowait())
        status_msgs = [m for m in messages if m["event"] == "status"]
        assert len(status_msgs) == 1
        data = json.loads(status_msgs[0]["data"])
        assert data["recording"] is False
        assert data["herdr_send_confirmed"] is False

        await runner.shutdown(timeout=1)

    async def test_broadcasts_session_id_and_herdr_send_confirmed_on_stop(self) -> None:
        service, app_state, _, runner, _hook = _make_service()
        await service.start_session()
        session_id = app_state.current_session.id  # type: ignore[union-attr]
        sub = app_state.broadcaster.subscribe()

        await service.stop_session(herdr_send_confirmed=True)

        messages = []
        while not sub.empty():
            messages.append(sub.get_nowait())
        status_msgs = [m for m in messages if m["event"] == "status"]
        data = json.loads(status_msgs[0]["data"])
        assert data["session_id"] == session_id
        assert data["herdr_send_confirmed"] is True

        await runner.shutdown(timeout=1)

    async def test_timed_out_flag_reaches_finalized_session(self) -> None:
        service, _app_state, _, runner, hook = _make_service()
        await service.start_session()

        await service.stop_session(timed_out=True)
        await runner.shutdown(timeout=1)

        assert hook.calls[-1][2] is True

    async def test_submits_transcription_job_on_stop(self) -> None:
        """停止時に文字起こしジョブがランナーに投入され、非同期に処理される"""
        service, app_state, _, runner, hook = _make_service()
        await service.start_session()

        await service.stop_session()
        await runner.shutdown(timeout=1)

        assert len(hook.calls) == 1
        assert app_state.current_session is None

    async def test_recognized_events_reach_pending_session_after_job_processing(
        self,
    ) -> None:
        service, _app_state, _, runner, hook = _make_service()
        await service.start_session()

        event_queue = service._audio_pipeline.event_queue
        assert event_queue is not None
        event_queue.put_nowait(RecognizedEvent(text="テスト", chunk_index=0))
        await asyncio.sleep(0.05)

        await service.stop_session()
        await runner.shutdown(timeout=1)

        assert hook.calls[-1][0].full_text == "テスト"

    async def test_stop_does_not_wait_for_sending_and_job_collects_result(
        self,
    ) -> None:
        """区間の送信中に停止しても停止は送信を待たず、送信の結果はジョブの
        処理 (STT の stop() が送信の決着を待つ) で確定テキストに含まれる。
        """
        engines: list[_ScriptedEngine] = []

        def factory(queue: asyncio.Queue[SttEvent]) -> SttEnginePort:
            engines.append(_ScriptedEngine(queue, [(0.2, "発話1")]))
            return engines[-1]

        service, _app_state, _, runner, hook = _make_service(engine_factory=factory)
        await service.start_session()
        coordinator = service._audio_pipeline
        cast("MagicMock", coordinator._vad).last_speech_start_sample = 0
        coordinator._on_audio_chunk(_PCM)
        await coordinator._flush_segment()  # 区間0の送信が始まる

        await asyncio.wait_for(service.stop_session(), timeout=0.1)
        await runner.shutdown(timeout=1)

        assert hook.calls[-1][0].full_text == "発話1"


class TestSttEventProcessing:
    async def test_full_text_assembled_from_segments(self) -> None:
        """全セグメントのテキスト結合"""
        service, _app_state, _, runner, hook = _make_service()
        await service.start_session()

        event_queue = service._audio_pipeline.event_queue
        assert event_queue is not None
        event_queue.put_nowait(RecognizedEvent(text="こんにちは。", chunk_index=0))
        event_queue.put_nowait(RecognizedEvent(text="お元気ですか。", chunk_index=1))
        await asyncio.sleep(0.05)

        await service.stop_session()
        await runner.shutdown(timeout=1)

        assert hook.calls[-1][0].full_text == "こんにちは。お元気ですか。"


class TestIncrementalSegments:
    """無音区切りの flush が既存の追記経路をそのまま通ることを確認する。

    プラン §5 の「`SegmentAccumulator`/SSE/フロントエンドは変更不要」という
    前提が、実際に flush 由来のイベントでも成立していることを担保する。
    """

    async def test_flushed_segments_are_appended_in_order_during_recording(
        self,
    ) -> None:
        """録音中の flush 結果が、到着順にセグメントとして追記・配信される。"""
        service, app_state, _stt, runner, hook = _make_service()
        recognized: list[dict[str, object]] = []
        subscriber = app_state.broadcaster.subscribe()
        await service.start_session()

        event_queue = service._audio_pipeline.event_queue
        assert event_queue is not None
        # flush が recognized を投入する状況を再現する (STT 側の送信は
        # tests/.../test_mai_transcribe_client.py で検証済み)
        for i, text in enumerate(("1つ目。", "2つ目。", "3つ目。")):
            event_queue.put_nowait(RecognizedEvent(text=text, chunk_index=i))
            await asyncio.sleep(0.01)

        session = app_state.current_session
        assert session is not None
        assert [s.id for s in session.segments] == [0, 1, 2], "録音中に逐次追記される"
        assert [s.text for s in session.segments] == ["1つ目。", "2つ目。", "3つ目。"]

        while not subscriber.empty():
            event = subscriber.get_nowait()
            if event["event"] == "recognized":
                recognized.append(json.loads(event["data"]))

        assert [d["segment_id"] for d in recognized] == [0, 1, 2], (
            "セグメントIDが到着順に配信される"
        )

        await service.stop_session()
        await runner.shutdown(timeout=1)

        assert hook.calls[-1][0].full_text == "1つ目。2つ目。3つ目。"

    async def test_slow_first_segment_keeps_order_end_to_end(self) -> None:
        """発話1の送信が遅く、発話2の送信がすぐ返る場合でも、区間順
        (=発話順) でセグメントが確定する。

        区間の切り出しは送信を待たないため、順序はエンジンの直列送信
        (前の区間が成功するまで後ろを送らない) が守る。その順序が
        SegmentAccumulator まで伝わり、full_text が崩れないことを確認する。
        """
        engines: list[_ScriptedEngine] = []

        def factory(queue: asyncio.Queue[SttEvent]) -> SttEnginePort:
            engines.append(_ScriptedEngine(queue, [(0.1, "発話1"), (0, "発話2")]))
            return engines[-1]

        service, app_state, _, runner, hook = _make_service(engine_factory=factory)
        await service.start_session()
        coordinator = service._audio_pipeline
        vad = cast("MagicMock", coordinator._vad)

        vad.last_speech_start_sample = 0
        coordinator._on_audio_chunk(_PCM)
        await coordinator._flush_segment()
        vad.last_speech_start_sample = len(_PCM) // 2
        coordinator._on_audio_chunk(_PCM)
        await coordinator._flush_segment()
        await asyncio.sleep(0.3)

        session = app_state.current_session
        assert session is not None
        assert [s.text for s in session.segments] == ["発話1", "発話2"], (
            "直列送信が効いていなければ発話2が先に確定してしまう"
        )

        await service.stop_session()
        await runner.shutdown(timeout=1)
        assert hook.calls[-1][0].full_text == "発話1発話2"


_PCM = b"\x01\x00" * 10


class _ScriptedEngine(BatchWavSttEngine):
    """送信ごとに (待ち秒, テキスト) の台本どおりに応答する偽エンジン。"""

    def __init__(
        self, queue: asyncio.Queue[SttEvent], script: list[tuple[float, str]]
    ) -> None:
        super().__init__(
            queue,
            timeout_sec_fn=lambda: 10,
            retry_policy_fn=SttRetryPolicy,
            sample_rate=16000,
        )
        self._script = script

    @property
    def engine_name(self) -> str:
        return "scripted"

    def _transcribe_sync(self, wav_bytes: bytes) -> str:
        delay, text = self._script.pop(0)
        time.sleep(delay)
        return text


class TestSessionTimeout:
    """`DynamicSettings` のタイムアウトは float なので、テストでは実時間
    消費を抑えるため 0.05 秒のような小さい値を使う。
    """

    async def test_auto_stops_after_max_duration(self) -> None:
        """最大セッション時間経過 → 超過時は自動で録音停止"""
        service, app_state, mock_stt, runner, _hook = _make_service(
            max_duration_sec=0.05, silence_timeout_sec=10
        )

        await service.start_session()
        assert app_state.recording is True

        await asyncio.sleep(0.15)

        assert app_state.recording is False
        assert app_state.current_session is None
        mock_stt.stop.assert_called_once()

        await runner.shutdown(timeout=1)

    async def test_auto_stops_after_silence_timeout(self) -> None:
        """発話なしのまま silence_timeout_sec 経過 → 自動で録音停止"""
        service, app_state, _, runner, _hook = _make_service(
            max_duration_sec=10, silence_timeout_sec=0.05
        )

        await service.start_session()
        assert app_state.recording is True

        await asyncio.sleep(0.15)

        assert app_state.recording is False
        assert app_state.current_session is None

        await runner.shutdown(timeout=1)

    async def test_next_session_uses_updated_timeout(self) -> None:
        """設定変更は次の `start_session()` から反映される。

        1回目のセッションは長いタイムアウトで開始し、その間に設定を
        0.05秒へ縮める。1回目は停止せず、停止後に開始した2回目だけが
        新しい値でタイムアウトすることを確認する。
        """
        service, app_state, _, runner, _hook = _make_service(
            max_duration_sec=600, silence_timeout_sec=120
        )
        await service.start_session()

        service._duration_sec_holder["value"] = 0.05  # type: ignore[attr-defined]
        await asyncio.sleep(0.15)
        assert app_state.recording is True, "実行中セッションには反映しない"

        await service.stop_session()
        await service.start_session()
        await asyncio.sleep(0.15)

        assert app_state.recording is False

        await runner.shutdown(timeout=1)


class TestSessionStartFailure:
    async def test_stt_failure_aborts_session(self) -> None:
        """STT開始失敗時はセッションを中止する"""
        service, app_state, _, runner, _hook = _make_service(
            stt_start_side_effect=RuntimeError("Auth failed")
        )

        await service.start_session()

        assert app_state.recording is False
        assert app_state.current_session is None

        await runner.shutdown(timeout=1)

    async def test_stt_failure_broadcasts_error(self) -> None:
        service, app_state, _, runner, _hook = _make_service(
            stt_start_side_effect=RuntimeError("Auth failed")
        )
        sub = app_state.broadcaster.subscribe()

        await service.start_session()

        messages = []
        while not sub.empty():
            messages.append(sub.get_nowait())
        error_msgs = [m for m in messages if m["event"] == "error"]
        assert len(error_msgs) == 1
        assert "失敗" in json.loads(error_msgs[0]["data"])["message"]

        await runner.shutdown(timeout=1)

    async def test_stream_open_failure_aborts_session(self) -> None:
        """ストリームを開けない場合はセッションを中止する"""
        service, app_state, _, runner, _hook = _make_service(
            audio_start_side_effect=RuntimeError("No audio device")
        )

        await service.start_session()

        assert app_state.recording is False
        assert app_state.current_session is None

        await runner.shutdown(timeout=1)

    async def test_stream_open_failure_broadcasts_error(self) -> None:
        """ストリームを開けない場合は error を配信する

        実デバイスを壊して確かめる E2E は ALSA を使うため Linux でしか動かない。
        経路そのものはここで偽のキャプチャを使って確かめる。
        """
        service, app_state, _, runner, _hook = _make_service(
            audio_start_side_effect=RuntimeError("No audio device")
        )
        sub = app_state.broadcaster.subscribe()

        await service.start_session()

        messages = []
        while not sub.empty():
            messages.append(sub.get_nowait())
        error_msgs = [m for m in messages if m["event"] == "error"]
        assert len(error_msgs) == 1
        assert "失敗" in json.loads(error_msgs[0]["data"])["message"]

        await runner.shutdown(timeout=1)


class TestConcurrentStartStop:
    """stop_session中にstart_sessionが呼ばれた場合の振る舞いテスト。

    文字起こし処理はTranscriptionJobRunnerに委譲されるため、stop_sessionは
    STT完了を待たずに即座に返る。これによりstop直後のstartがブロック
    されないことを検証する (ジョブ委譲の主目的)。
    """

    async def test_start_does_not_wait_for_transcription_to_complete(self) -> None:
        """stop_session中のSTT API呼び出しが長時間かかっても、
        start_sessionは待たされず即座に次のセッションを開始できる。"""
        service, app_state, mock_stt, runner, hook = _make_service(post_processing=True)
        await service.start_session()

        assert app_state.current_session is not None
        first_session_id = app_state.current_session.id

        stt_stop_entered = asyncio.Event()
        stt_stop_proceed = asyncio.Event()

        async def slow_stt_stop() -> None:
            stt_stop_entered.set()
            await stt_stop_proceed.wait()

        mock_stt.stop = slow_stt_stop

        await service.stop_session()
        await stt_stop_entered.wait()

        await asyncio.wait_for(service.start_session(), timeout=0.1)

        assert app_state.recording is True
        assert app_state.current_session is not None
        assert app_state.current_session.id != first_session_id

        second_session_id = app_state.current_session.id

        stt_stop_proceed.set()
        await service.stop_session()
        await runner.shutdown(timeout=1)

        pending_ids = {session.id for session, _, _ in hook.calls}
        assert pending_ids == {first_session_id, second_session_id}, (
            "両セッションが取り違え・欠落せず、それぞれ確定する"
        )

    async def test_later_sessions_finalize_while_first_still_processing(self) -> None:
        """1件目が処理中の間に2件目・3件目まで開始/停止しても、2件目・3件目は
        1件目を待たずに確定し、3セッションとも取り違え・欠落せず残る。"""
        service, app_state, mock_stt, runner, hook = _make_service(post_processing=True)

        stt_stop_entered = asyncio.Event()
        stt_stop_proceed = asyncio.Event()

        async def slow_stt_stop() -> None:
            stt_stop_entered.set()
            await stt_stop_proceed.wait()

        mock_stt.stop = slow_stt_stop

        await service.start_session()
        first_session_id = app_state.current_session.id  # type: ignore[union-attr]
        await service.stop_session()
        await stt_stop_entered.wait()

        # 1件目はまだランナーでstop()待ちのまま、2件目・3件目を
        # 連続して開始/終了する (いずれも即座に返り、ランナーに渡るだけ)。
        mock_stt.stop = AsyncMock()
        await service.start_session()
        second_session_id = app_state.current_session.id  # type: ignore[union-attr]
        await service.stop_session()

        await service.start_session()
        third_session_id = app_state.current_session.id  # type: ignore[union-attr]
        await service.stop_session()

        await asyncio.sleep(0.05)
        assert [session.id for session, _, _ in hook.calls] == [
            second_session_id,
            third_session_id,
        ], "1件目の送信を待たずに後ろのセッションが確定する"

        stt_stop_proceed.set()
        await runner.shutdown(timeout=1)

        pending_ids = [session.id for session, _, _ in hook.calls]
        assert pending_ids == [second_session_id, third_session_id, first_session_id]

    async def test_double_stop_second_call_is_noop(self) -> None:
        """録音していない状態でのstop_sessionは何もしない (冪等)。"""
        service, _, mock_stt, runner, _hook = _make_service(post_processing=True)
        await service.start_session()

        mock_stt.stop = AsyncMock()

        await service.stop_session()
        await service.stop_session()

        await runner.shutdown(timeout=1)
