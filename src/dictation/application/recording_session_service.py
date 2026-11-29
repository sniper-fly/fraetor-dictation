from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

from dictation.application.card import Card, CardState
from dictation.application.card_registry import CardRegistry
from dictation.application.session_timeout_monitor import SessionTimeoutMonitor
from dictation.application.stalled_card_retention import StalledCardRetention
from dictation.domain.models import RecordingSession

if TYPE_CHECKING:
    from collections.abc import Callable

    from dictation.application.app_state import AppState
    from dictation.domain.models import TranscriberConfig
    from dictation.domain.ports import (
        AudioCapturePort,
        EventBroadcasterPort,
        RecognizedTextTransformPort,
        SessionFinalizationHookPort,
        SpeechActivityDetectorPort,
        SttLatencyHookPort,
    )

logger = logging.getLogger(__name__)

_DEFAULT_SAMPLE_RATE = 16000
_START_FAILED_MESSAGE = "セッション開始に失敗しました。"


class RecordingSessionService:
    """録音の窓口。HTTP からの開始・終了・中止・再試行を受ける。

    開始ではカード (`Card`) を作って台帳に登録し、マイクをつなぐ。設定の写し
    (`transcriber_config_fn`) はカード作成時に1回だけ読み、手動再試行では
    押した時点で読み直す。それ以外の指示は台帳でカードを引いて呼ぶ。録音中の
    カードへの終了・中止は、マイクを外して停止の `status` を出してから呼ぶ。

    文字起こしはカードの中で進み、ここでは待たない (終了・中止はすぐ返る)。
    `DONE` になったカードは台帳から外し、`STALLED` になったカードは保持係
    (`StalledCardRetention`) が直近 `retained_count_fn()` 枚だけ残す。
    """

    def __init__(
        self,
        *,
        app_state: AppState,
        audio_capture: AudioCapturePort,
        vad_factory: Callable[[], SpeechActivityDetectorPort],
        broadcaster: EventBroadcasterPort,
        finalization_hook: SessionFinalizationHookPort,
        transcriber_config_fn: Callable[[], TranscriberConfig],
        retained_count_fn: Callable[[], int],
        segment_silence_sec_fn: Callable[[], float],
        max_session_duration_sec_fn: Callable[[], float],
        silence_timeout_sec_fn: Callable[[], float],
        text_transform: RecognizedTextTransformPort | None = None,
        latency_hook: SttLatencyHookPort | None = None,
        sample_rate: int = _DEFAULT_SAMPLE_RATE,
    ) -> None:
        self._app_state = app_state
        self._audio_capture = audio_capture
        self._vad_factory = vad_factory
        self._broadcaster = broadcaster
        self._finalization_hook = finalization_hook
        self._transcriber_config_fn = transcriber_config_fn
        self._segment_silence_sec_fn = segment_silence_sec_fn
        self._max_session_duration_sec_fn = max_session_duration_sec_fn
        self._silence_timeout_sec_fn = silence_timeout_sec_fn
        self._text_transform = text_transform
        self._latency_hook = latency_hook
        self._sample_rate = sample_rate
        self._registry = CardRegistry()
        self._retention = StalledCardRetention(
            registry=self._registry,
            broadcaster=broadcaster,
            retained_count_fn=retained_count_fn,
        )
        self._lock = asyncio.Lock()
        self._recording_card: Card | None = None
        self._timeout_monitor: SessionTimeoutMonitor | None = None

    async def start_session(
        self,
        *,
        target_pane_id: str | None = None,
        target_pane_label: str | None = None,
        herdr_requested: bool = False,
    ) -> None:
        """カードを作って録音を始める。録音中なら何もしない。

        失敗したら (設定の写しを作れない・マイクを開けない) `error` を配信する。
        """
        async with self._lock:
            if self._recording_card is not None:
                return
            session = RecordingSession(
                id=str(uuid4()),
                started_at=datetime.now(tz=UTC),
                target_pane_id=target_pane_id,
            )
            try:
                card = self._create_card(session)
            except Exception:
                logger.exception("Session start failed")
                await self._broadcast_start_failed()
                return
            self._registry.register(card)
            card.start()
            try:
                await self._audio_capture.start_recording(card.feed)
            except Exception:
                logger.exception("Session start failed")
                self._registry.remove(card.session_id)
                await card.close()
                await self._broadcast_start_failed()
                return

            self._recording_card = card
            self._app_state.current_session = session
            self._app_state.recording = True
            self._timeout_monitor = SessionTimeoutMonitor(
                max_duration_sec=self._max_session_duration_sec_fn(),
                silence_timeout_sec=self._silence_timeout_sec_fn(),
                last_speech_time_fn=card.last_speech_time,
                on_timeout=self._on_timeout,
            )
            self._timeout_monitor.start()

            await self._broadcaster.broadcast(
                "status",
                {
                    "recording": True,
                    "session_id": session.id,
                    "target_pane_id": target_pane_id,
                    "target_pane_label": target_pane_label,
                    "herdr_requested": herdr_requested,
                },
            )
            logger.info("Session started: %s", session.id)

    async def stop_session(
        self, *, timed_out: bool = False, herdr_send_confirmed: bool = False
    ) -> None:
        """録音中のカードを終える (いつもの停止)。録音していなければ何もしない。

        文字起こしの完了は待たずに返る。
        """
        async with self._lock:
            card = await self._detach_recording()
            if card is None:
                return
            await card.finish(timed_out=timed_out)
            await self._broadcast_stopped(
                card, herdr_send_confirmed=herdr_send_confirmed
            )
            logger.info(
                "Session stopped: %s (timed_out=%s)", card.session_id, timed_out
            )

    async def cancel_session(self, session_id: str) -> bool:
        """カードを中止する。受け付けたら `True`。

        録音中のカードならマイクを外して停止の `status` を出す。止まったカード・
        確定したカード・知らない session_id は受け付けない。
        """
        async with self._lock:
            card = self._registry.get(session_id)
            if card is None:
                return False
            if card is not self._recording_card:
                return await card.cancel()
            await self._detach_recording()
            accepted = await card.cancel()
            await self._broadcast_stopped(card, herdr_send_confirmed=False)
            logger.info("Session cancelled while recording: %s", session_id)
            return accepted

    async def retry_session(self, session_id: str) -> bool:
        """止まったカードを、押した時点の設定の写しで送り直す。受け付けたら `True`。

        止まっていないカード・保持から外れたカード・知らない session_id は
        受け付けない。設定の写しを作れないときも受け付けない。
        """
        async with self._lock:
            card = self._registry.get(session_id)
            if card is None or card.state is not CardState.STALLED:
                return False
            try:
                config = self._transcriber_config_fn()
            except Exception:
                logger.exception("Retry rejected: config failed: %s", session_id)
                return False
            return await card.retry(config)

    async def shutdown(self, timeout: float) -> None:
        """録音中なら終え、動いているカードの確定を `timeout` 秒まで待つ。"""
        await self.stop_session()
        await self._registry.shutdown(timeout)

    def _create_card(self, session: RecordingSession) -> Card:
        return Card(
            session=session,
            vad=self._vad_factory(),
            sample_rate=self._sample_rate,
            segment_silence_sec=self._segment_silence_sec_fn(),
            config=self._transcriber_config_fn(),
            broadcaster=self._broadcaster,
            finalization_hook=self._finalization_hook,
            text_transform=self._text_transform,
            latency_hook=self._latency_hook,
            on_done=self._on_card_done,
            on_stalled=self._on_card_stalled,
        )

    async def _detach_recording(self) -> Card | None:
        """録音中のカードからマイクとタイムアウト監視を外して返す。"""
        card = self._recording_card
        if card is None:
            return None
        self._recording_card = None
        self._app_state.recording = False
        self._app_state.current_session = None
        if self._timeout_monitor is not None:
            await self._timeout_monitor.stop()
            self._timeout_monitor = None
        try:
            await self._audio_capture.stop_recording()
        except Exception:
            logger.exception("Audio capture stop failed: %s", card.session_id)
        return card

    async def _broadcast_stopped(
        self, card: Card, *, herdr_send_confirmed: bool
    ) -> None:
        await self._broadcaster.broadcast(
            "status",
            {
                "recording": False,
                "session_id": card.session_id,
                "herdr_send_confirmed": herdr_send_confirmed,
            },
        )

    async def _broadcast_start_failed(self) -> None:
        await self._broadcaster.broadcast("error", {"message": _START_FAILED_MESSAGE})

    async def _on_card_done(self, card: Card) -> None:
        self._registry.remove(card.session_id)
        self._retention.remove(card)

    async def _on_card_stalled(self, card: Card) -> None:
        await self._retention.add(card)

    async def _on_timeout(self) -> None:
        await self.stop_session(timed_out=True)
