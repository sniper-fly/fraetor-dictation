"""fraetor-dictation の最小利用例 (import・最小構築のスモークスクリプト)。"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from dictation import (
    STT_ENGINE_SPECS,
    AppState,
    MaiSettings,
    RecordingSessionService,
    SSEBroadcaster,
    SttCredentials,
    SttRetryPolicy,
    TranscriberConfig,
    create_audio_capture,
    create_vad,
)
from dictation.domain.ports import SessionFinalizationHookPort

if TYPE_CHECKING:
    from datetime import datetime

    from dictation.domain.models import RecordingSession
    from dictation.domain.ports import SpeechActivityDetectorPort


class NoOpSessionFinalizationHook(SessionFinalizationHookPort):
    async def on_session_finalized(
        self, session: RecordingSession, *, ended_at: datetime, timed_out: bool
    ) -> None:
        pass


def build_recording_session_service(
    *, mai_endpoint: str, mai_api_key: str, sample_rate: int = 16000
) -> RecordingSessionService:
    """dictationライブラリの主要コンポーネントを組み立てる最小構成例。"""
    broadcaster = SSEBroadcaster()
    credentials = SttCredentials(mai_endpoint=mai_endpoint, mai_api_key=mai_api_key)

    def transcriber_config_fn() -> TranscriberConfig:
        # カード作成時と手動再試行時に呼ばれる。呼ばれた時点の設定でエンジンを選び、
        # クライアントを作る (実際のホストでは設定画面の値を読む)。
        settings = MaiSettings()
        client = STT_ENGINE_SPECS["mai"].create(
            credentials, sample_rate=sample_rate, settings=settings
        )
        return TranscriberConfig(
            client=client, timeout_sec=settings.timeout_sec, retry=SttRetryPolicy()
        )

    def vad_factory() -> SpeechActivityDetectorPort:
        return create_vad(sample_rate=sample_rate, threshold_fn=lambda: 0.5)

    return RecordingSessionService(
        app_state=AppState(broadcaster=broadcaster),
        audio_capture=create_audio_capture(sample_rate=sample_rate),
        vad_factory=vad_factory,
        broadcaster=broadcaster,
        finalization_hook=NoOpSessionFinalizationHook(),
        transcriber_config_fn=transcriber_config_fn,
        # 止まったカード (手動再試行待ち) の声を何枚まで残すか
        retained_count_fn=lambda: 5,
        segment_silence_sec_fn=lambda: 1.5,
        max_session_duration_sec_fn=lambda: 600.0,
        silence_timeout_sec_fn=lambda: 120.0,
        sample_rate=sample_rate,
    )


async def main() -> None:
    service = build_recording_session_service(
        mai_endpoint="https://mai.example/", mai_api_key="dummy"
    )
    print(f"RecordingSessionService constructed: {service}")


if __name__ == "__main__":
    asyncio.run(main())
