"""STTエンジン仕様 (`SttEngineSpecPort`) の実装とレジストリ。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, override

from dictation.domain.ports import SttEngineSpecPort
from dictation.domain.stt_settings import GeminiSettings, MaiSettings
from dictation.infrastructure.stt.gemini_transcribe_client import (
    GeminiTranscribeClient,
)
from dictation.infrastructure.stt.mai_transcribe_client import MaiTranscribeClient

if TYPE_CHECKING:
    from dictation.domain.models import SttCredentials
    from dictation.domain.ports import SttClientPort


class MaiEngineSpec(SttEngineSpecPort[MaiSettings]):
    @property
    def name(self) -> str:
        return "mai"

    @property
    def settings_model(self) -> type[MaiSettings]:
        return MaiSettings

    @override
    def create(
        self,
        credentials: SttCredentials,
        *,
        sample_rate: int,
        settings: MaiSettings,
    ) -> SttClientPort:
        # sample_rate は WAV ヘッダに入っているため MAI では使わない。
        if not credentials.mai_endpoint or not credentials.mai_api_key:
            msg = "MAI Transcribe の endpoint / api_key が未設定です"
            raise ValueError(msg)
        return MaiTranscribeClient(
            endpoint=credentials.mai_endpoint,
            api_key=credentials.mai_api_key,
            locale=settings.locale,
            model_name=settings.model_name,
            transcribe_style=settings.transcribe_style,
        )


class GeminiEngineSpec(SttEngineSpecPort[GeminiSettings]):
    @property
    def name(self) -> str:
        return "gemini"

    @property
    def settings_model(self) -> type[GeminiSettings]:
        return GeminiSettings

    @override
    def create(
        self,
        credentials: SttCredentials,
        *,
        sample_rate: int,
        settings: GeminiSettings,
    ) -> SttClientPort:
        # sample_rate は WAV ヘッダに入っているため Gemini では使わない。
        if not credentials.vertex_sa_info or not credentials.vertex_project:
            msg = "Vertex AI のサービスアカウント / プロジェクトが未設定です"
            raise ValueError(msg)
        return GeminiTranscribeClient(
            sa_info=credentials.vertex_sa_info,
            project=credentials.vertex_project,
            location=settings.location,
            language_code=settings.language_code,
        )


STT_ENGINE_SPECS: dict[str, SttEngineSpecPort[Any]] = {
    spec.name: spec for spec in (MaiEngineSpec(), GeminiEngineSpec())
}
