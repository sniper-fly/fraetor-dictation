from __future__ import annotations

import io
from typing import TYPE_CHECKING

from azure.ai.transcription import TranscriptionClient
from azure.ai.transcription.models import (
    EnhancedModeProperties,
    TranscriptionContent,
    TranscriptionOptions,
)
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import (
    HttpResponseError,
    ServiceRequestError,
    ServiceResponseError,
)

from dictation.domain.ports import SttClientPort

if TYPE_CHECKING:
    from dictation.domain.events import SttErrorKind


class MaiTranscribeClient(SttClientPort):
    """MAI-Transcribe の STT クライアント。

    Azure Foundry の LLM Speech API へ WAV を送り、
    combined_phrases[0].text を認識結果とする。
    """

    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str,
        locale: str,
        model_name: str,
        transcribe_style: str,
    ) -> None:
        self._client = TranscriptionClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(api_key),
        )
        self._locale = locale
        self._model_name = model_name
        self._transcribe_style = transcribe_style

    @property
    def engine_name(self) -> str:
        return "mai"

    def classify_error(self, exc: BaseException) -> tuple[SttErrorKind, int | None]:
        if isinstance(exc, HttpResponseError):
            return "http", exc.status_code
        if isinstance(exc, ServiceRequestError | ServiceResponseError):
            return "network", None
        if isinstance(exc, TimeoutError):
            return "timeout", None
        return "other", None

    def transcribe(self, wav: bytes) -> str:
        enhanced_mode = EnhancedModeProperties()
        enhanced_mode["enabled"] = True
        enhanced_mode["model"] = self._model_name
        enhanced_mode["modelOptions"] = {"transcribeStyle": self._transcribe_style}
        options = TranscriptionOptions(
            locales=[self._locale],
            enhanced_mode=enhanced_mode,
        )
        request = TranscriptionContent(
            definition=options,
            audio=("audio.wav", io.BytesIO(wav), "audio/wav"),
        )
        result = self._client.transcribe(request)
        if result.combined_phrases:
            text = result.combined_phrases[0].text
            return text or ""
        return ""
