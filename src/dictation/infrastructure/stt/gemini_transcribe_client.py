from __future__ import annotations

from typing import TYPE_CHECKING, Any

import httpx
from google import genai
from google.genai import errors, types
from google.oauth2 import service_account

from dictation.domain.ports import SttClientPort

if TYPE_CHECKING:
    from dictation.domain.events import SttErrorKind

_MODEL = "gemini-3.5-transcribe"
_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]


class GeminiTranscribeClient(SttClientPort):
    """Vertex AI の Gemini Transcribe の STT クライアント。

    WAV を inline で送る。数分を超える長い区間は未検証 (必要なら Files API)。
    """

    def __init__(
        self,
        *,
        sa_info: dict[str, Any],
        project: str,
        location: str,
        language_code: str,
    ) -> None:
        credentials = service_account.Credentials.from_service_account_info(  # type: ignore[no-untyped-call]
            sa_info, scopes=_SCOPES
        )
        self._client = genai.Client(
            vertexai=True,
            project=project,
            location=location,
            credentials=credentials,
        )
        self._language_code = language_code

    @property
    def engine_name(self) -> str:
        return "gemini"

    def classify_error(self, exc: BaseException) -> tuple[SttErrorKind, int | None]:
        if isinstance(exc, errors.APIError):
            return "http", exc.code
        if isinstance(exc, httpx.TransportError):
            return "network", None
        if isinstance(exc, TimeoutError):
            return "timeout", None
        return "other", None

    def transcribe(self, wav: bytes) -> str:
        response = self._client.models.generate_content(
            model=_MODEL,
            contents=[types.Part.from_bytes(data=wav, mime_type="audio/wav")],
            config=types.GenerateContentConfig(
                audio_transcription_config=types.AudioTranscriptionConfig(
                    language_codes=[self._language_code]
                )
            ),
        )
        return response.text or ""
