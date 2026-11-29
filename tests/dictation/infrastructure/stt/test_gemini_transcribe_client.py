"""`GeminiTranscribeClient` の送信1回 (`transcribe`) と例外の分類。"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
from google.genai import errors

from dictation.infrastructure.stt.gemini_transcribe_client import (
    GeminiTranscribeClient,
)

_WAV = b"RIFF-dummy-wav"


def _make_client() -> tuple[GeminiTranscribeClient, MagicMock]:
    with (
        patch(
            "dictation.infrastructure.stt.gemini_transcribe_client.genai.Client"
        ) as client_cls,
        patch("dictation.infrastructure.stt.gemini_transcribe_client.service_account"),
    ):
        client = GeminiTranscribeClient(
            sa_info={"type": "service_account"},
            project="proj",
            location="us",
            language_code="ja-JP",
        )
    return client, client_cls


class TestTranscribe:
    def test_engine_name(self) -> None:
        client, _ = _make_client()

        assert client.engine_name == "gemini"

    def test_sends_wav_with_language_to_transcribe_model(self) -> None:
        client, client_cls = _make_client()
        sdk = client_cls.return_value
        sdk.models.generate_content.return_value = MagicMock(text="こんにちは")

        text = client.transcribe(_WAV)

        assert text == "こんにちは"
        kwargs = sdk.models.generate_content.call_args.kwargs
        assert kwargs["model"] == "gemini-3.5-transcribe"
        part = kwargs["contents"][0]
        assert part.inline_data.mime_type == "audio/wav"
        assert part.inline_data.data == _WAV
        assert kwargs["config"].audio_transcription_config.language_codes == ["ja-JP"]

    def test_client_is_created_for_vertex_with_given_location(self) -> None:
        _, client_cls = _make_client()

        kwargs = client_cls.call_args.kwargs
        assert kwargs["vertexai"] is True
        assert kwargs["project"] == "proj"
        assert kwargs["location"] == "us"

    def test_silence_only_result_is_empty_text(self) -> None:
        """無音のみの音声では text が None で返り、空文字に正規化される。"""
        client, client_cls = _make_client()
        client_cls.return_value.models.generate_content.return_value = MagicMock(
            text=None
        )

        assert client.transcribe(_WAV) == ""


class TestClassifyError:
    """google-genai / httpx の実際の例外クラスで分類を確かめる。"""

    def test_api_errors_are_http_with_code(self) -> None:
        client, _ = _make_client()
        body = {"error": {"code": 0, "message": "m", "status": "S"}}

        assert client.classify_error(errors.ClientError(401, body)) == ("http", 401)
        assert client.classify_error(errors.ClientError(429, body)) == ("http", 429)
        assert client.classify_error(errors.ServerError(503, body)) == ("http", 503)

    def test_transport_errors_are_network(self) -> None:
        client, _ = _make_client()

        assert client.classify_error(
            httpx.ConnectError("SSL: UNEXPECTED_EOF_WHILE_READING")
        ) == ("network", None)
        assert client.classify_error(httpx.ReadTimeout("read")) == ("network", None)

    def test_timeout_and_unknown(self) -> None:
        client, _ = _make_client()

        assert client.classify_error(TimeoutError()) == ("timeout", None)
        assert client.classify_error(ValueError("x")) == ("other", None)
