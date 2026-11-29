"""`MaiTranscribeClient` の送信1回 (`transcribe`) と例外の分類。

区間の切り出し・直列送信・リトライは `SegmentCutter` / `Transcriber` のテストにある。
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from azure.core.exceptions import (
    ClientAuthenticationError,
    HttpResponseError,
    ServiceRequestError,
    ServiceResponseError,
)

from dictation.infrastructure.stt.mai_transcribe_client import MaiTranscribeClient

_WAV = b"RIFF-dummy-wav"


def _make_client(
    *, transcribe_style: str = "verbatim"
) -> tuple[MaiTranscribeClient, MagicMock]:
    """MaiTranscribeClient と SDK モックを返す。"""
    with patch(
        "dictation.infrastructure.stt.mai_transcribe_client.TranscriptionClient"
    ) as mock_client_cls:
        client = MaiTranscribeClient(
            endpoint="https://mai.example/",
            api_key="test-key",
            locale="ja",
            model_name="MAI-Transcribe-2",
            transcribe_style=transcribe_style,
        )
    return client, mock_client_cls.return_value


def _result(*texts: str) -> MagicMock:
    result = MagicMock()
    result.combined_phrases = [MagicMock(text=text) for text in texts]
    return result


class TestTranscribe:
    def test_engine_name(self) -> None:
        client, _ = _make_client()

        assert client.engine_name == "mai"

    def test_sends_wav_with_locale_and_model(self) -> None:
        client, sdk = _make_client()
        sdk.transcribe.return_value = _result("認識結果テキスト")

        text = client.transcribe(_WAV)

        assert text == "認識結果テキスト"
        request = sdk.transcribe.call_args.args[0]
        assert request.audio[1].getvalue() == _WAV
        assert request.audio[2] == "audio/wav"
        # enhancedMode.model/modelOptions でモデルと出力スタイルを指定 (REST 仕様準拠)
        assert request.definition.locales == ["ja"]
        assert request.definition.enhanced_mode["model"] == "MAI-Transcribe-2"
        assert request.definition.enhanced_mode["enabled"] is True
        assert request.definition.enhanced_mode["modelOptions"] == {
            "transcribeStyle": "verbatim"
        }

    def test_clean_style_is_reflected(self) -> None:
        client, sdk = _make_client(transcribe_style="clean")
        sdk.transcribe.return_value = _result("x")

        client.transcribe(_WAV)

        request = sdk.transcribe.call_args.args[0]
        assert request.definition.enhanced_mode["modelOptions"] == {
            "transcribeStyle": "clean"
        }

    def test_empty_or_missing_phrases_return_empty_text(self) -> None:
        client, sdk = _make_client()
        none_text = MagicMock()
        none_text.combined_phrases = [MagicMock(text=None)]
        sdk.transcribe.side_effect = [_result(""), _result(), none_text]

        assert [client.transcribe(_WAV) for _ in range(3)] == ["", "", ""]

    def test_sdk_exception_propagates(self) -> None:
        """失敗は例外のまま返す (分類とリトライは文字起こし係)。"""
        client, sdk = _make_client()
        sdk.transcribe.side_effect = RuntimeError("API error")

        with pytest.raises(RuntimeError, match="API error"):
            client.transcribe(_WAV)


class TestClassifyError:
    """azure-core の実際の例外クラスで分類を確かめる。"""

    def test_http_response_error_is_http_with_status(self) -> None:
        client, _ = _make_client()
        response = MagicMock(status_code=503, reason="Service Unavailable")
        exc = HttpResponseError(message="unavailable", response=response)

        assert client.classify_error(exc) == ("http", 503)

    def test_authentication_error_subclass_is_http(self) -> None:
        client, _ = _make_client()
        response = MagicMock(status_code=401, reason="Unauthorized")
        exc = ClientAuthenticationError(message="unauthorized", response=response)

        assert client.classify_error(exc) == ("http", 401)

    def test_connection_errors_are_network(self) -> None:
        client, _ = _make_client()

        assert client.classify_error(
            ServiceRequestError("SSL: UNEXPECTED_EOF_WHILE_READING")
        ) == ("network", None)
        assert client.classify_error(ServiceResponseError("reset")) == (
            "network",
            None,
        )

    def test_timeout_and_unknown(self) -> None:
        client, _ = _make_client()

        assert client.classify_error(TimeoutError()) == ("timeout", None)
        assert client.classify_error(ValueError("x")) == ("other", None)
