"""MAI Transcribe SDK の実HTTPスタック(requests層)で異常応答を受けた場合の振る舞い。

`test_mai_transcribe_client.py` はSDKクライアント自体をモックするのに対し、
こちらはSDKが実際にHTTPを発行する層を `responses` で差し替え、spec で作った
クライアントを文字起こし係 (`Transcriber`) から送る。
`azure-ai-transcription` SDK は `httpx` ではなく `requests` ベースの
`RequestsTransport` を使うため、`respx` (httpx専用) ではモックできない。
実クラウド通信もAPIキーも不要なので通常のテストとして実行できる。
"""

from __future__ import annotations

import asyncio
import io
import re
import time
import wave

import requests
import responses

from dictation import (
    MaiSettings,
    SttCredentials,
    SttLatencyHookPort,
    TranscriberConfig,
)
from dictation.application.chunk_queue import ChunkQueue
from dictation.application.transcriber import Transcriber
from dictation.domain.events import SttEvent, TranscriptionStalledEvent
from dictation.domain.models import Chunk
from dictation.domain.stt_settings import SttRetryPolicy
from dictation.infrastructure.stt.specs import MaiEngineSpec

_TRANSCRIBE_URL_PATTERN = re.compile(r".*/speechtotext/transcriptions:transcribe.*")
_SAMPLE_RATE = 16000
_CREDS = SttCredentials(mai_endpoint="https://mai.example/", mai_api_key="k")


def _silence_wav() -> bytes:
    """0.1秒分の無音 (16kHz/16bit/mono) の WAV。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(_SAMPLE_RATE)
        wf.writeframes(b"\x00\x00" * 1600)
    return buf.getvalue()


async def _send_one_chunk(
    *, timeout_sec: float = 60.0, latency_hook: SttLatencyHookPort | None = None
) -> list[SttEvent]:
    """1区間を、再送なし (分類と停止だけを見る) で送り、結果キューの中身を返す。"""
    client = MaiEngineSpec().create(
        _CREDS, sample_rate=_SAMPLE_RATE, settings=MaiSettings()
    )
    chunk_queue = ChunkQueue()
    chunk_queue.put(Chunk(chunk_index=0, wav=_silence_wav(), phase="stop"))
    chunk_queue.close()
    results: asyncio.Queue[SttEvent] = asyncio.Queue()
    transcriber = Transcriber(
        chunk_queue=chunk_queue,
        config=TranscriberConfig(
            client=client,
            timeout_sec=timeout_sec,
            retry=SttRetryPolicy(max_retries=0),
        ),
        results=results,
        latency_hook=latency_hook,
    )
    drained = await transcriber.run()
    assert drained is False
    assert len(chunk_queue) == 1, "止まった区間はキューに残る"
    return [results.get_nowait() for _ in range(results.qsize())]


def _stalled(events: list[SttEvent]) -> TranscriptionStalledEvent:
    assert len(events) == 1, events
    assert isinstance(events[0], TranscriptionStalledEvent)
    return events[0]


class TestErrorResponses:
    async def _run_with_status(
        self, status: int, body: dict[str, str]
    ) -> TranscriptionStalledEvent:
        with responses.RequestsMock() as rsps:
            rsps.add(responses.POST, _TRANSCRIBE_URL_PATTERN, status=status, json=body)
            events = await _send_one_chunk()
        return _stalled(events)

    async def test_unauthorized_response_is_classified_as_http_401(self) -> None:
        """401応答 → 例外は伝播せず、http/401 で止まる"""
        stalled = await self._run_with_status(401, {"error": "unauthorized"})
        assert (stalled.error_kind, stalled.status_code) == ("http", 401)

    async def test_rate_limited_response_is_classified_as_http_429(self) -> None:
        """429応答 → http/429 で止まる (ライブラリ側では再送対象)"""
        stalled = await self._run_with_status(429, {"error": "too many requests"})
        assert (stalled.error_kind, stalled.status_code) == ("http", 429)

    async def test_server_error_response_is_classified_as_http_503(self) -> None:
        """5xx応答 → azure-core 自身の再送を経て、http/503 で止まる"""
        stalled = await self._run_with_status(503, {"error": "service unavailable"})
        assert (stalled.error_kind, stalled.status_code) == ("http", 503)

    async def test_connection_error_is_classified_as_network(self) -> None:
        """接続断 (SSL EOF 相当) → azure-core の ServiceRequestError → network"""
        with responses.RequestsMock() as rsps:
            rsps.add(
                responses.POST,
                _TRANSCRIBE_URL_PATTERN,
                body=requests.exceptions.ConnectionError(
                    "SSL: UNEXPECTED_EOF_WHILE_READING"
                ),
            )
            events = await _send_one_chunk()

        stalled = _stalled(events)
        assert (stalled.error_kind, stalled.status_code) == ("network", None)
        assert "UNEXPECTED_EOF_WHILE_READING" in stalled.message

    async def test_timeout_is_classified_as_timeout(self) -> None:
        """タイムアウト超過 → timeout で止まる"""

        def _slow_response(request: object) -> tuple[int, dict[str, str], str]:
            time.sleep(0.5)
            return (200, {}, "{}")

        with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
            rsps.add_callback(
                responses.POST, _TRANSCRIBE_URL_PATTERN, callback=_slow_response
            )
            events = await _send_one_chunk(timeout_sec=0.1)
            # asyncio.wait_for のタイムアウトはスレッドの実行自体を中断しないため、
            # バックグラウンドのリクエスト送信が終わるまで待つ
            await asyncio.sleep(0.6)

        stalled = _stalled(events)
        assert stalled.error_kind == "timeout"
        assert stalled.message == "timeout after 0.1s"


class TestLatencyHook:
    async def test_hook_receives_failure_and_exception_is_swallowed(self) -> None:
        """5xx → succeeded=False で通知され、フックが例外を投げても止まらない"""
        calls: list[dict[str, object]] = []

        class _Hook(SttLatencyHookPort):
            def on_stt_completed(self, **kwargs: object) -> None:
                calls.append(kwargs)
                raise RuntimeError("hook broken")

        with responses.RequestsMock() as rsps:
            rsps.add(responses.POST, _TRANSCRIBE_URL_PATTERN, status=503, json={})
            events = await _send_one_chunk(latency_hook=_Hook())

        assert _stalled(events).status_code == 503
        assert len(calls) == 1
        assert calls[0]["engine"] == "mai"
        assert calls[0]["phase"] == "stop"
        assert calls[0]["succeeded"] is False
