"""MAI Transcribe SDK の実HTTPスタック(requests層)で異常応答を受けた場合の振る舞い。

`test_mai_transcribe_client.py` はSDKクライアント自体をモックするのに対し、
こちらはSDKが実際にHTTPを発行する層を `responses` で差し替える。
`azure-ai-transcription` SDK は `httpx` ではなく `requests` ベースの
`RequestsTransport` を使うため、`respx` (httpx専用) ではモックできない。
実クラウド通信もAPIキーも不要なので通常のテストとして実行できる。
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import TYPE_CHECKING

import requests
import responses

from dictation import (
    MaiSettings,
    SttCredentials,
    SttLatencyHookPort,
    create_stt_engine,
)
from dictation.domain.events import TranscriptionStalledEvent
from dictation.domain.stt_settings import SttRetryPolicy
from dictation.infrastructure.stt.specs import MaiEngineSpec

if TYPE_CHECKING:
    from dictation import SttEnginePort, SttEvent

_TRANSCRIBE_URL_PATTERN = re.compile(r".*/speechtotext/transcriptions:transcribe.*")
_SILENCE_PCM = b"\x00\x00" * 1600  # 0.1秒分の無音 (16kHz/16bit/mono)
_SAMPLE_RATE = 16000
_CREDS = SttCredentials(mai_endpoint="https://mai.example/", mai_api_key="k")


def _make_engine(
    queue: asyncio.Queue[SttEvent], *, timeout_sec: float = 60.0
) -> SttEnginePort:
    # ライブラリ側の再送は待ち時間が長いので行わない (分類と停止だけを見る)
    return MaiEngineSpec().create(
        queue,
        credentials=_CREDS,
        sample_rate=_SAMPLE_RATE,
        settings_fn=lambda: MaiSettings(timeout_sec=timeout_sec),
        retry_policy_fn=lambda: SttRetryPolicy(max_retries=0),
    )


async def _run(engine: SttEnginePort) -> None:
    await engine.start()
    engine.feed_audio(_SILENCE_PCM)
    await engine.flush(trim_before_sample=None, final=True)
    await engine.stop()


def _stalled(queue: asyncio.Queue[SttEvent]) -> TranscriptionStalledEvent:
    events = [queue.get_nowait() for _ in range(queue.qsize())]
    assert len(events) == 1, events
    assert isinstance(events[0], TranscriptionStalledEvent)
    return events[0]


class TestErrorResponses:
    async def _run_with_status(
        self, status: int, body: dict[str, str]
    ) -> TranscriptionStalledEvent:
        with responses.RequestsMock() as rsps:
            rsps.add(responses.POST, _TRANSCRIBE_URL_PATTERN, status=status, json=body)
            queue: asyncio.Queue[SttEvent] = asyncio.Queue()
            engine = _make_engine(queue)
            await _run(engine)
        assert engine.is_stalled
        return _stalled(queue)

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
            queue: asyncio.Queue[SttEvent] = asyncio.Queue()
            engine = _make_engine(queue)
            await _run(engine)

        stalled = _stalled(queue)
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
            queue: asyncio.Queue[SttEvent] = asyncio.Queue()
            engine = _make_engine(queue, timeout_sec=0.1)
            await _run(engine)
            # asyncio.wait_for のタイムアウトはスレッドの実行自体を中断しないため、
            # バックグラウンドのリクエスト送信が終わるまで待つ
            await asyncio.sleep(0.6)

        stalled = _stalled(queue)
        assert stalled.error_kind == "timeout"
        assert stalled.message == "timeout after 0.1s"


class TestLegacyFactory:
    async def test_create_stt_engine_classifies_like_spec(self) -> None:
        """後方互換ファクトリも同じエンジンで、401 を再送せず止まる"""
        with responses.RequestsMock() as rsps:
            rsps.add(responses.POST, _TRANSCRIBE_URL_PATTERN, status=401, json={})
            queue: asyncio.Queue[SttEvent] = asyncio.Queue()
            engine = create_stt_engine(
                queue,
                endpoint="https://mai.example/",
                api_key="dummy-key-for-test",
                sample_rate=_SAMPLE_RATE,
                locale_fn=lambda: "ja",
                model_name_fn=lambda: "MAI-Transcribe-2",
                transcribe_style_fn=lambda: "verbatim",
                timeout_sec_fn=lambda: 60.0,
            )
            await _run(engine)
            assert len(rsps.calls) == 1

        assert _stalled(queue).status_code == 401


class TestLatencyHook:
    async def test_hook_receives_failure_and_exception_is_swallowed(self) -> None:
        """5xx → succeeded=False で通知され、フックが例外を投げても録音は続く"""
        calls: list[dict[str, object]] = []

        class _Hook(SttLatencyHookPort):
            def on_stt_completed(self, **kwargs: object) -> None:
                calls.append(kwargs)
                raise RuntimeError("hook broken")

        with responses.RequestsMock() as rsps:
            rsps.add(responses.POST, _TRANSCRIBE_URL_PATTERN, status=503, json={})
            engine = MaiEngineSpec().create(
                asyncio.Queue(),
                credentials=_CREDS,
                sample_rate=_SAMPLE_RATE,
                settings_fn=MaiSettings,
                retry_policy_fn=lambda: SttRetryPolicy(max_retries=0),
                latency_hook=_Hook(),
            )
            await _run(engine)

        assert len(calls) == 1
        assert calls[0]["engine"] == "mai"
        assert calls[0]["phase"] == "stop"
        assert calls[0]["succeeded"] is False
