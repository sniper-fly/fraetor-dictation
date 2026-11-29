"""`Card` / `CardRegistry` / `StalledCardRetention` のテストで共有する偽物。"""

from __future__ import annotations

import io
import time
import wave
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from dictation.application.card import Card
from dictation.domain.models import RecordingSession, TranscriberConfig
from dictation.domain.ports import (
    EventBroadcasterPort,
    SpeechActivityDetectorPort,
    SttClientPort,
)
from dictation.domain.stt_settings import SttRetryPolicy
from tests.fakes import NoOpSessionFinalizationHook

if TYPE_CHECKING:
    import asyncio
    import threading
    from collections.abc import Callable

    from dictation.application.card import CardCallback
    from dictation.domain.events import SttErrorKind
    from dictation.domain.ports import (
        RecognizedTextTransformPort,
        SessionFinalizationHookPort,
    )

SAMPLE_RATE = 16000
# 無音区切りの監視がテスト中に勝手に発火しないよう、十分長い閾値にする。
_NEVER_FIRES_SEC = 3600.0

type Step = str | BaseException | Callable[[], str]


class FakeVad(SpeechActivityDetectorPort):
    def __init__(self) -> None:
        self.speech_time = time.monotonic()
        self.speech_start_sample: int | None = None

    @property
    def last_speech_time(self) -> float:
        return self.speech_time

    @property
    def last_speech_start_sample(self) -> int | None:
        return self.speech_start_sample

    def feed(self, pcm_bytes: bytes) -> None:
        pass


class FakeClient(SttClientPort):
    """`transcribe` が台本どおりに返す/投げる STT クライアント。"""

    def __init__(self, script: list[Step], *, name: str = "fake") -> None:
        self.script = script
        self.sent: list[bytes] = []
        self._name = name

    @property
    def engine_name(self) -> str:
        return self._name

    def transcribe(self, wav: bytes) -> str:
        with wave.open(io.BytesIO(wav), "rb") as wf:
            self.sent.append(wf.readframes(wf.getnframes()))
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        if callable(step):
            return step()
        return step

    def classify_error(self, exc: BaseException) -> tuple[SttErrorKind, int | None]:
        if isinstance(exc, ConnectionError):
            return "network", None
        return "other", None


def blocked_until(
    release: threading.Event, text: str = "遅い応答"
) -> Callable[[], str]:
    def run() -> str:
        release.wait(timeout=5)
        return text

    return run


class RecordingBroadcaster(EventBroadcasterPort):
    def __init__(self) -> None:
        self.messages: list[tuple[str, Any]] = []

    def subscribe(self) -> asyncio.Queue[dict[str, str]]:
        raise NotImplementedError

    def unsubscribe(self, queue: asyncio.Queue[dict[str, str]]) -> None:
        raise NotImplementedError

    async def broadcast(self, event: str, data: Any) -> None:
        self.messages.append((event, data))

    def names(self) -> list[str]:
        return [name for name, _ in self.messages]

    def of(self, event: str) -> list[Any]:
        return [data for name, data in self.messages if name == event]


def config(
    client: SttClientPort, *, max_retries: int = 0, timeout_sec: float = 10.0
) -> TranscriberConfig:
    return TranscriberConfig(
        client=client,
        timeout_sec=timeout_sec,
        retry=SttRetryPolicy(max_retries=max_retries),
    )


class CardKit:
    """カードと、その偽の部品一式。"""

    def __init__(
        self,
        client: SttClientPort,
        *,
        session_id: str = "s1",
        max_retries: int = 0,
        broadcaster: RecordingBroadcaster | None = None,
        finalization_hook: SessionFinalizationHookPort | None = None,
        text_transform: RecognizedTextTransformPort | None = None,
        on_done: CardCallback | None = None,
        on_stalled: CardCallback | None = None,
        retry_base_wait_sec: float = 0.0,
    ) -> None:
        self.vad = FakeVad()
        self.broadcaster = broadcaster or RecordingBroadcaster()
        self.hook = NoOpSessionFinalizationHook()
        self.card = Card(
            session=RecordingSession(id=session_id, started_at=datetime.now(tz=UTC)),
            vad=self.vad,
            sample_rate=SAMPLE_RATE,
            segment_silence_sec=_NEVER_FIRES_SEC,
            config=config(client, max_retries=max_retries),
            broadcaster=self.broadcaster,
            finalization_hook=finalization_hook or self.hook,
            text_transform=text_transform,
            on_done=on_done,
            on_stalled=on_stalled,
            retry_base_wait_sec=retry_base_wait_sec,
        )
        self._samples = 0

    def speak(self, pcm: bytes) -> None:
        """発話の PCM をマイクから流す (区切りはまだ入れない)。"""
        self.vad.speech_start_sample = self._samples
        self.card.feed(pcm)
        self._samples += len(pcm) // 2

    async def speak_and_cut(self, pcm: bytes) -> None:
        """発話の PCM を流し、無音区切りで1区間として切り出す。"""
        self.speak(pcm)
        await self.card._cutter._on_silence()
