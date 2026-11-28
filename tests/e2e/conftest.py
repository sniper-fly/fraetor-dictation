"""実音声・実STTを使うE2Eテストの共通部品。

HTTPサーバーもプロセス起動も使わず、`RecordingSessionService` をプロセス内で
直接組み立てて動かす。音声は `FileAudioCapture` でWAVを実時間再生し、VADは
実物のSilero、STTは実クラウドのMAI Transcribeを使う。

音声は本人の声を含むため公開リポジトリに置かない。次の環境変数で受け取り、
未設定の環境 (公開CI等) ではこのディレクトリのテストをスキップする。

- `FRAETOR_DICTATION_AUDIO_DIR`: WAV (16kHz/16bit/mono) を置いたフォルダ
- `FRAETOR_DICTATION_MAI_ENDPOINT` / `FRAETOR_DICTATION_MAI_API_KEY`
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import pytest

from dictation import (
    AppState,
    AudioPipelineCoordinator,
    FileAudioCapture,
    RecordingSessionService,
    SegmentAccumulator,
    SSEBroadcaster,
    SttEventRelay,
    TranscriptionJobRunner,
    create_audio_capture,
    create_stt_engine,
    create_vad,
)
from tests.fakes import NoOpSessionFinalizationHook

if TYPE_CHECKING:
    from collections.abc import Callable

    from dictation import AudioCapturePort, SpeechActivityDetectorPort, SttEnginePort
    from dictation.domain.events import SttEvent

_ENV_AUDIO_DIR = "FRAETOR_DICTATION_AUDIO_DIR"
_ENV_ENDPOINT = "FRAETOR_DICTATION_MAI_ENDPOINT"
_ENV_API_KEY = "FRAETOR_DICTATION_MAI_API_KEY"

_SAMPLE_RATE = 16000
# 既定値は、短い音声 (最長12秒) の1セッションが数十秒で終わるように選ぶ。
_DEFAULTS: dict[str, float] = {
    "max_session_duration_sec": 20,
    "silence_timeout_sec": 3,
    "segment_silence_sec": 1.0,
    "mai_timeout_sec": 60,
    "vad_threshold": 0.5,
}
# 通常の短い音声向けの、session_end を待つ上限。
SESSION_END_WAIT_SEC = 30.0


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """このディレクトリのテストに、実時間再生を許す長いタイムアウトを付ける。"""
    for item in items:
        if Path(__file__).parent in Path(item.fspath).parents:
            item.add_marker(pytest.mark.timeout(180))


@pytest.fixture(autouse=True)
def _require_e2e_environment() -> None:
    missing = [
        name
        for name in (_ENV_AUDIO_DIR, _ENV_ENDPOINT, _ENV_API_KEY)
        if not os.environ.get(name)
    ]
    if missing:
        pytest.skip(f"E2Eの環境変数が未設定です: {missing}")


def audio_path(wav_filename: str) -> Path:
    path = Path(os.environ[_ENV_AUDIO_DIR]) / wav_filename
    if not path.exists():
        pytest.skip(f"音声ファイルがありません: {path}")
    return path


class Harness(NamedTuple):
    """組み立て済みのサービスと、イベントを受けるキュー。"""

    service: RecordingSessionService
    transcription_runner: TranscriptionJobRunner
    events_queue: asyncio.Queue[dict[str, str]]
    mai_timeout_sec: float


def build_harness(
    audio_capture: AudioCapturePort, settings: dict[str, float] | None = None
) -> Harness:
    """実VAD・実MAIで `RecordingSessionService` を組み立てる。

    `settings` は `_DEFAULTS` の上書き。
    """
    cfg = {**_DEFAULTS, **(settings or {})}
    broadcaster = SSEBroadcaster()
    app_state = AppState(broadcaster=broadcaster)

    def stt_engine_factory(queue: asyncio.Queue[SttEvent]) -> SttEnginePort:
        return create_stt_engine(
            queue,
            endpoint=os.environ[_ENV_ENDPOINT],
            api_key=os.environ[_ENV_API_KEY],
            sample_rate=_SAMPLE_RATE,
            locale_fn=lambda: "ja",
            model_name_fn=lambda: "MAI-Transcribe-2",
            transcribe_style_fn=lambda: "verbatim",
            timeout_sec_fn=lambda: cfg["mai_timeout_sec"],
        )

    def vad_factory() -> SpeechActivityDetectorPort:
        return create_vad(
            sample_rate=_SAMPLE_RATE, threshold_fn=lambda: cfg["vad_threshold"]
        )

    accumulator = SegmentAccumulator(broadcaster)
    transcription_runner = TranscriptionJobRunner(
        app_state,
        accumulator,
        NoOpSessionFinalizationHook(),
        retained_sessions_fn=lambda: 1,
    )
    service = RecordingSessionService(
        app_state,
        AudioPipelineCoordinator(
            audio_capture,
            stt_engine_factory,
            vad_factory,
            segment_silence_sec_fn=lambda: cfg["segment_silence_sec"],
        ),
        SttEventRelay(app_state, accumulator),
        transcription_runner,
        max_session_duration_sec_fn=lambda: cfg["max_session_duration_sec"],
        silence_timeout_sec_fn=lambda: cfg["silence_timeout_sec"],
    )
    return Harness(
        service, transcription_runner, broadcaster.subscribe(), cfg["mai_timeout_sec"]
    )


async def run_session(
    audio_capture: AudioCapturePort,
    *,
    settings: dict[str, float] | None = None,
    session_end_wait_sec: float = SESSION_END_WAIT_SEC,
) -> list[dict[str, str]]:
    """録音開始から session_end (または error) までのイベントを集めて返す。

    届かなければ `TimeoutError`。
    """
    harness = build_harness(audio_capture, settings)
    events: list[dict[str, str]] = []

    async def collect() -> None:
        while True:
            event = await harness.events_queue.get()
            events.append(event)
            if event["event"] in ("session_end", "error"):
                return

    try:
        await harness.service.start_session()
        await asyncio.wait_for(collect(), timeout=session_end_wait_sec)
    finally:
        await harness.service.stop_session()
        await harness.transcription_runner.shutdown(timeout=harness.mai_timeout_sec)
    return events


def recognized_texts(events: list[dict[str, str]]) -> list[str]:
    return [json.loads(e["data"])["text"] for e in events if e["event"] == "recognized"]


@pytest.fixture
def broken_audio_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AudioCapturePort:
    """存在しないALSAカードを指す設定で、実デバイスのオープンを必ず失敗させる。"""
    conf_path = tmp_path / "broken_asound.conf"
    conf_path.write_text(
        "pcm.!default {\n    type hw\n    card 9999\n}\n"
        "ctl.!default {\n    type hw\n    card 9999\n}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ALSA_CONFIG_PATH", str(conf_path))
    return create_audio_capture(sample_rate=_SAMPLE_RATE)


@pytest.fixture
def real_audio_capture() -> AudioCapturePort:
    """実マイクデバイスを開くキャプチャ (実デバイスのストリーム開閉の検証用)。"""
    return create_audio_capture(sample_rate=_SAMPLE_RATE)


@pytest.fixture
def file_capture() -> Callable[[str], FileAudioCapture]:
    def make(wav_filename: str) -> FileAudioCapture:
        return FileAudioCapture(audio_path(wav_filename), sample_rate=_SAMPLE_RATE)

    return make
