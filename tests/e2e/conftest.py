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
    STT_ENGINE_SPECS,
    AppState,
    FileAudioCapture,
    MaiSettings,
    RecordingSessionService,
    SSEBroadcaster,
    SttCredentials,
    SttRetryPolicy,
    TranscriberConfig,
    create_audio_capture,
    create_vad,
)
from tests.fakes import NoOpSessionFinalizationHook

if TYPE_CHECKING:
    from collections.abc import Callable

    from dictation import AudioCapturePort, SpeechActivityDetectorPort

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
    # 自動リトライは、止まる→再試行を確かめるテスト以外では起きない想定
    "max_retries": 3,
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
    """組み立て済みのサービスと、イベントを受けるキュー。

    `settings` は `transcriber_config_fn` が呼ばれた時点で読む値。書き換えると
    次に作るカード・次の手動再試行から効く。
    """

    service: RecordingSessionService
    events_queue: asyncio.Queue[dict[str, str]]
    settings: dict[str, float]

    @property
    def mai_timeout_sec(self) -> float:
        return self.settings["mai_timeout_sec"]


def build_harness(
    audio_capture: AudioCapturePort, settings: dict[str, float] | None = None
) -> Harness:
    """実VAD・実MAIで `RecordingSessionService` を組み立てる。

    `settings` は `_DEFAULTS` の上書き。
    """
    cfg = {**_DEFAULTS, **(settings or {})}
    broadcaster = SSEBroadcaster()
    credentials = SttCredentials(
        mai_endpoint=os.environ[_ENV_ENDPOINT], mai_api_key=os.environ[_ENV_API_KEY]
    )

    def transcriber_config_fn() -> TranscriberConfig:
        client = STT_ENGINE_SPECS["mai"].create(
            credentials,
            sample_rate=_SAMPLE_RATE,
            settings=MaiSettings(transcribe_style="verbatim"),
        )
        return TranscriberConfig(
            client=client,
            timeout_sec=cfg["mai_timeout_sec"],
            retry=SttRetryPolicy(max_retries=int(cfg["max_retries"])),
        )

    def vad_factory() -> SpeechActivityDetectorPort:
        return create_vad(
            sample_rate=_SAMPLE_RATE, threshold_fn=lambda: cfg["vad_threshold"]
        )

    service = RecordingSessionService(
        app_state=AppState(broadcaster=broadcaster),
        audio_capture=audio_capture,
        vad_factory=vad_factory,
        broadcaster=broadcaster,
        finalization_hook=NoOpSessionFinalizationHook(),
        transcriber_config_fn=transcriber_config_fn,
        retained_count_fn=lambda: 1,
        segment_silence_sec_fn=lambda: cfg["segment_silence_sec"],
        max_session_duration_sec_fn=lambda: cfg["max_session_duration_sec"],
        silence_timeout_sec_fn=lambda: cfg["silence_timeout_sec"],
        sample_rate=_SAMPLE_RATE,
    )
    return Harness(service, broadcaster.subscribe(), cfg)


async def collect_until(
    harness: Harness,
    events: list[dict[str, str]],
    done: Callable[[dict[str, str]], bool],
    *,
    timeout: float,
) -> None:
    """`done` を満たすイベントが届くまで `events` に集める。

    届かなければ `TimeoutError`。
    """

    async def collect() -> None:
        while True:
            event = await harness.events_queue.get()
            events.append(event)
            if done(event):
                return

    await asyncio.wait_for(collect(), timeout=timeout)


def is_end(event: dict[str, str]) -> bool:
    return event["event"] in ("session_end", "error")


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
    try:
        await harness.service.start_session()
        await collect_until(harness, events, is_end, timeout=session_end_wait_sec)
    finally:
        await harness.service.shutdown(timeout=harness.mai_timeout_sec)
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
