"""録音済みWAVを「マイク入力」として、実VAD・実MAIで認識を検証するE2E。

環境変数が未設定ならスキップされる (`conftest.py` 参照)。音声ファイルの内容は
Fraetorの `tests/e2e/fixtures/audio/README.md` の想定発話と同じものを使う。
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import TYPE_CHECKING

import pytest

from tests.e2e.conftest import (
    build_harness,
    collect_until,
    is_end,
    recognized_texts,
    run_session,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from dictation import AudioCapturePort, FileAudioCapture

# 長文の session_end が届く最悪の時刻 = 録音が止まる上限 + 停止時に送信待ちの区間の
# 送信。
# 区間の切り出しは送信を待たないため、停止時点で未送信の区間が複数残りうる。ふつうは
# 1区間あたり1〜2.5秒で、残りの全区間の送信をタイムアウト1回分の待ちに収める
# (自動リトライが走るほどの通信障害は想定しない)。
_LONG_MAX_SESSION_SEC = 30
_LONG_MAI_TIMEOUT_SEC = 15.0

_TOGGLE_INTERVAL_SEC = 0.5
_TOGGLE_CYCLES = 3
# 06 の再生を始めてから中止するまで。最初の文の途中で中止する。
_CANCEL_AFTER_SEC = 3.0
# 必ずタイムアウトして止まる短さ (MAI の応答は1秒以上かかる)。
_STALLING_TIMEOUT_SEC = 0.05


class TestRealAudio:
    async def test_normal_speech_is_recognized_and_session_ends(
        self, file_capture: Callable[[str], FileAudioCapture]
    ) -> None:
        """01: 発話が検知され、無音タイムアウトで自動停止し、認識結果が非空"""
        events = await run_session(file_capture("01_normal_speech.wav"))

        assert [e["event"] for e in events][-1] == "session_end"
        assert json.loads(events[-1]["data"])["stalled"] is False
        texts = recognized_texts(events)
        assert texts, "recognized イベントが1件も届かなかった"
        print(f"\n[認識結果] {' / '.join(texts)}")

    async def test_long_speech_all_sentences_survive_incremental_flush(
        self, file_capture: Callable[[str], FileAudioCapture]
    ) -> None:
        """06: 長文を無音区切りで逐次flushしても、全文が失われず届く

        文間のポーズ (実測0.71〜0.87秒) より短く、文中の息継ぎ (実測最大0.29秒)
        より長い0.45秒で区切り、複数回のflushを確実に起こす。
        """
        events = await run_session(
            file_capture("06_long_speech.wav"),
            settings={
                "segment_silence_sec": 0.45,
                "silence_timeout_sec": 5,
                "max_session_duration_sec": _LONG_MAX_SESSION_SEC,
                "mai_timeout_sec": _LONG_MAI_TIMEOUT_SEC,
            },
            session_end_wait_sec=_LONG_MAX_SESSION_SEC + _LONG_MAI_TIMEOUT_SEC,
        )

        recognized = [
            json.loads(e["data"]) for e in events if e["event"] == "recognized"
        ]
        assert len(recognized) >= 2, "複数回のflushが発生するはず"
        full_text = "".join(r["text"] for r in recognized)
        for keyword in ["定例会議", "進捗", "課題", "スケジュール", "よろしく"]:
            assert keyword in full_text, f"'{keyword}' を含む文が失われた: {full_text}"
        print(f"\n[認識結果] {' / '.join(r['text'] for r in recognized)}")

    async def test_multiple_utterances_with_short_pause_stay_in_one_session(
        self, file_capture: Callable[[str], FileAudioCapture]
    ) -> None:
        """02: 短いポーズでは無音タイムアウトが発動せず、セッションが継続する"""
        events = await run_session(file_capture("02_multiple_utterances.wav"))

        status = [
            json.loads(e["data"])["recording"] for e in events if e["event"] == "status"
        ]
        # 途中で誤って停止/再開していれば3件以上になる。
        assert status == [True, False]
        print(f"\n[認識結果] {' / '.join(recognized_texts(events))}")

    async def test_multiple_utterances_are_flushed_as_separate_segments(
        self, file_capture: Callable[[str], FileAudioCapture]
    ) -> None:
        """02: 発話間のポーズで逐次flushされ、1セッション中に複数recognizedが届く

        ポーズの実測値(約1秒)のばらつきに関わらず確実に区切れるよう、
        `segment_silence_sec` を0.3秒にする。
        """
        events = await run_session(
            file_capture("02_multiple_utterances.wav"),
            settings={"segment_silence_sec": 0.3},
        )

        recognized = [
            json.loads(e["data"]) for e in events if e["event"] == "recognized"
        ]
        assert len(recognized) >= 2
        assert len({r["session_id"] for r in recognized}) == 1
        assert [r["chunk_index"] for r in recognized] == list(range(len(recognized)))

    async def test_no_utterance_is_lost_when_flush_overlaps_next_utterance(
        self, file_capture: Callable[[str], FileAudioCapture]
    ) -> None:
        """02: 1つ目の区間の送信中に次の発話が始まっても、両方の発話が残る

        発話の切れ目は1箇所(実測1.15秒)。`segment_silence_sec` を0.5秒にして
        1つ目の直後に区間を切り出させると、MAIの応答(1〜2.5秒)が返る前に2つ目が
        始まり、録音中に2つ目の区間も切り出される。切り出しは送信を待たないので、
        2つ目は1つ目の送信の成功を待って送られる。
        「flushが上書きされた発話開始位置を使って前の発話を消す」既知バグの回帰確認。
        """
        events = await run_session(
            file_capture("02_multiple_utterances.wav"),
            settings={"segment_silence_sec": 0.5},
        )

        full_text = "".join(recognized_texts(events))
        assert "明日" in full_text, f"1つ目の発話が失われた: {full_text}"
        assert "午後" in full_text, f"2つ目の発話が失われた: {full_text}"

    async def test_short_utterance_is_recognized(
        self, file_capture: Callable[[str], FileAudioCapture]
    ) -> None:
        """04: 短い発話でもVAD/STTが機能する"""
        events = await run_session(file_capture("04_short_utterance.wav"))

        texts = recognized_texts(events)
        assert texts, "短い発話が認識されなかった"
        print(f"\n[認識結果] {' / '.join(texts)}")

    async def test_silence_only_is_not_detected_as_speech(
        self, file_capture: Callable[[str], FileAudioCapture]
    ) -> None:
        """03: 無音のみの音声ではVADが誤検知せず、タイムアウトで自動停止する"""
        events = await run_session(file_capture("03_silence_only.wav"))

        assert events[-1]["event"] == "session_end"
        assert not recognized_texts(events), "無音でrecognizedが発生した(誤検知)"

    @pytest.mark.skipif(
        sys.platform != "linux",
        reason=(
            "デバイスを壊す手段が ALSA_CONFIG_PATH (Linux の ALSA) で、"
            "macOS の CoreAudio には効かない。error 配信の経路は単体テスト "
            "test_stream_open_failure_broadcasts_error で確かめる"
        ),
    )
    async def test_missing_audio_device_broadcasts_error(
        self, broken_audio_capture: AudioCapturePort
    ) -> None:
        """マイクデバイスが開けない状態で録音開始 → errorイベントが配信される"""
        events = await run_session(broken_audio_capture, session_end_wait_sec=10)

        assert events[-1]["event"] == "error"
        assert "失敗" in events[-1]["data"]

    async def test_repeated_start_stop_on_real_device_does_not_fail(
        self, real_audio_capture: AudioCapturePort
    ) -> None:
        """実マイクのストリームを開閉する録音開始→停止を連続しても、失敗しない

        `PerSessionStreamCapture` がセッションごとにストリームを開閉する実装の
        ライフサイクルを、`FileAudioCapture` ではなく実デバイスで検証する。
        """
        harness = build_harness(real_audio_capture)

        for _ in range(_TOGGLE_CYCLES):
            await harness.service.start_session()
            await asyncio.sleep(_TOGGLE_INTERVAL_SEC)
            await harness.service.stop_session()
            await asyncio.sleep(_TOGGLE_INTERVAL_SEC)
        await harness.service.shutdown(timeout=harness.mai_timeout_sec)

        events = []
        while not harness.events_queue.empty():
            events.append(harness.events_queue.get_nowait())
        status = [
            json.loads(e["data"])["recording"] for e in events if e["event"] == "status"
        ]
        assert status == [True, False] * _TOGGLE_CYCLES
        assert not [e for e in events if e["event"] == "error"]


def _data(event: dict[str, str]) -> dict[str, object]:
    data: dict[str, object] = json.loads(event["data"])
    return data


class TestStallAndRetry:
    async def test_cancel_while_recording_then_retry_finalizes(
        self, file_capture: Callable[[str], FileAudioCapture]
    ) -> None:
        """06: 録音中に中止 → 止まったカード → 再試行で残りの区間を送って確定する"""
        harness = build_harness(file_capture("06_long_speech.wav"))
        events: list[dict[str, str]] = []
        try:
            await harness.service.start_session()
            status = _data(await harness.events_queue.get())
            session_id = str(status["session_id"])
            await asyncio.sleep(_CANCEL_AFTER_SEC)

            assert await harness.service.cancel_session(session_id)
            await collect_until(harness, events, is_end, timeout=10)

            assert _data(events[-1]) == {"session_id": session_id, "stalled": True}
            stalled = [
                _data(e) for e in events if e["event"] == "transcription_stalled"
            ]
            assert [s["error_kind"] for s in stalled] == ["cancelled"]
            stopped = [_data(e) for e in events if e["event"] == "status"]
            assert stopped == [
                {
                    "recording": False,
                    "session_id": session_id,
                    "herdr_send_confirmed": False,
                }
            ], "中止でマイクが外れ、停止の status が出る"

            assert await harness.service.retry_session(session_id)
            await collect_until(
                harness, events, is_end, timeout=harness.mai_timeout_sec
            )
        finally:
            await harness.service.shutdown(timeout=harness.mai_timeout_sec)

        assert _data(events[-1]) == {
            "session_id": session_id,
            "stalled": False,
            "retried_manually": True,
        }
        recognized = [_data(e) for e in events if e["event"] == "recognized"]
        assert recognized, "中止までの発話が再試行で文字になるはず"
        assert [r["chunk_index"] for r in recognized] == list(range(len(recognized)))
        print(f"\n[認識結果] {' / '.join(str(r['text']) for r in recognized)}")

    async def test_stall_by_timeout_then_retry_with_new_settings(
        self, file_capture: Callable[[str], FileAudioCapture]
    ) -> None:
        """04: タイムアウトで止まる → 設定を直して再試行 → 押した時点の設定で確定する"""
        harness = build_harness(
            file_capture("04_short_utterance.wav"),
            settings={"mai_timeout_sec": _STALLING_TIMEOUT_SEC, "max_retries": 0},
        )
        events: list[dict[str, str]] = []
        try:
            await harness.service.start_session()
            await collect_until(harness, events, is_end, timeout=30)
            session_end = _data(events[-1])
            assert session_end["stalled"] is True
            stalled = [
                _data(e) for e in events if e["event"] == "transcription_stalled"
            ]
            assert [s["error_kind"] for s in stalled] == ["timeout"]

            harness.settings["mai_timeout_sec"] = 60
            assert await harness.service.retry_session(str(session_end["session_id"]))
            await collect_until(harness, events, is_end, timeout=60)
        finally:
            await harness.service.shutdown(timeout=60)

        assert _data(events[-1])["retried_manually"] is True
        texts = recognized_texts(events)
        assert texts, "再試行で短い発話が認識されるはず"
        print(f"\n[認識結果] {' / '.join(texts)}")
