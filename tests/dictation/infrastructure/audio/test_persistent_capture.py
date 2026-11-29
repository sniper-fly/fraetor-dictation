from __future__ import annotations

import asyncio
import gc
import weakref
from typing import TYPE_CHECKING, cast
from unittest.mock import MagicMock, patch

import pytest
import sounddevice

from dictation.infrastructure.audio.persistent_capture import (
    PersistentStreamCapture,
)

if TYPE_CHECKING:
    from collections.abc import Callable

_SAMPLE_RATE = 16000


class _CyclicStream:
    """`sd.RawInputStream` と同じく、コールバックでキャプチャと循環参照する。"""

    active = True

    def __init__(self, *, callback: Callable[..., object], **_: object) -> None:
        self.callback = callback

    def start(self) -> None:
        pass


@patch("dictation.infrastructure.audio.sounddevice_base.sd")
class TestPersistentStreamCapture:
    async def test_first_start_opens_stream_with_design_spec_params(
        self, mock_sd: MagicMock
    ) -> None:
        """design.md: 16kHz, 16-bit mono PCM"""
        capture = PersistentStreamCapture(_SAMPLE_RATE)

        await capture.start_recording(MagicMock())

        mock_sd.RawInputStream.assert_called_once_with(
            samplerate=_SAMPLE_RATE,
            channels=1,
            dtype="int16",
            callback=capture._audio_callback,
        )
        mock_sd.RawInputStream.return_value.start.assert_called_once()

    async def test_stream_reused_across_sessions(self, mock_sd: MagicMock) -> None:
        """常駐ストリーム: セッションをまたいでもストリームを作り直さない"""
        capture = PersistentStreamCapture(_SAMPLE_RATE)
        await capture.start_recording(MagicMock())
        await capture.stop_recording()

        await capture.start_recording(MagicMock())

        mock_sd.RawInputStream.assert_called_once()

    async def test_stop_recording_never_stops_or_closes_stream(
        self, mock_sd: MagicMock
    ) -> None:
        """録音停止でも stop()/close() は呼ばない
        (macOS CoreAudio デッドロック回避の根幹)"""
        capture = PersistentStreamCapture(_SAMPLE_RATE)
        await capture.start_recording(MagicMock())

        await capture.stop_recording()

        mock_sd.RawInputStream.return_value.stop.assert_not_called()
        mock_sd.RawInputStream.return_value.close.assert_not_called()
        assert capture._stream is not None

    async def test_open_failure_cleans_up_and_raises(self, mock_sd: MagicMock) -> None:
        """start() 失敗時はストリームを後始末して例外を伝播する"""
        mock_sd.RawInputStream.return_value.start.side_effect = RuntimeError(
            "no device"
        )
        capture = PersistentStreamCapture(_SAMPLE_RATE)

        with pytest.raises(RuntimeError, match="no device"):
            await capture.start_recording(MagicMock())

        mock_sd.RawInputStream.return_value.close.assert_called_once()
        assert capture._stream is None

    async def test_can_retry_after_open_failure(self, mock_sd: MagicMock) -> None:
        """開きそこねた場合、次の start_recording で再試行できる"""
        mock_sd.RawInputStream.return_value.start.side_effect = [
            RuntimeError("no device"),
            None,
        ]
        capture = PersistentStreamCapture(_SAMPLE_RATE)

        with pytest.raises(RuntimeError):
            await capture.start_recording(MagicMock())
        await capture.start_recording(MagicMock())

        assert capture._stream is not None

    async def test_reopens_without_closing_when_stream_becomes_inactive(
        self, mock_sd: MagicMock
    ) -> None:
        """PortAudio 側で無音 abort された (active=False) 場合、
        close()/stop() を呼ばずに (デッドロック回避) 新しいストリームへ差し替える"""
        capture = PersistentStreamCapture(_SAMPLE_RATE)
        await capture.start_recording(MagicMock())
        old_stream = cast("MagicMock", capture._stream)
        old_stream.active = False
        mock_sd.RawInputStream.reset_mock()
        new_stream = MagicMock()
        mock_sd.RawInputStream.return_value = new_stream

        await capture.start_recording(MagicMock())

        mock_sd.RawInputStream.assert_called_once()
        old_stream.close.assert_not_called()
        old_stream.stop.assert_not_called()
        assert capture._stream is new_stream

    async def test_stays_on_same_stream_while_active(self, mock_sd: MagicMock) -> None:
        """active なストリームはそのまま使い続ける (再オープンしない)"""
        capture = PersistentStreamCapture(_SAMPLE_RATE)
        await capture.start_recording(MagicMock())
        active_stream = cast("MagicMock", capture._stream)
        active_stream.active = True
        mock_sd.RawInputStream.reset_mock()

        await capture.start_recording(MagicMock())

        mock_sd.RawInputStream.assert_not_called()
        assert capture._stream is active_stream


@patch("dictation.infrastructure.audio.sounddevice_base.sd")
async def test_stream_survives_after_capture_is_discarded(mock_sd: MagicMock) -> None:
    """キャプチャを捨てても、開いたストリームは GC で回収されない。

    回収されると cffi のコールバックが解放され、動き続ける CoreAudio の
    IO スレッドがそれを呼んでプロセスが SIGSEGV で落ちる (E2E で発生)。
    """
    mock_sd.RawInputStream = _CyclicStream

    stream_ref = await _open_and_discard_capture()
    await asyncio.sleep(0)  # to_thread の完了コールバックが手放すまで進める
    gc.collect()

    assert stream_ref() is not None


async def _open_and_discard_capture() -> weakref.ref[_CyclicStream]:
    """常駐ストリームを開いたキャプチャを、この関数を抜けたら捨てる。"""
    capture = PersistentStreamCapture(_SAMPLE_RATE)
    await capture.start_recording(MagicMock())
    await capture.stop_recording()
    return weakref.ref(cast("_CyclicStream", capture._stream))


@patch("dictation.infrastructure.audio.persistent_capture.atexit")
@patch("dictation.infrastructure.audio.sounddevice_base.sd", MagicMock())
async def test_opening_stream_skips_sounddevice_cleanup_at_exit(
    mock_atexit: MagicMock,
) -> None:
    """常駐ストリームを開いたら、終了時に止める sounddevice の後始末を外す。

    残すと終了時の stop()/close() が既知のデッドロックを踏み、プロセスが固まる。
    """
    capture = PersistentStreamCapture(_SAMPLE_RATE)

    await capture.start_recording(MagicMock())

    mock_atexit.unregister.assert_called_once_with(sounddevice._exit_handler)


@patch("dictation.infrastructure.audio.persistent_capture.atexit")
@patch("dictation.infrastructure.audio.sounddevice_base.sd")
async def test_open_failure_keeps_sounddevice_cleanup(
    mock_sd: MagicMock, mock_atexit: MagicMock
) -> None:
    """開きそこねたら後始末は外さない (止めるべきストリームが無いため)。"""
    mock_sd.RawInputStream.return_value.start.side_effect = RuntimeError("no device")
    capture = PersistentStreamCapture(_SAMPLE_RATE)

    with pytest.raises(RuntimeError):
        await capture.start_recording(MagicMock())

    mock_atexit.unregister.assert_not_called()
