from __future__ import annotations

import asyncio
import atexit
import logging
from typing import TYPE_CHECKING

import sounddevice as sd

from dictation.infrastructure.audio.sounddevice_base import SounddeviceCaptureBase

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

# 開いた常駐ストリームをプロセス終了まで参照し続ける。sounddevice の
# `RawInputStream` は閉じずに捨てられても PortAudio のストリームを止めないため、
# キャプチャのインスタンスが先に捨てられて GC がストリーム (と cffi の
# コールバック) を回収すると、CoreAudio の IO スレッドが解放済みの
# コールバックを呼んでプロセスが SIGSEGV で落ちる。
_KEEP_ALIVE_STREAMS: list[sd.RawInputStream] = []


def _skip_portaudio_cleanup_at_exit() -> None:
    """sounddevice が終了時にストリームを止める後始末 (`_exit_handler`) を外す。

    `_exit_handler` は終了時に開いているストリームを `stop()`/`close()` し、
    `Pa_Terminate()` を呼ぶ。常駐ストリームではこれが既知の ABBA デッドロックを
    踏み、プロセスが終了処理で固まる (E2E で発生)。デバイスはプロセス終了時に
    OS が回収するため外してよい。`_exit_handler` は sounddevice の非公開名で、
    無くなっていたら何もしない (固まりうる元の挙動に戻るだけ)。
    """
    handler = getattr(sd, "_exit_handler", None)
    if callable(handler):
        atexit.unregister(handler)


class PersistentStreamCapture(SounddeviceCaptureBase):
    """ストリームを常駐させる実装 (macOS 用)。

    macOS の PortAudio (CoreAudio バックエンド, v19.7.0 時点) には、
    `stream.stop()/close()` が CoreAudio IO スレッドのリスナー発火と重なると
    ABBA デッドロックしてプロセス全体が固まる既知のバグがある。
    このためストリームは初回録音時に一度だけ開き、プロセス終了まで閉じない
    (終了時も sounddevice の後始末を外し、OS がデバイスを回収する)。
    録音 ON/OFF はシンク差し替えのみで行う。

    トレードオフ: 初回録音以降、マイクが常時オープンになる
    (macOS ではマイク使用中インジケータが点灯し続ける)。

    CoreAudio 側の要因 (省電力・デバイス切断等) でストリームが PortAudio 側
    から無音で abort されることがある。`start_recording` の度に
    `stream.active` を確認し、非アクティブなら (close() は呼ばずに) 再オープン
    することで自己修復する。
    """

    def __init__(self, sample_rate: int) -> None:
        super().__init__(sample_rate)
        self._stream: sd.RawInputStream | None = None

    async def start_recording(self, sink: Callable[[bytes], object]) -> None:
        if self._stream is not None and not self._stream.active:
            # コールバック例外等で PortAudio が無音で abort した状態。
            # 既知の stop()/close() デッドロックバグを踏まないよう、古い
            # ストリームは明示的に停止/close せず参照を捨てて再オープンする。
            logger.warning("Persistent audio stream became inactive; reopening")
            self._stream = None
        if self._stream is None:
            self._stream = await asyncio.to_thread(self._open_stream)
            _KEEP_ALIVE_STREAMS.append(self._stream)
            _skip_portaudio_cleanup_at_exit()
            logger.info("Persistent audio stream opened (rate=%d)", self._sample_rate)
        self._sink = sink
        logger.info("Audio capture started (rate=%d)", self._sample_rate)

    async def stop_recording(self) -> None:
        self._sink = None
        logger.info("Audio capture stopped (stream kept open)")
