from __future__ import annotations

import io
import logging
import threading
import wave
from typing import TYPE_CHECKING, Literal

from dictation.application.segment_silence_monitor import SegmentSilenceMonitor
from dictation.domain.models import Chunk

if TYPE_CHECKING:
    from dictation.application.chunk_queue import ChunkQueue
    from dictation.domain.ports import SpeechActivityDetectorPort

logger = logging.getLogger(__name__)

_PCM_SAMPLE_WIDTH_BYTES = 2  # 16-bit
_PCM_CHANNELS = 1


class SegmentCutter:
    """マイクの PCM を受けてバッファし、無音区切りで声のある区間を区間キューに積む。

    1枚のカード (1回の録音) につき1つ作る。`feed()` はマイクのコールバック
    (別スレッド) から呼ばれ、PCM をバッファに足して VAD に流す。無音区切りの
    監視は `SegmentSilenceMonitor` に委ね、発火のたびに「前回の切り出し以降で
    まだ切り出していない最初の発話開始位置」から末尾までを1区間として切り出す。

    VAD の `last_speech_start_sample` は「直近に検出した発話の開始位置」を
    常に上書きする値で、「まだ切り出していない発話区間の先頭」ではない。
    1区間に (短いポーズを挟んだ) 複数の発話が含まれるとき、VAD の値を
    そのまま使うと最後の発話より前が前方の無音として削られてしまう。
    このため未切り出し区間の最初の発話開始位置を `_pending_speech_start_sample`
    として自前で追跡する (VAD には「切り出し済み」という概念を持ち込まない)。

    新しい発話が無い間は切り出さない。マイクの PCM は無音でも増え続けるため、
    「新しいバイトがあるか」では無音のみの区間を送ってしまう。

    セッション全体の PCM を `_buffer` に保持し、どこまで切り出したかを
    `_cut_offset_bytes` で覚える。`trim_before_sample` (VAD の発話開始位置) が
    切り出し済みの位置より前を指す (発話が前の区間で始まっていた) ときは
    再送しないよう切り出し済みの位置を優先する。バッファは `cut_final()` で
    解放する (1セッション上限 10分/16kHz/16bit/mono ≒ 19MB)。
    """

    def __init__(
        self,
        *,
        chunk_queue: ChunkQueue,
        vad: SpeechActivityDetectorPort,
        sample_rate: int,
        segment_silence_sec: float,
    ) -> None:
        self._chunk_queue = chunk_queue
        self._vad = vad
        self._sample_rate = sample_rate
        self._segment_monitor = SegmentSilenceMonitor(
            segment_silence_sec=segment_silence_sec,
            last_speech_time_fn=self.last_speech_time,
            on_silence=self._on_silence,
        )
        self._lock = threading.Lock()
        self._buffer = bytearray()
        self._cut_offset_bytes = 0
        self._pending_speech_start_sample: int | None = None
        self._last_seen_speech_start_sample: int | None = None
        self._next_chunk_index = 0
        self._finished = False

    def last_speech_time(self) -> float:
        """最後に発話を検知した時刻 (`time.monotonic()`)。自動終了の判定にも使う。"""
        return self._vad.last_speech_time

    @property
    def next_chunk_index(self) -> int:
        """次に切り出す区間の番号 (= これまでに切り出した区間の数)。"""
        return self._next_chunk_index

    def start(self) -> None:
        """無音区切りの監視を始める。"""
        self._segment_monitor.start()

    def feed(self, pcm: bytes) -> None:
        """マイクの PCM チャンクをバッファに足し、VAD に流す (別スレッドから呼ばれる)。

        VAD が新しい発話開始を検出したとき、未切り出しの発話開始位置を
        まだ持っていなければ記録する (2件目以降は上書きしない)。
        """
        with self._lock:
            if self._finished:
                return
            self._buffer.extend(pcm)
        self._vad.feed(pcm)
        start = self._vad.last_speech_start_sample
        with self._lock:
            if start is None or start == self._last_seen_speech_start_sample:
                return
            self._last_seen_speech_start_sample = start
            if self._pending_speech_start_sample is None:
                self._pending_speech_start_sample = start

    async def cut_final(self) -> None:
        """監視を止め、残りに新しい発話があれば最後の区間として積む。

        録音の終了・中止のどちらでも呼ぶ。以後 `feed()` は無視し、バッファを
        解放する。区間キューは閉じない (閉じるのはカード)。
        """
        await self._segment_monitor.stop()
        self._cut(phase="stop")
        with self._lock:
            self._finished = True
            self._buffer = bytearray()
            self._cut_offset_bytes = 0

    async def _on_silence(self) -> None:
        self._cut(phase="flush")

    def _cut(self, *, phase: Literal["flush", "stop"]) -> None:
        with self._lock:
            if self._finished:
                return
            trim_before_sample = self._pending_speech_start_sample
            if trim_before_sample is None:
                return
            self._pending_speech_start_sample = None
            start = max(
                self._cut_offset_bytes, trim_before_sample * _PCM_SAMPLE_WIDTH_BYTES
            )
            pcm = bytes(self._buffer[start:])
            self._cut_offset_bytes = len(self._buffer)
        if not pcm:
            return
        chunk = Chunk(
            chunk_index=self._next_chunk_index,
            wav=self._build_wav(pcm),
            phase=phase,
        )
        self._next_chunk_index += 1
        self._chunk_queue.put(chunk)
        logger.info("cut chunk %d (%s)", chunk.chunk_index, phase)

    def _build_wav(self, pcm: bytes) -> bytes:
        bio = io.BytesIO()
        with wave.open(bio, "wb") as wf:
            wf.setnchannels(_PCM_CHANNELS)
            wf.setsampwidth(_PCM_SAMPLE_WIDTH_BYTES)
            wf.setframerate(self._sample_rate)
            wf.writeframes(pcm)
        return bio.getvalue()
