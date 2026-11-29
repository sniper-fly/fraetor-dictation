"""`SegmentCutter` の区切り・前方無音の削り・最後の切り出し。

v0.5.1 の `AudioPipelineCoordinator` (発話開始位置の追跡・無音のみの区間を
送らない) と `BatchWavSttEngine` (バッファ・`trim_before_sample`) のテストを
移したもの。
"""

from __future__ import annotations

import asyncio
import io
import time
import wave
from typing import TYPE_CHECKING

from dictation.application.chunk_queue import ChunkQueue
from dictation.application.segment_cutter import SegmentCutter
from dictation.domain.ports import SpeechActivityDetectorPort

if TYPE_CHECKING:
    from dictation.domain.models import Chunk

_SAMPLE_RATE = 16000
# 監視タスクがテスト中に勝手に発火しないよう、既定は十分長い閾値にする。
_NEVER_FIRES_SEC = 3600.0


class _FakeVad(SpeechActivityDetectorPort):
    """発話開始位置をテストから直接書き換える VAD。"""

    def __init__(self) -> None:
        self.speech_time = time.monotonic()
        self.speech_start_sample: int | None = None
        self.fed: list[bytes] = []

    @property
    def last_speech_time(self) -> float:
        return self.speech_time

    @property
    def last_speech_start_sample(self) -> int | None:
        return self.speech_start_sample

    def feed(self, pcm_bytes: bytes) -> None:
        self.fed.append(pcm_bytes)


def _make(
    *, segment_silence_sec: float = _NEVER_FIRES_SEC
) -> tuple[SegmentCutter, ChunkQueue, _FakeVad]:
    queue = ChunkQueue()
    vad = _FakeVad()
    cutter = SegmentCutter(
        chunk_queue=queue,
        vad=vad,
        sample_rate=_SAMPLE_RATE,
        segment_silence_sec=segment_silence_sec,
    )
    return cutter, queue, vad


def _drain(queue: ChunkQueue) -> list[Chunk]:
    chunks: list[Chunk] = []
    while len(queue):
        head = queue._chunks[0]
        queue.remove_head(head)
        chunks.append(head)
    return chunks


def _frames(chunk: Chunk) -> bytes:
    with wave.open(io.BytesIO(chunk.wav), "rb") as wf:
        assert wf.getframerate() == _SAMPLE_RATE
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        return wf.readframes(wf.getnframes())


class TestFeed:
    def test_pcm_is_forwarded_to_vad(self) -> None:
        cutter, _, vad = _make()

        cutter.feed(b"\x01\x02")

        assert vad.fed == [b"\x01\x02"]

    def test_last_speech_time_comes_from_vad(self) -> None:
        cutter, _, vad = _make()
        vad.speech_time = 123.0

        assert cutter.last_speech_time() == 123.0


class TestCut:
    async def test_silence_cuts_from_speech_start(self) -> None:
        """前方の無音 (発話開始位置より前) は区間に含めない。"""
        cutter, queue, vad = _make()
        vad.speech_start_sample = 4
        # 4サンプル(8バイト)の無音の後に4サンプルの発話がある想定
        cutter.feed(b"\x00" * 8 + b"\x11\x11\x22\x22\x33\x33\x44\x44")

        await cutter._on_silence()

        (chunk,) = _drain(queue)
        assert chunk.chunk_index == 0
        assert chunk.phase == "flush"
        assert _frames(chunk) == b"\x11\x11\x22\x22\x33\x33\x44\x44"

    async def test_no_cut_during_silence_only_period(self) -> None:
        """新しい発話が一度も無い間は切り出さない (無音のみを送らない)。

        マイクの PCM は無音でも増え続けるため、「新しいバイトがあるか」では
        無音のみの区間を送ってしまう (実機で無音中に一定間隔で API 呼び出しが
        発生し続けていた不具合の回帰確認)。
        """
        cutter, queue, _ = _make()
        cutter.feed(b"\x00\x00")
        cutter.feed(b"\x00\x00")

        await cutter._on_silence()

        assert len(queue) == 0

    async def test_no_recut_when_only_silence_follows(self) -> None:
        """切り出し後に無音だけが続くとき、VAD に残った古い開始位置で再度切らない。"""
        cutter, queue, vad = _make()
        vad.speech_start_sample = 0
        cutter.feed(b"\x01\x01")
        await cutter._on_silence()

        # 以後は無音のみ。VAD の last_speech_start_sample は 0 のまま残る。
        cutter.feed(b"\x00\x00")
        await cutter._on_silence()

        assert [c.chunk_index for c in _drain(queue)] == [0]

    async def test_uses_earliest_unsent_speech_start_not_latest(self) -> None:
        """1区間に複数の発話が含まれるとき、最初の発話の開始位置から切る。

        短いポーズを挟んで複数文を話したとき、最後の数言しか文字起こし
        されない不具合 (VAD の最新値で上書きしていた) の回帰確認。
        """
        cutter, queue, vad = _make()
        cutter.feed(b"\x00\x00")  # 1サンプルの無音
        vad.speech_start_sample = 1  # 発話A
        cutter.feed(b"\x0a\x0a")
        vad.speech_start_sample = 2  # 発話B (まだ切り出していない)
        cutter.feed(b"\x0b\x0b")

        await cutter._on_silence()

        (chunk,) = _drain(queue)
        assert _frames(chunk) == b"\x0a\x0a\x0b\x0b"

    async def test_offset_advances_and_chunk_index_increments(self) -> None:
        cutter, queue, vad = _make()
        vad.speech_start_sample = 0
        cutter.feed(b"\x01\x01")
        await cutter._on_silence()
        vad.speech_start_sample = 1
        cutter.feed(b"\x02\x02")
        await cutter._on_silence()

        chunks = _drain(queue)
        assert [c.chunk_index for c in chunks] == [0, 1]
        assert [_frames(c) for c in chunks] == [b"\x01\x01", b"\x02\x02"]

    async def test_trim_does_not_recut_already_cut_audio(self) -> None:
        """切り出し済み位置より前を指す発話開始位置は無視する (二重認識を防ぐ)。

        発話が前の区間から続いていたとき、VAD の開始位置は切り出し済みの
        範囲を指すことがある。
        """
        cutter, queue, vad = _make()
        vad.speech_start_sample = 0
        cutter.feed(b"\x01\x02\x03\x04")
        await cutter._on_silence()
        vad.speech_start_sample = 1  # 切り出し済みの範囲の中
        cutter.feed(b"\x05\x06")
        await cutter._on_silence()

        chunks = _drain(queue)
        assert _frames(chunks[1]) == b"\x05\x06"

    async def test_trim_beyond_buffer_cuts_nothing(self) -> None:
        cutter, queue, vad = _make()
        vad.speech_start_sample = 100
        cutter.feed(b"\x01\x02")

        await cutter._on_silence()

        assert len(queue) == 0

    async def test_silence_monitor_triggers_cut(self) -> None:
        cutter, queue, vad = _make(segment_silence_sec=0.05)
        vad.speech_time = time.monotonic()
        vad.speech_start_sample = 0
        cutter.start()
        cutter.feed(b"\x01\x01")

        await asyncio.sleep(0.15)
        await cutter.cut_final()

        assert [c.phase for c in _drain(queue)] == ["flush"]

    async def test_monitor_does_not_fire_before_start(self) -> None:
        cutter, queue, vad = _make(segment_silence_sec=0.05)
        vad.speech_start_sample = 0
        cutter.feed(b"\x01\x01")

        await asyncio.sleep(0.1)

        assert len(queue) == 0


class TestCutFinal:
    async def test_cuts_remaining_speech_as_stop_phase(self) -> None:
        cutter, queue, vad = _make()
        cutter.start()
        vad.speech_start_sample = 0
        cutter.feed(b"\x01\x01")

        await cutter.cut_final()

        (chunk,) = _drain(queue)
        assert chunk.phase == "stop"
        assert _frames(chunk) == b"\x01\x01"
        assert not queue.closed, "キューを閉じるのはカード"

    async def test_no_final_chunk_without_new_speech(self) -> None:
        """最後に新しい発話が無ければ積まない (無音を送っても完了が遅れるだけ)。"""
        cutter, queue, vad = _make()
        cutter.start()
        vad.speech_start_sample = 0
        cutter.feed(b"\x01\x01")
        await cutter._on_silence()
        cutter.feed(b"\x00\x00")

        await cutter.cut_final()

        assert [c.phase for c in _drain(queue)] == ["flush"]

    async def test_feed_and_monitor_are_ignored_after_final_cut(self) -> None:
        cutter, queue, vad = _make(segment_silence_sec=0.05)
        cutter.start()
        await cutter.cut_final()

        vad.speech_start_sample = 0
        cutter.feed(b"\x01\x01")
        await asyncio.sleep(0.15)
        await cutter._on_silence()

        assert len(queue) == 0
        assert vad.fed == []
