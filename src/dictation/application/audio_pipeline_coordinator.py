from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

from dictation.application.segment_silence_monitor import SegmentSilenceMonitor

if TYPE_CHECKING:
    from collections.abc import Callable

    from dictation.domain.events import SttEvent
    from dictation.domain.ports import (
        AudioCapturePort,
        SegmentLifecycleHookPort,
        SpeechActivityDetectorPort,
        SttEnginePort,
    )


class AudioPipelineCoordinator:
    """STT/VADの起動停止と、録音コールバックのfanoutを制御する。

    セッション開始のたびに新しい STT エンジンインスタンスと専用の
    イベントキューを生成する (`stt_engine_factory` の呼び出しごとの都度 new)。
    セッションごとにキューを分離することで、キュー化された文字起こし
    ジョブの結果が別セッションの処理に混線することを防ぐ。

    無音区切りごとの区間の切り出し (flush) もここで制御する。監視は
    `SegmentSilenceMonitor` に委ね、このクラスは「前回の切り出し以降で
    まだ切り出していない最初の発話開始位置を追跡する」ことと「切り出しを
    直列化する」ことを担う。切り出した区間の送信は STT エンジンが裏で
    区間順に行うため、ここでは HTTP の応答を待たない。

    VAD の `last_speech_start_sample` は「直近に検出した発話の開始位置」を
    常に上書きする値であり、「まだ送信していない発話区間の先頭」ではない。
    1回の flush 対象区間に (短いポーズを挟んだ) 複数の発話が含まれる場合、
    VAD の値をそのまま `trim_before_sample` に使うと最後の発話より前が
    誤って前方無音として削られてしまう。これを避けるため、「未送信区間の
    最初の発話開始位置」はコーディネーターが `_pending_speech_start_sample`
    として自前で追跡する。VAD 自身は発話区間検出のみに専念させる
    (「送信済み/未送信」という STT 側の概念をポートに持ち込まない)。
    """

    def __init__(
        self,
        audio_capture: AudioCapturePort,
        stt_engine_factory: Callable[[asyncio.Queue[SttEvent]], SttEnginePort],
        vad_factory: Callable[[], SpeechActivityDetectorPort],
        segment_silence_sec_fn: Callable[[], float],
        segment_lifecycle_hook: SegmentLifecycleHookPort | None = None,
    ) -> None:
        self._audio_capture = audio_capture
        self._stt_engine_factory = stt_engine_factory
        self._vad_factory = vad_factory
        self._segment_silence_sec_fn = segment_silence_sec_fn
        self._segment_lifecycle_hook = segment_lifecycle_hook
        self._stt_client: SttEnginePort | None = None
        self._event_queue: asyncio.Queue[SttEvent] | None = None
        self._vad: SpeechActivityDetectorPort | None = None
        self._session_start_time: float = time.monotonic()
        self._segment_monitor: SegmentSilenceMonitor | None = None
        # 前回 flush (または start()) 以降で、まだ送信していない最初の
        # 発話開始位置。`_on_audio_chunk` (音声コールバックスレッド) が
        # 発話開始を検出した直後に一度だけ書き込み、`_flush_segment`
        # (イベントループ) が読んでリセットする。
        self._pending_speech_start_sample: int | None = None
        # VAD から最後に取り込んだ発話開始位置。VAD の `last_speech_start_sample` は
        # 新しい発話が来るまで古い値を保持し続けるため、これと比較して「新しい発話か」を
        # 判定する。比較しないと flush 後の無音チャンクで古い値を拾い直し、無音のみの
        # 音声を STT へ繰り返し送ってしまう。
        self._last_seen_speech_start_sample: int | None = None
        # 無音区切りの切り出しと停止時の最後の切り出しを直列化する。
        # HTTP の応答は待たない (送信はエンジンが区間順に行う)。
        self._flush_lock = asyncio.Lock()
        self._session_id = ""

    @property
    def stt_client(self) -> SttEnginePort | None:
        return self._stt_client

    @property
    def event_queue(self) -> asyncio.Queue[SttEvent] | None:
        return self._event_queue

    def last_speech_time(self) -> float:
        """最後に発話を検知した時刻。VAD未起動時はセッション開始時刻を返す。"""
        return self._vad.last_speech_time if self._vad else self._session_start_time

    async def start(self, session_id: str) -> None:
        """STT接続 → マイクキャプチャ開始。失敗時は例外を伝播する。

        `session_id` はセグメントのフック呼び出しに使う。
        """
        self._session_id = session_id
        self._session_start_time = time.monotonic()
        self._pending_speech_start_sample = None
        self._last_seen_speech_start_sample = None
        self._event_queue = asyncio.Queue()
        self._stt_client = self._stt_engine_factory(self._event_queue)
        try:
            await self._stt_client.start()
        except Exception:
            self._stt_client = None
            self._event_queue = None
            raise
        self._vad = self._vad_factory()
        try:
            await self._audio_capture.start_recording(self._on_audio_chunk)
        except Exception:
            await self._stt_client.stop()
            self._stt_client = None
            self._event_queue = None
            self._vad = None
            raise
        # 無音区切り閾値はセッション開始時に1回だけ読む。セッション中に
        # 変更しても実行中の監視には反映しない (次のセッションから反映)。
        self._segment_monitor = SegmentSilenceMonitor(
            segment_silence_sec=self._segment_silence_sec_fn(),
            last_speech_time_fn=self.last_speech_time,
            on_silence=self._flush_segment,
        )
        self._segment_monitor.start()

    async def stop(self) -> tuple[SttEnginePort, asyncio.Queue[SttEvent]] | None:
        """録音を停止し、STTクライアントと専用イベントキューの所有権を返す。

        未送信区間に新しい発話があれば、最後の区間として `final=True` で
        切り出してから返す。新しい発話が無い (無音のみ) ときは切り出さない
        (送っても認識結果が空で、応答時間の分だけ完了が遅れるだけのため)。
        切り出した区間の送信は待たない。STT の stop() (送信の決着待ち) は
        ここでは呼ばず、呼び出し元がジョブとして委譲する。
        """
        await self._audio_capture.stop_recording()
        # 進行中の切り出しの完了を待ってから監視を止める。切り出しは HTTP を
        # 待たないので、ここで待たされるのは一瞬で済む。
        async with self._flush_lock:
            if self._segment_monitor:
                await self._segment_monitor.stop()
                self._segment_monitor = None
            # 判断はロック内で行う。待っている間に無音区切りの切り出しが
            # 未送信の発話を消化した結果を反映するため。
            if self._stt_client is not None:
                await self._cut_segment(self._stt_client, final=True)

        stt_client = self._stt_client
        event_queue = self._event_queue
        self._stt_client = None
        self._event_queue = None
        self._vad = None
        self._pending_speech_start_sample = None
        self._last_seen_speech_start_sample = None

        if stt_client is None or event_queue is None:
            return None
        return stt_client, event_queue

    async def _flush_segment(self) -> None:
        """無音区切り時に、まだ切り出していない最初の発話開始位置から切り出す。

        `_pending_speech_start_sample` が `None` (前回の切り出し以降、新しい
        発話が一度も検出されていない) なら切り出さずに return する。
        `_on_audio_chunk` は VAD の検知結果に関わらずあらゆる音声チャンクを
        `feed_audio` に流すため、無音が続く間も STT クライアント側のバッファは
        (無音の) PCM で増え続ける。STT クライアント自身の no-op ガードは
        「新しいバイトがあるか」しか見ていないため、無音のみの区間でも
        新しいバイトは常に存在し、`if not pending` には引っかからない。
        「新しい発話があったか」を知っているのはこのコーディネーターだけ
        なので、ここで判定する必要がある。
        """
        stt_client = self._stt_client
        if stt_client is None or self._pending_speech_start_sample is None:
            return
        async with self._flush_lock:
            await self._cut_segment(stt_client, final=False)

    async def _cut_segment(self, stt_client: SttEnginePort, *, final: bool) -> None:
        """未送信区間に新しい発話があれば1区間として切り出し、フックに知らせる。

        `_flush_lock` の中で呼ぶ。`trim_before_sample` の評価と
        `_pending_speech_start_sample` のリセットはロックを取った後に行う。
        ロック待ちの間に次の発話が始まっても、それは次回の切り出し対象として
        正しく追跡されるようにするため (待つ前に読むと、その間に上書きされた
        値を拾ってしまう)。
        """
        trim_before_sample = self._pending_speech_start_sample
        if trim_before_sample is None:
            return
        self._pending_speech_start_sample = None
        chunk_index = await stt_client.flush(
            trim_before_sample=trim_before_sample, final=final
        )
        if chunk_index is not None and self._segment_lifecycle_hook:
            self._segment_lifecycle_hook.on_segment_cut(self._session_id, chunk_index)

    def _on_audio_chunk(self, buffer: bytes) -> None:
        """PCMチャンクをSTTとVADの両方に転送する。

        VAD が発話開始を検出した直後、まだ未送信の発話開始位置を
        保持していなければ記録する (2件目以降の発話開始は無視する。
        「未送信区間の最初」を保持したいため上書きしない)。
        """
        if self._stt_client:
            self._stt_client.feed_audio(buffer)
        if self._vad:
            self._vad.feed(buffer)
            start = self._vad.last_speech_start_sample
            if start is not None and start != self._last_seen_speech_start_sample:
                self._last_seen_speech_start_sample = start
                if self._pending_speech_start_sample is None:
                    self._pending_speech_start_sample = start
                    if self._segment_lifecycle_hook:
                        self._segment_lifecycle_hook.on_speech_start(self._session_id)
