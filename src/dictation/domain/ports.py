from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Callable
    from datetime import datetime

    from dictation.domain.events import SttEvent
    from dictation.domain.models import RecordingSession, SttCredentials
    from dictation.domain.stt_settings import SttRetryPolicy


class AudioCapturePort(ABC):
    """マイク音声キャプチャの抽象ポート。

    PCM データ (16kHz/16-bit/mono) をシンクに渡す。ストリームの
    ライフサイクル戦略 (常駐/セッション毎開閉) は実装側の詳細。
    """

    @abstractmethod
    async def start_recording(self, sink: Callable[[bytes], object]) -> None:
        """シンクを設定して録音を開始する。"""

    @abstractmethod
    async def stop_recording(self) -> None:
        """録音を停止する。ストリームの扱いは実装のライフサイクル戦略に従う。"""


class SttCapabilities(BaseModel):
    """STTエンジンの能力を表す。"""

    streaming: bool
    """録音中に interim イベントを発火するか。"""

    post_processing: bool
    """stop() でバッチ処理が走り、完了まで時間がかかるか。"""


class SttEnginePort(ABC):
    """音声認識エンジンの抽象ポート。

    feed_audio で 16kHz/16bit/mono の PCM バイトを受け取り、
    認識結果や送信の状況は stt_event_queue に `SttEvent` (`InterimEvent` /
    `RecognizedEvent` / `SegmentRetryingEvent` / `TranscriptionStalledEvent`)
    として投入する。

    バッチ型エンジンでは、無音区切りごとに切り出した区間を送信待ちリストに
    積み、区間番号の順に1つずつ送る。送信に失敗した区間は自動で再送し、
    再送を打ち切ったら止まって (`is_stalled`) 区間を持ち続け、`resume()` で
    その区間から送り直せる。録音・停止は送信を待たない。
    """

    def __init__(self, stt_event_queue: asyncio.Queue[SttEvent]) -> None:
        self._queue = stt_event_queue

    @property
    @abstractmethod
    def capabilities(self) -> SttCapabilities: ...

    @abstractmethod
    async def start(self) -> None:
        """認識を開始する。"""

    @abstractmethod
    def feed_audio(self, buffer: bytes) -> None:
        """PCM音声データを送る (16kHz/16bit/mono)。"""

    @abstractmethod
    async def flush(
        self, *, trim_before_sample: int | None, final: bool = False
    ) -> int | None:
        """未送信の音声のうち trim_before_sample 以降を1区間として切り出す。

        切り出した区間は送信待ちリストに積み、HTTP の応答を待たずに返る。
        認識結果は送信が成功した時点で recognized イベントとして queue に
        投入する (テキストが空なら投入しない)。
        `trim_before_sample` (セッション開始からの累積サンプル数) より前は
        送信対象から除外する。`None` の場合は未送信分をそのまま送る。
        `final=True` は停止時の最後の区間であることを示す (応答時間の
        `phase="stop"` に使う)。

        戻り値は区間番号 (セッション内で0始まりの連番)。送るべき音声が
        無ければ何も積まずに `None` を返す。
        """

    @abstractmethod
    async def stop(self) -> None:
        """これ以上区間は来ないことを伝え、送信の決着を待つ。

        送信待ちリストが空になるか、止まる (`is_stalled`) まで待つ。
        flush() で切り出していない音声は送らない。
        """

    @abstractmethod
    async def resume(self) -> None:
        """止まった区間から送信を再開し、空になるか再び止まるまで待つ。

        止まった区間の再送回数と上限時間はリセットされる。
        """

    @property
    @abstractmethod
    def is_stalled(self) -> bool:
        """自動リトライを打ち切って止まり、手動再試行 (`resume()`) 待ちか。"""


class SpeechActivityDetectorPort(ABC):
    """発話区間検出の抽象ポート。"""

    @property
    @abstractmethod
    def last_speech_time(self) -> float:
        """最後に発話を検知した時刻 (time.monotonic())。"""

    @property
    @abstractmethod
    def last_speech_start_sample(self) -> int | None:
        """直近の発話開始位置 (このインスタンス生存期間の累積サンプル数)。

        発話がまだ一度も検出されていない場合は None。前方の無音を送信対象から
        削るために、STT の PCM バッファのオフセットとして使う。
        """

    @abstractmethod
    def feed(self, pcm_bytes: bytes) -> None:
        """PCM (16kHz/16bit/mono) を受け取り、発話区間を検出する。"""


class SegmentLifecycleHookPort(ABC):
    """音声側で区間に関して何がいつ起きたかを知らせる外部フック。

    発話区切りのタイミングに合わせて外部の材料を取得する、といった拡張の
    ための口。区間の送信は停止後や次の録音中にずれ込むため、通知は
    セッションIDと区間番号で recognized イベントと対応付ける。
    """

    @abstractmethod
    def on_speech_start(self, session_id: str) -> None:
        """未送信区間で最初の発話開始を検出した直後に呼ばれる。"""

    @abstractmethod
    def on_segment_cut(self, session_id: str, chunk_index: int) -> None:
        """区間を切り出した直後に呼ばれる。

        `chunk_index` は、その区間の認識結果 (`RecognizedEvent.chunk_index`)
        と同じ番号。
        """


class RecognizedTextTransformPort(ABC):
    """recognizedイベントのテキストに対する変換フック。"""

    @abstractmethod
    async def transform(self, session_id: str, text: str, chunk_index: int) -> str:
        """テキストを必要に応じて変換して返す。変換不要/失敗時は元のテキストを返す。

        `chunk_index` は区間番号 (`SegmentLifecycleHookPort.on_segment_cut` と
        同じ番号)。区間の送信は停止後や次の録音中にずれ込むため、切り出し時の
        情報との対応付けにはこれを使う。
        """


class SessionFinalizationHookPort(ABC):
    """録音停止後の文字起こし完了(セッション確定)時に呼ばれるフック。

    dictationは`RecordingSession`をそのまま渡すのみで、永続化・履歴化・
    不変レコードへの変換は関知しない(依存性逆転)。
    """

    @abstractmethod
    async def on_session_finalized(
        self, session: RecordingSession, *, ended_at: datetime, timed_out: bool
    ) -> None:
        """文字起こし完了直後(SSE `session_end` 配信の前)に呼ばれる。

        送信が止まったセッションでは呼ばれず、手動再試行で全区間が
        成功したときに初めて呼ばれる。`ended_at` は初回の停止時刻。

        呼び出し中の例外は`TranscriptionJobRunner`が握り潰し、ログに記録して
        処理を継続する(1セッションの確定失敗が他セッションの処理を
        止めないため)。
        """


class EventBroadcasterPort(ABC):
    """SSE配信の抽象ポート。"""

    @abstractmethod
    def subscribe(self) -> asyncio.Queue[dict[str, str]]:
        """新規購読者のキューを登録して返す。"""

    @abstractmethod
    def unsubscribe(self, queue: asyncio.Queue[dict[str, str]]) -> None:
        """購読者のキューを解除する。"""

    @abstractmethod
    async def broadcast(self, event: str, data: Any) -> None:
        """全購読者にイベントを配信する。"""


class SttLatencyHookPort(ABC):
    """STT 1リクエストごとの応答時間の通知先 (計測の「口」)。

    記録・集計・表示はホストが実装する。ライブラリはバッチ型エンジンの
    送信前後を測り、成功・失敗・タイムアウトのいずれでも通知する。
    実装が例外を投げても録音は止まらない (ライブラリ側で握り潰す)。
    """

    @abstractmethod
    def on_stt_completed(
        self,
        *,
        engine: str,
        phase: str,
        duration_sec: float,
        audio_duration_sec: float,
        succeeded: bool,
    ) -> None:
        """1回の送信が終わった。`phase` は `flush` / `stop`。"""


class SttEngineSpecPort[SettingsT: BaseModel](ABC):
    """STTエンジンの仕様 (名前・設定モデル・生成方法) を表すポート。

    エンジンごとに使える設定値が異なるため、設定の型・範囲・選択肢・既定値は
    エンジンごとの Pydantic モデルとして持つ。ホストは `settings_model` から
    設定画面を組み立て、保存した値を `Callable` で `create()` に渡す。
    表示用の日本語ラベルや単位はホストの責務で、ここには持たない。
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """エンジン名 (レジストリのキー。例: `mai`, `gemini`)。"""

    @property
    @abstractmethod
    def settings_model(self) -> type[SettingsT]:
        """このエンジンの設定を表すモデルの型。"""

    @abstractmethod
    def create(
        self,
        stt_event_queue: asyncio.Queue[SttEvent],
        *,
        credentials: SttCredentials,
        sample_rate: int,
        settings_fn: Callable[[], SettingsT],
        retry_policy_fn: Callable[[], SttRetryPolicy],
        latency_hook: SttLatencyHookPort | None = None,
    ) -> SttEnginePort:
        """エンジンを生成する。

        設定は生成時 (= セッション開始時) に `settings_fn` から読む。ただし
        送信のタイムアウトは送信の試行ごとに読む (設定を直してから手動再試行
        すれば新しい値が効く)。`retry_policy_fn` は区間の初回送信の直前に読む。
        必要な資格情報が `credentials` に無ければ `ValueError` を投げる。
        """
