from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Callable
    from datetime import datetime

    from dictation.domain.events import SttErrorKind
    from dictation.domain.models import RecordingSession, SttCredentials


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


class SttClientPort(ABC):
    """STT クライアントの抽象ポート。WAV を1回送って文字を返すだけを担う。

    区間の切り出し・送信の順番・タイムアウト・リトライ・中止は文字起こし係
    (`Transcriber`) が持つ。クライアントは送信1回と、失敗した例外の分類だけを持つ。
    """

    @property
    @abstractmethod
    def engine_name(self) -> str:
        """エンジン名 (応答時間フックの `engine` に使う。例: `mai`, `gemini`)。"""

    @abstractmethod
    def transcribe(self, wav: bytes) -> str:
        """WAV (16-bit/mono) を1回送り、認識結果の文字を返す (無音なら空文字列)。

        別スレッドで呼ばれる (`asyncio.to_thread`)。失敗時は例外を投げる。
        タイムアウトは呼び出し側が `asyncio.wait_for` で掛けるため、ここでは
        待ち時間を区切らなくてよい。
        """

    @abstractmethod
    def classify_error(self, exc: BaseException) -> tuple[SttErrorKind, int | None]:
        """送信失敗の例外を (種別, HTTP ステータス) に分類する。

        分類できない例外は `("other", None)`。リトライするかの判定は
        文字起こし係がこの結果から行う。
        """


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


class RecognizedTextTransformPort(ABC):
    """recognizedイベントのテキストに対する変換フック。"""

    @abstractmethod
    async def transform(self, session_id: str, text: str, chunk_index: int) -> str:
        """テキストを必要に応じて変換して返す。変換不要なら元のテキストを返す。

        `chunk_index` はカード内の区間番号 (`recognized` の `chunk_index` と
        同じ番号)。例外を投げたらライブラリは元のテキストを配信する。
        変換が遅くても、次の区間の送信は待たない (結果キューで切り離す)。
        """


class SessionFinalizationHookPort(ABC):
    """録音停止後の文字起こし完了(セッション確定)時に呼ばれるフック。

    dictationは`RecordingSession`(id・開始時刻・送信先の基本情報だけ)を渡すのみで、
    区間ごとの文字の記録・永続化・履歴化は関知しない(依存性逆転)。
    区間の文字は `recognized` イベントでホストが受け取る。
    """

    @abstractmethod
    async def on_session_finalized(
        self, session: RecordingSession, *, ended_at: datetime, timed_out: bool
    ) -> None:
        """文字起こし完了直後(SSE `session_end` 配信の前)に呼ばれる。

        送信が止まったセッションでは呼ばれず、手動再試行で全区間が
        成功したときに初めて呼ばれる。`ended_at` は初回の停止時刻。

        呼び出し中の例外はカードが握り潰し、ログに記録して処理を継続する
        (1セッションの確定失敗が他セッションの処理を止めないため)。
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

    記録・集計・表示はホストが実装する。ライブラリは文字起こし係の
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
    設定画面を組み立て、`transcriber_config_fn` の中で呼んだ時点の設定を
    `create()` に値で渡す。表示用の日本語ラベルや単位はホストの責務で、
    ここには持たない。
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
        credentials: SttCredentials,
        *,
        sample_rate: int,
        settings: SettingsT,
    ) -> SttClientPort:
        """STT クライアントを生成する。

        設定は値で受け、生成後は読み直さない (カード作成時・手動再試行時に
        ホストが呼ぶ)。タイムアウトとリトライは `TranscriberConfig` で
        文字起こし係に渡す。必要な資格情報が `credentials` に無ければ
        `ValueError` を投げる。
        """
