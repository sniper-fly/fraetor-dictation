from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from dictation.domain.ports import SttClientPort
from dictation.domain.stt_settings import SttRetryPolicy


class RecordingSession(BaseModel):
    """1回の録音の基本情報 (確定フックに渡す)。

    区間ごとの文字は持たない (`recognized` イベントでホストが記録する)。
    """

    id: str
    started_at: datetime
    target_pane_id: str | None = None


class SttCredentials(BaseModel):
    """STTエンジンの資格情報。ホストが取得して渡す (ライブラリは読まない)。

    エンジンごとに使う項目が異なり、使わない項目は空のままでよい。
    """

    model_config = ConfigDict(frozen=True)

    mai_endpoint: str = ""
    mai_api_key: str = ""
    vertex_sa_info: dict[str, Any] = {}
    vertex_project: str = ""


class Chunk(BaseModel):
    """区切り係が切り出した1区間 (声のある区間だけ)。

    `chunk_index` はカード内で0始まりの区間番号 (`RecognizedEvent.chunk_index`
    と同じ番号)。`phase` は無音区切りなら `flush`、録音終了時の最後の区間なら
    `stop` (応答時間フックの `phase` に使う)。
    """

    model_config = ConfigDict(frozen=True)

    chunk_index: int
    wav: bytes
    phase: Literal["flush", "stop"]


class TranscriberConfig(BaseModel):
    """文字起こし係が使う設定の写し。

    カード作成時と手動再試行時にホストの `transcriber_config_fn` から1回ずつ
    受け取り、カードの途中では読み直さない (途中で設定を変えても、送信中の
    カードには効かない)。`client` は ABC インスタンスのため
    `arbitrary_types_allowed` が必要。
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    client: SttClientPort
    timeout_sec: float = Field(gt=0)
    retry: SttRetryPolicy
