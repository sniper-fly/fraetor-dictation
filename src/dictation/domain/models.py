import asyncio
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

from dictation.domain.events import SttEvent
from dictation.domain.ports import SttEnginePort


class Segment(BaseModel):
    id: int
    text: str


class RecordingSession(BaseModel):
    """録音中のmutableな実行時状態。"""

    id: str
    segments: list[Segment] = []
    started_at: datetime
    target_pane_id: str | None = None

    @property
    def full_text(self) -> str:
        return "".join(seg.text for seg in self.segments if seg.text)


class TranscriptionJob(BaseModel):
    """文字起こし待ちの1セッション分のジョブ。

    `SttEnginePort` (ABCインスタンス) と `asyncio.Queue` をフィールドに
    持つため `arbitrary_types_allowed` が必要。ロジックは持たせず、
    `TranscriptionJobRunner` に引き渡すデータの入れ物に徹する。
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    session: RecordingSession
    stt_client: SttEnginePort
    event_queue: asyncio.Queue[SttEvent]
    timed_out: bool


class SttCredentials(BaseModel):
    """STTエンジンの資格情報。ホストが取得して渡す (ライブラリは読まない)。

    エンジンごとに使う項目が異なり、使わない項目は空のままでよい。
    """

    model_config = ConfigDict(frozen=True)

    mai_endpoint: str = ""
    mai_api_key: str = ""
    vertex_sa_info: dict[str, Any] = {}
    vertex_project: str = ""
