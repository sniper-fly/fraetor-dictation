from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field

SttErrorKind = Literal["timeout", "network", "http", "other"]


class InterimEvent(BaseModel):
    """未確定の認識中テキスト(ストリーミングSTTのみ発火)。"""

    type: Literal["interim"] = "interim"
    text: str


class RecognizedEvent(BaseModel):
    """確定した認識結果テキスト(1区間ごとに1件、空なら発行しない)。

    `chunk_index` はセッション内で0始まりの区間番号。
    """

    type: Literal["recognized"] = "recognized"
    text: str
    chunk_index: int


class SegmentRetryingEvent(BaseModel):
    """区間の送信に失敗し、`wait_sec` 秒後に `attempt` 回目の再送をする通知。"""

    type: Literal["segment_retrying"] = "segment_retrying"
    chunk_index: int
    attempt: int
    max_retries: int
    wait_sec: float
    error_kind: SttErrorKind
    status_code: int | None


class TranscriptionStalledEvent(BaseModel):
    """自動リトライを打ち切り、手動再試行待ちで止まった通知。

    `message` は最後の例外の `str(exc)` の先頭200文字
    (タイムアウトは `"timeout after {秒}s"`)。
    """

    type: Literal["transcription_stalled"] = "transcription_stalled"
    chunk_index: int
    error_kind: SttErrorKind
    status_code: int | None
    message: str


SttEvent = Annotated[
    InterimEvent | RecognizedEvent | SegmentRetryingEvent | TranscriptionStalledEvent,
    Field(discriminator="type"),
]
