from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from dictation.domain.models import (
    Chunk,
    RecordingSession,
    TranscriberConfig,
)
from dictation.domain.ports import SttClientPort
from dictation.domain.stt_settings import SttRetryPolicy

if TYPE_CHECKING:
    from dictation.domain.events import SttErrorKind


class TestRecordingSession:
    def test_holds_only_basic_information(self) -> None:
        started_at = datetime.now(tz=UTC)

        session = RecordingSession(id="s1", started_at=started_at)

        assert session.model_dump() == {
            "id": "s1",
            "started_at": started_at,
            "target_pane_id": None,
        }


class _NullClient(SttClientPort):
    @property
    def engine_name(self) -> str:
        return "null"

    def transcribe(self, wav: bytes) -> str:
        return ""

    def classify_error(self, exc: BaseException) -> tuple[SttErrorKind, int | None]:
        return "other", None


class TestChunk:
    def test_phase_is_flush_or_stop(self) -> None:
        with pytest.raises(ValidationError):
            Chunk(chunk_index=0, wav=b"", phase="final")  # type: ignore[arg-type]

    def test_is_immutable(self) -> None:
        chunk = Chunk(chunk_index=0, wav=b"\x01", phase="flush")

        with pytest.raises(ValidationError):
            chunk.chunk_index = 1  # type: ignore[misc]


class TestTranscriberConfig:
    def test_holds_client_instance(self) -> None:
        client = _NullClient()

        config = TranscriberConfig(
            client=client, timeout_sec=30, retry=SttRetryPolicy()
        )

        assert config.client is client

    def test_is_immutable(self) -> None:
        """写しは途中で書き換えられない (変えるときは別の写しを作る)。"""
        config = TranscriberConfig(
            client=_NullClient(), timeout_sec=30, retry=SttRetryPolicy()
        )

        with pytest.raises(ValidationError):
            config.timeout_sec = 10  # type: ignore[misc]

    def test_timeout_must_be_positive(self) -> None:
        with pytest.raises(ValidationError):
            TranscriberConfig(
                client=_NullClient(), timeout_sec=0, retry=SttRetryPolicy()
            )
