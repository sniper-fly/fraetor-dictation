from __future__ import annotations

import pytest
from pydantic import TypeAdapter, ValidationError

from dictation.domain.events import (
    RecognizedEvent,
    SegmentRetryingEvent,
    SttEvent,
    TranscriptionStalledEvent,
)

_ADAPTER: TypeAdapter[SttEvent] = TypeAdapter(SttEvent)


class TestSttEvent:
    def test_recognized_requires_chunk_index(self) -> None:
        with pytest.raises(ValidationError):
            RecognizedEvent(text="x")  # type: ignore[call-arg]

    def test_retrying_is_discriminated_by_type(self) -> None:
        event = _ADAPTER.validate_python(
            {
                "type": "segment_retrying",
                "chunk_index": 2,
                "attempt": 1,
                "max_retries": 3,
                "wait_sec": 2.0,
                "error_kind": "network",
                "status_code": None,
            }
        )

        assert isinstance(event, SegmentRetryingEvent)
        assert event.chunk_index == 2

    def test_stalled_is_discriminated_by_type(self) -> None:
        event = _ADAPTER.validate_python(
            {
                "type": "transcription_stalled",
                "chunk_index": 0,
                "error_kind": "http",
                "status_code": 401,
                "message": "unauthorized",
            }
        )

        assert isinstance(event, TranscriptionStalledEvent)
        assert event.status_code == 401

    def test_cancelled_is_an_error_kind(self) -> None:
        event = TranscriptionStalledEvent(
            chunk_index=0, error_kind="cancelled", status_code=None, message="cancelled"
        )

        assert event.error_kind == "cancelled"

    def test_unknown_error_kind_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            TranscriptionStalledEvent(
                chunk_index=0,
                error_kind="dns",  # type: ignore[arg-type]
                status_code=None,
                message="",
            )
