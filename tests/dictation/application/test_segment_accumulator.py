from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock

from dictation.application.segment_accumulator import SegmentAccumulator
from dictation.domain.events import (
    InterimEvent,
    RecognizedEvent,
    SegmentRetryingEvent,
    SttEvent,
    TranscriptionStalledEvent,
)
from dictation.domain.models import RecordingSession
from dictation.infrastructure.messaging.sse_broadcaster import SSEBroadcaster


def _make_session() -> RecordingSession:
    return RecordingSession(
        id="session-1", segments=[], started_at=datetime.now(tz=UTC)
    )


class TestHandleEvent:
    async def test_interim_broadcasts_without_touching_session(self) -> None:
        broadcaster = SSEBroadcaster()
        sub = broadcaster.subscribe()
        accumulator = SegmentAccumulator(broadcaster)
        session = _make_session()

        await accumulator.handle_event(session, InterimEvent(text="中間"))

        assert session.segments == []
        msg = sub.get_nowait()
        assert msg["event"] == "interim"
        data = json.loads(msg["data"])
        assert data["text"] == "中間"
        assert data["session_id"] == "session-1"

    async def test_recognized_appends_segment_and_broadcasts(self) -> None:
        broadcaster = SSEBroadcaster()
        sub = broadcaster.subscribe()
        accumulator = SegmentAccumulator(broadcaster)
        session = _make_session()

        await accumulator.handle_event(
            session, RecognizedEvent(text="認識結果", chunk_index=0)
        )

        assert len(session.segments) == 1
        assert session.segments[0].id == 0
        assert session.segments[0].text == "認識結果"
        msg = sub.get_nowait()
        assert msg["event"] == "recognized"
        data = json.loads(msg["data"])
        assert data["segment_id"] == 0
        assert data["text"] == "認識結果"
        assert data["session_id"] == "session-1"

    async def test_segment_id_derived_from_existing_segment_count(self) -> None:
        """セグメントIDは session.segments の長さから算出される (状態を持たない)"""
        broadcaster = SSEBroadcaster()
        accumulator = SegmentAccumulator(broadcaster)
        session = _make_session()

        await accumulator.handle_event(
            session, RecognizedEvent(text="1つ目", chunk_index=0)
        )
        await accumulator.handle_event(
            session, RecognizedEvent(text="2つ目", chunk_index=1)
        )

        assert session.segments[0].id == 0
        assert session.segments[1].id == 1

    async def test_recognized_with_no_session_is_ignored(self) -> None:
        broadcaster = SSEBroadcaster()
        accumulator = SegmentAccumulator(broadcaster)

        await accumulator.handle_event(
            None, RecognizedEvent(text="無視される", chunk_index=0)
        )

    async def test_recognized_passes_through_text_transform(self) -> None:
        """recognizedイベントのテキストはSegment生成前にtransformされる。"""
        broadcaster = SSEBroadcaster()
        sub = broadcaster.subscribe()
        text_transform = AsyncMock()
        text_transform.transform = AsyncMock(return_value="変換後")
        accumulator = SegmentAccumulator(broadcaster, text_transform=text_transform)
        session = _make_session()

        await accumulator.handle_event(
            session, RecognizedEvent(text="変換前", chunk_index=3)
        )

        text_transform.transform.assert_awaited_once_with("session-1", "変換前", 3)
        assert session.segments[0].text == "変換後"
        msg = sub.get_nowait()
        data = json.loads(msg["data"])
        assert data["text"] == "変換後"

    async def test_interim_does_not_invoke_text_transform(self) -> None:
        broadcaster = SSEBroadcaster()
        text_transform = AsyncMock()
        text_transform.transform = AsyncMock(return_value="変換後")
        accumulator = SegmentAccumulator(broadcaster, text_transform=text_transform)
        session = _make_session()

        await accumulator.handle_event(session, InterimEvent(text="中間"))

        text_transform.transform.assert_not_awaited()

    async def test_none_text_transform_leaves_existing_behavior_unaffected(
        self,
    ) -> None:
        broadcaster = SSEBroadcaster()
        accumulator = SegmentAccumulator(broadcaster)
        session = _make_session()

        await accumulator.handle_event(
            session, RecognizedEvent(text="そのまま", chunk_index=0)
        )

        assert session.segments[0].text == "そのまま"

    async def test_retrying_is_broadcast_without_touching_session(self) -> None:
        broadcaster = SSEBroadcaster()
        sub = broadcaster.subscribe()
        accumulator = SegmentAccumulator(broadcaster)
        session = _make_session()

        await accumulator.handle_event(
            session,
            SegmentRetryingEvent(
                chunk_index=1,
                attempt=2,
                max_retries=3,
                wait_sec=4.0,
                error_kind="http",
                status_code=503,
            ),
        )

        assert session.segments == []
        msg = sub.get_nowait()
        assert msg["event"] == "segment_retrying"
        assert json.loads(msg["data"]) == {
            "session_id": "session-1",
            "attempt": 2,
            "max_retries": 3,
            "wait_sec": 4.0,
            "error_kind": "http",
            "status_code": 503,
        }

    async def test_stalled_is_broadcast_without_touching_session(self) -> None:
        broadcaster = SSEBroadcaster()
        sub = broadcaster.subscribe()
        accumulator = SegmentAccumulator(broadcaster)
        session = _make_session()

        await accumulator.handle_event(
            session,
            TranscriptionStalledEvent(
                chunk_index=0,
                error_kind="network",
                status_code=None,
                message="SSL: UNEXPECTED_EOF_WHILE_READING",
            ),
        )

        assert session.segments == []
        msg = sub.get_nowait()
        assert msg["event"] == "transcription_stalled"
        assert json.loads(msg["data"]) == {
            "session_id": "session-1",
            "error_kind": "network",
            "status_code": None,
            "message": "SSL: UNEXPECTED_EOF_WHILE_READING",
        }


class TestDrain:
    async def test_drains_all_queued_events_into_session(self) -> None:
        broadcaster = SSEBroadcaster()
        accumulator = SegmentAccumulator(broadcaster)
        session = _make_session()
        queue: asyncio.Queue[SttEvent] = asyncio.Queue()
        queue.put_nowait(RecognizedEvent(text="ドレイン", chunk_index=0))
        queue.put_nowait(InterimEvent(text="中間は無視"))

        await accumulator.drain(session, queue)

        assert queue.empty()
        assert len(session.segments) == 1
        assert session.segments[0].text == "ドレイン"

    async def test_drain_on_empty_queue_is_noop(self) -> None:
        broadcaster = SSEBroadcaster()
        accumulator = SegmentAccumulator(broadcaster)
        session = _make_session()
        queue: asyncio.Queue[SttEvent] = asyncio.Queue()

        await accumulator.drain(session, queue)

        assert session.segments == []
