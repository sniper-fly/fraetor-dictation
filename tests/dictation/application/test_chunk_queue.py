from __future__ import annotations

import asyncio

import pytest

from dictation.application.chunk_queue import ChunkQueue
from dictation.domain.models import Chunk


def _chunk(index: int) -> Chunk:
    return Chunk(chunk_index=index, wav=bytes([index]), phase="flush")


class TestChunkQueue:
    async def test_head_is_kept_until_removed(self) -> None:
        queue = ChunkQueue()
        first = _chunk(0)
        queue.put(first)
        queue.put(_chunk(1))

        assert await queue.wait_head() is first
        assert await queue.wait_head() is first
        queue.remove_head(first)

        head = await queue.wait_head()
        assert head is not None
        assert head.chunk_index == 1
        assert len(queue) == 1

    async def test_wait_head_waits_for_next_chunk(self) -> None:
        queue = ChunkQueue()
        waiting = asyncio.create_task(queue.wait_head())
        await asyncio.sleep(0)
        assert not waiting.done()

        chunk = _chunk(0)
        queue.put(chunk)

        assert await waiting is chunk

    async def test_wait_head_returns_none_when_closed_and_empty(self) -> None:
        queue = ChunkQueue()
        waiting = asyncio.create_task(queue.wait_head())
        await asyncio.sleep(0)

        queue.close()

        assert await waiting is None

    async def test_closed_queue_still_returns_remaining_chunks(self) -> None:
        queue = ChunkQueue()
        chunk = _chunk(0)
        queue.put(chunk)
        queue.close()

        assert await queue.wait_head() is chunk

    def test_put_after_close_is_rejected(self) -> None:
        queue = ChunkQueue()
        queue.close()

        with pytest.raises(RuntimeError):
            queue.put(_chunk(0))

    def test_remove_head_rejects_non_head_chunk(self) -> None:
        queue = ChunkQueue()
        queue.put(_chunk(0))
        second = _chunk(1)
        queue.put(second)

        with pytest.raises(ValueError, match="not at the head"):
            queue.remove_head(second)
        assert len(queue) == 2

    async def test_discard_drops_chunks_and_closes(self) -> None:
        queue = ChunkQueue()
        queue.put(_chunk(0))

        queue.discard()

        assert len(queue) == 0
        assert queue.closed
        assert await queue.wait_head() is None
