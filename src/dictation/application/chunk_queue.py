from __future__ import annotations

import asyncio
from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dictation.domain.models import Chunk


class ChunkQueue:
    """1枚のカードの区間 (`Chunk`) の行列。

    区切り係が末尾に積み、文字起こし係が先頭から1件ずつ読む。読んだだけでは
    取り除かず、送信が成功した区間だけを `remove_head()` で取り除く。送れて
    いない区間 (止まった・中止した) は先頭に残り、手動再試行でそこから送り直す。

    `close()` 後は新しい区間は来ない (録音の終了・中止)。イベントループの
    スレッドからだけ使う。
    """

    def __init__(self) -> None:
        self._chunks: deque[Chunk] = deque()
        self._closed = False
        self._changed = asyncio.Event()

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def head(self) -> Chunk | None:
        """先頭の区間 (待たない。空なら `None`)。"""
        return self._chunks[0] if self._chunks else None

    def put(self, chunk: Chunk) -> None:
        if self._closed:
            msg = "ChunkQueue is closed"
            raise RuntimeError(msg)
        self._chunks.append(chunk)
        self._changed.set()

    def close(self) -> None:
        self._closed = True
        self._changed.set()

    async def wait_head(self) -> Chunk | None:
        """先頭の区間を取り除かずに返す。空なら次の区間か `close()` を待つ。

        閉じていて空なら `None` (送るべき区間がもう来ない)。
        """
        while True:
            if self._chunks:
                return self._chunks[0]
            if self._closed:
                return None
            self._changed.clear()
            await self._changed.wait()

    def remove_head(self, chunk: Chunk) -> None:
        """送信に成功した先頭の区間を取り除く。

        先頭が `chunk` でなければ `ValueError` (送った区間と取り除く区間が
        ずれると、区間を取りこぼすか二重に送るため)。
        """
        if not self._chunks or self._chunks[0] is not chunk:
            msg = f"chunk {chunk.chunk_index} is not at the head"
            raise ValueError(msg)
        self._chunks.popleft()

    def discard(self) -> None:
        """残っている区間をすべて捨てて閉じる (止まったカードの声を手放す)。"""
        self._chunks.clear()
        self.close()
