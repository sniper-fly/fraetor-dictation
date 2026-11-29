from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dictation.application.card import Card

logger = logging.getLogger(__name__)


class CardRegistry:
    """カード台帳。session_id でカードを登録・引く・外すだけで、判断はしない。

    録音サービスがユーザーの指示 (終了・中止・再試行) を session_id で
    カードに届けるために使う。
    """

    def __init__(self) -> None:
        self._cards: dict[str, Card] = {}

    def __len__(self) -> int:
        return len(self._cards)

    def __contains__(self, session_id: object) -> bool:
        return session_id in self._cards

    def register(self, card: Card) -> None:
        if card.session_id in self._cards:
            msg = f"card {card.session_id} is already registered"
            raise ValueError(msg)
        self._cards[card.session_id] = card

    def get(self, session_id: str) -> Card | None:
        return self._cards.get(session_id)

    def remove(self, session_id: str) -> None:
        """外す。登録されていなければ何もしない。"""
        self._cards.pop(session_id, None)

    async def shutdown(self, timeout: float) -> None:
        """動いているカードの確定を `timeout` 秒まで待ち、待ちきれなければ止める。"""
        cards = list(self._cards.values())
        if not cards:
            return
        waits = {asyncio.create_task(card.wait_settled()): card for card in cards}
        _, pending = await asyncio.wait(set(waits), timeout=timeout)
        if pending:
            logger.warning(
                "CardRegistry shutdown timed out with %d cards running", len(pending)
            )
        for task in pending:
            task.cancel()
            await waits[task].close()
