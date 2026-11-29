from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from dictation.application.card import CardState

if TYPE_CHECKING:
    from collections.abc import Callable

    from dictation.application.card import Card
    from dictation.application.card_registry import CardRegistry
    from dictation.domain.ports import EventBroadcasterPort

logger = logging.getLogger(__name__)


class StalledCardRetention:
    """止まったカードを止まった順に直近 `retained_count_fn()` 枚だけ残す。

    外したカードは声を捨て (`Card.discard`)、台帳から外し、`retry_expired` を
    配信する。保持数は判定のたび (`add` / `trim`) に読むため、減らすと次の
    判定で切り詰める。

    再試行中 (`TRANSCRIBING`) のカードは数に含めるが、その場では捨てない。
    再試行の結果が `STALLED` なら `add` で止まった順の末尾に回り、`DONE` なら
    `remove` で外れる。ライブラリは画面のカード数を知らず、保持数だけを受け取る。
    """

    def __init__(
        self,
        *,
        registry: CardRegistry,
        broadcaster: EventBroadcasterPort,
        retained_count_fn: Callable[[], int],
    ) -> None:
        self._registry = registry
        self._broadcaster = broadcaster
        self._retained_count_fn = retained_count_fn
        self._order: list[Card] = []

    @property
    def retained_session_ids(self) -> list[str]:
        """止まった順 (古い順)。"""
        return [card.session_id for card in self._order]

    async def add(self, card: Card) -> None:
        """止まったカードを止まった順の末尾に加え、切り詰める。"""
        self._order = [c for c in self._order if c is not card]
        self._order.append(card)
        await self.trim()

    def remove(self, card: Card) -> None:
        """保持から外す (再試行で `DONE` になったとき)。声は捨てない。"""
        self._order = [c for c in self._order if c is not card]

    async def trim(self) -> None:
        retained_count = max(self._retained_count_fn(), 0)
        overflow = len(self._order) - retained_count
        if overflow <= 0:
            return
        excess, kept = self._order[:overflow], self._order[overflow:]
        still_running = [c for c in excess if c.state is not CardState.STALLED]
        self._order = still_running + kept
        for card in excess:
            if card.state is CardState.STALLED:
                await self._expire(card)

    async def _expire(self, card: Card) -> None:
        card.discard()
        self._registry.remove(card.session_id)
        logger.info("Stalled card expired: %s", card.session_id)
        try:
            await self._broadcaster.broadcast(
                "retry_expired", {"session_id": card.session_id}
            )
        except Exception:
            logger.exception("Broadcast failed: event=retry_expired")
