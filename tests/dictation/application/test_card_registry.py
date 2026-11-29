from __future__ import annotations

import asyncio
import threading

import pytest

from dictation.application.card import CardState
from dictation.application.card_registry import CardRegistry
from tests.dictation.application.card_fakes import CardKit, FakeClient, blocked_until


class TestCardRegistry:
    def test_register_get_remove(self) -> None:
        registry = CardRegistry()
        card = CardKit(FakeClient([]), session_id="s1").card

        registry.register(card)

        assert registry.get("s1") is card
        assert "s1" in registry
        assert len(registry) == 1
        registry.remove("s1")
        assert registry.get("s1") is None
        registry.remove("s1")  # 2回目は何もしない

    def test_duplicate_session_id_is_rejected(self) -> None:
        registry = CardRegistry()
        registry.register(CardKit(FakeClient([]), session_id="s1").card)

        with pytest.raises(ValueError, match="already registered"):
            registry.register(CardKit(FakeClient([]), session_id="s1").card)

    async def test_shutdown_waits_for_running_cards(self) -> None:
        registry = CardRegistry()
        release = threading.Event()
        kit = CardKit(FakeClient([blocked_until(release, "A")]))
        registry.register(kit.card)
        kit.card.start()
        kit.speak(b"\x0a\x0a")
        await kit.card.finish()

        shutdown = asyncio.create_task(registry.shutdown(timeout=2))
        await asyncio.sleep(0.05)
        assert not shutdown.done()
        release.set()
        await shutdown

        assert kit.card.state is CardState.DONE

    async def test_shutdown_closes_cards_that_do_not_settle_in_time(self) -> None:
        registry = CardRegistry()
        release = threading.Event()
        kit = CardKit(FakeClient([blocked_until(release)]))
        registry.register(kit.card)
        kit.card.start()
        kit.speak(b"\x0a\x0a")
        await kit.card.finish()

        await asyncio.wait_for(registry.shutdown(timeout=0.05), timeout=1)
        release.set()

        assert kit.card.state is CardState.TRANSCRIBING
        assert "session_end" not in kit.broadcaster.names()

    async def test_shutdown_returns_immediately_for_stalled_cards(self) -> None:
        registry = CardRegistry()
        kit = CardKit(FakeClient([ConnectionError("eof")]))
        registry.register(kit.card)
        kit.card.start()
        kit.speak(b"\x0a\x0a")
        await kit.card.finish()
        await kit.card.wait_settled()

        await asyncio.wait_for(registry.shutdown(timeout=5), timeout=0.5)
