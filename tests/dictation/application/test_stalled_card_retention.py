from __future__ import annotations

import threading

from dictation.application.card import CardState
from dictation.application.card_registry import CardRegistry
from dictation.application.stalled_card_retention import StalledCardRetention
from tests.dictation.application.card_fakes import (
    CardKit,
    FakeClient,
    RecordingBroadcaster,
    blocked_until,
    config,
)


class _Env:
    def __init__(self, retained: int) -> None:
        self.retained = retained
        self.registry = CardRegistry()
        self.broadcaster = RecordingBroadcaster()
        self.retention = StalledCardRetention(
            registry=self.registry,
            broadcaster=self.broadcaster,
            retained_count_fn=lambda: self.retained,
        )

    async def stalled_card(self, session_id: str) -> CardKit:
        """`on_stalled` で保持係に加わる、止まったカード。"""
        kit = CardKit(
            FakeClient([ConnectionError("eof")]),
            session_id=session_id,
            broadcaster=self.broadcaster,
            on_stalled=self.retention.add,
        )
        self.registry.register(kit.card)
        kit.card.start()
        kit.speak(b"\x0a\x0a")
        await kit.card.finish()
        await kit.card.wait_settled()
        assert kit.card.state is CardState.STALLED
        return kit

    def expired(self) -> list[str]:
        return [data["session_id"] for data in self.broadcaster.of("retry_expired")]


class TestStalledCardRetention:
    async def test_keeps_only_latest_n_stalled_cards(self) -> None:
        env = _Env(retained=2)
        oldest = await env.stalled_card("s1")
        await env.stalled_card("s2")
        await env.stalled_card("s3")

        assert env.retention.retained_session_ids == ["s2", "s3"]
        assert env.expired() == ["s1"]
        assert env.registry.get("s1") is None
        assert env.registry.get("s3") is not None
        assert oldest.card.pending_chunk_count == 0, "外したカードの声は捨てる"
        assert not await oldest.card.retry(config(FakeClient(["A"])))

    async def test_reducing_n_trims_on_next_judgement(self) -> None:
        env = _Env(retained=3)
        for session_id in ("s1", "s2", "s3"):
            await env.stalled_card(session_id)

        env.retained = 1
        assert env.expired() == [], "減らしただけでは捨てない"
        await env.retention.trim()

        assert env.retention.retained_session_ids == ["s3"]
        assert env.expired() == ["s1", "s2"]

    async def test_zero_keeps_nothing(self) -> None:
        env = _Env(retained=0)

        await env.stalled_card("s1")

        assert env.retention.retained_session_ids == []
        assert env.expired() == ["s1"]

    async def test_stalling_again_moves_card_to_latest(self) -> None:
        env = _Env(retained=2)
        first = await env.stalled_card("s1")
        await env.stalled_card("s2")

        await first.card.retry(config(FakeClient([ConnectionError("again")])))
        await first.card.wait_settled()
        await env.stalled_card("s3")

        assert env.retention.retained_session_ids == ["s1", "s3"]
        assert env.expired() == ["s2"]

    async def test_retrying_card_is_not_discarded(self) -> None:
        env = _Env(retained=1)
        first = await env.stalled_card("s1")
        release = threading.Event()
        await first.card.retry(config(FakeClient([blocked_until(release, "A")])))

        await env.stalled_card("s2")

        retrying_state = first.card.state
        assert retrying_state is CardState.TRANSCRIBING
        assert env.expired() == []
        release.set()
        await first.card.wait_settled()
        assert first.card.state is CardState.DONE

    async def test_removed_card_is_no_longer_counted(self) -> None:
        env = _Env(retained=1)
        first = await env.stalled_card("s1")

        env.retention.remove(first.card)
        await env.stalled_card("s2")

        assert env.retention.retained_session_ids == ["s2"]
        assert env.expired() == []
        assert first.card.pending_chunk_count == 1
