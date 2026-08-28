"""The break nudge.

The whole point is that it survives the obvious dodge: tap to stop, tap to start.
That is what a child does when told to stop, and an in-memory timer loses to it.
"""

import pytest

from server import breaks


@pytest.fixture
def clock(tmp_path, monkeypatch):
    """Isolate the state file so tests never touch the real playtime.json."""
    monkeypatch.setattr(breaks, "STATE", str(tmp_path / "playtime.json"))


class Config:
    play_minutes = 10
    break_minutes = 10


def talk_for(minutes, start=1_000_000.0, step=30):
    """Simulate a turn every `step` seconds. Returns the turn that nudged, if any."""
    nudged_at = None
    for i in range(int(minutes * 60 / step) + 1):
        result = breaks.tick(Config(), now=start + i * step)
        if result["nudge"]:
            nudged_at = result["stretch_s"]
    return nudged_at


class TestNudge:
    def test_a_short_chat_is_left_alone(self, clock):
        assert talk_for(5) is None

    def test_ten_minutes_ends_the_conversation(self, clock):
        nudged_at = talk_for(11)
        assert nudged_at is not None
        assert 600 <= nudged_at < 660          # fires at 10 min, not late

    def test_it_asks_once_not_every_turn(self, clock):
        fired = sum(
            breaks.tick(Config(), now=1_000_000.0 + i * 30)["nudge"]
            for i in range(40)                  # 20 minutes of talking
        )
        assert fired == 1

    def test_stopping_and_restarting_does_not_reset_the_clock(self, clock):
        """The dodge. Nine minutes, close the app, reopen ten seconds later."""
        for i in range(18):
            breaks.tick(Config(), now=1_000_000.0 + i * 30)     # 9 minutes
        # A new socket, a new SessionManager, no in-memory state — and the clock
        # has to remember anyway.
        after = breaks.tick(Config(), now=1_000_000.0 + 18 * 30 + 10)
        assert after["stretch_s"] >= 9 * 60

    def test_a_real_break_earns_a_fresh_stretch(self, clock):
        talk_for(11)
        # Away for eleven minutes, then back.
        again = breaks.tick(Config(), now=1_000_000.0 + 11 * 60 + 11 * 60)
        assert again["stretch_s"] == 0
        assert not again["nudge"]
        assert talk_for(11, start=1_000_000.0 + 22 * 60) is not None

    def test_a_toilet_break_is_not_a_break(self, clock):
        """Two minutes away is not going outside — the stretch continues, and the
        two minutes themselves are not counted as play."""
        for i in range(17):                                     # 8 minutes of turns
            breaks.tick(Config(), now=1_000_000.0 + i * 30)
        after = breaks.tick(Config(), now=1_000_000.0 + 8 * 60 + 120)
        assert 8 * 60 <= after["stretch_s"] < 9 * 60

    def test_time_away_is_never_counted_as_play(self, clock):
        breaks.tick(Config(), now=1_000_000.0)
        after = breaks.tick(Config(), now=1_000_000.0 + 3600)
        assert after["today_s"] < 60            # an hour away is not an hour played


class TestFarewell:
    """The goodbye is a separate one-shot completion, not an extra rule on the
    system prompt — that was tried and llama3.2:3b ignored it every time."""

    class FakeLLM:
        def __init__(self):
            self.prompt = None

        async def complete(self, prompt, json_mode=False):
            self.prompt = prompt
            return "I have to run about! Go and count the crows and tell me."

    @pytest.mark.asyncio
    async def test_it_asks_for_something_to_go_and_do(self):
        llm = self.FakeLLM()
        await breaks.farewell(llm)
        # The errand is the point: "go and do something else" is a dismissal,
        # "count the crows and tell me" is an invitation, and only one brings
        # him back with something to say.
        assert "away from the screen" in llm.prompt
        assert "hear about it when he comes back" in llm.prompt

    @pytest.mark.asyncio
    async def test_the_errand_follows_the_weeks_topic(self):
        llm = self.FakeLLM()
        await breaks.farewell(llm, "Ramayana")
        assert "Ramayana" in llm.prompt

    @pytest.mark.asyncio
    async def test_no_topic_leaves_the_errand_open(self):
        llm = self.FakeLLM()
        await breaks.farewell(llm)
        assert "something to do with" not in llm.prompt
