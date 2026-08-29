"""Weekly review.

Two things are worth locking. The counting must be arithmetic a parent can trust
(minutes, sittings, questions). And the attribution guard must hold: asked what
Thrinetra explained, the model reliably hands back ChuChu's lines instead, and
without _by_speaker the digest reports the bot's growth as the child's.
"""

import datetime
import json
import pathlib

import pytest

from server import review

MONDAY = datetime.date(2026, 8, 24)


def _turn(day, hhmm, role, text):
    return {"t": f"{day.isoformat()}T{hhmm}:00", "role": role, "text": text}


@pytest.fixture
def week_kid(kid):
    """A child with two sittings on Monday (12 minutes apart) and one Tuesday."""
    folder = pathlib.Path(kid.transcripts)
    folder.mkdir(parents=True, exist_ok=True)
    lines = [
        _turn(MONDAY, "09:00", "user", "Why is the sky blue?"),
        _turn(MONDAY, "09:03", "assistant", "I think birds paint it!"),
        _turn(MONDAY, "09:04", "user", "No, it is the tiny bits of air bending the light"),
        _turn(MONDAY, "09:30", "user", "I found the sparkly rock"),
        _turn(MONDAY, "09:32", "assistant", "Show me!"),
    ]
    (folder / f"{MONDAY.isoformat()}.jsonl").write_text(
        "\n".join(json.dumps(line) for line in lines) + "\n"
    )
    tuesday = MONDAY + datetime.timedelta(days=1)
    (folder / f"{tuesday.isoformat()}.jsonl").write_text(
        json.dumps(_turn(tuesday, "18:00", "user", "Hello")) + "\n"
        "this line is torn and must not kill the read\n"
    )
    return kid


class TestCounting:
    def test_sittings_split_on_a_gap(self, week_kid):
        _, by_day = review.load_week(week_kid.transcripts, days=7, end=MONDAY + datetime.timedelta(days=1))
        assert review._sittings(by_day[MONDAY]) == 2

    def test_minutes_sum_the_sittings_not_the_span(self, week_kid):
        """09:00-09:04 and 09:30-09:32 is 6 minutes, not the 32 between the ends."""
        _, by_day = review.load_week(week_kid.transcripts, days=7, end=MONDAY + datetime.timedelta(days=1))
        assert review._minutes(by_day[MONDAY]) == 6.0

    def test_a_lone_turn_still_counts_as_time(self, week_kid):
        tuesday = MONDAY + datetime.timedelta(days=1)
        _, by_day = review.load_week(week_kid.transcripts, days=7, end=tuesday)
        assert review._minutes(by_day[tuesday]) == review._MIN_SESSION

    def test_questions_are_his_only(self, week_kid):
        _, by_day = review.load_week(week_kid.transcripts, days=7, end=MONDAY)
        assert review._questions(by_day[MONDAY]) == ["Why is the sky blue?"]

    def test_the_same_question_asked_twice_is_listed_once(self):
        assert review._distinct(["Why is the sky blue?", "why is the sky blue"]) == [
            "Why is the sky blue?"
        ]

    def test_a_torn_line_does_not_lose_the_day(self, week_kid):
        tuesday = MONDAY + datetime.timedelta(days=1)
        _, by_day = review.load_week(week_kid.transcripts, days=7, end=tuesday)
        assert len(by_day[tuesday]) == 1


class TestAttribution:
    turns = [
        {"role": "user", "text": "It is the tiny bits of air bending the light"},
        {"role": "assistant", "text": "Go and find me a sparkly rock in the park"},
    ]

    def test_chuchus_words_are_not_his_growth(self):
        quotes = ["Go and find me a sparkly rock in the park",
                  "It is the tiny bits of air bending the light"]
        assert review._by_speaker(quotes, self.turns, his=True) == [
            "It is the tiny bits of air bending the light"
        ]

    def test_his_own_question_is_not_a_mission(self):
        quotes = ["It is the tiny bits of air bending the light",
                  "Go and find me a sparkly rock in the park"]
        assert review._by_speaker(quotes, self.turns, his=False) == [
            "Go and find me a sparkly rock in the park"
        ]

    def test_near_duplicates_collapse(self):
        quotes = ["It is the tiny bits of air bending the light",
                  "It is the tiny bits of air bending the light!"]
        assert len(review._by_speaker(quotes, self.turns, his=True)) == 1

    def test_junk_survives_without_raising(self):
        assert review._by_speaker([None, 42, ""], self.turns, his=True) == []


class TestBuild:
    @pytest.mark.asyncio
    async def test_a_broken_judgement_still_yields_the_counting(self, week_kid):
        """The LLM is the unreliable half. Losing it must not lose the digest."""

        class Broken:
            async def complete(self, prompt, json_mode=False):
                return "sorry, I am not going to answer that"

        result = await review.build(Broken(), week_kid, days=7,
                                    end=MONDAY + datetime.timedelta(days=1))
        assert result["counted"]["sittings"] == 3
        assert result["judged"] == {"explained": [], "mentions": 0,
                                    "missions": [], "flags": []}

    @pytest.mark.asyncio
    async def test_an_empty_week_asks_the_model_nothing(self, kid):
        class Never:
            async def complete(self, prompt, json_mode=False):
                raise AssertionError("no transcript, nothing to judge")

        result = await review.build(Never(), kid, days=7, end=MONDAY)
        assert result["counted"]["minutes"] == 0
