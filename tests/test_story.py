"""Story mode.

The thing worth locking is that a digression cannot lose the story. The model is
never trusted with the plot — the beat counter lives in Story — so "what happens
next" does not depend on whether the child stayed on topic, and there is no
classifier to get it wrong.
"""

import re

import pytest

from server import story


class TestAsking:
    """Starting is his call. A story he did not ask for is a lesson in a costume."""

    @pytest.mark.parametrize("said", [
        "tell me a story",
        "ChuChu can you tell me a story please",
        "another story!",
        "i want one more story",
        "story time",
    ])
    def test_he_asked(self, said):
        assert story.wants_story(said)

    @pytest.mark.parametrize("said", [
        "what did you do today",
        "i drew a dinosaur at school",
        "why is the sky blue",
    ])
    def test_he_did_not_ask(self, said):
        assert not story.wants_story(said)


RETOLD = ("the crow was thirsty and he found a pot but it was too deep so he "
          "put stones in and drank it")


class TestArc:
    def test_it_reaches_the_retell_and_the_moral(self, kid):
        s = story.Story(kid, "thirsty_crow")
        said = [s.step("") for _ in range(len(s.data["beats"]) + 1)]
        said.append(s.step(RETOLD))
        assert said[0] == s.data["beats"][0]
        assert "tell it back to me" in said[-2]
        assert "teach us" in said[-1]
        assert not s.active

    def test_every_beat_is_spoken_exactly_once_and_verbatim(self, kid):
        """Verbatim is the point: asked to retell each beat "in its own words",
        a 3B model invented a pond the crow could drink from, which destroys the
        problem the story exists to pose."""
        s = story.Story(kid, "lion_and_mouse")
        told = [s.step("") for _ in range(len(s.data["beats"]))]
        assert told == s.data["beats"]

    def test_a_digression_cannot_lose_the_story(self, kid):
        """The whole design. He can talk about his red car for five turns; the
        beat counter is ours, so the story still finishes, one step per turn."""
        s = story.Story(kid, "thirsty_crow")
        for i in range(len(s.data["beats"])):
            assert s.step("but i have a red car at home!") == s.data["beats"][i]
        assert s.stage == "asking"

    def test_the_moral_is_never_handed_over(self, kid):
        """He has to say what it means. Being told a moral is being told; saying
        it is understanding it."""
        s = story.Story(kid, "two_cats_and_monkey")
        for _ in range(len(s.data["beats"]) + 1):
            s.step("")
        final = s.step("a monkey ate the whole roti while the cats argued about it")
        assert "What do you think" in final
        assert s.data["moral"] not in final

    def test_a_beat_asks_him_to_predict_before_it_tells_him(self, kid):
        """Guessing before being told is what turns listening into thinking."""
        for key, data in story.CATALOGUE.items():
            assert any("?" in beat for beat in data["beats"][:-1]), key


class TestRetell:
    """The retell is the whole point of the feature, so it is the one stage that
    waits for him instead of advancing on a tick."""

    def _to_the_retell(self, kid):
        s = story.Story(kid, "thirsty_crow")
        for _ in range(len(s.data["beats"]) + 1):
            s.step("")
        return s

    def test_a_one_word_answer_is_nudged_not_praised(self, kid):
        """It used to congratulate him on a retelling he had not given: the
        machine ticked on while he was still saying "yes"."""
        s = self._to_the_retell(kid)
        reply = s.step("yes")
        assert "what happened" in reply.lower()
        assert "remembered so much" not in reply
        assert s.active

    def test_a_real_retelling_is_celebrated(self, kid):
        s = self._to_the_retell(kid)
        assert "remembered so much" in s.step(RETOLD)
        assert not s.active

    def test_it_stops_asking_after_two_nudges(self, kid):
        """A third ask is badgering, and he may just not want to today."""
        s = self._to_the_retell(kid)
        s.step("no")
        s.step("dunno")
        assert "remembered so much" in s.step("no")
        assert not s.active

    def test_nothing_answers_over_the_top_of_him_mid_retell(self, kid):
        s = self._to_the_retell(kid)
        assert s.expects_retell


class TestDigressions:
    @pytest.mark.parametrize("said", [
        "why do crows have black feathers",
        "i have a red car at home do you want to see it",
    ])
    def test_a_real_remark_gets_an_answer(self, said):
        """The red car was ignored once and ChuChu ploughed on with the crow —
        the exact behaviour that makes a child stop talking to something."""
        assert story.deserves_reply(said)

    @pytest.mark.parametrize("said", ["okay", "yeah", "mm hmm"])
    def test_an_acknowledgement_gets_no_answer(self, said):
        assert not story.deserves_reply(said)


class TestPicking:
    def test_it_does_not_repeat_a_story(self, kid):
        first = story.Story(kid, story.pick(kid))
        for _ in range(len(first.data["beats"]) + 1):
            first.step("")
        first.step(RETOLD)                    # to the end, marking it heard
        assert story.pick(kid) != first.key

    def test_it_prefers_the_weeks_topic(self, kid):
        assert story.CATALOGUE[story.pick("panchatantra")]["topic"] == "panchatantra"

    def test_an_unknown_topic_still_returns_a_story(self, kid):
        assert story.pick("dinosaurs") in story.CATALOGUE

    def test_it_recycles_once_he_has_heard_them_all(self, kid):
        for key in list(story.CATALOGUE):
            s = story.Story(kid, key)
            for _ in range(len(s.data["beats"]) + 1):
                s.step("")
            s.step(RETOLD)
        assert story.pick(kid) in story.CATALOGUE      # oldest, not a crash


class TestChuChuStartsIt:
    """He opens. A silent screen makes a 7-year-old responsible for thinking of
    something to say, which is exactly the moment he goes back to a game."""

    @pytest.mark.parametrize("said", ["yes", "yeah!", "ok", "sure", "tell me",
                                      "yes please chuchu"])
    def test_taking_up_the_offer(self, said):
        assert story.is_yes(said)

    @pytest.mark.parametrize("said", ["no", "not now", "i want to talk about dinosaurs"])
    def test_turning_it_down(self, said):
        assert not story.is_yes(said)

    def test_the_offer_is_an_actual_offer(self, kid):
        """Fixed words on purpose: a model asked to "maybe mention a story"
        mentions everything except a story. And it names the story on offer —
        an offer he can picture is one he can actually want."""
        line = story.offer(kid, "The Thirsty Crow")
        assert line.rstrip().endswith(("?", "!"))
        assert "The Thirsty Crow" in line
        assert all("story" in o.lower() and "{hook}" in o for o in story.OFFERS)

    def test_the_offer_varies(self, kid):
        seen = {story.offer(kid, "The Thirsty Crow") for _ in range(40)}
        assert len(seen) >= 2

    def test_no_second_story_the_same_day(self, kid):
        assert not story.told_today(kid)
        s = story.Story(kid, "thirsty_crow")
        for _ in range(len(s.data["beats"]) + 1):
            s.step("")
        s.step(RETOLD)
        assert story.told_today(kid)


class TestEveryBeatIsAQuestion:
    def test_the_story_is_a_conversation_not_a_recording(self):
        """A story told AT a child is a recording. One that stops to ask him
        something is a conversation, and he does the thinking in the gaps."""
        for key, data in story.CATALOGUE.items():
            for i, beat in enumerate(data["beats"]):
                assert beat.rstrip().endswith("?"), f"{key} beat {i}"

    def test_the_questions_are_not_all_the_same_shape(self):
        """Four "what happens next" in a row is a quiz. Mix prediction with
        opinion and with his own life, or he learns the rhythm and stops
        thinking."""
        for key, data in story.CATALOGUE.items():
            # Split on every sentence ending, not just the full stop — half the
            # beats end an exclamation and then ask.
            openers = {re.split(r"[.!?]", beat.strip())[-2].strip().split()[0].lower()
                       for beat in data["beats"]}
            assert len(openers) >= 3, f"{key}: {sorted(openers)}"


class TestTheLibrary:
    """Eighteen stories that have been told to children for two thousand years.
    Retellings, not copies — the tales are public domain, the words are ours."""

    def test_every_value_has_a_story(self):
        told = {s["value"] for s in story.CATALOGUE.values()}
        assert not [v for v in story.VALUES if v not in told]

    def test_every_story_is_well_formed(self):
        for key, data in story.CATALOGUE.items():
            assert len(data["beats"]) == 4, key
            assert all(b.strip().endswith("?") for b in data["beats"]), key
            assert data.get("value") and data.get("moral") and data.get("topic"), key

    def test_no_beat_says_the_moral_out_loud(self):
        """Being told a moral is being told. He has to say it himself."""
        for key, data in story.CATALOGUE.items():
            for beat in data["beats"]:
                low = beat.lower()
                assert "moral" not in low and "lesson" not in low, key

    def test_the_written_ones_are_preferred_over_invention(self, kid):
        """Invention exists to stop the library running out, not to replace it —
        the invented stories passed their gates but the causality was thin."""
        assert story.pick_by_value(kid, "keeping a promise") is not None

    def test_invention_takes_over_when_a_value_is_used_up(self, kid):
        used = [k for k, v in story.CATALOGUE.items()
                if v["value"] == "keeping a promise"]
        assert story.pick_by_value(kid, "keeping a promise", heard=used) is None
