"""Story mode.

The thing worth locking is that a digression cannot lose the story. The model is
never trusted with the plot — the beat counter lives in Story — so "what happens
next" does not depend on whether the child stayed on topic, and there is no
classifier to get it wrong.
"""

import pytest

from server import story


@pytest.fixture
def clean(tmp_path, monkeypatch):
    monkeypatch.setattr(story, "STATE", str(tmp_path / "stories.json"))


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
    def test_it_reaches_the_retell_and_the_moral(self, clean):
        s = story.Story("thirsty_crow")
        said = [s.step("") for _ in range(len(s.data["beats"]) + 1)]
        said.append(s.step(RETOLD))
        assert said[0] == s.data["beats"][0]
        assert "tell it back to me" in said[-2]
        assert "teach us" in said[-1]
        assert not s.active

    def test_every_beat_is_spoken_exactly_once_and_verbatim(self, clean):
        """Verbatim is the point: asked to retell each beat "in its own words",
        a 3B model invented a pond the crow could drink from, which destroys the
        problem the story exists to pose."""
        s = story.Story("lion_and_mouse")
        told = [s.step("") for _ in range(len(s.data["beats"]))]
        assert told == s.data["beats"]

    def test_a_digression_cannot_lose_the_story(self, clean):
        """The whole design. He can talk about his red car for five turns; the
        beat counter is ours, so the story still finishes, one step per turn."""
        s = story.Story("thirsty_crow")
        for i in range(len(s.data["beats"])):
            assert s.step("but i have a red car at home!") == s.data["beats"][i]
        assert s.stage == "asking"

    def test_the_moral_is_never_handed_over(self, clean):
        """He has to say what it means. Being told a moral is being told; saying
        it is understanding it."""
        s = story.Story("two_cats_and_monkey")
        for _ in range(len(s.data["beats"]) + 1):
            s.step("")
        final = s.step("a monkey ate the whole roti while the cats argued about it")
        assert "What do you think" in final
        assert s.data["moral"] not in final

    def test_a_beat_asks_him_to_predict_before_it_tells_him(self, clean):
        """Guessing before being told is what turns listening into thinking."""
        for key, data in story.CATALOGUE.items():
            assert any("?" in beat for beat in data["beats"][:-1]), key


class TestRetell:
    """The retell is the whole point of the feature, so it is the one stage that
    waits for him instead of advancing on a tick."""

    def _to_the_retell(self):
        s = story.Story("thirsty_crow")
        for _ in range(len(s.data["beats"]) + 1):
            s.step("")
        return s

    def test_a_one_word_answer_is_nudged_not_praised(self, clean):
        """It used to congratulate him on a retelling he had not given: the
        machine ticked on while he was still saying "yes"."""
        s = self._to_the_retell()
        reply = s.step("yes")
        assert "what happened" in reply.lower()
        assert "remembered so much" not in reply
        assert s.active

    def test_a_real_retelling_is_celebrated(self, clean):
        s = self._to_the_retell()
        assert "remembered so much" in s.step(RETOLD)
        assert not s.active

    def test_it_stops_asking_after_two_nudges(self, clean):
        """A third ask is badgering, and he may just not want to today."""
        s = self._to_the_retell()
        s.step("no")
        s.step("dunno")
        assert "remembered so much" in s.step("no")
        assert not s.active

    def test_nothing_answers_over_the_top_of_him_mid_retell(self, clean):
        s = self._to_the_retell()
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
    def test_it_does_not_repeat_a_story(self, clean):
        first = story.Story(story.pick())
        for _ in range(len(first.data["beats"]) + 1):
            first.step("")
        first.step(RETOLD)                    # to the end, marking it heard
        assert story.pick() != first.key

    def test_it_prefers_the_weeks_topic(self, clean):
        assert story.CATALOGUE[story.pick("panchatantra")]["topic"] == "panchatantra"

    def test_an_unknown_topic_still_returns_a_story(self, clean):
        assert story.pick("dinosaurs") in story.CATALOGUE

    def test_it_recycles_once_he_has_heard_them_all(self, clean):
        for key in list(story.CATALOGUE):
            s = story.Story(key)
            for _ in range(len(s.data["beats"]) + 1):
                s.step("")
            s.step(RETOLD)
        assert story.pick() in story.CATALOGUE      # oldest, not a crash
