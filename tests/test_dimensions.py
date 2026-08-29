"""CURIO's spine: which of the three a session opens on."""

import pytest

from server import curiosity, dimensions, prompts, story


@pytest.fixture
def clean(tmp_path, monkeypatch):
    monkeypatch.setattr(dimensions, "STATE", str(tmp_path / "dimensions.json"))
    monkeypatch.setattr(curiosity, "STATE", str(tmp_path / "curiosity.json"))


class TestRotation:
    def test_never_the_same_twice_running(self, clean):
        """The rule that makes it a rotation rather than a coin toss."""
        seen = [dimensions.next_one() for _ in range(40)]
        assert not any(a == b for a, b in zip(seen, seen[1:]))

    def test_all_three_come_round(self, clean):
        assert set(dimensions.next_one() for _ in range(40)) == set(dimensions.ALL)

    def test_it_survives_closing_the_app(self, clean):
        """A session is one WebSocket, and a 7-year-old opens forty an evening.
        In memory, "never twice running" would mean nothing at all."""
        first = dimensions.next_one()
        # nothing kept in memory — a brand new read, as after a reconnect
        assert dimensions._read()["last"] == first
        assert dimensions.next_one() != first

    def test_a_parent_can_lean_the_mix(self, clean):
        heavy = [dimensions.next_one({"communication": 8}) for _ in range(60)]
        talk = heavy.count(dimensions.COMMUNICATION)
        assert talk > len(heavy) / 3          # leaned…
        assert set(heavy) == set(dimensions.ALL)   # …but nothing is shut out

    def test_the_split_is_reportable(self, clean):
        for _ in range(9):
            dimensions.next_one()
        assert sum(dimensions.counts().values()) == 9


class TestCuriosity:
    def test_a_hundred_questions_with_answers(self):
        assert curiosity.total() == 100
        for topic_key, pairs in curiosity.BANK.items():
            assert len(pairs) == 10, topic_key
            for question, answer in pairs:
                assert len(answer.split()) >= 12, question   # a real explanation
                assert not question.endswith("?")            # ChuChu adds the tone

    def test_it_prefers_the_weeks_topic(self, clean):
        question, _ = curiosity.pick("space")
        assert question in [q for q, _ in curiosity.BANK["space"]]

    def test_it_does_not_ask_the_same_wonder_twice(self, clean):
        first, _ = curiosity.pick("ocean")
        curiosity.note_asked(first)
        assert curiosity.pick("ocean")[0] != first

    def test_asking_never_leaks_the_answer(self):
        """Step one exists to get a guess. An answer in the question kills it."""
        prompt = curiosity.ask_prompt("why do you think the Earth does not fall down")
        assert "Do NOT answer it" in prompt

    def test_telling_hands_over_the_true_answer_verbatim(self):
        prompt = curiosity.tell_prompt("why is the sky blue", "The air scatters blue.",
                                       "because it is made of water")
        assert "The air scatters blue." in prompt
        assert "Never say he is wrong" in prompt
        assert "Do not add any fact" in prompt


class TestCharacterStories:
    def test_ten_values_to_teach(self):
        assert len(story.VALUES) == 10

    def test_a_short_story_is_rejected(self):
        assert not story._usable({"title": "x", "moral": "y",
                                  "beats": ["word " * 20 + "?"] * 3})

    def test_a_beat_that_does_not_ask_is_rejected(self):
        assert not story._usable({"title": "x", "moral": "y",
                                  "beats": ["word " * 20 + "."] * 4})

    def test_a_generic_question_is_rejected(self):
        """"What do you think happens next" fits any story, so it is a question
        about nothing. The first invented batch was full of them."""
        assert not story._usable({
            "title": "x", "moral": "y",
            "beats": ["A crow and a squirrel wanted the very last guava on the "
                      "whole tree and they both got there at the same moment. "
                      "What do you think happens next?"] * 4})

    def test_an_invented_story_is_told_like_any_other(self):
        """Invented once, then FROZEN — spoken word for word like the written
        ones. The failure was never that a model wrote it, it was that a model
        wrote it during the telling."""
        data = {"title": "The Guava", "topic": "invented", "moral": "sharing",
                "beats": [f"beat {i} and a question?" for i in range(4)]}
        s = story.Story("invented", data)
        assert [s.step("") for _ in range(4)] == data["beats"]


class TestCommunication:
    def test_the_openers_slot_into_a_sentence(self):
        """They complete "ask him ___", so they are fragments, not questions —
        ChuChu supplies the tone and the question mark himself."""
        assert len(dimensions.TALK_OPENERS) >= 12
        for opener in dimensions.TALK_OPENERS:
            assert not opener.endswith("?"), opener
            assert opener[0].islower(), opener
            assert len(opener.split()) >= 4, opener

    def test_chuchu_goes_first(self):
        """An opener that only asks is an interview, and he can feel it."""
        assert "{adventure}" in prompts.raw("communication/open")

    def test_the_follow_up_stays_on_what_he_said(self):
        """One question then a new question is an interview. Staying on it three
        or four turns deep is the thing being practised."""
        follow = prompts.raw("communication/follow")
        assert "do not change the subject" in follow
        assert "about that same thing" in follow
