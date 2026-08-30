"""Checked answers, because the model is fluent and wrong.

Thrinetra asked three times who Lord Ganesha's friends are. He got "the other
gods, like Brahma and Vishnu", then "a mouse friend named Murugan" — Murugan is
Ganesha's brother — then "snake, monkey and elephant". Three tries, three
different wrong answers, every one delivered with complete confidence.

He already knew the answer. He wanted to hear it back.
"""

import re

import pytest

from server import facts, prompts


class TestTheAnswersAreThere:
    @pytest.mark.parametrize("asked,must_say", [
        ("Who are Lord Ganesha's friends?", "Mushika"),
        ("who is ganesha's mouse", "Mushika"),
        ("who is ganesha's brother", "Kartikeya"),
        ("who is ganesha's father", "Shiva"),
        ("who is nandi", "Shiva"),
        ("tell me about hanuman", "Rama"),
        ("who is sita", "Rama"),
        ("who took sita away", "Ravana"),
        ("what is a vanara", "monkey"),
        ("who is krishna's brother", "Balarama"),
    ])
    def test_the_questions_he_asks_have_checked_answers(self, asked, must_say):
        answer = facts.lookup(asked)
        assert answer is not None, asked
        assert must_say in answer

    def test_nandi_is_shivas_bull_not_ganeshas(self):
        """The detail the model kept getting wrong, and the one Thrinetra half
        knew. Nandi belongs to his father — near enough to count as family, and
        worth being exactly right about."""
        answer = facts.lookup("who are ganesha's friends")
        assert "Nandi the bull belongs to his father Shiva" in answer

    def test_murugan_is_the_brother_not_the_mouse(self):
        """It said "a mouse friend named Murugan". Murugan IS Kartikeya."""
        assert "brother" in facts.lookup("who is murugan")
        assert "Murugan" not in facts.lookup("who is ganesha's mouse")


class TestNotKnowingIsFine:
    @pytest.mark.parametrize("asked", [
        "why is the sky blue",
        "what did you have for breakfast",
        "how do aeroplanes fly",
    ])
    def test_nothing_is_invented_for_what_is_not_in_the_bank(self, asked):
        """None is a good outcome: ChuChu then says he is not sure and asks HIM,
        which is honest and is also how a child ends up doing the explaining."""
        assert facts.lookup(asked) is None

    def test_matching_needs_every_word(self):
        """Deliberately dumb matching. A cleverer matcher fires on the wrong
        entry, and a wrong fact confidently delivered is the whole problem."""
        assert facts.lookup("ganesha") is None          # too vague to answer
        assert facts.lookup("tell me about the mouse") is None


class TestTheAnswersAreSayable:
    def test_every_fact_is_short_enough_to_speak(self):
        for keys, fact in facts.BANK:
            assert len(fact.split()) <= 45, keys

    def test_no_fact_hedges(self):
        """These are the checked ones. Hedging belongs in the path where there is
        no answer, not in the answers themselves."""
        for keys, fact in facts.BANK:
            assert "I think" not in fact and "maybe" not in fact, keys

    def test_the_prompt_forbids_adding_names(self):
        text = prompts.raw("facts/answer")
        assert "do not add a single name" in text
        assert "do not swap one name for another" in text
