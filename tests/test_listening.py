"""ChuChu's first responsibility: listen to the child and answer what was asked.

Written from a real transcript. Thrinetra asked six times who Lord Ganesha's
friends were, while a story was running, and got the crow and the pot every
time:

    HIM   : Can you tell me Lord Ganesha's friends?
    CHUCHU: Ooh, good guess, let us see! So he looked around, and he saw little
            pebbles lying on the ground.
    HIM   : I'm asking about Lord Ganesha friends.
    CHUCHU: I'm asking about Lord Ganesha friends too! He dropped them in the
            pot, one by one by one!
    HIM   : asking about Lord Ganesha friends. Don't talk about the story.
    CHUCHU: Hmm, you're talking about Lord Ganesha again? That's interesting!
            Now you tell it back to me!

The cause: the check for "he has changed the subject" lived inside the dimension
path, which is never reached while a story is running. Nothing in this app
outranks answering him, and these tests hold that.
"""

import pytest

from server import story
from server.session import SessionManager


class Listener:
    """The branch under test, without a WebSocket or a model behind it."""

    _REACTION_WORDS = SessionManager._REACTION_WORDS
    _STEERING = SessionManager._STEERING
    _asked_something_else = SessionManager._asked_something_else

    def __init__(self, kid, telling=None):
        self.kid = kid
        self._story = story.Story(kid, telling) if telling else None
        if self._story:
            self._story.step("")
        self._wondering = None
        self._asked_about = None
        self._digressions = 0


class TestHisQuestionWins:
    @pytest.mark.parametrize("said", [
        "Can you tell me Lord Ganesha's friends?",
        "Who are Ganesha's friends? I know two, Musika and Nandi.",
        "why do crows have black feathers and not blue ones",
        "what is at the bottom of the sea",
    ])
    def test_a_real_question_interrupts_a_story(self, kid, said):
        assert Listener(kid, "thirsty_crow")._asked_something_else(said)

    @pytest.mark.parametrize("said", [
        "I'm asking about Lord Ganesha friends. Don't talk about the story.",
        "Stop. Listen to me.",
        "no more story",
        "I want to know about volcanoes",
    ])
    def test_an_instruction_counts_too(self, kid, said):
        """He said "Don't talk about the story" — as plain as a 7-year-old gets,
        with no question mark in it. The first version of this check missed it."""
        assert Listener(kid, "thirsty_crow")._asked_something_else(said)

    @pytest.mark.parametrize("said", [
        "did he?", "why?", "then what?", "yes", "I think he puts the stones in",
        "he dropped them in the pot one by one",
    ])
    def test_playing_along_does_not_derail_the_story(self, kid, said):
        """A beat ends with a question, so a short "did he?" is him engaging.
        Treating that as a digression would make the story impossible to tell."""
        assert not Listener(kid, "thirsty_crow")._asked_something_else(said)


class TestWhatHappensToTheStory:
    def test_one_digression_pauses_it(self, kid):
        listener = Listener(kid, "thirsty_crow")
        listener._asked_something_else("Who are Ganesha's friends?")
        assert listener._story is not None          # waiting, not abandoned

    def test_two_in_a_row_lets_it_go(self, kid):
        """A story he has to fight past is worse than no story at all."""
        listener = Listener(kid, "thirsty_crow")
        listener._asked_something_else("Who are Ganesha's friends?")
        listener._asked_something_else("Can you tell me about Ganesha?")
        assert listener._story is None

    def test_a_pending_wonder_is_dropped_not_queued(self, kid):
        """He asked a wonder, got asked one back, and answered with something of
        his own. The answer he was owed is no longer the thing he wants."""
        listener = Listener(kid)
        listener._wondering = ("why is the sky blue", "the air scatters blue light")
        listener._asked_about = "what he had for lunch"
        listener._asked_something_else("who are Ganesha's friends?")
        assert listener._wondering is None
        assert listener._asked_about is None


class TestNotReopeningMidConversation:
    def test_a_reconnect_seconds_later_is_the_same_conversation(self, kid):
        """One afternoon collected four different openings, each starting a new
        subject over the top of what he was in the middle of asking."""
        from server import breaks
        from server.config import Config
        breaks.tick(kid, Config(), now=1_000_000.0)
        assert breaks.since_last_turn(kid, now=1_000_030.0) == 30
        assert breaks.since_last_turn(kid, now=1_000_030.0) < 120

    def test_coming_back_after_tea_gets_a_proper_hello(self, kid):
        from server import breaks
        from server.config import Config
        breaks.tick(kid, Config(), now=1_000_000.0)
        assert breaks.since_last_turn(kid, now=1_003_600.0) > 120

    def test_a_child_who_has_never_spoken_gets_one(self, kid):
        from server import breaks
        assert breaks.since_last_turn(kid) == float("inf")
