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

import pathlib
import re

import pytest

from server import story
from server.session import SessionManager


class FakeLLM:
    async def complete(self, prompt, json_mode=False):
        return "Ooh, that is so cool!"


class Listener:
    """The branch under test, without a WebSocket or a model behind it."""

    _REACTION_WORDS = SessionManager._REACTION_WORDS
    _STEERING = SessionManager._STEERING
    _WANTS_IT_BACK = SessionManager._WANTS_IT_BACK
    _asked_something_else = SessionManager._asked_something_else
    _story_turn = SessionManager._story_turn

    def __init__(self, kid, telling=None):
        self.kid = kid
        self.llm = FakeLLM()
        self._story = story.Story(kid, telling) if telling else None
        if self._story:
            self._story.step("")
        self._digressions = 0
        self._dwelled = False
        self._story_offered = False
        self._answered_a_question = False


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


class TestDwellingBeforeTheStoryComesBack:
    """The parent's observation, 2026-09-05: "it tries to achieve its objective
    and misses what the kid is asking... after answering, ask him, slowly talk
    about the new topics." A digression used to get one sentence of reply with
    the next beat bolted on in the same breath. Now his subject keeps the floor
    for a whole turn, and the story returns with a spoken bridge."""

    @pytest.mark.asyncio
    async def test_his_subject_keeps_the_floor_for_a_turn(self, kid):
        listener = Listener(kid, "thirsty_crow")
        listener._asked_something_else("Who are Ganesha's friends?")
        out = await listener._story_turn("Mushika is my favourite because he is tiny")
        assert out is None                      # free chat stays on HIS subject

    @pytest.mark.asyncio
    async def test_the_story_returns_with_a_bridge_not_a_jump(self, kid):
        listener = Listener(kid, "thirsty_crow")
        listener._asked_something_else("Who are Ganesha's friends?")
        await listener._story_turn("Mushika is my favourite because he is tiny")
        out = await listener._story_turn("ok")
        assert out and out[0] in story.BRIDGES
        assert listener._digressions == 0 and not listener._dwelled

    @pytest.mark.asyncio
    async def test_asking_for_the_story_back_skips_the_wait(self, kid):
        listener = Listener(kid, "thirsty_crow")
        listener._asked_something_else("Who are Ganesha's friends?")
        out = await listener._story_turn("then what?")
        assert out and any(line in story.BRIDGES for line in out)

    @pytest.mark.asyncio
    async def test_no_bridge_when_nothing_was_interrupted(self, kid):
        listener = Listener(kid, "thirsty_crow")
        out = await listener._story_turn("I think he drops the stones in")
        assert out and not any(line in story.BRIDGES for line in out)


class TestAHelloIsNotContent:
    """He walked in, ChuChu launched a story, he said "hai" — and the hello was
    swallowed as beat one's answer (parent, 2026-09-05). A greeting gets a hello
    back; nothing pending is consumed by it and nothing steps forward."""

    @pytest.mark.parametrize("said", ["hai", "Hi ChuChu!", "hello hello", "namaste", "hey there"])
    def test_a_whole_turn_of_greeting_is_a_greeting(self, said):
        assert story.is_greeting(said)

    @pytest.mark.parametrize("said", ["hi can you tell me about Ganesha", "yes", "nothing"])
    def test_words_with_a_greeting_shape_are_not(self, said):
        assert not story.is_greeting(said)

    @pytest.mark.asyncio
    async def test_a_hello_does_not_step_the_story(self, kid):
        listener = Listener(kid, "thirsty_crow")
        before = listener._story.last_line
        assert await listener._story_turn("hai") is None
        assert listener._story.last_line == before

class TestAStoryOnlyWhenHeAsks:
    """Simplified on the parent's direction (2026-09-06): no objectives at the
    opening, no offers, no driving. ChuChu greets; the conversation is his.
    A story starts on his request and on nothing else."""

    @pytest.mark.asyncio
    async def test_asking_for_one_starts_one(self, kid):
        listener = Listener(kid)
        out = await listener._story_turn("can you tell me a story")
        assert out and listener._story is not None

    @pytest.mark.asyncio
    async def test_ordinary_talk_starts_nothing(self, kid):
        listener = Listener(kid)
        assert await listener._story_turn("I played cricket with Rahul today") is None
        assert listener._story is None


class TestTheGreetingIsNotOptional:
    """He opened the app and got an anecdote with no "Hi Thrinetra" in front of
    it — the prompt said "say hello" and the model skipped it. The greeting is
    written in code, his name in it, and it is the whole opening now."""

    def test_every_written_greeting_carries_his_name(self):
        from server import dimensions
        assert all("{child}" in g for g in dimensions.GREETINGS)
        for g in dimensions.GREETINGS:
            line = g.format(child="Meera")
            assert "Meera" in line and "{" not in line


class TestTheSeamsCarryTheKid:
    """Two call sites lost their `kid` argument in the multi-child migration —
    breaks.farewell got the week's title as the kid, and story.pick got the week
    key — and both crashed at runtime while every unit test stayed green. Each
    component correct, the seam between them not (architecture.md §11)."""

    def test_farewell_and_story_pick_receive_the_kid(self):
        src = (pathlib.Path(__file__).parent.parent / "server" / "session.py").read_text()
        assert re.search(r"breaks\.farewell\(self\.llm,\s*self\.kid", src)
        assert re.search(r"story\.pick\(self\.kid", src)
        assert re.search(r"story\.Story\(\s*self\.kid", src)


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
