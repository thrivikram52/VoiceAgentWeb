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
    _NO_TOPIC = SessionManager._NO_TOPIC
    _asked_something_else = SessionManager._asked_something_else
    _story_turn = SessionManager._story_turn
    _story_from_offer = SessionManager._story_from_offer
    _dimension_turn = SessionManager._dimension_turn
    _dry = SessionManager._dry
    _offer_a_story = SessionManager._offer_a_story
    _open_with_his_day = SessionManager._open_with_his_day
    _ADVENTURES = SessionManager._ADVENTURES

    def __init__(self, kid, telling=None):
        self.kid = kid
        self.llm = FakeLLM()
        self._story = story.Story(kid, telling) if telling else None
        if self._story:
            self._story.step("")
        self._wondering = None
        self._asked_about = None
        self._digressions = 0
        self._dwelled = False
        self._story_offered = False
        self._story_on_offer = None
        self._drive_pending = True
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

    def test_a_pending_wonder_is_dropped_not_queued(self, kid):
        """He asked a wonder, got asked one back, and answered with something of
        his own. The answer he was owed is no longer the thing he wants."""
        listener = Listener(kid)
        listener._wondering = ("why is the sky blue", "the air scatters blue light")
        listener._asked_about = "what he had for lunch"
        listener._asked_something_else("who are Ganesha's friends?")
        assert listener._wondering is None
        assert listener._asked_about is None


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

    @pytest.mark.asyncio
    async def test_a_hello_does_not_kill_an_open_offer(self, kid):
        listener = Listener(kid)
        listener._story_offered = True
        assert await listener._story_turn("hai") is None
        assert listener._story_offered            # still open for his yes

    @pytest.mark.asyncio
    async def test_a_hello_is_not_a_guess_at_the_wonder(self, kid):
        listener = Listener(kid)
        listener._wondering = ("why is the sky blue", "the air scatters blue light")
        assert await listener._dimension_turn("hai") is None
        assert listener._wondering is not None    # still owed the answer


class TestTheStoryIsOfferedNeverLaunched:
    """First objective: talk to him. The dimension drives only when the talk
    runs dry, and even then the story waits for his yes."""

    def test_an_offer_starts_no_story(self, kid):
        listener = Listener(kid)
        lines = listener._offer_a_story()
        assert lines and lines[0] in [
            o.format(child=kid.name, hook=story.CATALOGUE[listener._story_on_offer[0]]["title"])
            for o in story.OFFERS
        ]
        assert listener._story is None and listener._story_offered

    @pytest.mark.asyncio
    async def test_yes_starts_the_story_that_was_offered(self, kid):
        listener = Listener(kid)
        listener._offer_a_story()
        offered_key = listener._story_on_offer[0]
        out = await listener._story_turn("yes")
        assert out and listener._story is not None
        assert listener._story.key == offered_key

    @pytest.mark.parametrize("said,dry", [
        ("nothing", True), ("dunno", True), ("ok", True),
        ("hai", False),                                   # a hello gets a hello
        ("why do birds fly south", False),                # a question is a topic
        ("I played cricket with Rahul today", False),     # he has plenty to say
    ])
    def test_dry_means_no_topic_not_no_words(self, kid, said, dry):
        assert Listener(kid)._dry(said) is dry


class TestTheGreetingIsNotOptional:
    """He opened the app and got a nut-cracking anecdote with no "Hi Thrinetra"
    in front of it — the prompt said "say hello" and the model skipped it. The
    greeting is written in code now, his name in it, guaranteed first."""

    def test_every_written_greeting_carries_his_name(self):
        from server import dimensions
        assert all("{child}" in g for g in dimensions.GREETINGS)

    @pytest.mark.asyncio
    async def test_the_first_words_of_a_session_greet_him_by_name(self, kid):
        listener = Listener(kid)
        lines = await listener._open_with_his_day("")
        assert kid.name in lines[0]
        from server import dimensions
        assert lines[0] in [g.format(child=kid.name) for g in dimensions.GREETINGS]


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
