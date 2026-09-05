"""The session's whole contract, after the 2026-09-06 simplification.

The parent: "remove all the complex logic, just interact with Thrinetra, keep
it as simple as possible — I love the voice, retain the voice related stuff."

So a turn is now: his words → a checked answer if the facts bank has one,
otherwise free conversation. A session opens with a written greeting carrying
his name, and nothing else. The story/dimension machinery is parked in its own
modules (still covered by test_story.py) and the session does not call it.
"""

import pathlib
import re

import pytest

from server.session import SessionManager

_SESSION_SRC = (pathlib.Path(__file__).parent.parent / "server" / "session.py").read_text()


class FakeLLM:
    def __init__(self):
        self.prompt = None

    async def complete(self, prompt, json_mode=False):
        self.prompt = prompt
        return "Mushika is his mouse friend and Nandi is the bull!"


class Listener:
    """The branch under test, without a WebSocket or a model behind it."""

    _answer_from_facts = SessionManager._answer_from_facts

    def __init__(self, kid):
        self.kid = kid
        self.llm = FakeLLM()


class TestACheckedAnswerBeatsTheModel:
    @pytest.mark.asyncio
    async def test_a_known_question_is_answered_from_the_bank(self, kid):
        listener = Listener(kid)
        out = await listener._answer_from_facts("who are Lord Ganesha's friends?")
        assert out and "Mushika" in listener.llm.prompt   # the checked fact rode in

    @pytest.mark.asyncio
    async def test_ordinary_talk_goes_to_free_chat(self, kid):
        listener = Listener(kid)
        assert await listener._answer_from_facts("I played cricket with Rahul") is None
        assert listener.llm.prompt is None                # no one-shot was made


class TestTheGreetingIsNotOptional:
    """He opened the app and got an anecdote with no "Hi Thrinetra" in front of
    it — the prompt said "say hello" and the model skipped it. The greeting is
    written in code, his name in it, and it is the whole opening."""

    def test_every_written_greeting_carries_his_name(self):
        from server import dimensions
        assert all("{child}" in g for g in dimensions.GREETINGS)
        for g in dimensions.GREETINGS:
            line = g.format(child="Meera")
            assert "Meera" in line and "{" not in line


class TestTheCharacterSheetIsFilled:
    def test_no_placeholder_reaches_the_model(self, kid):
        """The system prompt went to the model with {child} still in it — the
        braces survived the multi-child migration unfilled, so ChuChu was
        improvising who he was talking to."""
        from server import prompts
        filled = prompts.raw("character/system").format(**kid.vars())
        assert "{" not in filled and "}" not in filled
        assert kid.name in filled


class TestTheSeamsHold:
    """Source assertions, because seams have failed here while every unit test
    stayed green (architecture.md §11)."""

    def test_farewell_receives_the_kid(self):
        assert re.search(r"breaks\.farewell\(self\.llm,\s*self\.kid", _SESSION_SRC)

    def test_the_session_calls_no_objective_machinery(self):
        """The simplification holds until the parent asks for a piece back."""
        for banned in ("story.Story", "story.pick", "story.wants_story",
                       "dimensions.next_one", "curiosity."):
            assert banned not in _SESSION_SRC, banned
