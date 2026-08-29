"""Every prompt lives in prompts/ as plain text.

A prompt is not code — it is the script a character speaks from, and the person
most likely to want to change it should not have to find a string spread over
fourteen lines of implicit concatenation and get the escaping right.

These tests keep the folder honest: nothing missing, nothing orphaned, and no
prompt that silently loses its instructions.
"""

import pathlib
import re

import pytest

from server import prompts


class TestTheFolder:
    def test_every_prompt_loads(self):
        for name in prompts.every():
            assert prompts.raw(name).strip(), name

    def test_they_are_where_a_human_would_look(self):
        """Beside docs/ and transcripts/, not buried in the package."""
        assert prompts.ROOT.name == "prompts"
        assert prompts.ROOT.parent.name == "VoiceAgentWeb"

    def test_none_is_left_empty_or_a_stub(self):
        for name in prompts.every():
            assert len(prompts.raw(name).split()) > 20, name


class TestPlaceholders:
    def test_a_missing_value_raises_rather_than_shipping_a_broken_prompt(self):
        """A model handed a prompt with {question} still in it does not fail. It
        answers, plausibly and wrongly, and nobody notices for a week."""
        with pytest.raises(KeyError):
            prompts.get("curiosity/ask")          # needs `question`

    def test_a_missing_prompt_says_which_one(self):
        with pytest.raises(FileNotFoundError, match="no/such/prompt"):
            prompts.raw("no/such/prompt")

    def test_every_placeholder_is_a_real_word(self):
        """A stray brace in prose is a KeyError at the worst moment — mid-turn,
        with a child waiting. JSON examples must double their braces."""
        for name in prompts.every():
            # A doubled brace is a literal one — JSON examples need them.
            text = re.sub(r"\{\{.*?\}\}", "", prompts.raw(name), flags=re.S)
            for field in re.findall(r"\{([^}]*)\}", text):
                assert re.fullmatch(r"[a-z_]+", field), f"{name}: {{{field}}}"


class TestNothingLeftBehind:
    def test_no_module_still_holds_a_prompt_of_its_own(self):
        """The point of the folder is that there is one place to look. A prompt
        that stayed behind in a .py file is one somebody will edit and wonder why
        nothing changed."""
        for path in pathlib.Path("server").glob("*.py"):
            source = path.read_text()
            for marker in ("You are ChuChu", "Reply with JSON only",
                           "Plain spoken English"):
                assert marker not in source, f"{path.name} still holds a prompt"
