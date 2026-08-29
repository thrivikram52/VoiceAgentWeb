"""Showing ChuChu something.

Two things matter here beyond "does it work". A failed look must cost one turn
and never the session — a child who shows you his drawing and gets a crash has
been taught not to bother. And the picture must not reach the disk: a camera in
a child's app is a different privacy category from a microphone, and the safest
version of this feature is the one with nothing to leak.
"""

import inspect

import pytest

from server import prompts, vision


class TestGuards:
    @pytest.mark.asyncio
    async def test_an_empty_image_is_refused_not_sent(self):
        assert await vision.describe(b"", "qwen2.5vl:3b") == ""

    @pytest.mark.asyncio
    async def test_an_enormous_image_is_refused(self):
        """The backstop for a client that forgot to shrink: this frame shares a
        socket with live audio, and a 12-megapixel photo would block it."""
        assert await vision.describe(b"x" * (vision.MAX_BYTES + 1), "m") == ""

    @pytest.mark.asyncio
    async def test_a_dead_model_returns_empty_rather_than_raising(self):
        assert await vision.describe(
            b"\xff\xd8\xff", "nope", base_url="http://127.0.0.1:1", timeout=2
        ) == ""


class TestNothingIsStored:
    def test_the_module_never_writes_a_file(self):
        """Enforced, not just intended. The moment someone adds a debug dump of
        the last photo, this fails."""
        source = inspect.getsource(vision)
        for writer in ("open(", "write_bytes", "write_text", "pathlib", "shutil"):
            assert writer not in source, f"vision.py touches the filesystem: {writer}"


class TestReaction:
    def test_it_reacts_rather_than_reading_the_caption_back(self, kid):
        """He knows what he drew. Being told what is in his own picture is the
        difference between a friend looking and a machine labelling."""
        prompt = vision.reaction_prompt(kid, "a crayon drawing of a green dinosaur")
        assert "Do not list what is in it" in prompt
        assert "a crayon drawing of a green dinosaur" in prompt
        assert "ONE question" in prompt

    def test_a_mission_gives_the_reaction_context(self, kid):
        prompt = vision.reaction_prompt(kid, "a shiny grey rock", mission="find a sparkly rock")
        assert "find a sparkly rock" in prompt

    def test_the_looking_prompt_avoids_describing_people(self):
        """A camera pointed at a room contains people. Describing their faces or
        appearance is not something this feature needs to do."""
        assert "do not describe people's faces" in prompts.raw("vision/look").lower()
