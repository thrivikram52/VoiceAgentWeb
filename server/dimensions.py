"""CURIO's spine: which of the three a session opens on.

    Curiosity      wanting to know why
    Character      knowing right from wrong
    Communication  being able to talk to another person

Every session opens on exactly one, and never the same one twice running. That
last rule is the whole reason this is on disk rather than in memory: a session
lasts as long as a WebSocket, and closing and reopening the app is a thing a
7-year-old does forty times an evening. In memory, "never twice running" would
mean nothing at all.

A dimension chooses the OPENING, not the rest of the conversation. If he wants to
talk about something else thirty seconds in, ChuChu goes with him — he is a
friend, not a syllabus. The dimension is how the talk starts, and starting is the
only part a child cannot be relied on to do himself.
"""

import json
import logging
import pathlib
import random

from server import prompts

logger = logging.getLogger(__name__)

_FILE = "dimensions.json"

CURIOSITY = "curiosity"
CHARACTER = "character"
COMMUNICATION = "communication"
ALL = (CURIOSITY, CHARACTER, COMMUNICATION)


def _read(kid) -> dict:
    try:
        return json.loads(kid.path(_FILE).read_text())
    except FileNotFoundError:
        return {}
    except Exception as e:
        logger.error(f"dimension state unreadable: {e}")
        return {}


def next_one(kid, weights: dict[str, int] | None = None) -> str:
    """The dimension this session opens on. Records it, so the next one differs.

    `weights` lets a parent lean the mix — three parts communication in a shy
    week — without ever letting one dimension win outright.
    """
    state = _read(kid)
    last = state.get("last")
    pool = [d for d in ALL if d != last] or list(ALL)
    if weights:
        pool = [d for d in pool for _ in range(max(1, weights.get(d, 1)))]

    chosen = random.choice(pool)
    counts = state.get("counts", {})
    counts[chosen] = counts.get(chosen, 0) + 1
    try:
        kid.path(_FILE).write_text(
            json.dumps({"last": chosen, "counts": counts}, indent=2)
        )
    except Exception as e:
        logger.error(f"dimension state write failed: {e}")
    return chosen


def counts(kid) -> dict[str, int]:
    """How the three have actually been split, for the parent's digest."""
    return _read(kid).get("counts", {})


# --------------------------------------------------------------------------
# The third C. It is the only one with no subject matter, on purpose: the
# subject is him.
# --------------------------------------------------------------------------

#: ChuChu goes first with something of his own, then asks. An opener that only
#: asks is an interview, and a 7-year-old can feel the difference immediately.
#: The first words of every session, spoken BEFORE anything the model writes.
#: Written in code because the greeting is not optional: the prompt said "say
#: hello" and the model skipped it — he opened the app and got a nut-cracking
#: anecdote with no "Hi Thrinetra" in front of it (transcript, 2026-09-05).
GREETINGS = [
    "Hi {child}!",
    "Hello hello {child}!",
    "{child}! You came!",
    "Hi {child}, I was hoping you would come!",
    "Hello {child}! I was just thinking about you!",
]

TALK_OPENERS = [
    "what the best bit of his day was",
    "who he played with today, and what they played",
    "what he had for lunch and whether it was any good",
    "whether anything funny happened today",
    "whether anything annoying happened today",
    "what he is going to do after this",
    "what he made or drew or built today",
    "who he sat next to today",
    "what the hardest thing he did today was",
    "what he is looking forward to tomorrow",
    "whether he helped anybody today",
    "what he can see out of the window right now",
    "what the noisiest thing that happened today was",
    "whether he learned anything today that surprised him",
    "what he would do today again if he could",
    "who made him laugh today",
]


#: The follow-up is the entire dimension. One question then a new question is an
#: interview; staying on what he actually said, three or four turns deep, is a
#: conversation — and it is the thing being practised.
