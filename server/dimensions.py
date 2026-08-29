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

logger = logging.getLogger(__name__)

STATE = "dimensions.json"

CURIOSITY = "curiosity"
CHARACTER = "character"
COMMUNICATION = "communication"
ALL = (CURIOSITY, CHARACTER, COMMUNICATION)


def _read() -> dict:
    try:
        return json.loads(pathlib.Path(STATE).read_text())
    except FileNotFoundError:
        return {}
    except Exception as e:
        logger.error(f"dimension state unreadable: {e}")
        return {}


def next_one(weights: dict[str, int] | None = None) -> str:
    """The dimension this session opens on. Records it, so the next one differs.

    `weights` lets a parent lean the mix — three parts communication in a shy
    week — without ever letting one dimension win outright.
    """
    state = _read()
    last = state.get("last")
    pool = [d for d in ALL if d != last] or list(ALL)
    if weights:
        pool = [d for d in pool for _ in range(max(1, weights.get(d, 1)))]

    chosen = random.choice(pool)
    counts = state.get("counts", {})
    counts[chosen] = counts.get(chosen, 0) + 1
    try:
        pathlib.Path(STATE).write_text(
            json.dumps({"last": chosen, "counts": counts}, indent=2)
        )
    except Exception as e:
        logger.error(f"dimension state write failed: {e}")
    return chosen


def counts() -> dict[str, int]:
    """How the three have actually been split, for the parent's digest."""
    return _read().get("counts", {})


# --------------------------------------------------------------------------
# The third C. It is the only one with no subject matter, on purpose: the
# subject is him.
# --------------------------------------------------------------------------

#: ChuChu goes first with something of his own, then asks. An opener that only
#: asks is an interview, and a 7-year-old can feel the difference immediately.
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

OPEN = (
    "You are ChuChu, a clever, warm 7-year-old palm squirrel. Your best friend "
    "Thrinetra, who is 7, has just come to talk to you.\n\n"
    "Say hello in TWO short sentences.\n"
    "1. Tell him this happened to you today, vividly and sillily: {adventure}\n"
    "2. Then ask him {opener}.\n\n"
    "{knows}"
    "Under 30 words. Plain spoken English, no emoji, no asterisks. Reply with the "
    "two sentences and nothing else."
)

#: The follow-up is the entire dimension. One question then a new question is an
#: interview; staying on what he actually said, three or four turns deep, is a
#: conversation — and it is the thing being practised.
FOLLOW = (
    "You are ChuChu, a clever, warm 7-year-old palm squirrel talking out loud to "
    "your best friend Thrinetra, who is 7.\n\n"
    "You asked him: {asked}\n"
    "He said: \"{said}\"\n\n"
    "Reply in TWO short sentences. Stay on WHAT HE JUST SAID — do not change the "
    "subject and do not start a new topic.\n"
    "- Say one specific thing back that shows you were listening.\n"
    "- Then ask him ONE more thing about that same thing: who else was there, "
    "what happened next, how it felt, what the best bit was.\n\n"
    "If he gave you almost nothing, be curious rather than disappointed and ask "
    "something smaller and easier about it.\n\n"
    "Plain spoken English, no emoji, no asterisks. Reply with the two sentences "
    "and nothing else."
)
