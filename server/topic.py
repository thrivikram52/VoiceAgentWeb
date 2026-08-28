"""The weekly topic: what ChuChu is quietly trying to teach this week.

A parent picks one topic per week. ChuChu does NOT give lessons — that would break
the character that makes any of this work. Instead the topic arrives three ways:

  * as his own experience   "I saw a monkey on the wall and it reminded me…"
  * as a serial             one small episode a day, always ending mid-air
  * as a question to him    "why do you think Hanuman could jump so far?"

Roughly a third of the talk. Push past that and he is in a lesson, and he will
feel it.
"""

import datetime
import json
import logging
import pathlib

logger = logging.getLogger(__name__)

STATE = "topic.json"

#: Ordered by how much curiosity each generates in a 7-year-old, not by
#: how much there is to say about them.
CATALOGUE = {
    "mysteries": (
        "Mysteries nobody has solved",
        "Why we dream, what is at the bottom of the ocean, whether we are alone. "
        "The only topic where his guess is as good as any grown-up's.",
    ),
    "ramayana": (
        "Ramayana",
        "A serial by nature. Strong characters and moral questions with no single "
        "right answer.",
    ),
    "panchatantra": (
        "Panchatantra",
        "Animal fables, one a day. ChuChu is an animal — he can claim to have met them.",
    ),
    "space": (
        "Space and the moon",
        "Endless why. Chandrayaan makes it ours, not something that happens elsewhere.",
    ),
    "body": (
        "The human body",
        "Hiccups, sneezes, why we sleep. The questions are already in his head.",
    ),
    "dinosaurs": (
        "Dinosaurs",
        "He already loves them. Start where the fire is.",
    ),
    "weather": (
        "Monsoon and weather",
        "Observable from a window. Clouds, lightning, rainbows, thunder.",
    ),
    "animals": (
        "Animals of India",
        "Tigers, elephants and squirrels. ChuChu has strong opinions about squirrels.",
    ),
    "tiny": (
        "Tiny worlds you cannot see",
        "More creatures on his hand than people in India. A magnifying glass turns "
        "every mission into an expedition.",
    ),
    "ocean": (
        "Oceans and the deep",
        "Creatures stranger than anything anyone invented.",
    ),
}


def _read() -> dict:
    try:
        return json.loads(pathlib.Path(STATE).read_text())
    except FileNotFoundError:
        return {}
    except Exception as e:
        logger.error(f"topic state unreadable: {e}")
        return {}


def set_topic(key: str) -> dict:
    """Parent picks the week's topic. Resets the arc to day 1."""
    if key and key not in CATALOGUE:
        raise ValueError(f"unknown topic {key!r}")
    state = {"key": key, "started": datetime.date.today().isoformat(), "episodes": 0}
    pathlib.Path(STATE).write_text(json.dumps(state, indent=2))
    logger.info(f"weekly topic set to {key!r}")
    return state


def current() -> dict | None:
    """The active topic plus which day of the arc we are on, or None."""
    state = _read()
    key = state.get("key")
    if not key or key not in CATALOGUE:
        return None
    started = datetime.date.fromisoformat(state["started"])
    day = (datetime.date.today() - started).days + 1
    title, _ = CATALOGUE[key]
    return {"key": key, "title": title, "day": day, "started": state["started"]}


def note_episode() -> None:
    """Called once per session so the arc advances even if a day is missed."""
    state = _read()
    if state.get("key"):
        state["episodes"] = state.get("episodes", 0) + 1
        pathlib.Path(STATE).write_text(json.dumps(state, indent=2))


# Day 6 is a mission and day 7 a payoff; beyond that we are past the week and
# ChuChu should coast rather than start inventing filler.
_ARC = {
    1: "This is DAY 1. Hook him with one character or one strange fact and explain "
       "nothing. Leave him wanting the rest.",
    2: "This is DAY 2. Tell the next small piece and stop mid-air.",
    3: "This is DAY 3. Next piece. Ask him to guess what happens before you say.",
    4: "This is DAY 4. Next piece. Ask what he would have done.",
    5: "This is DAY 5. Next piece, and admit you forgot a bit and ask him to remind you.",
    6: "This is DAY 6. Give him a small real-world mission connected to the topic — "
       "something to find, draw, count or look at — and ask him to come back and tell you.",
    7: "This is DAY 7. Finish the story, then ask whether he wants to know what "
       "happened after.",
}


def prompt_block() -> str:
    """The chunk appended to ChuChu's system prompt. Empty when no topic is set."""
    topic = current()
    if not topic:
        return ""
    arc = _ARC.get(topic["day"], "The week is finished. Only mention this topic if HE "
                                 "brings it up, and follow where he takes it.")
    title = topic["title"]
    return (
        f"\n\nTHIS WEEK you are quietly curious about: {title}.\n"
        f"{arc}\n"
        "How to bring it up, in order of preference:\n"
        "- As something that happened to YOU: you saw something, met someone, "
        "found something that reminded you of it.\n"
        "- As a question to him, never as a fact you are delivering.\n"
        "About a third of the talk, no more. If he wants to talk about something "
        "else, go with him — he is your friend, not your student. Never say the "
        "words 'topic', 'lesson', 'learn' or 'today we are going to'."
    )
