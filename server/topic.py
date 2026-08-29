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

_FILE = "topic.json"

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


#: The opening question for each topic, written down rather than generated.
#:
#: Asked to invent one, qwen3:8b produced "did you know the Ramayana has a part
#: where a monkey king builds a bridge with stones?" — a closed question, a shaky
#: fact, and not something a child can have an opinion about. Then it asked the
#: same one four sessions running. Same lesson as the story beats: the model is
#: good at delivery and bad at being the source of the thing that has to be right.
#:
#: Every one of these is a question he can HAVE A GO AT. None has a right answer
#: he might not know, because being asked something you cannot answer is how a
#: conversation becomes a test.
QUESTIONS = {
    "mysteries": [
        "where do you think dreams come from",
        "what do you think is at the very bottom of the ocean, where nobody has ever been",
        "do you think there is anybody else out there in space",
        "why do you think we have to sleep every single night",
        "what is something nobody knows that you would most like to find out",
        "if you could ask the whole universe one question, what would you ask it",
    ],
    "ramayana": [
        "if you had to leave home for fourteen whole years, what one thing would you take",
        "Hanuman had to jump all the way across the sea. What do you think he was thinking just before he jumped",
        "do you think it was fair that Rama had to go and live in the forest",
        "if you had a whole army of monkeys and bears helping you, what would you get them to build",
        "Lakshmana went with his brother instead of staying safe at home. Would you have gone",
        "which do you think is braver, being very strong or never giving up on your friend",
    ],
    "panchatantra": [
        "if animals could talk, which one do you think would be the wisest",
        "do you think it is ever alright to trick somebody",
        "what would you do if two of your friends were fighting over one biscuit",
        "which animal do you think you are most like, and why",
        "do you think a small animal can beat a big one? How would it do it",
        "what is the best advice anybody has ever given you",
    ],
    "space": [
        "what do you think it would feel like if there was no gravity at all",
        "if you could go to the moon tomorrow, what would you do first",
        "why do you think the moon changes shape every night",
        "what do you think is on the side of the moon we never see",
        "would you rather visit Mars or the very bottom of the sea",
        "how do you think astronauts eat their dinner up there",
    ],
    "body": [
        "why do you think we get hiccups",
        "what do you think is happening inside you when you laugh really hard",
        "why do you think we dream at night",
        "what do you think your heart is doing right this second",
        "why do you think a cut heals by itself but a broken toy does not",
        "what is the strangest thing your body does that you cannot explain",
    ],
    "dinosaurs": [
        "if you could see one dinosaur alive today, which one would you pick",
        "why do you think they all disappeared",
        "do you think dinosaurs made noises? What did they sound like",
        "who would win, a T rex or an elephant, and why",
        "how do you think anybody knows what colour dinosaurs were",
        "if you found a dinosaur bone in your garden, what would you do first",
    ],
    "weather": [
        "where do you think rain goes after it lands",
        "what do you think a cloud would feel like if you could hold one",
        "why do you think thunder comes AFTER the lightning",
        "what is your favourite kind of weather, and why",
        "how do you think a rainbow gets made",
        "what do you think animals do when it rains really hard",
    ],
    "animals": [
        "if you could be any animal in India for one day, which would you be",
        "why do you think squirrels have such big fluffy tails",
        "what do you think an elephant remembers",
        "do you think animals have best friends like we do",
        "which animal do you think is the cleverest, and why",
        "why do you think tigers have stripes",
    ],
    "tiny": [
        "how small do you think the smallest living thing is",
        "what do you think is living on your hand right now",
        "if you had a magnifying glass, what would you look at first",
        "why do you think ants always walk in a line",
        "what do you think a ladybird sees when it looks at you",
        "do you think tiny creatures know how big we are",
    ],
    "ocean": [
        "what do you think lives right down where it is completely dark",
        "how do you think fish sleep",
        "if you could breathe underwater, where would you swim to first",
        "why do you think the sea is salty but rain is not",
        "what is the strangest sea creature you have ever heard of",
        "do you think there are creatures down there nobody has found yet",
    ],
}


def question_for(key: str, used: list[str]) -> str:
    """The next unasked question for this topic, or the oldest once all are used."""
    pool = QUESTIONS.get(key, [])
    if not pool:
        return ""
    fresh = [q for q in pool if q not in used]
    return fresh[0] if fresh else pool[0]


def covered(kid) -> list[str]:
    """Which of the topic's questions he has already been opened with, so a new
    session lands somewhere new. Without it he was asked about the same bridge
    four sessions running."""
    return _read(kid).get("covered", [])


def note_covered(kid, question: str) -> None:
    state = _read(kid)
    if not state.get("key") or not question:
        return
    asked = [q for q in state.get("covered", []) if q != question] + [question]
    state["covered"] = asked[-12:]
    try:
        kid.path(_FILE).write_text(json.dumps(state, indent=2))
    except Exception as e:
        logger.error(f"topic state write failed: {e}")


def _read(kid) -> dict:
    try:
        return json.loads(kid.path(_FILE).read_text())
    except FileNotFoundError:
        return {}
    except Exception as e:
        logger.error(f"topic state unreadable: {e}")
        return {}


def set_topic(kid, key: str) -> dict:
    """Parent picks the week's topic. Resets the arc to day 1."""
    if key and key not in CATALOGUE:
        raise ValueError(f"unknown topic {key!r}")
    state = {"key": key, "started": datetime.date.today().isoformat(),
             "episodes": 0, "covered": []}
    kid.path(_FILE).write_text(json.dumps(state, indent=2))
    logger.info(f"weekly topic for {kid.slug} set to {key!r}")
    return state


def current(kid) -> dict | None:
    """The active topic plus which day of the arc we are on, or None."""
    state = _read(kid)
    key = state.get("key")
    if not key or key not in CATALOGUE:
        return None
    started = datetime.date.fromisoformat(state["started"])
    day = (datetime.date.today() - started).days + 1
    title, _ = CATALOGUE[key]
    return {"key": key, "title": title, "day": day, "started": state["started"]}


def note_episode(kid) -> None:
    """Called once per session so the arc advances even if a day is missed."""
    state = _read(kid)
    if state.get("key"):
        state["episodes"] = state.get("episodes", 0) + 1
        kid.path(_FILE).write_text(json.dumps(state, indent=2))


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


def prompt_block(kid) -> str:
    """The chunk appended to ChuChu's system prompt. Empty when no topic is set."""
    topic = current(kid)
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
