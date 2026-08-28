"""Telling a story a bit at a time, and getting it told back.

The retelling is the point. A child who listens to a story remembers it for an
afternoon; a child who tells it back has to rebuild it, and rebuilding is what
makes it stick. So this is not a story player — it is a machine for getting
Thrinetra to say the story out loud in his own words.

WHY THE STORY IS WRITTEN DOWN AND NOT GENERATED

First attempt handed the model one beat per turn and asked it to tell that bit
"in its own excited words". It improvised over the top of nearly every beat: the
crow found a pond he could drink from (which destroys the entire problem the
story exists to pose), then a bamboo stick, then a penny at the bottom of a well,
then attributed the whole thing to a man named Thaddeus. Moving the beat to the
end of the prompt and stripping the history did not fix it. A 3B model hears "in
your own words" as an invitation.

So the beats below are not hints. They are the lines. ChuChu speaks them exactly,
and the story cannot drift because nothing generates it. The same story comes out
word-for-word the second time, which is not a defect — it is how a seven-year-old
prefers his stories, and it is what makes the retelling checkable.

The model is still used for the one thing that genuinely has to be live: whatever
he interrupts with.

WHY A DIGRESSION CANNOT LOSE THE STORY

Where we are is a counter in here, never something the model has to remember.
Every turn answers whatever he just said AND advances exactly one beat. He can
ask about crow feathers for five minutes and the story still finishes, one step
at a time, every question answered on the way. There is nothing to classify and
nothing to recover from.
"""

import json
import logging
import pathlib
import re

logger = logging.getLogger(__name__)

STATE = "stories.json"

#: He asks in a dozen ways and a 7-year-old's grammar is his own.
_ASKS = re.compile(
    r"\b(tell|say|read)\b.{0,20}\b(story|stories|tale)\b|\bstory time\b|"
    r"\b(a|another|one more|new) story\b",
    re.I,
)

#: Spoken exactly as written, so keep them short, plain and in his voice — every
#: character here goes to the speaker. The question inside a middle beat is the
#: one that matters most: predicting before being told is what turns listening
#: into thinking.
CATALOGUE = {
    "thirsty_crow": {
        "title": "The Thirsty Crow",
        "topic": "panchatantra",
        "beats": [
            "Okay okay listen! There was a crow, and it was the hottest day ever, "
            "and he was SO thirsty he could hardly flap his wings. He looked "
            "everywhere for water and there was none anywhere.",
            "Then he found a pot! But there was only a tiny bit of water right at "
            "the very bottom. He put his beak in and stretched and stretched, and "
            "he could not reach it.",
            "So he looked around, and he saw little pebbles lying on the ground. "
            "What do you think he did with the pebbles?",
            "He dropped them in the pot, one by one by one! And the water came up "
            "and up and up, until he could reach it, and he drank the whole lot.",
        ],
        "moral": "a little idea can beat a big problem",
    },
    "lion_and_mouse": {
        "title": "The Lion and the Mouse",
        "topic": "panchatantra",
        "beats": [
            "There was a teeny tiny mouse, and he ran right over a sleeping "
            "lion's nose! The lion woke up and caught him in one enormous paw.",
            "The mouse squeaked, please let me go, and one day I will help you "
            "back! And the lion laughed and laughed. How could a little mouse "
            "help a lion? But he let him go anyway.",
            "Then days later, the lion got caught in a hunter's net, and he could "
            "not get out however loud he roared. Who do you think came to help "
            "him?",
            "The little mouse heard him! He ran all the way there and chewed "
            "through the ropes with his tiny teeth, one by one, until the lion "
            "was free.",
        ],
        "moral": "nobody is too small to help, and a kindness comes back to you",
    },
    "monkey_and_crocodile": {
        "title": "The Monkey and the Crocodile",
        "topic": "panchatantra",
        "beats": [
            "There was a monkey who lived in a rose apple tree by the river, and "
            "every single day he threw sweet fruit down to his friend the "
            "crocodile.",
            "But the crocodile's wife tasted the fruit and said, if the fruit is "
            "this sweet, that monkey's heart must be sweeter. Go and bring me his "
            "heart!",
            "So the crocodile said, come for a ride on my back! And then he "
            "stopped right in the deep middle of the river and told the monkey "
            "the truth. What would YOU do, stuck out there in the middle?",
            "The monkey said, oh no! I left my heart hanging up in my tree! Take "
            "me back and I will fetch it. So the crocodile swam back, and the "
            "monkey jumped into his tree and stayed there.",
        ],
        "moral": "thinking fast gets you out of trouble, and a friend who wants to "
                 "hurt you was never a friend",
    },
    "two_cats_and_monkey": {
        "title": "The Two Cats and the Monkey",
        "topic": "panchatantra",
        "beats": [
            "Two cats found one piece of roti, and they fought and fought over "
            "it, because each one was sure the other one got more.",
            "A monkey came past and said, I will help! I will share it out "
            "perfectly fairly. And the cats said yes please.",
            "So he broke it in two and put the pieces on a weighing scale. One "
            "side was heavier, so he took a big bite off that side to make them "
            "even. What do you think happened next?",
            "Now the other side was heavier! So he bit that one. And then the "
            "other one. Bite, bite, bite, until there was nothing left at all, "
            "and the monkey walked off with a very full tummy.",
        ],
        "moral": "when two people fight, somebody else takes the prize",
    },
}


def wants_story(text: str) -> bool:
    return bool(_ASKS.search(text))


_QUESTION = re.compile(
    r"\?|^\s*(what|why|how|who|where|when|which|can|could|do|does|did|is|are|was|"
    r"will|would|should)\b",
    re.I,
)


def is_question(text: str) -> bool:
    return bool(_QUESTION.search(text.strip()))


def deserves_reply(text: str) -> bool:
    """Should we answer him before carrying on with the story?

    Questions obviously. But also any real remark: he said "I have a red car at
    home, do you want to see it" and ChuChu ploughed straight on with the crow,
    which is the exact behaviour that makes a child stop talking to something.
    "Okay" and "yeah" get nothing, because they are asking for nothing.
    """
    return is_question(text) or len(text.split()) >= 4


def answer_prompt(said: str, after: str = "", truth: str = "") -> str:
    """Whatever he just said, answered on its own — never blended with the beat.

    One small model asked to "answer his question AND then tell the next bit"
    does one or the other, never both. Two prompts with one job each cost an
    extra 0.4s and always do both.

    `after` is what ChuChu said last, and it matters more than it looks. Without
    it, the child answered the story's own prediction question — "he puts the
    stones in!", which is exactly right — and ChuChu replied "I think he's making
    a wish". Getting it right and being talked past is worse than not being asked.
    """
    context = (f"You had just said to him:\n\"{after}\"\n\n" if after else
               "You are in the middle of telling him a story.\n\n")
    # The model is given what happens next so it does not contradict it — never
    # to judge his guess. Asked to say whether he was right, a 3B model told a
    # child who guessed "he flies away and gives up" that he had "totally guessed
    # it right". A wrong congratulation is worse than none.
    #
    # Nothing needs to judge, because the next beat reveals the answer one
    # sentence later. Let the story do it: he finds out he was right by hearing
    # it happen, which is better than being marked correct anyway.
    truth_block = (
        f"For your information only, what happens next in the story is this — "
        f"NEVER say it here, it comes next:\n\"{truth}\"\n\n" if truth else ""
    )
    return (
        "You are ChuChu, a cheerful 7-year-old palm squirrel talking out loud to "
        f"your best friend Thrinetra, who is 7.\n\n{context}{truth_block}"
        f"And he said:\n\"{said}\"\n\n"
        "Say ONE short sentence back to him, warmly, the way a 7-year-old friend "
        "would. If he has guessed what happens next, do NOT say whether he is "
        "right or wrong — say something excited like ooh, good guess, let us see! "
        "If he asked you something you do not know, guess something silly and "
        "admit you are not sure. Do NOT tell any of the story. Reply with the one "
        "sentence and nothing else.\n\n"
        "Plain spoken English, no emoji, no asterisks."
    )


def _heard() -> list[str]:
    try:
        return json.loads(pathlib.Path(STATE).read_text()).get("heard", [])
    except FileNotFoundError:
        return []
    except Exception as e:
        logger.error(f"story state unreadable: {e}")
        return []


def _remember_heard(key: str) -> None:
    heard = [k for k in _heard() if k != key] + [key]
    try:
        pathlib.Path(STATE).write_text(json.dumps({"heard": heard}, indent=2))
    except Exception as e:
        logger.error(f"story state write failed: {e}")


def pick(week_topic_key: str | None = None) -> str:
    """A story he has not heard, preferring the week's topic. Oldest if all heard."""
    heard = _heard()
    fresh = [k for k in CATALOGUE if k not in heard]
    on_topic = [k for k in (fresh or list(CATALOGUE))
                if CATALOGUE[k]["topic"] == week_topic_key]
    if on_topic:
        return on_topic[0]
    if fresh:
        return fresh[0]
    return heard[0]          # least recently told


class Story:
    """One telling, start to finish. Lives for a session; the plot lives here."""

    #: How much he has to say before it counts as having told the story back.
    #: Low enough that a shy attempt passes, high enough that "yes" does not.
    _RETELL_MIN_WORDS = 8
    #: After this many nudges, move on regardless. Asking a third time is
    #: badgering, and he may simply not want to today.
    _MAX_NUDGES = 2

    _NUDGES = [
        "Ooh, what happened right at the beginning? I forgot that bit!",
        "And then what happened? You are so good at this!",
    ]

    def __init__(self, key: str):
        self.key = key
        self.data = CATALOGUE[key]
        self.beat = 0
        self.nudges = 0
        self.last_line = ""         # what he heard last, so a reply can answer it
        self.stage = "telling"      # telling -> asking -> listening -> done

    @property
    def active(self) -> bool:
        return self.stage != "done"

    @property
    def expects_retell(self) -> bool:
        """He is mid-retelling, so nothing else should answer him — the next
        thing he hears must be about what he just remembered."""
        return self.stage == "listening"

    @property
    def coming_next(self) -> str:
        """The beat he has not heard yet — the answer to any guess he just made."""
        beats = self.data["beats"]
        return beats[self.beat] if self.beat < len(beats) else ""

    @property
    def title(self) -> str:
        return self.data["title"]

    def step(self, said: str = "") -> str:
        line = self._step(said)
        self.last_line = line
        return line

    def _step(self, said: str) -> str:
        """What ChuChu says next, word for word.

        Every call during the telling moves forward, which is the whole trick:
        the story cannot stall because he changed the subject, and it cannot skip
        because he said something short.

        The retell is the one stage that waits. Advancing through it on a timer
        praised him for a retelling he had not given yet — the machine ticked on
        while he was still saying "yes".
        """
        beats = self.data["beats"]

        if self.stage == "telling" and self.beat < len(beats):
            line = beats[self.beat]
            self.beat += 1
            if self.beat == len(beats):
                self.stage = "asking"
            return line

        if self.stage == "asking":
            self.stage = "listening"
            # This is the part that makes it stick, so it is asked the same
            # careful way every time rather than left to a model.
            return (
                "Now you tell it back to me! I am a very forgetful squirrel and I "
                "love hearing you tell it. Start at the very beginning!"
            )

        if self.stage == "listening":
            if len(said.split()) < self._RETELL_MIN_WORDS \
                    and self.nudges < self._MAX_NUDGES:
                nudge = self._NUDGES[self.nudges]
                self.nudges += 1
                return nudge

        self.stage = "done"
        _remember_heard(self.key)
        # He says what it means. Being told a moral is being told; saying it is
        # understanding it — so ChuChu asks and never answers.
        return (
            "Wow, you remembered so much! Now tell me one more thing. What do you "
            "think that story is trying to teach us?"
        )
