"""Noticing when he got something right, so the screen can show it.

Deliberately NOT a score. No points, no streak, no jar filling up — that was
rejected early and for a good reason: the moment a child is playing for the
counter, he is not playing for the thing the counter measures. This is the
opposite kind of feedback. It happens once, it costs nothing, it accumulates
into nothing, and two seconds later it is gone.

The signal is ChuChu's own words. He is already written to be genuinely amazed
when Thrinetra explains something to him, so his delight is already in the
reply — we just have to notice it and put it on the glass. Reading the reply
rather than asking the model for a control token also means a 3B model cannot
forget to emit it, and the child cannot learn to trigger it.
"""

import re

#: What being impressed sounds like. Kept to unambiguous phrases: an over-eager
#: burst of hearts is a small cost, but one that fires on every "okay" would make
#: the whole thing meaningless within a day.
_DELIGHTED = re.compile(
    r"\b(wow+|woah|whoa|amazing|brilliant|clever|exactly|so smart|good one|"
    # "you are" as well as "you're": a TTS-facing prompt asks for plain spoken
    # English, and the model expands contractions about half the time.
    r"nice one|well done|you got it|you(?:'?re| are) right|that'?s right|i never knew|"
    r"i didn'?t know that|you taught me|now i get it)\b",
    re.I,
)

#: He has to have actually said something. "Hi" answered with "Wow!" teaches him
#: the celebration is wallpaper.
_MIN_WORDS = 4


def earned(child_said: str, chuchu_said: str) -> bool:
    """True when the child's turn is worth celebrating on screen."""
    if len(child_said.split()) < _MIN_WORDS:
        return False
    return bool(_DELIGHTED.search(chuchu_said))


def answered(child_said: str, chuchu_asked: str) -> bool:
    """He gave a real answer to a question ChuChu actually asked him.

    Reading ChuChu's delight does not work during a story: the beats are fixed
    text and never say "wow", so the hearts stopped appearing exactly when the
    interaction got good. This path does not need his delight — the question is
    right there, and a child who answers it in a whole sentence has done the
    thing we wanted. There is no right answer to check against and there should
    not be: this is a reaction, like a thumbs-up in a meeting, not a mark.
    """
    if not chuchu_asked.rstrip().endswith("?"):
        return False
    return len(child_said.split()) >= _MIN_WORDS
