"""Checked answers to the things children actually ask about the week's topic.

WHY THIS EXISTS

Thrinetra asked who Lord Ganesha's friends are. He already knew the answer —
Mushika and Nandi — and wanted to hear it back. qwen3:8b said "the other gods,
like Brahma and Vishnu", then "a mouse friend named Murugan" (Murugan is
Ganesha's brother), then "snake, monkey and elephant". Three tries, three
different wrong answers, all delivered with complete confidence.

That is not a prompt problem and no amount of "be accurate" fixes it. An 8B model
knows the shape of Hindu mythology and not its details, and a wrong name told to
an Indian child is worse than no answer: he remembers it and repeats it at school.

So the same thing that fixed the story beats, the topic questions and the hundred
curiosity answers fixes this. The facts are written down and checked. ChuChu says
them in his own words; he is never the source.

WHAT GOES IN HERE

Only things a child asks and a model gets wrong: names, relationships, who did
what to whom. Not explanations — those live in curiosity.py with their questions.
When nothing here matches, ChuChu says he is not sure and asks HIM, which is both
honest and the better lesson.
"""

import logging
import re

logger = logging.getLogger(__name__)

#: (words that must appear, the checked answer)
#:
#: Matching is deliberately dumb: every word in the tuple must be somewhere in
#: what he said. A cleverer matcher would fire on the wrong entry, and a wrong
#: fact confidently delivered is the exact failure this file exists to prevent.
#: Sources checked 2026-08-30, and each fact is written to be said out loud to a
#: 7-year-old rather than to be correct in a footnote.
BANK: list[tuple[tuple[str, ...], str]] = [
    # ---- Ganesha ----
    (("ganesh", "friend"),
     "Ganesha's closest companion is Mushika, his little mouse, who carries him "
     "everywhere. Nandi the bull belongs to his father Shiva, and his brother "
     "Kartikeya rides a peacock — so his house is full of animals."),
    (("ganesh", "mouse"),
     "The mouse is called Mushika, and Ganesha rides on him even though Ganesha "
     "is enormous and the mouse is tiny."),
    (("ganesh", "vahana"),
     "Ganesha's vahana — the animal he rides — is Mushika the mouse."),
    (("ganesh", "brother"),
     "Ganesha's brother is Kartikeya, also called Murugan or Skanda. He rides a "
     "peacock and is a warrior."),
    (("ganesh", "father"),
     "Ganesha's father is Shiva, and Shiva rides a huge white bull called Nandi."),
    (("ganesh", "mother"),
     "Ganesha's mother is Parvati, and she rides a lion."),
    (("ganesh", "elephant"),
     "Ganesha has an elephant's head. The best-known story says Shiva did not "
     "recognise him, and afterwards gave him the head of an elephant."),
    (("ganesh", "tusk"),
     "Ganesha has only one whole tusk. One story says he broke the other one off "
     "himself to use as a pen, so he could write down a very long story without "
     "stopping."),
    (("ganesh", "favourite"),
     "Ganesha's favourite food is modak, a sweet dumpling. He is usually shown "
     "holding a bowl of them."),

    # ---- the rest of the family, because a child asks sideways ----
    (("nandi",),
     "Nandi is the great white bull who belongs to Shiva. He usually sits facing "
     "the temple door, waiting."),
    (("mushika",),
     "Mushika is Ganesha's mouse, the little one who carries him about."),
    (("mooshika",),
     "Mooshika is Ganesha's mouse, the little one who carries him about."),
    (("kartikeya",),
     "Kartikeya is Ganesha's brother, also called Murugan or Skanda. He rides a "
     "peacock."),
    (("murugan",),
     "Murugan is another name for Kartikeya, Ganesha's brother. He rides a "
     "peacock and carries a spear."),
    (("shiva",),
     "Shiva is Ganesha's father. He rides a white bull called Nandi and has the "
     "river Ganga in his hair."),
    (("parvati",),
     "Parvati is Ganesha's mother and Shiva's wife. She rides a lion."),

    # ---- Ramayana, because it is the week's topic ----
    (("hanuman", "son"),
     "Hanuman's son is Makardhwaja, and he was born in the strangest way — from "
     "a single drop of Hanuman's sweat, which a big fish swallowed. When they "
     "finally met, they had a whole adventure before they knew who each other was."),
    (("hanuman",),
     "Hanuman is a vanara — a monkey — and Rama's greatest helper. He jumped all "
     "the way across the sea to find Sita, and he is famous for being strong and "
     "completely loyal."),
    (("rama", "wife"),
     "Rama's wife is Sita."),
    (("sita",),
     "Sita is Rama's wife. Ravana carried her away to Lanka, and the whole story "
     "is about Rama getting her back."),
    (("ravana",),
     "Ravana is the king of Lanka, and the one who took Sita away. He is usually "
     "shown with ten heads."),
    (("lakshman",),
     "Lakshmana is Rama's younger brother. He chose to go to the forest with Rama "
     "for all fourteen years rather than stay comfortable at home."),
    (("rama", "brother"),
     "Rama has three brothers: Lakshmana, Bharata and Shatrughna. Lakshmana is "
     "the one who went with him to the forest."),
    (("jatayu",),
     "Jatayu is the great eagle who tried to stop Ravana carrying Sita away, and "
     "was hurt doing it. He told Rama which way they had gone."),
    (("vanara",),
     "The vanaras are the monkey people who helped Rama. Hanuman is one, and "
     "Sugriva is their king."),
    (("sugriva",),
     "Sugriva is the king of the vanaras, the monkey people who helped Rama."),
    (("ramayana", "who wrote"),
     "The Ramayana was composed by the sage Valmiki, a very long time ago."),
    (("bridge",),
     "The vanaras built a bridge of stones all the way to Lanka so Rama's army "
     "could cross the sea. In the story even a squirrel helped, carrying tiny "
     "pebbles."),

    # ---- Krishna, who comes up constantly ----
    (("krishna", "friend"),
     "Krishna's closest friend is Sudama, who he knew from when they were boys. "
     "Arjuna is his great friend later on."),
    (("krishna", "flute"),
     "Krishna plays a bamboo flute called a bansuri, and the story says the cows "
     "and everyone else stopped to listen."),
    (("krishna", "brother"),
     "Krishna's older brother is Balarama."),
]


#: What whisper actually hears from a 7-year-old. "Ganesha" came back as
#: "Ganache" and the bank missed it entirely, so he got the model's guess
#: instead — which is the one path this file exists to close. Child ASR is
#: materially worse than adult, and Indian names are where it slips most.
#: Applied WHOLE WORD ONLY. As a substring replacement "anuman" -> "hanuman"
#: turned "hanuman" itself into "hhanuman", which broke the entry it was meant to
#: rescue — the kind of fix that quietly makes things worse.
_MISHEARD = {
    "ganache": "ganesha", "gonesha": "ganesha", "kanesha": "ganesha",
    "guanaco": "ganesha", "ganeshas": "ganesha", "ganeesha": "ganesha",
    "hanumaan": "hanuman", "anuman": "hanuman", "hanuma": "hanuman",
    "moosika": "mushika", "musika": "mushika", "mooshika": "mushika",
    "mushik": "mushika", "moshika": "mushika",
    "nandhi": "nandi", "nandy": "nandi",
    "karthikeya": "kartikeya", "kartikay": "kartikeya",
    "seetha": "sita", "seeta": "sita", "sitha": "sita",
    "shiv": "shiva", "shivaa": "shiva",
    "raavan": "ravana", "ravan": "ravana", "raavana": "ravana",
    "lakshman": "lakshmana", "laxman": "lakshmana",
    "krishnaa": "krishna", "krsna": "krishna", "krisha": "krishna",
}


def lookup(said: str) -> str | None:
    """A checked answer for what he just asked, or None if we do not have one.

    None is a perfectly good outcome: ChuChu then says he is not sure and asks
    him instead, which is honest and is also how a child ends up doing the
    explaining.
    """
    text = re.sub(r"[^a-z0-9 ]", " ", said.lower())
    text = " ".join(_MISHEARD.get(word, word) for word in text.split())
    words = f" {text} "
    for keys, fact in BANK:
        if all(f" {key}" in words for key in keys):
            logger.info(f"answering from the fact bank: {keys}")
            return fact
    return None


def size() -> int:
    return len(BANK)
