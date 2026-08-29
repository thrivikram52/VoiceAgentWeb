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

import datetime
import json
import logging
import pathlib
import random
import re

logger = logging.getLogger(__name__)

STATE = "stories.json"

_last: dict[str, str] = {}


def _pick(options: list[str], slot: str) -> str:
    """A different one from last time — variety chosen by something that counts."""
    choice = random.choice([o for o in options if o != _last.get(slot)])
    _last[slot] = choice
    return choice

#: He asks in a dozen ways and a 7-year-old's grammar is his own.
_ASKS = re.compile(
    r"\b(tell|say|read)\b.{0,20}\b(story|stories|tale)\b|\bstory time\b|"
    r"\b(a|another|one more|new) story\b",
    re.I,
)

#: Spoken exactly as written, so keep them short, plain and in his voice — every
#: character here goes to the speaker.
#:
#: EVERY beat ends with a question, and that is the design, not decoration. A
#: story told at a child is a recording; a story that keeps stopping to ask him
#: something is a conversation, and he is doing the thinking in the gaps. The
#: questions are deliberately of different kinds — predict, decide, remember
#: something of your own, work out why — so it never settles into a quiz.
CATALOGUE = {
    "thirsty_crow": {
        "value": "not giving up when something is difficult",
        "title": "The Thirsty Crow",
        "topic": "panchatantra",
        "beats": [
            "Okay okay listen! I saw a crow on the wall today and it made me "
            "remember this. There was a crow, and it was the HOTTEST day ever, "
            "and he was so thirsty he could hardly flap his wings. Have you ever "
            "been that thirsty?",
            "He looked everywhere and there was no water anywhere. Then he found "
            "a pot! But the water was right down at the very bottom and his beak "
            "could not reach it. What would you do if you were him?",
            "So he looked around, and he saw little pebbles lying on the ground. "
            "Ooh! What do you think he did with the pebbles?",
            "He dropped them in the pot, one by one by one! And the water came up "
            "and up and up until he could drink the whole lot. Why do you think "
            "the water came up when he put the stones in?",
        ],
        "moral": "a little idea can beat a big problem",
    },
    "lion_and_mouse": {
        "value": "being kind to somebody smaller",
        "title": "The Lion and the Mouse",
        "topic": "panchatantra",
        "beats": [
            "There was a teeny tiny mouse, and he ran right over a sleeping "
            "lion's nose! The lion woke up and caught him in one enormous paw. "
            "Ooh, do you think the lion ate him?",
            "The mouse squeaked, please let me go, and one day I will help you "
            "back! And the lion laughed and laughed. Do you think a little mouse "
            "could ever help a great big lion?",
            "Well, the lion let him go. And then days later the lion got caught "
            "in a hunter's net, and he could not get out however loud he roared. "
            "Who do you think came to help him?",
            "The little mouse! He chewed through the ropes with his tiny teeth "
            "until the lion was free. How do you think the lion felt about "
            "laughing at him before?",
        ],
        "moral": "nobody is too small to help, and a kindness comes back to you",
    },
    "monkey_and_crocodile": {
        "value": "being brave when you are frightened",
        "title": "The Monkey and the Crocodile",
        "topic": "panchatantra",
        "beats": [
            "There was a monkey who lived in a rose apple tree by the river, and "
            "every single day he threw sweet fruit down to his friend the "
            "crocodile. Do you have a friend you share things with?",
            "But the crocodile's wife tasted the fruit and said, if the fruit is "
            "this sweet, that monkey's heart must be sweeter. Go and bring me his "
            "heart! What do you think the crocodile should do?",
            "He said, come for a ride on my back! And then he stopped right in "
            "the deep middle of the river and told the monkey the truth. What "
            "would YOU do, stuck out there in the middle?",
            "The monkey said, oh no! I left my heart hanging up in my tree! So "
            "the crocodile swam back, and the monkey jumped into his tree and "
            "stayed there. Was that crocodile ever really his friend?",
        ],
        "moral": "thinking fast gets you out of trouble, and a friend who wants to "
                 "hurt you was never a friend",
    },
    "tortoise_and_hare": {
        "title": "The Tortoise and the Hare",
        "topic": "animals",
        "value": "not giving up when something is difficult",
        "beats": [
            "A hare was the fastest animal anywhere, and he told EVERYONE about "
            "it, every single day. Then one day a slow old tortoise said, I will "
            "race you. Do you think the tortoise had gone mad?",
            "Everyone came to watch. The hare shot off so fast he was out of "
            "sight, and the tortoise just started plodding. Plod. Plod. Plod. How "
            "do you think the tortoise was feeling?",
            "The hare looked back, saw nobody at all, and thought, I have ages! "
            "So he lay down under a tree for a little sleep. What do you think "
            "happened while he was asleep?",
            "The tortoise plodded right past him and kept going. The hare woke up "
            "and ran like the wind, but the tortoise had already crossed the "
            "line. How did the slowest one win?",
        ],
        "moral": "keeping going beats being fast",
    },
    "boy_who_cried_wolf": {
        "title": "The Boy Who Cried Wolf",
        "topic": "animals",
        "value": "telling the truth after doing something wrong",
        "beats": [
            "A boy looked after sheep on a hill all day, and it was SO boring. So "
            "one day he shouted, WOLF! A wolf! And the whole village came running "
            "up the hill. Why do you think he did that?",
            "There was no wolf. He just laughed and laughed at them. And a few "
            "days later he got bored again, so he did exactly the same thing. Do "
            "you think they came the second time?",
            "They did, and they were cross. Then one evening a REAL wolf came out "
            "of the trees. The boy shouted WOLF as loud as he could. What do you "
            "think the village did?",
            "Nobody came. They all thought he was joking again, and the sheep ran "
            "away over the hill. Why do you think nobody believed him when he was "
            "finally telling the truth?",
        ],
        "moral": "once you have lied, people stop believing the true things too",
    },
    "honest_woodcutter": {
        "title": "The Honest Woodcutter",
        "topic": "panchatantra",
        "value": "telling the truth after doing something wrong",
        "beats": [
            "A poor woodcutter was chopping by a river when his axe slipped out "
            "of his hands and SPLASH, straight into the deep water. It was the "
            "only one he had. How do you think he felt?",
            "A river spirit rose up holding an axe made of solid gold. Is this "
            "yours, she asked. He looked at it for a long moment. What do you "
            "think he said?",
            "He said no. That is not mine. So she went down and came up with a "
            "silver one, and he said no again. Why do you think he kept saying no "
            "to the shiny ones?",
            "Then she brought up his old iron axe, and he said YES, that is mine! "
            "And she was so pleased that she gave him all three. Do you think he "
            "expected that?",
        ],
        "moral": "telling the truth when a lie would pay better",
    },
    "ant_and_grasshopper": {
        "title": "The Ant and the Grasshopper",
        "topic": "tiny",
        "value": "waiting patiently for something good",
        "beats": [
            "All summer a grasshopper sang and hopped in the sunshine, while a "
            "line of ants marched past carrying seeds, one grain at a time, over "
            "and over. Which one would you rather have been?",
            "Come and play, said the grasshopper. Why are you working on a "
            "beautiful day like this? The ants said, we are getting ready for "
            "winter. What do you think they meant?",
            "Then the cold came. There were no leaves and no seeds anywhere, and "
            "the grasshopper had nothing at all to eat. What do you think he did "
            "next?",
            "He knocked on the ants' door. They were warm inside with all their "
            "seeds stacked up. Do you think the ants should have shared with him?",
        ],
        "moral": "a bit of work now buys a lot of comfort later",
    },
    "golden_goose": {
        "title": "The Goose and the Golden Egg",
        "topic": "animals",
        "value": "why being greedy leaves you with nothing",
        "beats": [
            "A farmer had an ordinary grey goose, and one morning she laid an egg "
            "made of solid GOLD. And then another one the next day, and another "
            "one after that. What would you do with a goose like that?",
            "He sold them and got richer and richer. But one egg a day started to "
            "feel slow to him, and he began to wonder how many were inside her. "
            "Do you think that was a good thing to wonder?",
            "He decided there must be a whole pile of gold in there, and he could "
            "have it all at once instead of waiting. How much gold do you think "
            "was really inside her?",
            "He cut the goose open, and there was nothing inside but goose. No "
            "gold, and no more eggs ever again. What should he have done instead?",
        ],
        "moral": "wanting it all at once can lose you what you already had",
    },
    "wind_and_sun": {
        "title": "The Wind and the Sun",
        "topic": "weather",
        "value": "being kind to somebody smaller",
        "beats": [
            "The wind and the sun had an argument about which of them was "
            "stronger. They saw a man walking along in a warm coat, and the wind "
            "said, whoever gets that coat off him wins. Who do you think would win?",
            "The wind went first. He blew and blew, harder and harder, until "
            "hats flew off and trees bent over. What do you think the man did "
            "with his coat?",
            "He gripped it and pulled it tighter and tighter, until the wind gave "
            "up completely, all puffed out. Then the sun said, my turn. What do "
            "you think the sun did?",
            "He just shone, gently and warmly. And after a minute the man got "
            "hot, smiled, and took his coat off himself. Why did being gentle "
            "work when being strong did not?",
        ],
        "moral": "gentle gets you further than forceful",
    },
    "elephant_and_friends": {
        "title": "The Elephant and the Friends",
        "topic": "animals",
        "value": "being kind to somebody smaller",
        "beats": [
            "A new elephant came to the forest and wanted a friend. He asked the "
            "monkey, who said, you are too big to swing. He asked the rabbit, who "
            "said, you are too big for my burrow. How do you think he felt?",
            "Nobody wanted him because of his size, and he sat down all by "
            "himself. Have you ever been left out of something?",
            "Then a tiger came into the forest and started chasing everybody, and "
            "they all ran and hid. Who do you think could help them now?",
            "The elephant walked over and gave that tiger one enormous shove, and "
            "it ran away and never came back. Suddenly everybody wanted to be his "
            "friend. Do you think they were right to say no at the start?",
        ],
        "moral": "the thing that makes somebody different is often what helps you",
    },
    "blue_jackal": {
        "title": "The Blue Jackal",
        "topic": "panchatantra",
        "value": "owning up to a mistake",
        "beats": [
            "A jackal was being chased through a village and he jumped into a big "
            "tub to hide. It was full of blue dye, and when he climbed out he was "
            "BRIGHT BLUE all over. What would you do if that happened to you?",
            "Back in the forest, no animal had ever seen anything blue before, "
            "and they were terrified. So the jackal said, I have been sent to be "
            "your king! Do you think they believed him?",
            "They did. He sat on a rock and everybody brought him food, and he "
            "never told anybody the truth. Then one night, far away, he heard the "
            "other jackals howling. Why do you think that was so hard for him?",
            "He forgot himself completely and howled back. And every animal knew "
            "instantly he was just a jackal, and chased him out. What should he "
            "have done on the very first day?",
        ],
        "moral": "pretending to be something you are not never lasts",
    },
    "bundle_of_sticks": {
        "title": "The Bundle of Sticks",
        "topic": "panchatantra",
        "value": "being fair when it costs you",
        "beats": [
            "An old farmer had four sons who argued about absolutely everything, "
            "every single day. It made him very sad. Do you ever argue with "
            "somebody in your family?",
            "So one day he gave each of them one thin stick and said, snap it. "
            "And they all snapped theirs straight away, easily. Why do you think "
            "he asked them to do that?",
            "Then he tied four sticks together into a bundle and passed it round, "
            "and asked each of them to snap that instead. What do you think "
            "happened?",
            "Not one of them could, however hard they pulled. And he said, that "
            "is you four. What do you think he meant by that?",
        ],
        "moral": "together you are much harder to break",
    },
    "monkey_and_caps": {
        "title": "The Monkeys and the Caps",
        "topic": "animals",
        "value": "not giving up when something is difficult",
        "beats": [
            "A cap seller carried a big basket of caps to market, and on the way "
            "he fell asleep under a tree. When he woke up, the basket was "
            "completely empty. Where do you think all the caps went?",
            "He looked up, and every single monkey in that tree was wearing one "
            "of his caps. He shouted at them, and they all shouted back at him. "
            "What would you try next?",
            "He waved his arms, and every monkey waved back. He jumped, and they "
            "jumped. They copied absolutely everything he did. Ooh, does that "
            "give you an idea?",
            "He pulled his OWN cap off and threw it on the ground, and every "
            "monkey did exactly the same. He picked them all up and walked to "
            "market. How did copying help him?",
        ],
        "moral": "when shouting fails, thinking works",
    },
    "talkative_tortoise": {
        "title": "The Talkative Tortoise",
        "topic": "panchatantra",
        "value": "being brave when you are frightened",
        "beats": [
            "A tortoise lived in a pond with two goose friends, and he talked and "
            "talked and talked, all day long. Then one summer the pond began to "
            "dry right up. How would YOU get a tortoise to a new lake?",
            "The geese said, we will carry you to a new lake. Hold this stick in "
            "your mouth and we will hold each end. But do NOT open your mouth. "
            "Why do you think they said that?",
            "Up they went, high over the villages, and people looked up and "
            "laughed and pointed at the strange flying tortoise. What do you "
            "think the tortoise wanted to do?",
            "He wanted to tell them off. And the second he opened his mouth to "
            "do it, down he went. Why is stopping yourself sometimes harder than "
            "being brave?",
        ],
        "moral": "knowing when not to speak",
    },
    "milkmaid": {
        "title": "The Milkmaid's Pail",
        "topic": "animals",
        "value": "waiting patiently for something good",
        "beats": [
            "A girl was walking to market with a big pail of milk balanced on her "
            "head, and she started planning. With this money I will buy some "
            "hens, she thought. What would you buy first?",
            "And the hens will lay eggs, and I will sell the eggs and buy a "
            "beautiful dress. And in that dress, everyone at the fair will look "
            "at me! Which bit of that plan would you have done first?",
            "And when they look at me, she thought, I shall toss my head like "
            "THIS. Ooh. Can you guess what happened when she tossed her head?",
            "The pail went straight off and all the milk soaked into the road. No "
            "milk, no hens, no dress. What could she have done differently?",
        ],
        "moral": "do not spend what you have not got yet",
    },
    "stone_soup": {
        "value": "sharing, even when it is hard",
        "title": "Stone Soup",
        "topic": "panchatantra",
        "beats": [
            "A hungry traveller came to a village where nobody would give him "
            "anything, because everyone was hiding what little food they had. So "
            "he put a pot of water on a fire and dropped in a stone. Why do you "
            "think he did that?",
            "People came to look. I am making stone soup, he said, and it is "
            "delicious. Although it would be even better with one small onion. "
            "What do you think happened next?",
            "Somebody fetched an onion. Then he said it would be perfect with a "
            "carrot or two, and somebody fetched those, and then somebody else "
            "brought a handful of rice. Do you see what he was doing?",
            "By the evening the whole village sat down and ate the best soup any "
            "of them had had for months, and everybody had helped make it. Was "
            "the magic really in the stone?",
        ],
        "moral": "everyone eats when everyone puts something in",
    },
    "punyakoti": {
        "value": "keeping a promise",
        "title": "The Cow Who Came Back",
        "topic": "animals",
        "beats": [
            "A cow was grazing far from home when a hungry tiger stepped out in "
            "front of her and said, now I am going to eat you. What would you "
            "want to say to that tiger?",
            "She said, please, my calf is waiting for me and he has had no milk. "
            "Let me feed him and say goodbye, and I promise I will come straight "
            "back. Do you think the tiger believed her?",
            "He let her go. She fed her calf, and told him to be good, and then "
            "she turned round and walked all the way back to the tiger. Why do "
            "you think she went back?",
            "And the tiger was so astonished that anybody would keep a promise "
            "like that, he could not do it. He let her go home. What do you think "
            "changed his mind?",
        ],
        "moral": "a promise is still a promise when it costs you everything",
    },
    "two_cats_and_monkey": {
        "value": "being fair when it costs you",
        "title": "The Two Cats and the Monkey",
        "topic": "panchatantra",
        "beats": [
            "Two cats found one piece of roti, and they fought and fought over "
            "it, because each one was sure the other one got more. Have you ever "
            "argued with somebody over something?",
            "A monkey came past and said, I will help! I will share it out "
            "perfectly fairly. And the cats said yes please. Do you think that "
            "was a good idea?",
            "He broke it in two and weighed the pieces. One side was heavier, so "
            "he took a big bite off that side to make them even. What do you "
            "think happened next?",
            "Now the other side was heavier! So he bit that one. Bite, bite, "
            "bite, until there was nothing left at all. What should those two "
            "cats have done instead?",
        ],
        "moral": "when two people fight, somebody else takes the prize",
    },
}


#: ChuChu offering, rather than waiting to be asked. Rotated by how many he has
#: heard so it is not the same words every time.
OFFERS = [
    "Ooh, I heard the BEST story today. Do you want me to tell you?",
    "I have a story stuck in my head all day! Shall I tell you it?",
    "Guess what, my grandpa told me a story this morning. Want to hear it?",
]

#: "i want" needs its object: "I want to talk about dinosaurs" is him saying no
#: to the story and yes to something better, and starting a story over the top of
#: that is the whole failure this feature is supposed to avoid.
_YES = re.compile(r"^\s*(yes|yeah|yep|ya|yup|ok|okay|sure|please|go on|tell me|"
                  r"alright|mm+ hm+|i want (to hear|it|one|a story))\b", re.I)


def is_yes(text: str) -> bool:
    """Did he take up the offer? Only ever asked right after one was made."""
    return bool(_YES.search(text.strip()))


#: The ten values the Character dimension is for. A story is invented to carry
#: exactly one of them.
VALUES = [
    "sharing, even when it is hard",
    "telling the truth after doing something wrong",
    "being kind to somebody smaller",
    "why being greedy leaves you with nothing",
    "waiting patiently for something good",
    "being brave when you are frightened",
    "owning up to a mistake",
    "not giving up when something is difficult",
    "being fair when it costs you",
    "keeping a promise",
]

_INVENT = """You are writing a bedtime story for a 7-year-old Indian child called \
Thrinetra. It must teach him this WITHOUT EVER SAYING IT:

{value}

The two characters are a {cast}. What they both want is {want}. Use those and \
nothing else — do not change the animals or the thing.

Reply with JSON only, exactly these keys:

"title": four words or fewer.

"beats": EXACTLY four strings. Each is 25 to 45 words, two or three short simple \
sentences, and each MUST end with a question to Thrinetra.
  beat 1 — who they are and what they both want. End by asking him something about \
himself that this reminds him of.
  beat 2 — one of them does the WRONG thing, and it works, for now. End by asking \
whether that was fair or what the other one is feeling.
  beat 3 — it goes wrong for them. STOP right at the moment of the choice and ask \
him what he would do standing there. Do NOT say what they chose — that is beat 4.
  beat 4 — what they actually chose and what came of it. End by asking him why he \
thinks it turned out that way.

"moral": one short line naming what it teaches. For the grown-ups; never spoken.

Every question must be one he can answer with an opinion or a guess about THIS \
story. Never a general question like "what would you do if you had a choice". \
Never the words moral, lesson, or should. Plain spoken English, no emoji, no \
asterisks."""

#: The cast is chosen HERE, not offered to the model as examples. Given "a mango,
#: a dry patch of shade" as illustrations, it returned a story called The Mango
#: and the Shade for six different values in a row. Fourth time an example in a
#: prompt has come back as the answer.
CASTS = [
    "crow and a palm squirrel", "mongoose and a myna bird", "goat and a peacock",
    "monkey and a gecko", "buffalo and a mouse", "parrot and a stray puppy",
    "elephant and an ant", "street dog and a pigeon", "tortoise and a kingfisher",
    "camel and a beetle",
]
WANTS = [
    "the last ripe guava on the tree", "one warm dry spot out of the rain",
    "a shiny bottle top they both found", "the shade under the one big leaf",
    "the first drink from a puddle", "a soft feather for a nest",
    "the biggest piece of a dropped roti", "the best branch to sleep on",
    "a whole handful of spilled peanuts", "the only umbrella-sized leaf left",
]

#: A question that would fit any story at all is a question about nothing. The
#: first invented batch was full of them.
_LIMP = (
    "what do you think happens next",
    "what would you do if you had a choice",
    "what do you think",
    "do you think that was good",
)


def _usable(data: dict) -> bool:
    """Would this story actually work if ChuChu started telling it?

    Checked before a single word is spoken, because once the telling starts there
    is no recovering — the child is waiting and the plot has to exist.
    """
    beats = data.get("beats")
    if not isinstance(beats, list) or len(beats) != 4:
        return False
    if not all(isinstance(b, str) and b.strip().endswith("?") for b in beats):
        return False
    if not all(18 <= len(b.split()) <= 75 for b in beats):
        return False
    # A generic question is a question about nothing, and four of them in a row
    # is a form with the story left out.
    for beat in beats:
        question = beat.rsplit(".", 1)[-1].strip().lower().rstrip("?")
        if any(question.endswith(limp) for limp in _LIMP):
            return False
    return bool(data.get("title")) and bool(data.get("moral"))


async def invent(llm, value: str) -> dict | None:
    """A fresh story for this value, or None if it did not come out usable.

    GENERATED ONCE, THEN FROZEN. Beats are still spoken word for word — the
    lesson that made them verbatim stands, because the failure was never that
    the story was written by a model, it was that it was written DURING the
    telling. Asked for one beat at a time mid-conversation, the model gave the
    thirsty crow a pond he could drink from. Asked for the whole story before a
    word is spoken, it has the shape in front of it and cannot wander.
    """
    try:
        raw = await llm.complete(_INVENT.format(
            value=value, cast=_pick(CASTS, "cast"), want=_pick(WANTS, "want"),
        ), json_mode=True)
        data = json.loads(raw)
    except Exception as e:
        logger.error(f"story invention failed: {e}")
        return None
    if not _usable(data):
        logger.error(f"invented story unusable: {str(data)[:120]}")
        return None
    if not await _coherent(llm, data, value):
        return None
    return {"title": data["title"], "topic": "invented",
            "beats": [b.strip() for b in data["beats"]], "moral": data["moral"]}


_CHECK = """Here is a four-part story written for a 7-year-old, meant to teach \
this without saying it: {value}

{beats}

Answer with JSON only: {{"follows": true or false, "teaches": true or false}}

"follows" is true only if part 4 is a sensible ending to parts 1 to 3 and does \
not contradict them.
"teaches" is true only if a child who heard this would end up believing the \
lesson above, from what actually happens in the story.
Be strict. Say false if you are unsure."""


async def _coherent(llm, data: dict, value: str) -> bool:
    """Does the ending follow, and does the story teach what it was for?

    Structure can be forced by a prompt; causality cannot. Left to itself the
    model produced a greed story whose greedy monkey ends up with the mango AND
    the shade, and an owning-up story with no mistake in it — both perfectly
    well-formed. This is a second pair of eyes on the only two things that
    matter, and it fails closed: anything unclear falls back to a written story.
    """
    beats = "\n".join(f"{i}. {b}" for i, b in enumerate(data["beats"], 1))
    try:
        verdict = json.loads(await llm.complete(
            _CHECK.format(value=value, beats=beats), json_mode=True))
    except Exception as e:
        logger.error(f"story check failed: {e}")
        return False
    if not (verdict.get("follows") and verdict.get("teaches")):
        logger.info(f"invented story rejected: {verdict} — {data.get('title')}")
        return False
    return True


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
        f"And he answered:\n\"{said}\"\n\n"
        "Say ONE short sentence back about WHAT HE JUST SAID — not about the "
        "story. If he told you something about himself, be interested in that. "
        "If he guessed what happens next, do NOT say whether he is right or "
        "wrong; say something excited like ooh, good guess, let us see! If he "
        "asked you something you do not know, guess something silly and admit "
        "you are not sure. Never continue the story and never suggest what the "
        "characters should do. Reply with the one sentence and nothing else.\n\n"
        "Plain spoken English, no emoji, no asterisks."
    )


def told_today() -> bool:
    """Has he already had a story today? Decides whether ChuChu offers one."""
    try:
        return json.loads(pathlib.Path(STATE).read_text()).get("last") == _today()
    except FileNotFoundError:
        return False
    except Exception:
        return False


def offer() -> str:
    """The line ChuChu opens with when a story is going spare."""
    return OFFERS[len(_heard()) % len(OFFERS)]


def _today() -> str:
    return datetime.date.today().isoformat()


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
        pathlib.Path(STATE).write_text(
            json.dumps({"heard": heard, "last": _today()}, indent=2)
        )
    except Exception as e:
        logger.error(f"story state write failed: {e}")


def pick_by_value(value: str, heard: list[str] | None = None) -> str | None:
    """A story he has not heard that carries this value, or None if they are all
    used up — at which point the Character dimension invents a fresh one."""
    used = set(heard if heard is not None else _heard())
    for key, data in CATALOGUE.items():
        if data.get("value") == value and key not in used:
            return key
    return None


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

    def __init__(self, key: str, data: dict | None = None):
        self.key = key
        # An invented story is passed in; a written one is looked up. Either way
        # the beats are fixed before the first word is spoken.
        self.data = data if data is not None else CATALOGUE[key]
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
