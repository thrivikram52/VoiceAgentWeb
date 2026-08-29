"""The first C: wanting to know why.

One hundred questions a 7-year-old actually wonders about, ten for each of the
parent's ten topics — and, next to every one, the true answer in words he can
picture.

THE ORDER IS THE WHOLE THING

    ChuChu asks  →  Thrinetra guesses  →  ChuChu tells him

Never the reverse. A guess made before the answer arrives is the difference
between listening and thinking, and a child who has committed to "I think the
Earth is stuck on something" remembers the real answer in a way that a child who
was simply told it never does. His guess is never marked wrong; it is met warmly,
and then the truth arrives as the interesting part rather than the correction.

WHY THE ANSWERS ARE WRITTEN DOWN TOO

The questions could be generated. The answers cannot. Asked to explain things to
a child, a local model produces confident, wrong, forgettable physics — this is
the same lesson that made the story beats verbatim and the topic questions fixed.
Everything here is checked, and ChuChu's job is to say it warmly in his own
words, not to know it.

Each answer is ONE idea he can see in his head. Not a paragraph, not a list, and
never the word "because" doing the work of an explanation.
"""

import json
import logging
import pathlib

logger = logging.getLogger(__name__)

STATE = "curiosity.json"

#: (question he is asked, the true answer in child-sized words)
#: Keyed by the same ten topics the parent picks from, so the week's choice
#: still selects the material.
BANK: dict[str, list[tuple[str, str]]] = {
    "mysteries": [
        ("where do you think dreams come from",
         "Nobody knows for sure! Your brain keeps working while you sleep, and "
         "it mixes up bits of your day into a story."),
        ("what do you think is at the very bottom of the sea, where nobody has been",
         "We have seen less of the deep sea than we have of the moon. There are "
         "fish down there that make their own light."),
        ("do you think there is anybody else out there in space",
         "Nobody knows. There are more stars than there are grains of sand on "
         "every beach on Earth, so a lot of people think there must be."),
        ("why do you think we have to sleep every single night",
         "Your brain tidies itself up while you sleep and packs away everything "
         "you learned that day. Nobody fully understands why we need so much."),
        ("what do you think happens inside your head when you forget something",
         "The memory is often still in there. Your brain just cannot find the "
         "path to it, like a book put back on the wrong shelf."),
        ("why do you think time feels slow when you are bored",
         "When nothing new is happening your brain has nothing to remember, so "
         "afterwards it feels like ages went by."),
        ("do you think animals think in words like we do",
         "Probably not in words. They think in pictures and smells and feelings, "
         "which is why a dog knows your street without knowing its name."),
        ("what is something nobody knows that you would most like to find out",
         "That is a brilliant thing to want. Almost everything we know now was "
         "once somebody's odd question."),
        ("why do you think we yawn, and why is it catching",
         "Nobody is certain! One good guess is that it cools your brain down a "
         "bit, and we copy each other without meaning to."),
        ("if you could ask the whole universe one question, what would you ask",
         "Scientists ask questions like that for their whole lives, and the good "
         "ones take hundreds of years to answer."),
    ],
    "space": [
        ("why do you think the Earth does not fall down",
         "It IS falling! It is falling around the sun forever, going sideways so "
         "fast that it keeps missing. That is what going round something means."),
        ("what do you think it would feel like if there was no gravity at all",
         "You would float, and so would your dinner, and your tears would stick "
         "to your face in a wobbly ball instead of falling."),
        ("why do you think the moon changes shape every night",
         "It does not change shape at all. The sun only lights up one side, and "
         "we see that lit part from a different angle each night."),
        ("how do you think astronauts eat their dinner up there",
         "Out of pouches, with sticky sauce so it does not float away. Crumbs are "
         "dangerous up there because they drift into people's eyes."),
        ("why do you think space is completely black even though the sun is there",
         "Light only shows up when it hits something. In space there is nothing "
         "for it to bounce off, so you see the light but not the beam."),
        ("what do you think is on the side of the moon we never see",
         "More moon! Rocks and craters. The moon spins at exactly the speed it "
         "goes round us, so the same face always points our way."),
        ("how long do you think it would take to drive a car to the sun",
         "About two hundred years without stopping. Space is much emptier and "
         "much bigger than it looks."),
        ("why do you think stars twinkle but planets do not",
         "The air above us wobbles. Stars are so far they are a single point that "
         "wobbles; planets are a tiny disc, and the wobbles cancel out."),
        ("what do you think would happen if you shouted in space",
         "Nothing at all. Sound needs air to travel through, and space has none, "
         "so the loudest shout would be completely silent."),
        ("why do you think the sun is so hot",
         "It is squeezing itself so hard in the middle that it turns into light "
         "and heat, and it has been doing that for four and a half billion years."),
    ],
    "weather": [
        ("how do you think rain gets all the way up into the sky",
         "The sun warms puddles and seas until the water turns invisible and "
         "floats up. High up it gets cold, turns back into drops, and falls."),
        ("what do you think a cloud would feel like if you could hold one",
         "Like fog — cold and wet and not solid at all. A cloud is millions of "
         "water drops so tiny they float."),
        ("why do you think thunder comes AFTER the lightning",
         "They happen together! Light reaches you almost instantly, but sound is "
         "slow, so it arrives late."),
        ("how do you think a rainbow gets made",
         "Every raindrop bends sunlight and splits it into its colours, like a "
         "tiny prism. You need sun behind you and rain in front."),
        ("why do you think the sky is blue",
         "Sunlight is all colours mixed. The air scatters the blue part around "
         "the sky more than the rest, so blue comes at you from everywhere."),
        ("where do you think puddles go when they disappear",
         "Straight up into the air, invisibly, one tiny bit at a time. Nothing is "
         "lost — it becomes cloud."),
        ("why do you think it gets colder when you go higher up a mountain",
         "The air is thinner up there and holds heat badly, so mountaintops stay "
         "cold even in summer."),
        ("what do you think animals do when it rains really hard",
         "Birds sit very still and flatten their feathers, ants block their doors "
         "with soil, and squirrels curl their tails over themselves like umbrellas."),
        ("why do you think snow is white when water is see-through",
         "A snowflake is full of tiny surfaces that bounce every colour of light "
         "back at you at once, and all the colours together look white."),
        ("what do you think wind actually is",
         "Air moving from a crowded place to an emptier one. The sun heats some "
         "places more, the air there rises, and other air rushes in to fill the gap."),
    ],
    "body": [
        ("why do you think we get hiccups",
         "The big muscle under your lungs twitches by accident and grabs a gulp "
         "of air, and the top of your throat snaps shut. That snap is the hic."),
        ("what do you think is happening inside you when you laugh really hard",
         "Your body pushes air out in bursts and floods you with chemicals that "
         "kill pain, which is why you can ache and feel wonderful at once."),
        ("why do you think we dream at night",
         "Your brain is sorting the day and practising things it might need — "
         "including things that frighten you, in a safe place."),
        ("what do you think your heart is doing right this second",
         "Squeezing about once a second, all day, all night, and it has never "
         "once stopped since before you were born."),
        ("why do you think a cut heals by itself but a broken toy does not",
         "You are alive, so your body builds new skin from underneath. A toy has "
         "nothing inside that can build."),
        ("why do you think your tummy rumbles when you are hungry",
         "Your stomach squeezes to clean itself out even when it is empty, and "
         "the air and juices sloshing about make the noise."),
        ("why do you think you blink without deciding to",
         "It wipes your eyes clean and keeps them wet. You do it about fifteen "
         "times a minute and almost never notice."),
        ("what do you think happens to the food you eat",
         "It gets broken into pieces so tiny they slip into your blood, and your "
         "body uses them to build you. You are made of old dinners."),
        ("why do you think you get goosebumps when you are cold",
         "Tiny muscles pull your hairs upright to trap warm air. It works well on "
         "furry animals; on us it is mostly a leftover."),
        ("why do you think your voice sounds odd on a recording",
         "Normally you hear yourself through your own bones as well as your ears. "
         "The recording is the voice everybody else has always heard."),
    ],
    "animals": [
        ("why do you think squirrels have such big fluffy tails",
         "For balance when they run along thin branches, as a blanket in the "
         "cold, and as a sunshade. One tail, three jobs."),
        ("what do you think an elephant remembers",
         "Water holes from decades ago, and every elephant it has ever met. Old "
         "females lead the herd because they remember the way in a drought."),
        ("why do you think tigers have stripes",
         "So they vanish. In long grass with sun coming through, stripes break up "
         "their shape until you cannot see a tiger at all."),
        ("do you think animals have best friends like we do",
         "Some really do. Cows have a favourite cow and get stressed when they "
         "are separated, and crows remember faces for years."),
        ("how do you think fish breathe underwater",
         "There is air dissolved in the water. Their gills comb it out as the "
         "water flows past — like drinking your air instead of breathing it."),
        ("why do you think birds can sit on electric wires without being hurt",
         "Electricity only hurts you if it has somewhere to go. A bird touching "
         "one wire is not a path to anywhere, so nothing flows through it."),
        ("how do you think a spider walks on its own web without getting stuck",
         "Only some threads are sticky, and the spider knows which. It walks the "
         "dry ones, and has oily feet as well."),
        ("why do you think cats always land on their feet",
         "They twist mid-air, front half first, then back half, using the tail to "
         "steer. Kittens can do it at about seven weeks old."),
        ("how do you think birds know which way to fly in winter",
         "They can sense the Earth's magnetism, and they use the sun and the "
         "stars. Some young birds get it right on the very first try, alone."),
        ("why do you think dogs smell everything before they do anything",
         "Their nose is thousands of times better than yours. A lamp post tells a "
         "dog who came past, how long ago, and how they were feeling."),
    ],
    "tiny": [
        ("how small do you think the smallest living thing is",
         "So small that thousands would fit across a full stop, and they are "
         "everywhere — in the air, on your hands, inside you helping you digest."),
        ("what do you think is living on your hand right now",
         "Millions of bacteria, and almost all of them are harmless or helpful. "
         "You are carrying a whole invisible zoo."),
        ("why do you think ants always walk in a line",
         "The first ant leaves an invisible smell trail and the rest follow it. "
         "If you rub across the line with your finger, they get completely lost."),
        ("what do you think a ladybird sees when it looks at you",
         "Something enormous and blurry. Its eyes are made of hundreds of tiny "
         "eyes, so the picture is more like a mosaic than a photo."),
        ("how do you think a seed knows which way is up",
         "It can feel gravity. The root grows down towards the pull and the shoot "
         "grows away from it, even in complete darkness."),
        ("why do you think mosquitoes bite some people more than others",
         "They follow the carbon dioxide you breathe out and the smell of your "
         "skin. Some people simply smell more interesting to them."),
        ("what do you think dust in a sunbeam actually is",
         "Bits of skin, cloth, soil and even specks that came from space. It is "
         "always in the air; the sunbeam just lets you see it."),
        ("how do you think a caterpillar turns into a butterfly",
         "Almost all of it dissolves into a soup inside the case and rebuilds. "
         "Astonishingly, it can still remember things it learned as a caterpillar."),
        ("do you think tiny creatures know how big we are",
         "An ant has no idea you exist as a whole thing. To it you are weather — "
         "a shadow, a tremor in the ground."),
        ("why do you think bread goes mouldy",
         "Mould spores float in the air and land on it, then grow like a tiny "
         "forest. That fuzzy green is a plant-like thing eating your bread."),
    ],
    "ocean": [
        ("why do you think the sea is salty but rain is not",
         "Rivers carry tiny bits of salt off the rocks into the sea. The water "
         "leaves again as cloud, but the salt cannot — so it builds up."),
        ("what do you think lives right down where it is completely dark",
         "Fish that make their own light, and creatures so strange we keep "
         "finding new ones. Most of the deep sea has never been seen."),
        ("how do you think fish sleep",
         "Most rest with their eyes open because they have no eyelids. Some "
         "wedge themselves in rocks so they do not drift off while resting."),
        ("what do you think makes the waves",
         "Wind pushing on the surface, sometimes from a storm hundreds of miles "
         "away. The water mostly stays put — the wave moves through it."),
        ("why do you think the sea looks blue",
         "Water quietly swallows red light and lets blue bounce back up. The "
         "deeper it is, the bluer it looks."),
        ("how do you think a whale holds its breath for so long",
         "It stores oxygen in its muscles as well as its blood, and slows its "
         "heart right down. Some can stay under for an hour and a half."),
        ("what do you think the tide actually is",
         "The moon pulling the sea towards it as the Earth turns. The whole ocean "
         "leans very slightly at the moon, twice a day."),
        ("how do you think dolphins find things in muddy water",
         "They click, and listen to the echo. From the echo they can tell shape, "
         "size and distance — seeing with sound."),
        ("why do you think ice floats when most things sink",
         "Water is odd: it swells as it freezes. That is lucky, because it means "
         "lakes freeze on top and fish live on underneath."),
        ("do you think there are creatures down there nobody has found yet",
         "Almost certainly thousands. New ones turn up every year, and we have "
         "properly explored only a tiny fraction of the sea floor."),
    ],
    "dinosaurs": [
        ("why do you think all the dinosaurs disappeared",
         "A rock the size of a city hit the Earth and threw up so much dust that "
         "the sun was blocked for years, and the plants died."),
        ("how do you think anybody knows what colour dinosaurs were",
         "Some feathers survived as fossils with their colour-making parts still "
         "in them. That is how we know a few were ginger and stripy."),
        ("do you think dinosaurs made noises, and what did they sound like",
         "Probably booms and rumbles rather than roars. Some had hollow crests on "
         "their heads that worked like trumpets."),
        ("what do you think a fossil actually is",
         "Rock in the shape of a bone. Water carried minerals into the bone over "
         "millions of years until stone replaced every bit of it."),
        ("who do you think would win, a T rex or an elephant",
         "The T rex — it was twice as heavy and its bite could crush a car. But "
         "an elephant is far cleverer."),
        ("do you think any dinosaurs are still alive today",
         "Yes! Birds are dinosaurs. Every sparrow in your garden is a very small "
         "living dinosaur."),
        ("why do you think dinosaurs got so enormous",
         "There was more oxygen, huge amounts of plants, and their bones were "
         "hollow like a bird's — strong but surprisingly light."),
        ("how do you think we know how fast a dinosaur could run",
         "From footprints. The gap between them plus the leg length tells you the "
         "speed, the same way your stride shows if you were running."),
        ("what do you think dinosaurs ate for breakfast",
         "Some ate a tonne of plants a day, which is about a whole tree. Others "
         "ate the ones eating the plants."),
        ("if you found a dinosaur bone in your garden, what would you do first",
         "The right answer is leave it exactly where it is and tell a grown-up. "
         "Where it lies tells scientists as much as the bone does."),
    ],
    "ramayana": [
        ("if you had to leave home for fourteen whole years, what one thing would you take",
         "Rama took his bow, his wife and his brother, and left everything else "
         "behind without complaining once."),
        ("Hanuman had to jump across the whole sea. What do you think he was thinking first",
         "The story says he had forgotten how strong he was, and somebody had to "
         "remind him before he could do it."),
        ("do you think it was fair that Rama had to go and live in the forest",
         "It was not fair at all. He went anyway, because he had promised — and "
         "that is the part the story wants you to notice."),
        ("Lakshmana went with his brother instead of staying safe. Would you have gone",
         "He chose fourteen years in a forest over comfort without his brother. "
         "There is no right answer to this one."),
        ("if you had an army of monkeys and bears, what would you get them to build",
         "They built a bridge across the sea, passing stones hand to hand, "
         "including one squirrel who carried tiny pebbles."),
        ("which do you think is braver, being very strong or never giving up on a friend",
         "The story is full of both, and it keeps quietly siding with the second."),
        ("why do you think Ravana had ten heads in the story",
         "Storytellers used it to show he was clever ten times over — and proud "
         "ten times over, which is what undid him."),
        ("what do you think makes somebody a good king in the story",
         "Keeping your word even when it costs you everything, and listening to "
         "people much smaller than you."),
        ("the squirrel in the story only carried pebbles. Do you think that mattered",
         "The story says Rama stroked its back to thank it, and that is where "
         "the stripes on a palm squirrel come from."),
        ("if you could ask Hanuman one question, what would you ask him",
         "He is remembered less for his strength than for never once thinking "
         "about himself."),
    ],
    "panchatantra": [
        ("if animals could talk, which one do you think would be the wisest",
         "In these stories it is almost never the biggest one. It is usually a "
         "small clever animal who thinks fastest."),
        ("do you think it is ever alright to trick somebody",
         "In these stories tricking someone to escape is fine; tricking someone "
         "out of greed always goes wrong for the trickster."),
        ("what would you do if two friends were fighting over one biscuit",
         "In the story a monkey offered to share it fairly and ate the lot. When "
         "two people fight, somebody else takes the prize."),
        ("do you think a small animal can beat a big one? How",
         "Nearly every time in these tales — by thinking. A mouse frees a lion "
         "that all its strength could not free."),
        ("which animal do you think you are most like, and why",
         "These stories were written two thousand years ago to help children "
         "work out exactly that about themselves, by watching animals do it."),
        ("what is the best advice anybody has ever given you",
         "This whole book is two thousand years old and was written to give "
         "advice without ever telling anybody what to do."),
        ("do you think it is better to be clever or to be kind",
         "The stories reward clever, but the ones who are only clever and never "
         "kind always end up alone."),
        ("what would you do if a friend asked you to keep a bad secret",
         "In these tales, secrets kept out of fear are what get the animals into "
         "trouble. Telling somebody bigger is usually the way out."),
        ("do you think you should always share, even when it is hard",
         "The greedy ones in these stories never end up with more. They end up "
         "with nothing, and usually alone."),
        ("what makes somebody a real friend, do you think",
         "The stories test it the same way every time: what a friend does when "
         "helping you costs them something."),
    ],
}


def _heard() -> list[str]:
    try:
        return json.loads(pathlib.Path(STATE).read_text()).get("asked", [])
    except FileNotFoundError:
        return []
    except Exception as e:
        logger.error(f"curiosity state unreadable: {e}")
        return []


def note_asked(question: str) -> None:
    """Remember it so he is not asked the same wonder twice."""
    asked = [q for q in _heard() if q != question] + [question]
    try:
        pathlib.Path(STATE).write_text(json.dumps({"asked": asked[-60:]}, indent=2))
    except Exception as e:
        logger.error(f"curiosity state write failed: {e}")


def pick(topic_key: str | None = None) -> tuple[str, str]:
    """An unasked question and its true answer, preferring the week's topic."""
    asked = set(_heard())
    pools = ([BANK[topic_key]] if topic_key in BANK else []) + list(BANK.values())
    for pool in pools:
        for question, answer in pool:
            if question not in asked:
                return question, answer
    # He has heard all hundred. Start again with the oldest.
    return BANK[topic_key or "mysteries"][0]


def ask_prompt(question: str) -> str:
    """Step one: ChuChu wonders it aloud. He must NOT answer it yet."""
    return (
        "You are ChuChu, a clever, warm 7-year-old palm squirrel talking out loud "
        "to your best friend Thrinetra, who is 7.\n\n"
        "Ask him this, in your own excited words. You may reword it but must not "
        "change what it asks:\n"
        f"{question}\n\n"
        "Say you have been wondering about it all day. Do NOT answer it and do "
        "not hint at the answer — you want to hear what HE thinks first.\n\n"
        "TWO short sentences, under 30 words. Plain spoken English, no emoji, no "
        "asterisks. Reply with the sentences and nothing else."
    )


def tell_prompt(question: str, answer: str, guess: str) -> str:
    """Step two: he has guessed. Now, and only now, ChuChu tells him.

    The answer is handed over word for word rather than left to the model. Asked
    to explain the world to a child from its own knowledge, a local model gives
    confident wrong physics — the same reason the story beats are written down.
    """
    return (
        "You are ChuChu, a clever, warm 7-year-old palm squirrel talking out loud "
        "to your best friend Thrinetra, who is 7.\n\n"
        f"You asked him: {question}\n"
        f"He answered: \"{guess}\"\n\n"
        "Say something warm about his answer FIRST, in a few words. Never say he "
        "is wrong — if he is off, be delighted he had a go.\n\n"
        "Then tell him this, in your own excited words, keeping every fact exactly "
        "as it is here:\n"
        f"{answer}\n\n"
        "THREE short sentences at most, under 45 words. Do not add any fact that "
        "is not above. Plain spoken English, no emoji, no asterisks. Reply with "
        "the sentences and nothing else."
    )


def total() -> int:
    return sum(len(v) for v in BANK.values())
