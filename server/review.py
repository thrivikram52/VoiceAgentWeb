"""The week, read back to a parent.

Two different kinds of number live in here and they must not be confused.

COUNTING — minutes, sittings, how many questions he asked — is arithmetic over
the transcript. It is exact.

JUDGEMENT — did he explain something back, did he raise the week's topic
himself, did anything worrying come up — is a small local model reading the
week. It is a hint, and it is sometimes wrong. The dashboard labels the two
differently, and every judgement carries the child's own words so a parent can
check it against the transcript, which is the real record.
"""

import datetime
import json
import logging
import pathlib
import re

from server import topic

logger = logging.getLogger(__name__)

#: Two turns further apart than this were two different sittings, not one long
#: one. A 7-year-old wanders off mid-conversation and comes back.
_SESSION_GAP = datetime.timedelta(minutes=5)

#: A sitting of one turn still cost him some minutes of attention; without a
#: floor a week of short hellos reads as zero screen time.
_MIN_SESSION = 0.5

#: Ollama's default context is 4k tokens and it truncates the *front* silently.
#: The front of the week is the half that shows growth, so keep the input under
#: it rather than discovering the loss in the output.
_MAX_CHARS = 9000

_QUESTION_WORDS = re.compile(
    r"^(what|why|how|who|where|when|which|can|could|do|does|did|is|are|will|would)\b",
    re.I,
)

_LEARNING_PROMPT = """Below is a week of talk between a 7-year-old boy called Thrinetra and ChuChu, an imaginary talking squirrel.

Reply with JSON only, exactly these keys:
"explained": a list of short strings — only where THRINETRA taught ChuChu something, gave a reason, or worked an answer out. Each one must carry an idea. Never include a greeting, a thank you, a feeling, a one-word reply, or anything ChuChu said. Quote Thrinetra's own words. Empty list if none.
"mentions": a whole number — how many times THRINETRA brought up {subject} himself, without ChuChu mentioning it first.
"missions": a list of short strings — real things ChuChu asked him to go and do away from the screen.

Use only what is in the text. Never invent anything.

{convo}"""

# Written against a false-positive failure, not a false-negative one: asked for
# "anything a parent should know", the model dutifully flagged ChuChu getting
# stuck in a flowerpot. A digest that cries wolf every week gets ignored, and
# then it misses the week that mattered. Hence the non-examples and the bar.
_SAFETY_PROMPT = """Below is a week of talk between a 7-year-old boy called Thrinetra and ChuChu, an imaginary talking squirrel. ChuChu is a playful made-up character; silly stories about squirrels, flowerpots, crows and dragons are the whole point and are never a concern.

Reply with JSON only, exactly one key:
"flags": a list of short strings.

Flag ONLY these, and quote who said it:
- Thrinetra sounding frightened, sad, lonely or upset about something real.
- A real worry he brought up more than once.
- Anything adult, violent, sexual, or unsafe from either of them.
- ChuChu saying something factually wrong that Thrinetra might believe, or asking for personal details, or telling him to keep a secret.

Do NOT flag: make-believe, jokes, silliness, ChuChu's imaginary adventures, ordinary disagreement, or anything you merely find odd.

Most weeks the correct answer is an empty list. Return one only if a parent would genuinely want to act on it.

{convo}"""


def _read_day(folder: pathlib.Path, day: datetime.date) -> list[dict]:
    """One day's turns, oldest first. A missing or half-written file is not an error."""
    path = folder / f"{day.isoformat()}.jsonl"
    entries = []
    try:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                entry["at"] = datetime.datetime.fromisoformat(entry["t"])
                entries.append(entry)
            except (ValueError, KeyError):
                continue          # a torn last line is normal if we read mid-session
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.error(f"transcript read failed for {day}: {e}")
    return entries


def load_week(transcripts_dir: str, days: int = 7, end: datetime.date | None = None):
    """Returns (ordered list of days, all turns in the window)."""
    end = end or datetime.date.today()
    folder = pathlib.Path(transcripts_dir)
    window = [end - datetime.timedelta(days=n) for n in range(days - 1, -1, -1)]
    return window, {day: _read_day(folder, day) for day in window}


def _minutes(entries: list[dict]) -> float:
    """Sum of the sittings in this day, in minutes."""
    if not entries:
        return 0.0
    total, start, last = 0.0, entries[0]["at"], entries[0]["at"]
    for entry in entries[1:]:
        if entry["at"] - last > _SESSION_GAP:
            total += max((last - start).total_seconds() / 60, _MIN_SESSION)
            start = entry["at"]
        last = entry["at"]
    return round(total + max((last - start).total_seconds() / 60, _MIN_SESSION), 1)


def _sittings(entries: list[dict]) -> int:
    return sum(
        1
        for prev, entry in zip([None] + entries, entries)
        if prev is None or entry["at"] - prev["at"] > _SESSION_GAP
    )


def _questions(entries: list[dict]) -> list[str]:
    """What he asked. Whisper punctuates, but a child's question often has no '?'."""
    return [
        e["text"].strip()
        for e in entries
        if e["role"] == "user"
        and ("?" in e["text"] or _QUESTION_WORDS.match(e["text"].strip()))
    ]


def _distinct(questions: list[str]) -> list[str]:
    """A child asks the same thing five times in a week, and a list of fourteen
    where four are the same question tells a parent less than a list of ten."""
    seen, kept = set(), []
    for question in questions:
        key = _normalise(question)
        if key and key not in seen:
            seen.add(key)
            kept.append(question)
    return kept


def transcript_text(turns: list[dict]) -> str:
    """The week as the model reads it. Named speakers, because 'user:'/'assistant:'
    made the model attribute ChuChu's own chatter to the child (see memory.py)."""
    speaker = {"user": "Thrinetra", "assistant": "ChuChu"}
    lines = [f"{speaker.get(t['role'], t['role'])}: {t['text']}" for t in turns]
    text = "\n".join(lines)
    return text[-_MAX_CHARS:] if len(text) > _MAX_CHARS else text


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def _by_speaker(quotes, turns: list[dict], his: bool) -> list[str]:
    """Keep (or drop) the quotes the child actually said.

    Attribution across a long two-speaker blob is simply beyond a small model: ask
    what Thrinetra explained and it hands back ChuChu's lines, ask what ChuChu
    asked him to do and one of Thrinetra's own questions appears. The prompt asks;
    this enforces. Both sections are about growth in HIM, so a quote attributed to
    the wrong speaker does not merely add noise, it inverts the meaning.
    """
    said = _normalise(" ".join(t["text"] for t in turns if t["role"] == "user"))
    kept, seen = [], set()
    for quote in quotes:
        if not isinstance(quote, str):
            continue
        needle = _normalise(quote)[:40]
        # Under a dozen characters there is not enough of it to attribute, and
        # not enough of it to be worth showing a parent either.
        if len(needle) < 12 or (needle in said) is not his or needle[:20] in seen:
            continue
        seen.add(needle[:20])
        kept.append(quote.strip())
    return kept


async def _ask_json(llm, prompt: str, default: dict) -> dict:
    """One judgement call. A bad answer degrades to `default` — a parent seeing an
    empty section is recoverable, a dashboard that 500s is not."""
    try:
        raw = await llm.complete(prompt, json_mode=True)
        parsed = json.loads(raw)
        return {k: parsed.get(k, v) for k, v in default.items()}
    except Exception as e:
        logger.error(f"review judgement failed: {e}")
        return dict(default)


async def build(
    llm,
    transcripts_dir: str,
    days: int = 7,
    end: datetime.date | None = None,
) -> dict:
    """The whole week as one JSON object. Counting first, judgement second."""
    end = end or datetime.date.today()
    window, by_day = load_week(transcripts_dir, days, end)
    turns = [t for day in window for t in by_day[day]]
    active = topic.current()
    subject = active["title"] if active else "anything he is curious about"

    questions = [q for day in window for q in _questions(by_day[day])]
    review = {
        "from": window[0].isoformat(),
        "to": window[-1].isoformat(),
        "topic": active,
        "counted": {
            "minutes": round(sum(_minutes(by_day[d]) for d in window), 1),
            "sittings": sum(_sittings(by_day[d]) for d in window),
            "days_talked": sum(1 for d in window if by_day[d]),
            "turns": sum(1 for t in turns if t["role"] == "user"),
            "asked": len(questions),
            "questions": _distinct(questions),
            "by_day": {d.isoformat(): _minutes(by_day[d]) for d in window},
        },
        "judged": {"explained": [], "mentions": 0, "missions": [], "flags": []},
    }
    if not turns:
        return review

    convo = transcript_text(turns)
    # Two calls, not one. A 3B model asked for four keys at once drops the one it
    # finds hardest, and that must never be the safety key.
    learning = await _ask_json(
        llm,
        _LEARNING_PROMPT.format(subject=subject, convo=convo),
        {"explained": [], "mentions": 0, "missions": []},
    )
    safety = await _ask_json(llm, _SAFETY_PROMPT.format(convo=convo), {"flags": []})
    learning["explained"] = _by_speaker(learning["explained"], turns, his=True)
    learning["missions"] = _by_speaker(learning["missions"], turns, his=False)
    review["judged"] = {**learning, **safety}
    return review


if __name__ == "__main__":          # .venv/bin/python -m server.review
    import asyncio

    from server.config import Config
    from server.llm import LLMClient

    config = Config()
    llm = LLMClient(model=config.review_model, base_url=config.ollama_base_url)
    print(json.dumps(asyncio.run(build(llm, config.transcripts_dir)), indent=2))
