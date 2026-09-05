"""Parent-facing records: a readable transcript per day, and durable facts across sessions.

Both are plain files on disk, deliberately. The transcript is the only real oversight
this system has — a system prompt is a strong request, not a guarantee, so what makes
this safe enough for a child is that a parent can read what actually happened.
"""

import datetime
import json
import logging
import pathlib

from server import prompts

logger = logging.getLogger(__name__)

# Kept deliberately small. Every fact rides in the system prompt on every turn,
# so a long list is a permanent latency and quality tax.
_MAX_FACTS = 12

#: Anything mentioning the bot is a fact about the bot, not the child — that is
#: how "Choo Choo likes trains" ended up stored as something about Thrinetra.
_NOT_ABOUT_HIM = ("chuchu", "chu chu", "choo choo", "jugnu", "junwoo", "squirrel", "firefly")


def log_turn(kid, role: str, text: str) -> None:
    """Append one line to today's transcript. Never raises — logging must not kill a turn."""
    try:
        folder = pathlib.Path(kid.transcripts)
        folder.mkdir(parents=True, exist_ok=True)
        entry = {
            "t": datetime.datetime.now().isoformat(timespec="seconds"),
            "role": role,
            "text": text,
        }
        with (folder / f"{datetime.date.today().isoformat()}.jsonl").open("a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        logger.error(f"transcript write failed: {e}")


def load_facts(kid) -> list[str]:
    try:
        return json.loads(kid.path("memory.json").read_text()).get("facts", [])
    except FileNotFoundError:
        return []
    except Exception as e:
        logger.error(f"memory read failed: {e}")
        return []


def save_facts(kid, facts: list[str]) -> list[str]:
    """Replace what ChuChu remembers. Returns what was actually kept.

    The parent is the last word on this file. Everything in it was written by a
    model reading a 7-year-old through speech recognition, and some of it is
    wrong in ways only a parent can see — a misheard uncle's name, a photo
    caption fossilised into a fact. Those facts ride in the prompt on every turn,
    so a wrong one shapes what ChuChu says to a child until somebody removes it.

    Deliberately a whole-list replace rather than per-fact edits: the file is
    twelve lines long, there is exactly one editor, and a diff of the whole thing
    is easier to reason about than a merge.
    """
    kept, seen = [], set()
    for fact in facts:
        if not isinstance(fact, str):
            continue
        text = " ".join(fact.split())[:200]
        if len(text) < 3 or text.lower() in seen:
            continue
        seen.add(text.lower())
        kept.append(text)
    kept = kept[:_MAX_FACTS]
    try:
        kid.path("memory.json").write_text(json.dumps({"facts": kept}, indent=2))
        logger.info(f"{kid.slug}: memory edited by the parent, {len(kept)} facts")
    except Exception as e:
        logger.error(f"memory write failed: {e}")
        raise
    return kept


def facts_prompt(facts: list[str]) -> str:
    """The block appended to the system prompt so ChuChu opens already knowing him."""
    if not facts:
        return ""
    return ("\n\nThings you remember about the child:\n- " + "\n- ".join(facts)
            + "\nMention one ONLY when it fits what the child just said — "
            "never bring one up out of nowhere.")


async def remember(llm, kid, history: list[dict]) -> list[str]:
    """Ask the model what is worth keeping from this session, merge into memory.json."""
    if not history:
        return load_facts(kid)
    # Label the speakers by name. With bare "user:"/"assistant:" the model
    # attributed ChuChu's own chatter to the child.
    speaker = {"user": "Thrinetra", "assistant": "ChuChu"}
    convo = "\n".join(f"{speaker.get(m['role'], m['role'])}: {m['content']}" for m in history)
    try:
        extract = prompts.get("memory/extract", **kid.vars())
        said = await llm.complete(f"{extract}\n\n{convo}")
    except Exception as e:
        logger.error(f"fact extraction failed: {e}")
        return load_facts(kid)

    new = [
        line.strip(" -*\t")
        for line in said.splitlines()
        if line.strip() and "NONE" not in line.upper()
    ]
    # Belt to the prompt's braces: drop anything that is plainly about the bot.
    # The prompt asks; this enforces, because a small model will slip.
    new = [f for f in new if not any(w in f.lower() for w in _NOT_ABOUT_HIM)]
    facts = list(dict.fromkeys(load_facts(kid) + new))[-_MAX_FACTS:]
    try:
        kid.path("memory.json").write_text(json.dumps({"facts": facts}, indent=2))
    except Exception as e:
        logger.error(f"memory write failed: {e}")
    return facts
