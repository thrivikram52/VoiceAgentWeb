"""Parent-facing records: a readable transcript per day, and durable facts across sessions.

Both are plain files on disk, deliberately. The transcript is the only real oversight
this system has — a system prompt is a strong request, not a guarantee, so what makes
this safe enough for a child is that a parent can read what actually happened.
"""

import datetime
import json
import logging
import pathlib

logger = logging.getLogger(__name__)

_EXTRACT_PROMPT = (
    "Below is a chat between a 7-year-old boy called Thrinetra and his imaginary "
    "friend ChuChu, a talking squirrel.\n\n"
    "List up to 3 short durable facts ABOUT THRINETRA that are worth remembering "
    "next time — his interests, people in his life, things he is making or learning.\n\n"
    "Rules:\n"
    "- Only facts THRINETRA said about himself. Ignore everything ChuChu said.\n"
    "- ChuChu is not real. Never record a fact about ChuChu, squirrels, or fireflies.\n"
    "- Never record a fact about a name you are unsure of — speech recognition "
    "mishears names constantly.\n"
    "- Write each fact starting with 'Thrinetra'.\n"
    "- One per line, no bullets, no preamble. If nothing is worth keeping, reply NONE."
)
# Kept deliberately small. Every fact rides in the system prompt on every turn,
# so a long list is a permanent latency and quality tax.
_MAX_FACTS = 12

#: Anything mentioning the bot is a fact about the bot, not the child — that is
#: how "Choo Choo likes trains" ended up stored as something about Thrinetra.
_NOT_ABOUT_HIM = ("chuchu", "chu chu", "choo choo", "jugnu", "junwoo", "squirrel", "firefly")


def log_turn(transcripts_dir: str, role: str, text: str) -> None:
    """Append one line to today's transcript. Never raises — logging must not kill a turn."""
    try:
        folder = pathlib.Path(transcripts_dir)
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


def load_facts(memory_path: str) -> list[str]:
    try:
        return json.loads(pathlib.Path(memory_path).read_text()).get("facts", [])
    except FileNotFoundError:
        return []
    except Exception as e:
        logger.error(f"memory read failed: {e}")
        return []


def facts_prompt(facts: list[str]) -> str:
    """The block appended to the system prompt so ChuChu opens already knowing him."""
    if not facts:
        return ""
    return "\n\nThings you remember about him:\n- " + "\n- ".join(facts)


async def remember(llm, memory_path: str, history: list[dict]) -> list[str]:
    """Ask the model what is worth keeping from this session, merge into memory.json."""
    if not history:
        return load_facts(memory_path)
    # Label the speakers by name. With bare "user:"/"assistant:" the model
    # attributed ChuChu's own chatter to the child.
    speaker = {"user": "Thrinetra", "assistant": "ChuChu"}
    convo = "\n".join(f"{speaker.get(m['role'], m['role'])}: {m['content']}" for m in history)
    try:
        said = await llm.complete(f"{_EXTRACT_PROMPT}\n\n{convo}")
    except Exception as e:
        logger.error(f"fact extraction failed: {e}")
        return load_facts(memory_path)

    new = [
        line.strip(" -*\t")
        for line in said.splitlines()
        if line.strip() and "NONE" not in line.upper()
    ]
    # Belt to the prompt's braces: drop anything that is plainly about the bot.
    # The prompt asks; this enforces, because a small model will slip.
    new = [f for f in new if not any(w in f.lower() for w in _NOT_ABOUT_HIM)]
    facts = list(dict.fromkeys(load_facts(memory_path) + new))[-_MAX_FACTS:]
    try:
        pathlib.Path(memory_path).write_text(json.dumps({"facts": facts}, indent=2))
    except Exception as e:
        logger.error(f"memory write failed: {e}")
    return facts
