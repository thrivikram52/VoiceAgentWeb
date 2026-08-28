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
    "From this chat with a 7-year-old, list up to 3 short durable facts about HIM "
    "worth remembering next time (interests, people, things he is working on). "
    "One per line, no bullets, no preamble. If there is nothing worth keeping, reply NONE."
)
_MAX_FACTS = 20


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
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history)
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
    facts = list(dict.fromkeys(load_facts(memory_path) + new))[-_MAX_FACTS:]
    try:
        pathlib.Path(memory_path).write_text(json.dumps({"facts": facts}, indent=2))
    except Exception as e:
        logger.error(f"memory write failed: {e}")
    return facts
