"""Every prompt in CURIO, loaded from `prompts/` as plain text.

WHY THEY LIVE IN A FOLDER AND NOT IN THE CODE

A prompt is not code. It is the script a character speaks from, and the people
who most need to change it — anybody deciding how ChuChu should talk to a
7-year-old — should not have to open a Python file, find a string spread over
fourteen lines of implicit concatenation, and get the escaping right.

They are also the part of this project that gets edited most and reasoned about
hardest. As Python string literals a one-word change produced a diff full of
re-wrapped lines; as `.md` files a one-word change is a one-word diff, which is
what makes a prompt's history readable a year later.

USAGE

    from server import prompts

    prompts.get("story/invent", value="sharing", cast="crow and a squirrel")

`get()` reads the file, caches it, and applies `.format(**kwargs)`. A missing
file or an unfilled placeholder raises immediately and loudly at the call site,
which is the correct moment: a prompt that silently loses its instructions
produces confidently wrong output that nobody notices for a week.

Braces in prompt text must be doubled — `{{like this}}` — because the whole file
goes through `.format()`. The JSON examples in the review prompts are the only
places this comes up.
"""

import logging
import pathlib

logger = logging.getLogger(__name__)

#: Beside `docs/` and `transcripts/`, not buried in the package — this is content,
#: and it belongs where the other content a human edits lives.
ROOT = pathlib.Path(__file__).resolve().parent.parent / "prompts"

_cache: dict[str, str] = {}


def raw(name: str) -> str:
    """The prompt text, unformatted. Cached after the first read."""
    if name not in _cache:
        path = ROOT / f"{name}.md"
        try:
            _cache[name] = path.read_text().strip()
        except FileNotFoundError:
            raise FileNotFoundError(
                f"prompt {name!r} is missing — expected {path}"
            ) from None
    return _cache[name]


def get(name: str, **values) -> str:
    """The prompt with its placeholders filled in.

    Raises rather than returning a half-filled prompt. A model handed a prompt
    with `{value}` still in it does not fail — it answers, plausibly and wrongly,
    which is the expensive kind of broken.
    """
    text = raw(name)
    if "{" not in text:
        return text
    try:
        return text.format(**values)
    except KeyError as e:
        raise KeyError(f"prompt {name!r} wants {e} and was not given it") from None


def reload() -> None:
    """Drop the cache so edits land without a restart. Called by /api/reload."""
    _cache.clear()


def every() -> list[str]:
    """Every prompt on disk, for the test that keeps this folder honest."""
    return sorted(
        str(p.relative_to(ROOT))[:-3]
        for p in ROOT.rglob("*.md")
    )
