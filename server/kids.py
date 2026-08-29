"""Who is talking, and where their things are kept.

THE TOKEN IS THE IDENTITY

A child never picks a profile, never logs in, never sees a name. He taps the icon
on his phone and the URL he arrived on says who he is. The alternative — a "who
are you?" screen — is a 7-year-old picking his brother's face, and it would be
the first thing in this whole app he had to read.

ONE DIRECTORY EACH

    kids/thrinetra/  memory · topic · dimensions · curiosity · stories · playtime
                     transcripts/

Isolation is then a filesystem fact rather than a query filter. There is no
`WHERE kid_id =` for a future change to forget, and one child cannot see
another's memory because the path does not exist.

Shared and never copied: the prompts, the hundred questions, the eighteen
stories, the models. Content is content; only what has happened to THIS child is
per-child.
"""

import dataclasses
import datetime
import json
import logging
import pathlib
import re
import secrets

logger = logging.getLogger(__name__)

REGISTRY = pathlib.Path("kids.json")
ROOT = pathlib.Path("kids")

#: The state files each child gets. Listed here so a new one cannot be added in
#: some other module and quietly land in the repo root, shared by everybody.
FILES = ("memory.json", "topic.json", "dimensions.json",
         "curiosity.json", "stories.json", "playtime.json")

#: Gender is collected at registration; the pronouns ChuChu speaks with are
#: derived from it. Both are stored, because the derivation is only a default —
#: a parent can override the pronouns without the gender being wrong.
GENDERS = {
    "boy":   ("he", "him", "his"),
    "girl":  ("she", "her", "her"),
    "other": ("they", "them", "their"),
}


@dataclasses.dataclass(frozen=True)
class Kid:
    slug: str
    name: str
    born: str          # "YYYY-MM" — see age, below
    gender: str        # boy | girl | other
    they: str          # derived from gender, overridable
    them: str
    their: str
    token: str

    @property
    def age(self) -> int:
        """Derived, never stored.

        Age has an expiry date and a stored one silently rots: a child registered
        at five is still on the five-year-old content tier at eight, and nothing
        in the system would ever say so.
        """
        try:
            year, month = (int(x) for x in self.born.split("-"))
        except (ValueError, AttributeError):
            return 7
        today = datetime.date.today()
        return max(2, today.year - year - ((today.month, 1) < (month, 1)))

    @property
    def dir(self) -> pathlib.Path:
        return ROOT / self.slug

    def path(self, filename: str) -> pathlib.Path:
        """Where one of this child's state files lives."""
        return self.dir / filename

    @property
    def transcripts(self) -> str:
        return str(self.dir / "transcripts")

    def vars(self) -> dict:
        """What the prompts need. Every prompt says {child}, never a name."""
        return {"child": self.name, "age": self.age,
                "they": self.they, "them": self.them, "their": self.their}


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "child"


def load() -> list[Kid]:
    try:
        raw = json.loads(REGISTRY.read_text()).get("kids", [])
    except FileNotFoundError:
        return []
    except Exception as e:
        logger.error(f"kids.json unreadable: {e}")
        return []
    kids = []
    for entry in raw:
        try:
            kids.append(Kid(**entry))
        except TypeError as e:
            logger.error(f"skipping malformed kid entry: {e}")
    return kids


def by_token(token: str) -> Kid | None:
    """Which child arrived on this link. Constant-time compare, because this is
    the only thing standing between one child and another's conversations."""
    if not token:
        return None
    for kid in load():
        if secrets.compare_digest(kid.token, token):
            return kid
    return None


def by_slug(slug: str) -> Kid | None:
    return next((k for k in load() if k.slug == slug), None)


def _save(kids: list[Kid]) -> None:
    REGISTRY.write_text(json.dumps(
        {"kids": [dataclasses.asdict(k) for k in kids]}, indent=2
    ) + "\n")


def add(name: str, born: str, gender: str = "other",
        loves: list[str] | None = None) -> Kid:
    """Register a child: mint a token, make their directory, seed what we know.

    Called from the parent's setup form, and by the migration. One code path, so
    a hand-written kids.json cannot disagree with what the form produces.
    """
    name = " ".join(name.split())[:40]
    if not name:
        raise ValueError("a child needs a name")
    if not re.fullmatch(r"\d{4}-\d{2}", born or ""):
        raise ValueError("born must look like 2019-04")

    kids = load()
    slug = _slugify(name)
    if any(k.slug == slug for k in kids):
        raise ValueError(f"{name} is already here")

    gender = gender if gender in GENDERS else "other"
    they, them, their = GENDERS[gender]
    kid = Kid(slug=slug, name=name, born=born, gender=gender, they=they,
              them=them, their=their, token=secrets.token_hex(12))

    (kid.dir / "transcripts").mkdir(parents=True, exist_ok=True)
    # Seeded, so ChuChu knows them a little on the very first hello rather than
    # on the fifth. The parent knows these; the model would take a week.
    if loves:
        facts = [f"{name} loves {thing.strip()}." for thing in loves if thing.strip()]
        kid.path("memory.json").write_text(
            json.dumps({"facts": facts[:6]}, indent=2) + "\n"
        )

    _save(kids + [kid])
    logger.info(f"registered {name} ({slug}), age {kid.age}")
    return kid


def remove(slug: str) -> bool:
    """Take a child off the registry. Their directory is left alone on purpose —
    deleting a child's conversations should be a deliberate act with a shell, not
    something a mis-tap on a phone can do."""
    kids = load()
    remaining = [k for k in kids if k.slug != slug]
    if len(remaining) == len(kids):
        return False
    _save(remaining)
    logger.info(f"removed {slug} from the registry; {ROOT / slug} left in place")
    return True
