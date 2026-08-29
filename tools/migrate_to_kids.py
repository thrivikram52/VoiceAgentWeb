"""Move the single-child state into kids/<slug>/. Run once.

Everything Thrinetra has said is preserved exactly — files are moved, never
regenerated. Registration goes through kids.add() rather than writing kids.json
by hand, so the migration and the parent's form cannot disagree about what a
registered child looks like.

    .venv/bin/python tools/migrate_to_kids.py "Thrinetra" 2019-04 boy
"""

import pathlib
import shutil
import sys

from server import kids

LEGACY = ("memory.json", "topic.json", "dimensions.json",
          "curiosity.json", "stories.json", "playtime.json")


def main(name: str, born: str, gender: str) -> int:
    if kids.load():
        print("kids.json already exists — nothing to migrate")
        return 1

    kid = kids.add(name=name, born=born, gender=gender)
    print(f"registered {kid.name} → {kid.dir}")

    for filename in LEGACY:
        old = pathlib.Path(filename)
        if old.exists():
            shutil.move(str(old), str(kid.path(filename)))
            print(f"  moved {filename}")

    old_transcripts = pathlib.Path("transcripts")
    if old_transcripts.is_dir():
        for line in sorted(old_transcripts.glob("*.jsonl")):
            shutil.move(str(line), str(pathlib.Path(kid.transcripts) / line.name))
            print(f"  moved transcripts/{line.name}")
        if not any(old_transcripts.iterdir()):
            old_transcripts.rmdir()

    print(f"\nHis link:  /?k={kid.token}")
    print("Put that on his phone. The old one no longer opens the app.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    raise SystemExit(main(sys.argv[1], sys.argv[2], sys.argv[3]))
