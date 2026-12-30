#!/usr/bin/env python3
"""The published results in benchmarks/ (maintainers and CI). Standard library only.

  tools/benchmarks.py check        every file is valid and the table in README.md is up to date
  tools/benchmarks.py table        write the table
  tools/benchmarks.py add FILE     add a result and update the table; FILE is a result file or the saved text of an
                                   issue ("-" reads it from standard input: gh issue view N --json body -q .body | ...)
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cli"))
from localai_cli import official  # noqa: E402


def check() -> list[str]:
    bad = []
    for f in sorted((official.FOLDER / "results").iterdir()):
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError) as exc:
            bad.append(f"{f.name}: {exc}")
            continue
        bad += [f"{f.name}: {x}" for x in official.problems(r)]
        if isinstance(r, dict) and f.name != f"{r.get('id')}.json":
            bad.append(f"{f.name}: must be named after its id")
    if not bad and not official.write_table(check=True):
        bad.append("benchmarks/README.md: the table is out of date, run tools/benchmarks.py table")
    return bad


def read(text: str) -> dict:
    """A result file, or the one inside the text of an issue."""
    m = re.search(r"```json\s*\n(.*?)\n```", text.replace("\r", ""), re.S)
    return json.loads(m[1] if m else text)


def main(argv: list[str]) -> None:
    if argv == ["check"]:
        if bad := check():
            sys.exit("\n".join(bad))
        print("benchmarks/: ok")
    elif argv == ["table"]:
        official.write_table()
    elif len(argv) == 2 and argv[0] == "add":
        try:
            print(official.add(read(sys.stdin.read() if argv[1] == "-" else Path(argv[1]).read_text())))
        except (OSError, ValueError) as exc:
            sys.exit(f"error: {exc}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
