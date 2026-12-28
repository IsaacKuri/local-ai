#!/usr/bin/env python3
"""Check that a pull request names the graphics card and driver it comes from (.github/workflows/pr-hardware.yml).

GitHub can require fields in issues, but not in pull requests. Reads the description from PR_BODY.
"""
import os
import re
import sys

FIELDS = ("Graphics card", "Driver version")   # as in .github/PULL_REQUEST_TEMPLATE.md
NO_ANSWER = {"", "-", "?", "n/a", "na", "none", "no", "unknown", "tbd", "todo", "x"}


def missing(body: str) -> list[str]:
    """The fields without a usable answer. A driver version needs a digit."""
    body = re.sub(r"<!--.*?(-->|\Z)", "", body.replace("\r", ""), flags=re.S)
    out = []
    for name in FIELDS:
        m = re.search(rf"^[ \t]*[-*]?[ \t]*\**{name}:?\**:?[ \t]*(.*)$", body, re.M | re.I)
        answer = m[1].strip(" \t`*_.") if m else ""
        if answer.lower() in NO_ANSWER or (name == "Driver version" and not re.search(r"\d", answer)):
            out.append(name)
    return out


if __name__ == "__main__":
    gaps = missing(os.environ.get("PR_BODY", ""))
    if gaps:
        sys.exit(f"::error::Missing in the description: {' and '.join(gaps)}. Edit the description and fill in the "
                 "Hardware section of the template (.github/PULL_REQUEST_TEMPLATE.md). The check then runs again.")
    print("Graphics card and driver version are given.")
