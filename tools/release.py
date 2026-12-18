#!/usr/bin/env python3
"""Cut a release of ik-local-ai-cli (maintainers). Standard library only.

  tools/release.py prepare <version>   bump the version, date the changelog, commit, tag (no push)
  tools/release.py check <version>     the tag, __version__, CITATION.cff and CHANGELOG.md agree (CI)
  tools/release.py notes <version>     print that version's changelog section (CI release notes)

Versions: X.Y.Z (stable), X.Y.Z-rc.N (release candidate), X.Y.Z-beta.N (beta).
Pushing the tag (`git push origin main v<version>`) makes .github/workflows/release.yml
publish the GitHub release; beta and rc are marked as pre-releases.
"""
from __future__ import annotations

import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INIT = ROOT / "cli" / "localai_cli" / "__init__.py"
CFF = ROOT / "CITATION.cff"
CHANGELOG = ROOT / "CHANGELOG.md"
REPO_URL = "https://github.com/IsaacKuri/local-ai"
VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-(beta|rc)\.(\d+))?$")
RANK = {"beta": 0, "rc": 1, None: 2}


def key(v: str) -> tuple:
    m = VERSION_RE.match(v)
    return (int(m[1]), int(m[2]), int(m[3]), RANK[m[4]], int(m[5] or 0))


def git(*args: str, check: bool = True) -> str:
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def die(msg: str) -> None:
    sys.exit(f"error: {msg}")


def code_version() -> str:
    return re.search(r'__version__\s*=\s*"([^"]+)"', INIT.read_text()).group(1)


def cff_version() -> str:
    m = re.search(r"^version:\s*(\S+)", CFF.read_text(), re.M)
    return m.group(1) if m else ""


def section(text: str, version: str) -> str | None:
    m = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|^\[[^\]]+\]: |\Z)", text, re.M | re.S)
    return m.group(1).strip() if m else None


def cmd_notes(version: str) -> None:
    body = section(CHANGELOG.read_text(), version)
    if body is None:
        die(f"CHANGELOG.md has no section for {version}")
    print(body)


def cmd_check(version: str) -> None:
    problems = []
    if code_version() != version:
        problems.append(f"cli/localai_cli/__init__.py says {code_version()}")
    if cff_version() != version:
        problems.append(f"CITATION.cff says {cff_version()}")
    if not section(CHANGELOG.read_text(), version):
        problems.append("CHANGELOG.md has no (or an empty) section for it")
    if problems:
        die(f"release {version}: " + "; ".join(problems))
    print(f"release {version}: version files and changelog agree")


def catalog_note() -> str:
    """The shipped model catalogs and their dates, as a reminder to refresh them (docs/MODEL-SETUP.md)."""
    old = []
    for cat in sorted((ROOT / "engines").glob("*/catalog.json")):
        try:
            gen = json.loads(cat.read_text()).get("generated", "")
        except ValueError:
            gen = ""
        old.append(f"{cat.parent.name} (generated {gen or '?'})")
    return ("Model catalogs shipped: " + ", ".join(old) + ". Refresh them against the engine builds you release "
            "with: tools/update-catalogs.sh") if old else ""


def cmd_prepare(version: str) -> None:
    if git("symbolic-ref", "--quiet", "--short", "HEAD", check=False) != "main":
        die("release from the main branch")
    if note := catalog_note():
        print(note)
    if git("status", "--porcelain", "--untracked-files=no"):
        die("the working tree has uncommitted changes")
    tags = [t[1:] for t in git("tag", "-l", "v*").split() if VERSION_RE.match(t[1:])]
    if f"{version}" in tags:
        die(f"v{version} already exists")
    if tags and key(version) <= key(max(tags, key=key)):
        die(f"{version} is not newer than the latest release {max(tags, key=key)}")
    today = datetime.date.today().isoformat()
    text = CHANGELOG.read_text()
    if section(text, version) is None:
        unreleased = section(text, "Unreleased")
        if not unreleased:
            die("CHANGELOG.md: nothing under [Unreleased] to release")
        text = text.replace("## [Unreleased]\n", f"## [Unreleased]\n\n## [{version}] - {today}\n", 1)
    else:
        text = re.sub(rf"^## \[{re.escape(version)}\][^\n]*", f"## [{version}] - {today}", text, count=1, flags=re.M)
    # comparison links at the bottom
    text = re.sub(r"^\[Unreleased\]: .*$", f"[Unreleased]: {REPO_URL}/compare/v{version}...HEAD", text, count=1, flags=re.M)
    if f"[{version}]: " not in text:
        text = text.replace(f"[Unreleased]: {REPO_URL}/compare/v{version}...HEAD",
                            f"[Unreleased]: {REPO_URL}/compare/v{version}...HEAD\n"
                            f"[{version}]: {REPO_URL}/releases/tag/v{version}", 1)
    CHANGELOG.write_text(text)
    INIT.write_text(re.sub(r'__version__\s*=\s*"[^"]+"', f'__version__ = "{version}"', INIT.read_text(), count=1))
    cff = re.sub(r"^version:.*$", f"version: {version}", CFF.read_text(), count=1, flags=re.M)
    cff = re.sub(r"^date-released:.*$", f'date-released: "{today}"', cff, count=1, flags=re.M) \
        if "date-released:" in cff else cff.replace(f"version: {version}\n", f'version: {version}\ndate-released: "{today}"\n', 1)
    CFF.write_text(cff)
    cmd_check(version)
    git("add", str(CHANGELOG), str(INIT), str(CFF))
    if git("diff", "--cached", "--name-only"):
        git("commit", "-m", f"Release v{version}")
    git("tag", "-a", f"v{version}", "-m", f"ik-local-ai-cli {version}")
    stage = VERSION_RE.match(version)[4] or "stable"
    print(f"Tagged v{version} ({stage}). Review it, then publish with:\n  git push origin main v{version}")


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in ("prepare", "check", "notes"):
        sys.exit(__doc__)
    cmd, version = sys.argv[1], sys.argv[2].removeprefix("v")
    if not VERSION_RE.match(version):
        die(f"not a version: {version} (X.Y.Z, X.Y.Z-rc.N or X.Y.Z-beta.N)")
    {"prepare": cmd_prepare, "check": cmd_check, "notes": cmd_notes}[cmd](version)


if __name__ == "__main__":
    main()
