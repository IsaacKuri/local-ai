"""The documentation points at things that exist: files, headings, sources and commands."""
import os
import re
import subprocess
import sys

from conftest import REPO

DOCS = [REPO / f for f in subprocess.run(["git", "-C", REPO, "ls-files"], capture_output=True, text=True).stdout.split()
        if f.lower().endswith(".md")]
# The changelog tells what was true then.
CURRENT = [d for d in DOCS if d.name != "CHANGELOG.md"]


def prose(doc):
    return re.sub(r"^ *```.*?^ *```", "", doc.read_text(), flags=re.S | re.M)


def headings(doc):
    """The anchors GitHub makes from the headings."""
    names = [re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", h) for h in re.findall(r"^#+ (.*)$", prose(doc), re.M)]
    return {re.sub(r"[^\w\- ]", "", n.lower()).strip().replace(" ", "-") for n in names}


def test_links():
    bad = []
    for d in CURRENT:
        for link in re.findall(r"\]\(([^)\s]+)\)", prose(d)):
            path, _, anchor = link.partition("#")
            target = d.parent / path if path else d
            if not link.startswith("http") and (not target.exists() or anchor and anchor not in headings(target)):
                bad.append(f"{d.relative_to(REPO)}: {link}")
    assert not bad, "\n".join(bad)


def test_sources():
    known = headings(REPO / "REFERENCES.MD")
    bad = [f"{d.relative_to(REPO)}: {r}" for d in CURRENT for r in re.findall(r"\[ref:\s+([\w.-]+)\]", d.read_text()) if r not in known]
    assert not bad, "\n".join(bad)


def test_commands():
    """`ik-local-ai-cli <group> <command>` and `--option`, as --help knows them."""
    env = {**os.environ, "PYTHONPATH": str(REPO / "cli"), "COLUMNS": "200"}

    def usage(*args):
        return subprocess.run([sys.executable, "-m", "localai_cli", *args, "--help"], env=env, capture_output=True, text=True).stdout
    options = set(re.findall(r"--[a-z][a-z-]+", usage()))
    groups = {g: set(re.search(r"\{([a-z,-]+)\}", usage(g))[1].split(",")) for g in ("engine", "model", "profile", "bench", "tune", "provider", "settings")}
    bad = []
    for d in CURRENT:
        for word, sub in re.findall(r"ik-local-ai-cli +(--[a-z-]+|[a-z]+)(?: +([a-z][a-z-]+))?", d.read_text()):
            if word.startswith("--") and word not in options or word in groups and sub and sub not in groups[word]:
                bad.append(f"{d.relative_to(REPO)}: {word} {sub}")
    assert not bad, "\n".join(bad)
