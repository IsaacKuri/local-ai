"""Versions of ik-local-ai-cli itself: list, update and roll back.

Releases are git tags `v<version>` on the CLI's repository, with SemVer
pre-releases for the channels: `0.2.0-beta.3` (beta) < `0.2.0-rc.1` (rc) <
`0.2.0` (stable). Release notes come from CHANGELOG.md at the tag, so listing
and switching work from the clone alone (`git fetch --tags`), with no API calls.

Switching checks out the tag (a detached HEAD, which is what an install is),
reinstalls the Python requirements when they changed, checks that the new code
imports, and goes back to the previous version if anything fails. A clone on a
branch is a development checkout and is never switched (use git there).
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass

from . import activity
from .config import CLI_DIR, DATA_DIR, REPO_ROOT, write_atomic
from .platforms import HOST

CHANNELS = ("stable", "rc", "beta")          # each channel also offers the more stable ones
STAGE_RANK = {"beta": 0, "rc": 1, "stable": 2}
VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-(beta|rc)\.(\d+))?$")
HEADING_RE = re.compile(r"^## \[(?P<v>[^\]]+)\](?:\s*-\s*(?P<date>\S+))?", re.M)
NO_GIT = "git is not installed; versions of this app come through it"
STATE_FILE = DATA_DIR / "cli-state.json"
INIT_FILE = CLI_DIR / "localai_cli" / "__init__.py"


@dataclass(frozen=True)
class Version:
    major: int
    minor: int
    patch: int
    stage: str = "stable"          # beta | rc | stable
    n: int = 0

    @classmethod
    def parse(cls, s: str) -> "Version | None":
        m = VERSION_RE.match(s.strip())
        if not m:
            return None
        return cls(int(m[1]), int(m[2]), int(m[3]), m[4] or "stable", int(m[5] or 0))

    @property
    def key(self) -> tuple:
        return (self.major, self.minor, self.patch, STAGE_RANK[self.stage], self.n)

    def __lt__(self, other: "Version") -> bool:
        return self.key < other.key

    def __str__(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        return base if self.stage == "stable" else f"{base}-{self.stage}.{self.n}"

    @property
    def tag(self) -> str:
        return f"v{self}"

    def in_channel(self, channel: str) -> bool:
        return STAGE_RANK[self.stage] >= STAGE_RANK.get(channel, 0)


@dataclass
class Release:
    version: Version
    date: str = ""


def _git(*args: str, timeout: float = 30) -> subprocess.CompletedProcess:
    cmd = ["git", "-C", str(REPO_ROOT), *args]
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        return subprocess.CompletedProcess(cmd, 127, "", NO_GIT)


def code_version() -> str:
    """The version of the code on disk (it changes under a running process after a switch)."""
    m = re.search(r'__version__\s*=\s*"([^"]+)"', INIT_FILE.read_text())
    return m.group(1) if m else "unknown"


# ------------------------------------------------------------------ state --
def load_state() -> dict:
    try:
        return json.loads(HOST.read_text(STATE_FILE))
    except (OSError, ValueError):
        return {}


def save_state(**kw) -> None:
    st = {**load_state(), **kw}
    write_atomic(STATE_FILE, json.dumps(st, indent=2) + "\n")


def channel() -> str:
    """Saved channel, else the channel of the running version (a beta install follows betas)."""
    ch = load_state().get("channel")
    if ch in CHANNELS:
        return ch
    v = Version.parse(code_version())
    return v.stage if v else "stable"


# --------------------------------------------------------------- releases --
def fetch() -> str | None:
    """Get new tags from origin. Returns an error message or None."""
    try:
        r = _git("fetch", "--quiet", "--tags", "--force", "origin", timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"git fetch failed: {exc}"
    return f"git fetch failed: {r.stderr.strip()[:300]}" if r.returncode else None


def releases(chan: str | None = None) -> list[Release]:
    """Release tags, newest first; only those in `chan` when given."""
    r = _git("for-each-ref", "--sort=-creatordate", "--format=%(refname:short) %(creatordate:short)", "refs/tags/v*")
    out = []
    for line in r.stdout.splitlines():
        tag, _, date = line.partition(" ")
        v = Version.parse(tag)
        if v and (chan is None or v.in_channel(chan)):
            out.append(Release(v, date))
    return sorted(out, key=lambda rel: rel.version.key, reverse=True)


def changelog_sections(text: str) -> list[tuple[str, str, str]]:
    """[(version, date, body)] from a Keep-a-Changelog file, in file order."""
    heads = list(HEADING_RE.finditer(text))
    out = []
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        out.append((h["v"], h["date"] or "", text[h.end():end].strip()))
    return out


def notes(current: str, target: Version) -> tuple[str, str]:
    """('upgrade'|'rollback'|'reinstall', text): what you gain, or what you lose, by switching."""
    cur = Version.parse(current)
    newer = target if cur is None or cur < target else cur
    r = _git("show", f"{newer.tag}:CHANGELOG.md")
    text = r.stdout if r.returncode == 0 else (REPO_ROOT / "CHANGELOG.md").read_text() if \
        (REPO_ROOT / "CHANGELOG.md").exists() else ""
    if cur is not None and target.key == cur.key:
        kind, lo, hi = "reinstall", None, target
    elif cur is None or cur < target:
        kind, lo, hi = "upgrade", cur, target
    else:
        kind, lo, hi = "rollback", target, cur
    parts = []
    for ver, date, body in changelog_sections(text):
        v = Version.parse(ver)
        if v is None:
            continue
        if kind == "reinstall":
            keep = v.key == target.key
        else:
            keep = (lo is None or lo < v) and not (hi < v)
        if keep:
            parts.append(f"{ver}  ({date})\n{body}" if date else f"{ver}\n{body}")
    return kind, "\n\n".join(parts) or "(no changelog entries between these versions)"


# -------------------------------------------------------------- switching --
def can_switch(force: bool = False) -> str | None:
    """Why this clone can't be switched, or None."""
    r = _git("rev-parse", "--git-dir")
    if r.returncode == 127:
        return NO_GIT
    if r.returncode:
        return f"{REPO_ROOT} is not a git clone: reinstall from a clone to get updates"
    branch = _git("symbolic-ref", "--quiet", "--short", "HEAD").stdout.strip()
    if branch and not force:
        return (f"this is a development clone on branch '{branch}': switch versions with git "
                f"(git checkout v<version>), or pass --force-detach to detach it")
    dirty = _git("status", "--porcelain", "--untracked-files=no").stdout.strip()
    if dirty:
        return "tracked files are modified here (git status): commit, stash or discard them first"
    return None


def _pip_install(log) -> bool:
    py = CLI_DIR / ".venv" / HOST.venv_bin / f"python{HOST.exe}"
    if not py.exists():
        log(f"{py} missing: run {HOST.installer}")
        return False
    lock = CLI_DIR / "requirements.lock"
    what = ["--require-hashes", "--only-binary", ":all:", "-r", str(lock)] if lock.exists() \
        else ["-r", str(CLI_DIR / "requirements.txt")]          # a rollback to a version without lock file
    return subprocess.run([str(py), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *what]).returncode == 0


def _requirements(ref: str) -> list[str]:
    return [_git("rev-parse", "--verify", "--quiet", f"{ref}:cli/{f}").stdout.strip()
            for f in ("requirements.txt", "requirements.lock")]


def _imports_ok() -> bool:
    py = CLI_DIR / ".venv" / HOST.venv_bin / f"python{HOST.exe}"
    r = subprocess.run([str(py if py.exists() else sys.executable), "-c", "import localai_cli.app, localai_cli.headless"],
                       cwd=str(CLI_DIR), capture_output=True, text=True)
    return r.returncode == 0


def switch(target: Version, force: bool = False, log=print) -> str | None:
    """Check out `target`; returns an error or None. Restores the old version on failure.
    Every attempt goes to the activity log."""
    before = code_version()
    err = _switch(target, force, log)
    activity.record("switch", f"ik-local-ai-cli {before} -> {target}", engine="cli",
                    result="failed" if err else "ok", detail=err or "", source="cli")
    return err


def _switch(target: Version, force: bool, log) -> str | None:
    if err := can_switch(force):
        return err
    if _git("rev-parse", "--verify", "--quiet", f"refs/tags/{target.tag}").returncode:
        return f"no release {target.tag} here (fetch first, or check the version)"
    before_ref = _git("rev-parse", "HEAD").stdout.strip()
    before_ver = code_version()
    req_before = _requirements(before_ref)
    old = {k: load_state().get(k, "") for k in ("previous", "previous_ref")}
    if str(target) != before_ver:           # first, so --rollback works even if this process is killed
        save_state(previous=before_ver, previous_ref=before_ref)
    installed = False

    def back() -> None:
        _git("checkout", "--quiet", "--detach", before_ref)
        if installed:
            _pip_install(log)
        save_state(**old)
    try:
        r = _git("checkout", "--quiet", "--detach", target.tag)
        if r.returncode:
            save_state(**old)
            return f"git checkout {target.tag} failed: {r.stderr.strip()[:300]}"
        ok = _requirements("HEAD") == req_before and _imports_ok()
        if not ok:                          # new requirements, or packages an interrupted update left half done
            log("Installing the Python requirements")
            installed = True
            ok = _pip_install(log) and _imports_ok()
    except BaseException:                   # Ctrl+C too
        log(f"interrupted: going back to {before_ver}")
        back()
        raise
    if not ok:
        log(f"{target} did not install cleanly: going back to {before_ver}")
        back()
        return f"switching to {target} failed; still on {before_ver}"
    save_state(version=str(target))
    return None


def previous() -> Version | None:
    return Version.parse(load_state().get("previous", ""))


# -------------------------------------------------------------- command line --
def run_cli(action: str, version: str | None, chan: str | None, yes: bool, force: bool) -> int:
    """--versions / --update [V] / --rollback [V]. Returns an exit code."""
    if chan:
        save_state(channel=chan)
    chan = chan or channel()
    cur = code_version()
    if err := fetch():
        print(f"warning: {err} (showing the releases already known here)", file=sys.stderr)
    rels = releases()
    shown = [r for r in rels if r.version.in_channel(chan)]
    if action == "versions":
        print(f"ik-local-ai-cli {cur} · channel {chan} (stable < rc < beta: each shows the more stable ones too)")
        for r in shown:
            mark = "*" if str(r.version) == cur else " "
            print(f"{mark} {str(r.version):<18} {r.version.stage:<7} {r.date}")
        if not shown:
            print("  no releases in this channel yet")
        return 0
    if version:
        target = Version.parse(version)
        if target is None:
            print(f"not a version: {version} (e.g. 0.2.0, 0.2.0-rc.1, 0.2.0-beta.3)", file=sys.stderr)
            return 2
    elif action == "rollback":
        target = previous()
        if target is None:
            print("no previous version recorded: give one (--rollback 0.1.0-beta.1, see --versions)", file=sys.stderr)
            return 2
    else:
        target = shown[0].version if shown else None
        if target is None:
            print(f"no releases in the {chan} channel", file=sys.stderr)
            return 1
    if err := can_switch(force):
        print(f"error: {err}", file=sys.stderr)
        return 1
    kind, text = notes(cur, target)
    if kind == "reinstall" and not version:
        print(f"ik-local-ai-cli {cur} is the newest {chan} release")
        return 0
    print(f"\n{kind.title()}: {cur} -> {target}\n")
    print(("Changes you would LOSE:\n\n" if kind == "rollback" else "Changes:\n\n") + text + "\n")
    if not yes:
        if not sys.stdin.isatty():
            print("not a terminal: pass --yes to accept", file=sys.stderr)
            return 2
        if input(f"Accept and switch to {target}? [y/N] ").strip().lower() not in ("y", "yes"):
            print("cancelled")
            return 1
    if err := switch(target, force=force):
        print(f"error: {err}", file=sys.stderr)
        return 1
    print(f"Now on ik-local-ai-cli {target}. Restart the UI or the service to use it"
          + (f" ({HOST.service.format('restart')}, if installed)" if HOST.service else "") + ". Roll back with --rollback.")
    return 0
