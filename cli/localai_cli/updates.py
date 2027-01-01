"""Engine versions: GitHub releases, changelogs, install state, upgrade/rollback.

Engines with `[build] isolated = true` get every version in its own folder, tested
before it becomes active, and keep the previous build for an instant rollback
(builds.py). The others are installed in place: upgrading or rolling back runs the
helper's install in the engine's folder. The state file remembers the previous
release; a failed install never changes which one that is.

State: ~/.local/share/ik-local-ai/engines/<id>/state.json
"""
from __future__ import annotations

import contextlib
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import CACHE_DIR, DATA_DIR, Context, Engine, write_atomic
from .jobs import Job
from .platforms import HOST

CACHE_TTL = 3600          # GitHub allows 60 unauthenticated requests/hour; cache an hour
PER_PAGE = 40
DESCRIBE_RE = re.compile(r"^(?P<tag>.+?)-(?P<ahead>\d+)-g(?P<sha>[0-9a-f]{6,})$")


@dataclass
class Release:
    tag: str
    name: str
    date: str
    prerelease: bool
    body: str
    url: str


@dataclass
class EngineState:
    ref: str = ""                 # what was asked for (tag / branch)
    version: str = ""             # git describe after the build
    previous: str = ""            # version before the last install (rollback target on failure)
    gpu_vendor: str = ""
    gpu_arch: str = ""
    installed_at: float = 0.0
    status: str = ""              # ok | failed (in place only: the active install may be broken) | ""
    failed_ref: str = ""          # the last install that failed, while the active build stayed as it was
    failed_at: float = 0.0
    failed_why: str = ""
    previous_state: dict = field(default_factory=dict)   # state of the kept previous build (builds.py)


def state_file(eng: Engine) -> Path:
    return DATA_DIR / "engines" / eng.id / "state.json"


def load_state(eng: Engine) -> EngineState:
    try:
        data = json.loads(HOST.read_text(state_file(eng)))
        return EngineState(**{k: v for k, v in data.items() if k in EngineState.__dataclass_fields__})
    except (OSError, ValueError, TypeError):
        return EngineState()


def save_state(eng: Engine, st: EngineState) -> None:
    write_atomic(state_file(eng), json.dumps(asdict(st), indent=2) + "\n")


def installed_version(ctx: Context, eng: Engine) -> str | None:
    """git describe of the engine build, or None when not installed."""
    if eng.scaffold:
        return None
    try:
        r = eng.run(["version"], ctx.env_for(eng), timeout=15)
    except Exception:
        return None
    v = r.stdout.strip()
    return v if r.returncode == 0 and v else None


def base_tag(version: str | None) -> tuple[str, int]:
    """'v0.14.1-6-g7673686' -> ('v0.14.1', 6 commits ahead); 'b13209' -> ('b13209', 0)."""
    if not version:
        return "", 0
    m = DESCRIBE_RE.match(version)
    return (m.group("tag"), int(m.group("ahead"))) if m else (version, 0)


def fetch_releases(eng: Engine, force: bool = False, vendor: str = "", installed: str | None = None) -> list[Release]:
    """Those to offer for a card of this vendor, newest first. Cached for an hour; raises RuntimeError on network/API errors.
    An installed one stays in the list even when it is broken: its place tells which ones are updates."""
    hidden = set(eng.broken.get(vendor, [])) - {base_tag(installed)[0]}
    return [r for r in _all_releases(eng, force) if r.tag not in hidden]


def _all_releases(eng: Engine, force: bool) -> list[Release]:
    if not eng.github:
        return []
    cache = CACHE_DIR / "releases" / f"{eng.id}.json"
    if not force and cache.is_file() and time.time() - cache.stat().st_mtime < CACHE_TTL:
        try:
            return [Release(**r) for r in json.loads(cache.read_text())]
        except (ValueError, TypeError):
            pass
    url = f"https://api.github.com/repos/{eng.github}/releases?per_page={PER_PAGE}"
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                               "User-Agent": "ik-local-ai-cli"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.load(r)
        if not isinstance(data, list):
            raise ValueError("not a list of releases")
    except urllib.error.HTTPError as exc:
        if exc.code == 403:
            raise RuntimeError("GitHub rate limit reached (60/hour without login); try again later") from exc
        raise RuntimeError(f"GitHub API: HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"cannot reach GitHub: {exc}") from exc
    except (ValueError, http.client.HTTPException) as exc:      # cut off, or a login page of the network
        raise RuntimeError(f"GitHub's answer can't be read: {type(exc).__name__}") from exc
    rels = [Release(tag=x["tag_name"], name=x.get("name") or x["tag_name"], date=(x.get("published_at") or "")[:10],
                    prerelease=bool(x.get("prerelease")), body=(x.get("body") or "").strip(), url=x.get("html_url", ""))
            for x in data if not x.get("draft")]
    if not eng.prereleases:
        rels = [r for r in rels if not r.prerelease]
    with contextlib.suppress(OSError):                  # no cache on a full disk
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps([asdict(r) for r in rels]))
    return rels


def position(rels: list[Release], version: str | None) -> int | None:
    """Index of the installed release in rels (0 = newest), None if unknown."""
    tag, _ = base_tag(version)
    return next((i for i, r in enumerate(rels) if r.tag == tag), None)


def _tag_key(tag: str) -> tuple[int, ...] | None:
    """Comparable numbers of a release tag: 'b13209' -> (13209,), 'v0.16.1' -> (0, 16, 1); None if no numbers."""
    nums = re.findall(r"\d+", tag)
    return tuple(int(n) for n in nums) if nums else None


def feed_relation(rels: list[Release], version: str | None) -> str:
    """Where an installed tag that the feed doesn't list stands: 'older' (behind every listed release; the
    feed only holds the newest PER_PAGE), 'newer' (ahead of all), or 'unknown' (a branch build)."""
    tag, _ = base_tag(version)
    k = _tag_key(tag)
    keys = [x for x in (_tag_key(r.tag) for r in rels) if x is not None]
    if not k or not keys or any(len(x) != len(k) for x in keys):
        return "unknown"
    if k < min(keys):
        return "older"
    if k > max(keys):
        return "newer"
    return "unknown"


def updates_available(rels: list[Release], version: str | None) -> list[Release]:
    pos = position(rels, version)
    if pos is None:
        return list(rels) if version and feed_relation(rels, version) == "older" else []
    tag, ahead = base_tag(version)
    newer = rels[:pos]
    # a build ahead of its tag (e.g. main) already contains that tag's changes
    return newer if not ahead else [r for r in newer if r.tag != tag]


def changelog(rels: list[Release], version: str | None, target: Release) -> tuple[str, list[Release]]:
    """('upgrade'|'rollback'|'reinstall'|'switch', releases whose notes apply).

    upgrade:  notes of every release newer than the installed one, up to target (what you gain)
    rollback: notes of every release newer than target, up to the installed one (what you lose)
    """
    cur = position(rels, version)
    t = rels.index(target)
    if cur is None:
        if version and feed_relation(rels, version) == "older":
            return "upgrade", rels[t:]           # everything listed from the target down is newer than ours
        return "switch", [target]
    if t < cur:
        return "upgrade", rels[t:cur]
    if t > cur:
        return "rollback", rels[cur:t]
    return "reinstall", [target]


def trim_notes(body: str, max_lines: int = 60) -> str:
    lines = [l.rstrip() for l in body.replace("\r", "").splitlines()]
    # llama.cpp notes end with a long asset/download table; drop it
    out = []
    for l in lines:
        if l.startswith(("<details", "**macOS", "**Linux", "**Windows", "| ")) and out:
            break
        out.append(l)
    if len(out) > max_lines:
        out = out[:max_lines] + [f"… ({len(lines) - max_lines} more lines on GitHub)"]
    return "\n".join(out).strip()


def install_in_place(ctx: Context, eng: Engine, ref: str, job: Job) -> str | None:
    before = installed_version(ctx, eng) or ""
    st = load_state(eng)
    from . import patches
    env = {**ctx.env_for(eng), **patches.env(ctx, eng)}
    job.log(f"Engine {eng.name}: {before or 'not installed'} -> {ref}  "
            f"(GPU {ctx.gpu.label if ctx.gpu else 'none'}; source {eng.src_dir(ctx.cfg)})")
    rc = job.run_cmd([str(eng.helper), "install", ref], env, cwd=eng.dir)
    after = installed_version(ctx, eng) or ""
    ok = rc == 0 and bool(after)
    if not ok:
        st.failed_ref, st.failed_at, st.failed_why = ref, time.time(), f"exit {rc}"
        st.status = "failed"
        save_state(eng, st)
        back = before if before and before != ref else st.previous
        hint = f" Roll back to {back} from Engine settings -> Versions." if back else ""
        return f"install of {ref} failed (exit {rc}).{hint}"
    st.failed_ref, st.failed_at, st.failed_why = "", 0.0, ""
    if before and before != after:       # a reinstall doesn't make the installed version the previous one
        st.previous = before
    st.ref = ref
    st.version = after
    st.gpu_vendor, st.gpu_arch = (ctx.gpu.vendor, ctx.gpu.arch) if ctx.gpu else ("", "")
    st.installed_at = time.time()
    st.status = "ok"
    save_state(eng, st)
    return None


def built_for_other_gpu(ctx: Context, eng: Engine) -> str | None:
    """Warn when the build was made for a different GPU than the selected one."""
    st = load_state(eng)
    if ctx.gpu and st.gpu_arch and (st.gpu_vendor, st.gpu_arch) != (ctx.gpu.vendor, ctx.gpu.arch):
        return f"built for {st.gpu_vendor}/{st.gpu_arch}, selected GPU is {ctx.gpu.vendor}/{ctx.gpu.arch}: reinstall to rebuild"
    return None


def forget(eng: Engine) -> None:
    state_file(eng).unlink(missing_ok=True)
    os.makedirs(state_file(eng).parent, exist_ok=True)
