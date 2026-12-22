#!/usr/bin/env python3
"""Keeps the CLI's own dependencies current: Python, Python packages, GitHub Actions, gitleaks.
(Engines have their own versions and update from the UI.)

  tools/deps.py check [--json]    what is behind, held back or has a known vulnerability; changes nothing
  tools/deps.py check --security  only known vulnerabilities; prints nothing when there are none
  tools/deps.py update            write new lock files and pins (review with git diff, then ./tests/run.sh)
  tools/deps.py lock              rebuild the lock files after editing a requirements.txt

A release must be 7 days old before it is taken (--days N): bad and hijacked releases are usually
found within days. For a security fix use --days 0. The lock files hold every package with its version
and sha256, so an install gets exactly what was tested.

Sources: PyPI, osv.dev (vulnerabilities), endoflife.date (Python), GitHub releases.
docs/DEPENDENCIES.md describes the routine that runs this.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCKS = {  # lock file: the requirements it covers
    "cli/requirements.lock": ["cli/requirements.txt"],
    "tests/requirements.lock": ["cli/requirements.txt", "tests/requirements.txt"],
}
DAYS = 7
EOL_NOTICE_DAYS = 365


def fetch(url: str, body: object = None) -> dict | list:
    req = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json", "User-Agent": "ik-local-ai-deps"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 + 3 * attempt)
    raise AssertionError


def github(path: str) -> dict:
    if shutil.which("gh"):                        # logged in: no 60-requests-an-hour limit
        r = subprocess.run(["gh", "api", path], capture_output=True, text=True)
        if r.returncode == 0:
            return json.loads(r.stdout)
    return fetch(f"https://api.github.com/{path}")


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def vkey(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v.split("+")[0])[:4])


def old_enough(iso: str, days: int) -> bool:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")) <= datetime.now(timezone.utc) - timedelta(days=days)


# ---------------------------------------------------------------- packages --
def read_lock(name: str) -> dict[str, str]:
    p = ROOT / name
    return dict(re.findall(r"^([A-Za-z0-9._-]+)==([^\s\\]+)", p.read_text(), re.M)) if p.exists() else {}


def pip_python() -> str:
    dev = ROOT / ".venv-dev/bin/python"
    return os.environ.get("PYTHON") or (str(dev) if dev.exists() else sys.executable)


def resolve(reqs: list[str], days: int, pins: dict[str, str]) -> dict[str, str]:
    """What pip would install today for these requirements, from releases at least `days` old."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as c:
        c.write("".join(f"{n}=={v}\n" for n, v in pins.items()))
        c.flush()
        cmd = [pip_python(), "-m", "pip", "install", "--dry-run", "--ignore-installed", "--quiet", "--no-input",
               "--disable-pip-version-check", "--only-binary", ":all:", "--report", "-", "-c", c.name]
        cmd += ["--uploaded-prior-to", f"P{days}D"] if days else []
        for r in reqs:
            cmd += ["-r", str(ROOT / r)]
        r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"pip could not resolve {', '.join(reqs)}:\n{r.stderr.strip()[-1500:]}")
    got = {norm(x["metadata"]["name"]): x["metadata"]["version"] for x in json.loads(r.stdout)["install"]}
    return dict(sorted(got.items()))


def resolve_all(days: int) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for lock, reqs in LOCKS.items():
        out[lock] = resolve(reqs, days, out.get("cli/requirements.lock", {}))
    return out


def downgrades(new: dict[str, dict[str, str]]) -> list[str]:
    """A young release taken early for security must not be undone by the waiting period."""
    return [f"{n} {read_lock(lock)[n]} -> {v}" for lock, pk in new.items() for n, v in pk.items()
            if n in read_lock(lock) and vkey(v) < vkey(read_lock(lock)[n])]


def write_locks(new: dict[str, dict[str, str]]) -> None:
    hashes: dict[tuple[str, str], list[str]] = {}
    for lock, pk in new.items():
        lines = [f"# Written by tools/deps.py from {' and '.join(LOCKS[lock])}; don't edit.",
                 "# Install with: pip install --require-hashes --only-binary :all: -r " + lock]
        for n, v in pk.items():
            if (n, v) not in hashes:
                files = fetch(f"https://pypi.org/pypi/{n}/{v}/json")["urls"]
                hashes[n, v] = sorted(f["digests"]["sha256"] for f in files if f["packagetype"] == "bdist_wheel")
            lines.append(f"{n}=={v} \\\n" + " \\\n".join(f"    --hash=sha256:{h}" for h in hashes[n, v]))
        (ROOT / lock).write_text("\n".join(lines) + "\n")


def vulnerabilities(packages: dict[str, str]) -> list[dict]:
    names = sorted(packages)
    res = fetch("https://api.osv.dev/v1/querybatch", {"queries": [
        {"package": {"name": n, "ecosystem": "PyPI"}, "version": packages[n]} for n in names]})["results"]
    out = []
    for n, r in zip(names, res, strict=True):
        for v in r.get("vulns") or []:
            d = fetch(f"https://api.osv.dev/v1/vulns/{v['id']}")
            if d.get("withdrawn"):
                continue
            fixed = sorted({e["fixed"] for a in d.get("affected", []) if norm(a["package"]["name"]) == n
                            for rg in a.get("ranges", []) if rg["type"] == "ECOSYSTEM" for e in rg["events"] if "fixed" in e}, key=vkey)
            out.append({"package": n, "version": packages[n], "id": v["id"], "fixed_in": fixed,
                        "summary": d.get("summary") or (d.get("details") or "")[:160], "url": f"https://osv.dev/{v['id']}"})
    return out


# ------------------------------------------------------- actions, gitleaks --
def workflows() -> list[Path]:
    return sorted((ROOT / ".github/workflows").glob("*.yml"))


ACTION = re.compile(r"uses: ([\w.-]+/[\w.-]+)@([0-9a-f]{40}) # (v[\w.]+)")


def latest_release(repo: str, days: int) -> str | None:
    """Newest full release that is old enough."""
    rel = [r for r in github(f"repos/{repo}/releases?per_page=30") if not r["prerelease"] and not r["draft"]
           and re.fullmatch(r"v?\d+(\.\d+)*", r["tag_name"]) and old_enough(r["published_at"], days)]
    return max((r["tag_name"] for r in rel), key=vkey, default=None)


def pinned() -> dict[str, str]:
    out = {m[1]: m[3] for f in workflows() for m in ACTION.finditer(f.read_text())}
    out["gitleaks/gitleaks"] = re.search(r"gitleaks/gitleaks\n\s+rev: (\S+)", (ROOT / ".pre-commit-config.yaml").read_text())[1]
    return out


def move_pin(repo: str, tag: str) -> None:
    if repo == "gitleaks/gitleaks":
        p = ROOT / ".pre-commit-config.yaml"
        p.write_text(re.sub(r"(gitleaks/gitleaks\n\s+rev: )\S+", rf"\g<1>{tag}", p.read_text()))
        p = ROOT / ".github/workflows/gitleaks.yml"
        p.write_text(re.sub(r'(GITLEAKS_VERSION: ")[^"]+', rf"\g<1>{tag.lstrip('v')}", p.read_text()))
        return
    sha = github(f"repos/{repo}/commits/{tag}")["sha"]        # a tag can be moved later, a commit can't
    for p in workflows():
        p.write_text(ACTION.sub(lambda m: f"uses: {repo}@{sha} # {tag}" if m[1] == repo else m[0], p.read_text()))


# ------------------------------------------------------------------ python --
def python_state() -> dict:
    want = (ROOT / ".python-version").read_text().strip()
    cycles = {c["cycle"]: c for c in fetch("https://endoflife.date/api/python.json")}
    cur, notes = cycles.get(want, {}), []
    eol = str(cur.get("eol", ""))
    if eol and date.fromisoformat(eol) < date.today() + timedelta(days=EOL_NOTICE_DAYS):
        notes.append(f"Python {want} gets no security fixes after {eol}: move .python-version on")
    pkg = ""
    if shutil.which("apt-cache"):
        pol = subprocess.run(["apt-cache", "policy", f"python{want}"], capture_output=True, text=True,
                             env={**os.environ, "LC_ALL": "C"}).stdout
        m = re.search(r"Installed: (\S+)\s+Candidate: (\S+)", pol)
        if m:
            pkg = m[1]
            if m[1] != m[2] and m[1] != "(none)":
                notes.append(f"a newer python{want} package is ready ({m[1]} -> {m[2]}): sudo apt update && sudo apt upgrade")
    newest = max((c for c in cycles), key=vkey)
    return {"tracked": want, "package": pkg, "upstream": cur.get("latest", ""), "security_fixes_until": eol,
            "newest_series": newest, "notes": notes}


# ---------------------------------------------------------------- commands --
def check(days: int) -> dict:
    locked = read_lock("tests/requirements.lock")
    new = resolve_all(days)
    want = {n: v for pk in new.values() for n, v in pk.items()}
    updates = [{"what": n, "from": locked.get(n, "-"), "to": v} for n, v in sorted(want.items())
               if vkey(v) > vkey(locked.get(n, "0"))]
    held = []
    for n, v in sorted(want.items()):
        info = fetch(f"https://pypi.org/pypi/{n}/json")
        latest, files = info["info"]["version"], info["urls"]
        if vkey(latest) > vkey(v) and files and old_enough(files[0]["upload_time_iso_8601"], days):
            held.append({"what": n, "at": v, "latest": latest})
    for repo, tag in sorted(pinned().items()):
        latest = latest_release(repo, days)
        if latest and vkey(latest) > vkey(tag):
            updates.append({"what": repo, "from": tag, "to": latest})
    return {"vulnerabilities": vulnerabilities(locked), "updates": updates, "held_back": held, "python": python_state()}


def show_vulns(vulns: list[dict]) -> None:
    for v in vulns:
        fix = f"fixed in {', '.join(v['fixed_in'])}" if v["fixed_in"] else "no fixed version yet"
        print(f"VULNERABLE  {v['package']} {v['version']}: {v['id']} {v['summary']} ({fix}) {v['url']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "update", "lock"])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--security", action="store_true")
    ap.add_argument("--days", type=int, default=DAYS)
    a = ap.parse_args()
    if a.cmd == "check" and a.security:
        v = vulnerabilities({**read_lock("cli/requirements.lock"), **read_lock("tests/requirements.lock")})
        print(json.dumps(v, indent=1)) if a.json else show_vulns(v)
        return 0
    if a.cmd == "check":
        r = check(a.days)
        if a.json:
            print(json.dumps(r, indent=1))
            return 0
        show_vulns(r["vulnerabilities"])
        for u in r["updates"]:
            print(f"UPDATE      {u['what']} {u['from']} -> {u['to']}")
        for h in r["held_back"]:
            print(f"HELD BACK   {h['what']} {h['at']} (latest {h['latest']}): a requirement doesn't allow it")
        p = r["python"]
        for n in p["notes"]:
            print(f"PYTHON      {n}")
        print(f"Python {p['tracked']} is tracked ({'package ' + p['package'] + ', ' if p['package'] else ''}upstream {p['upstream']}, "
              f"security fixes until {p['security_fixes_until']}; newest series {p['newest_series']})")
        if not (r["vulnerabilities"] or r["updates"]):
            print("Packages, actions and gitleaks are up to date; no known vulnerabilities.")
        return 0
    new = resolve_all(a.days)
    if back := downgrades(new):
        print("These would go back to an older release because the current one is younger than "
              f"{a.days} days: {', '.join(back)}. Try later, or use --days 0.", file=sys.stderr)
        return 1
    write_locks(new)
    if a.cmd == "update":
        for repo, tag in pinned().items():
            latest = latest_release(repo, a.days)
            if latest and vkey(latest) > vkey(tag):
                move_pin(repo, latest)
                print(f"{repo} {tag} -> {latest}")
    print("Lock files written. Review with git diff, then ./install.sh dev && ./tests/run.sh")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, KeyError) as exc:
        print(f"deps: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
