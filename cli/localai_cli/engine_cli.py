"""`ik-local-ai-cli engine …`: engines without the UI, for scripts and agents.

  ik-local-ai-cli engine list                       engines, support on this GPU, installed version
  ik-local-ai-cli engine status ENGINE              version, support, dependencies, presets for this GPU
  ik-local-ai-cli engine deps ENGINE                dependency check; prints the commands for missing ones
  ik-local-ai-cli engine versions ENGINE            releases (newest first) and which one is installed
  ik-local-ai-cli engine install ENGINE [REF]       build/install a release (default: newest); --yes to run,
                                                    --without PATCH|all leaves platform optimizations out
  ik-local-ai-cli engine rollback ENGINE            switch back to the kept previous build (nothing is rebuilt)

Every command takes --json. Exit code 0 = done, 1 = error, 2 = usage, 3 = needs the user
(dependencies need sudo; `install` without --yes only shows the plan and the changelog).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from . import builds, patches, updates
from .config import SUPPORTED, Context, Engine, platform_label
from .jobs import JobRunner
from .server import ServerManager, port_pid


def _out(a, data, text: str) -> None:
    print(json.dumps(data, indent=1, default=str) if a.json else text)


def _engine(ctx: Context, eid: str) -> Engine:
    e = ctx.engines.get(eid)
    if not e or e.scaffold:
        raise SystemExit(f"unknown engine '{eid}' (engines: {', '.join(x.id for x in ctx.engines.values() if not x.scaffold)})")
    return e


def deps(ctx: Context, eng: Engine) -> list[dict]:
    rows = []
    for d in eng.deps_for(ctx.gpu):
        try:
            r = eng.run(["check", d.id], ctx.env_for(eng), timeout=60, helper=eng.deps_helper)
            ok, line = r.returncode == 0, ((r.stdout or r.stderr).strip().splitlines() or [""])[-1]
        except Exception as exc:  # a broken check is a missing dependency, not a crash
            ok, line = False, f"check failed: {exc}"
        rows.append({"id": d.id, "name": d.name, "ok": ok, "detail": line, "sudo": d.sudo, "notes": d.notes,
                     "install_command": f"{eng.deps_helper} install {d.id}"})
    return rows


def optimizations(ctx: Context, eng: Engine) -> list[dict]:
    off, have = patches.turned_off(eng), patches.applied(eng.src_dir(ctx.cfg))
    return [{"id": p.id, "name": p.name, "on": p.id not in off, "in_active_build": p.id in have, "notes": p.notes}
            for p in patches.available(ctx, eng)]


def _choose(ctx: Context, eng: Engine, on: list[str], off: list[str]) -> set[str]:
    """The ids that are off after --with/--without."""
    known = {p.id for p in patches.available(ctx, eng)}
    if bad := (set(on) | set(off)) - known - {"all"}:
        raise SystemExit(f"{eng.name} has no optimization '{sorted(bad)[0]}' on {platform_label()} "
                         f"(available: {', '.join(sorted(known)) or 'none'})")
    left = patches.turned_off(eng) - (known if "all" in on else set(on))
    return left | (known if "all" in off else set(off))


def running_engines(ctx: Context) -> list[dict]:
    """Engines listening on their ports (the UI's, a headless run, or one started by hand)."""
    mgr = ServerManager(ctx)
    out = []
    for e in ctx.engines.values():
        if e.scaffold:
            continue
        try:
            port = int(mgr.engine_paths(e).get("PORT", 0) or 0)
        except (ValueError, OSError):
            port = 0
        for p in {port, port + 1} - {0, 1}:
            pid = port_pid(p)
            if pid:
                out.append({"engine": e.id, "port": p, "pid": pid})
    return out


def run(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="ik-local-ai-cli engine", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def cmd(name, help_, engine=True):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--json", action="store_true")
        if engine:
            p.add_argument("engine")
        return p
    cmd("list", "engines on this machine", engine=False)
    cmd("status", "one engine in detail")
    cmd("deps", "check dependencies")
    cmd("versions", "releases")
    p = cmd("install", "build/install a release")
    p.add_argument("ref", nargs="?", default="", help="release tag (default: the newest release)")
    p.add_argument("--yes", action="store_true", help="accept the changelog and run the build")
    p.add_argument("--force", action="store_true", help="also when the engine is not supported on this GPU")
    p.add_argument("--no-test", action="store_true", help="switch to the new build without loading a model with it first")
    p.add_argument("--without", action="append", default=[], metavar="PATCH",
                   help="leave out an optimization for this platform (id from `engine status`, or all); remembered")
    p.add_argument("--with", action="append", default=[], metavar="PATCH", dest="with_",
                   help="turn an optimization on again (id or all)")
    cmd("rollback", "switch back to the kept previous build")
    a = ap.parse_args(argv[1:] if argv[:1] == ["engine"] else argv)
    try:
        return _run(a)
    except SystemExit as exc:
        if isinstance(exc.code, str):
            print(json.dumps({"error": exc.code}) if a.json else f"error: {exc.code}", file=sys.stderr)
            return 1
        raise


def _run(a) -> int:
    ctx = Context()
    gpu = ctx.gpu.label if ctx.gpu else None
    if a.cmd == "list":
        rows = [{"id": e.id, "name": e.name, "support": e.support_for(ctx.gpu).status,
                 "installed": updates.installed_version(ctx, e) or None, "mode": e.setup_models}
                for e in ctx.engines.values() if not e.scaffold]
        _out(a, {"gpu": gpu, "engines": rows}, f"GPU: {gpu or 'none'}\n" + "\n".join(
            f"  {r['id']:<10} {r['support']:<13} {r['installed'] or 'not installed':<28} {r['name']}" for r in rows))
        return 0
    eng = _engine(ctx, a.engine)
    if a.cmd == "deps":
        rows = deps(ctx, eng)
        missing = [r for r in rows if not r["ok"]]
        _out(a, {"engine": eng.id, "deps": rows, "missing": len(missing)},
             "\n".join(f"  {'✔' if r['ok'] else '✖'} {r['name']:<28} {r['detail']}" for r in rows)
             + ("\n\nMissing dependencies need the user (sudo). Ask them to run:\n"
                + "\n".join(f"  {r['install_command']}" for r in missing) if missing else ""))
        return 3 if missing else 0
    if a.cmd == "status":
        sup = eng.support_for(ctx.gpu)
        st = updates.load_state(eng)
        rows = deps(ctx, eng)
        prof = eng.profile_for(ctx.gpu)
        data = {"engine": eng.id, "name": eng.name, "gpu": gpu, "support": sup.status, "support_notes": sup.notes,
                "installed": updates.installed_version(ctx, eng) or None, "last_install": st.status or None,
                "previous": st.previous or None, "previous_kept": bool(eng.isolated and builds.previous(eng)),
                "last_failure": {"ref": st.failed_ref, "why": st.failed_why} if st.failed_ref else None,
                "source": str(eng.src_dir(ctx.cfg)), "deps": rows,
                "platform": platform_label(), "optimizations": optimizations(ctx, eng),
                "presets": [{"id": p.id, "title": p.name, "model": p.model, "ai_tuned": p.ai_tuned}
                            for p in (prof.presets if prof else [])],
                "models": sorted(eng.models), "log": str(eng.log_dir / "engine.log")}
        _out(a, data, f"{eng.name}: {data['installed'] or 'not installed'}  ({sup.status} on {gpu or 'no GPU'})\n"
             f"  deps: {sum(r['ok'] for r in rows)}/{len(rows)} ready\n"
             f"  optimizations for {data['platform']}: "
             + (", ".join(f"{o['id']} ({'on' if o['on'] else 'off'}, {'in' if o['in_active_build'] else 'NOT in'} the active build)"
                          for o in data["optimizations"]) or "none") + "\n"
             f"  presets for this GPU: {', '.join(p['id'] for p in data['presets']) or 'none'}\n"
             f"  engine log: {data['log']}")
        return 0
    if a.cmd == "rollback":
        if busy := [r for r in running_engines(ctx) if r["engine"] == eng.id]:
            raise SystemExit(f"{eng.name} is running (port {busy[0]['port']}, pid {busy[0]['pid']}); stop it first")
        if err := builds.rollback(ctx, eng):
            raise SystemExit(err)
        ver = updates.installed_version(ctx, eng)
        _out(a, {"engine": eng.id, "version": ver, "previous": updates.load_state(eng).previous},
             f"{eng.name}: now {ver} ({updates.load_state(eng).previous} is kept)")
        return 0
    rels = updates.fetch_releases(eng)
    cur = updates.installed_version(ctx, eng)
    if a.cmd == "versions":
        tag, ahead = updates.base_tag(cur)
        rows = [{"tag": r.tag, "date": r.date, "prerelease": r.prerelease, "installed": r.tag == tag} for r in rels]
        _out(a, {"engine": eng.id, "installed": cur, "releases": rows},
             f"installed: {cur or 'none'}\n" + "\n".join(
                 f"  {'●' if r['installed'] else '○'} {r['tag']:<14} {r['date']}{'  pre' if r['prerelease'] else ''}"
                 for r in rows))
        return 0
    # install
    sup = eng.support_for(ctx.gpu)
    if sup.status != SUPPORTED and not a.force:
        raise SystemExit(f"{eng.name} is {sup.status} on {gpu or 'this machine'}: {sup.notes} (--force to try anyway)")
    missing = [r for r in deps(ctx, eng) if not r["ok"]]
    if missing:
        _out(a, {"engine": eng.id, "needs_user": True, "missing": missing},
             "Missing dependencies need the user (sudo). Ask them to run:\n"
             + "\n".join(f"  {r['install_command']}" for r in missing))
        return 3
    if not rels and not a.ref:
        raise SystemExit("no release list (offline?); give a REF")
    target = next((r for r in rels if r.tag == a.ref), None) if a.ref else rels[0]
    ref = a.ref or target.tag
    notes = updates.changelog(rels, cur, target)[0] if target else ""
    busy = [r for r in running_engines(ctx) if r["engine"] == eng.id]
    off = _choose(ctx, eng, a.with_, a.without)
    opts = [{"id": p.id, "name": p.name, "on": p.id not in off} for p in patches.available(ctx, eng)]
    flags = "".join(f" --with {x}" for x in a.with_) + "".join(f" --without {x}" for x in a.without)
    if not a.yes:
        _out(a, {"engine": eng.id, "from": cur, "to": ref, "changelog": notes, "running": busy,
                 "platform": platform_label(), "optimizations": opts,
                 "next": f"ik-local-ai-cli engine install {eng.id} {ref}{flags} --yes"},
             f"{eng.name}: {cur or 'not installed'} -> {ref}\n\n{notes or '(no release notes)'}\n\n"
             f"Optimizations for {platform_label()}: "
             + (", ".join(f"{o['id']} ({'on' if o['on'] else 'off'})" for o in opts) or "none") + "\n"
             f"Run it with: ik-local-ai-cli engine install {eng.id} {ref}{flags} --yes")
        return 3
    if busy:
        raise SystemExit(f"{eng.name} is running (port {busy[0]['port']}, pid {busy[0]['pid']}); stop it first")
    patches.set_off(eng, off)
    runner = JobRunner()
    runner.source = "cli"
    log = eng.log_dir / "install.log"
    if log.exists():
        log.rename(log.with_suffix(".log.1"))
    job = runner.start(eng.id, f"build {ref}", log, lambda j: updates.install(ctx, eng, ref, j, not a.no_test))
    if isinstance(job, str):
        raise SystemExit(job)
    last = 0.0
    while job.status == "running":
        time.sleep(2)
        if not a.json and time.time() - last > 30:
            last = time.time()
            print(f"  building {ref}… {job.lines[-1][:120] if job.lines else ''}", flush=True)
    after = updates.installed_version(ctx, eng)
    _out(a, {"engine": eng.id, "status": job.status, "message": job.message, "version": after,
             "log": str(log), "engine_log": str(eng.log_dir / "engine.log")},
         f"{eng.name}: {job.status}{': ' + job.message if job.message else ''}  (version {after or '-'}; log {log})")
    return 0 if job.status == "ok" else 1
