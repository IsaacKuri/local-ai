"""Side-by-side engine builds: build apart, test, switch, keep the previous one.

For engines with `[build] isolated = true` in engine.toml. Every version gets its own folder and
is never moved (builds contain absolute paths):

    ~/.local/share/ik-local-ai/engines/<id>/
        versions/<ref>-<time>/   one build each (the helper sees it as ENGINE_SRC)
        current  -> the active build      previous -> the one before it (instant rollback)

An install builds into a new folder in the sandbox (sandbox.py), loads a small model with it, and
only then switches `current`. Whatever fails, the active build was never touched. A build from
before this layout (the `src` folder of config.toml) becomes `previous` on the first update.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path

from . import models as mdl
from . import headroom, patches, sandbox
from .diskspace import free_bytes
from .config import CONFIG_FILE, DATA_DIR, GPUS_FILE, REPO_ROOT, Context, Engine, Preset, helper_argv
from .health import NoiseDetector, reply_texts
from .jobs import Job
from .platforms import HOST

TEST_CONTEXT = 8192
TEST_LOAD_S, TEST_REPLY_S = 600, 180


def root(eng: Engine) -> Path:
    return DATA_DIR / "engines" / eng.id


def _link(eng: Engine, name: str) -> Path | None:
    p = root(eng) / name
    return p.resolve() if p.is_dir() else None


def current(eng: Engine) -> Path | None:
    return _link(eng, "current")


def previous(eng: Engine) -> Path | None:
    return _link(eng, "previous")


def _point(eng: Engine, name: str, target: Path | None) -> None:
    link = root(eng) / name
    if target is None:
        link.unlink(missing_ok=True)
        return
    HOST.point(link, target)


def kept_dirs(eng: Engine) -> list[Path]:
    return [d for d in dict.fromkeys([current(eng), previous(eng)]) if d]


@contextlib.contextmanager
def lock(eng: Engine):
    """One install per engine across processes (the UI and a terminal). Raises BlockingIOError."""
    root(eng).mkdir(parents=True, exist_ok=True)
    with open(root(eng) / ".install.lock", "w") as fh:
        HOST.lock(fh)
        yield


def _version(ctx: Context, eng: Engine, src: Path) -> str:
    try:
        r = eng.run(["version"], {**ctx.env_for(eng), "ENGINE_SRC": str(src)}, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout.strip() if r.returncode == 0 else ""


def prune(eng: Engine, log=lambda s: None) -> None:
    """Delete builds that are neither active nor the previous one (also what an interrupted install left)."""
    keep = set(kept_dirs(eng))
    base = root(eng) / "versions"
    for d in sorted(base.iterdir()) if base.is_dir() else []:
        if d.is_dir() and not d.is_symlink() and d.resolve() not in keep:
            shutil.rmtree(d, ignore_errors=True)
            log(f"Removed old build {d.name}")


def _python() -> list[Path]:
    """Where this Python is installed, when that is in the home folder: the sandbox hides it, and helpers run with it."""
    where = {Path(sys.base_prefix), Path(os.path.realpath(sys.executable)).parent.parent}
    return [p for p in sorted(where) if Path.home() in p.parents]


# --------------------------------------------------------------- load test --
def _test_preset(ctx: Context, eng: Engine, src: Path) -> Preset | None:
    """The smallest downloaded model that has a preset for this GPU and that the build in `src` can run."""
    prof = eng.profile_for(ctx.gpu)
    ready = []
    for p in prof.presets if prof else []:
        m = eng.models.get(p.model)
        st = mdl.status(m, ctx.cfg.models_dir) if m else None
        if st and st.present and not patches.blocker(ctx, eng, p.model, src):
            ready.append((st.size, p.id, p))
    return min(ready, key=lambda x: x[:2])[2] if ready else None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _ask(port: int, served_model: bool = False) -> str | None:
    """One short chat. Returns what is wrong with the answer, or None."""
    name = "test"
    if served_model:                        # it answers only to its own model name
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=TEST_REPLY_S) as r:
                name = json.load(r)["data"][0]["id"]
        except (OSError, ValueError, LookupError, TypeError) as exc:
            return f"no model name: {exc}"
    body = {"model": name, "messages": [{"role": "user", "content": "Count from one to ten in words."}],
            "max_tokens": 64, "stream": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TEST_REPLY_S) as r:
            data = json.load(r)
    except urllib.error.HTTPError as exc:
        return f"HTTP {exc.code}: {exc.read().decode(errors='replace')[:200]}"
    except (OSError, ValueError) as exc:
        return f"no answer: {exc}"
    text = "".join(reply_texts(data))
    noise = NoiseDetector()
    if noise.feed(text) or noise.finish():
        return f"unreadable output: {text[:40]!r}"
    return None if text.strip() else "an empty answer"


def load_test(ctx: Context, eng: Engine, src: Path, job: Job, ram_limit_gib: float = 0) -> str | None:
    """Start the new build with a small context, ask one question, stop it. Error string or None."""
    from .server import http_ok, running_engines
    p = _test_preset(ctx, eng, src)
    if not p:
        job.log("warning: not load-tested: no downloaded model has a preset for this GPU that this build can run")
        return None
    if busy := running_engines(ctx):
        job.log(f"warning: not load-tested: the GPU is in use ({busy[0]['engine']} on port {busy[0]['port']})")
        return None
    port = _free_port()
    env = {**ctx.env_for(eng, p), "ENGINE_SRC": str(src), "PORT": str(port)}
    if eng.headroom_vram == "share":
        env.update(headroom.engine_env(headroom.Values(), 0, headroom.vram_room(ctx, p, headroom.Values(), None)))
    if eng.context_env:
        env[eng.context_env] = str(TEST_CONTEXT)
    if eng.slots_env:
        env[eng.slots_env] = "1"
    if ram_limit_gib:                       # as in a normal start: the preset adapts to the limit
        env["IK_RAM_LIMIT_MB"] = str(int(ram_limit_gib * 1024))
    job.log(f"Load test: {eng.models[p.model].name}, {TEST_CONTEXT // 1024}K context")
    t0 = time.time()
    log = src / "load-test.log"
    with open(log, "w") as fh:
        proc = subprocess.Popen([*sandbox.memory_scope(ram_limit_gib), *helper_argv([str(eng.helper), "serve"])],
                                cwd=eng.dir, env=env, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                                **HOST.spawn(group=True, tied=True))
        try:
            while not http_ok(f"http://127.0.0.1:{port}{eng.health}"):
                if job.cancel.is_set():
                    return "cancelled"
                if proc.poll() is not None:
                    err = f"it stopped while loading (exit {proc.returncode})"
                    break
                if time.time() - t0 > TEST_LOAD_S:
                    err = f"it wasn't ready after {TEST_LOAD_S // 60} min"
                    break
                time.sleep(0.5)
            else:
                loaded = time.time() - t0
                err = _ask(port, eng.served_model)
                if not err:
                    job.log(f"Load test passed (loaded in {loaded:.0f} s, answered in {time.time() - t0 - loaded:.1f} s)")
        finally:
            with contextlib.suppress(OSError):
                HOST.end_group(proc.pid)
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    HOST.end_group(proc.pid, kill=True)
                proc.wait(5)
    if err:
        for line in log.read_text(errors="replace").splitlines()[-25:]:
            job.log("  | " + line)
    return err


# ----------------------------------------------------------------- install --
def _install_apart(ctx: Context, eng: Engine, ref: str, job: Job, test: bool) -> str | None:
    """Build `ref` apart, test it, switch to it. Returns an error (the active build is untouched) or None."""
    try:
        with lock(eng):
            return _install(ctx, eng, ref, job, test)
    except BlockingIOError:
        return f"another install of {eng.name} is running"


def _install(ctx: Context, eng: Engine, ref: str, job: Job, test: bool) -> str | None:
    from . import safeguards, updates
    from .idle import Settings
    old = eng.src_dir(ctx.cfg)
    before = updates.installed_version(ctx, eng) or ""
    keeps = f" {before} is still installed and active." if before else ""
    st = updates.load_state(eng)
    prune(eng, job.log)

    def fail(why: str) -> str:
        shutil.rmtree(new, ignore_errors=True)
        st.failed_ref, st.failed_at, st.failed_why = ref, time.time(), why
        updates.save_state(eng, st)
        return f"{why}.{keeps}"

    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", ref).strip("-.") or "build"
    new = root(eng) / "versions" / f"{slug}-{time.strftime('%Y%m%d-%H%M%S')}"
    free = free_bytes(root(eng)) / 2**30
    if free < eng.build_disk_gib:
        return fail(f"not enough disk space to build {ref}: {free:.1f} GiB free in {root(eng)}, "
                    f"needs about {eng.build_disk_gib:g} GiB")
    new.mkdir(parents=True)
    env = {**ctx.env_for(eng), "ENGINE_SRC": str(new), **patches.env(ctx, eng)}
    use = patches.wanted(ctx, eng)
    if options := patches.available(ctx, eng):
        job.log(f"Running on {HOST.label}. Optimizations: "
                + ", ".join(f"{p.name} ({'on' if p in use else 'off'})" for p in options))
    if (old / ".git").is_dir():
        env["ENGINE_SEED"] = str(old)      # copy the git history instead of downloading it again
    job.log(f"Engine {eng.name}: {before or 'not installed'} -> {ref}  "
            f"(GPU {ctx.gpu.label if ctx.gpu else 'none'}; building in {new})")
    argv = helper_argv([str(eng.helper), "install", ref])
    limit = headroom.ram_limit(safeguards.limits(Settings.load(), ctx, engine=eng.id).room.ram_gib)
    if sandbox.mode() != "off" and sandbox.can_isolate():
        argv = sandbox.bwrap(argv, writable=[new], readable=[REPO_ROOT, CONFIG_FILE, GPUS_FILE, old, eng.dir, *_python()],
                             cwd=eng.dir)
        env = sandbox.clean_env(env)
        note = "Sandbox: only the new build's folder is writable; your home folder is hidden"
    elif sandbox.mode() == "require":
        return fail("IK_BUILD_SANDBOX=require, but bubblewrap doesn't work here")
    else:
        why = ("IK_BUILD_SANDBOX=off" if sandbox.mode() == "off" else "there is none on Windows" if HOST.id == "windows" else
               "bubblewrap is missing or blocked here")
        note = f"warning: building without a sandbox ({why})"
    scope = sandbox.memory_scope(limit)
    job.log(note + (f"; at most {limit:.0f} GiB RAM" if scope else ""))
    runtime = {k: os.environ[k] for k in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS") if k in os.environ}
    rc = job.run_cmd([*scope, *argv], {**env, **runtime} if scope else env, cwd=eng.dir,
                     show=f"{eng.helper} install {ref}")
    if job.cancel.is_set():
        return fail("cancelled")
    if rc:
        return fail(f"build of {ref} failed (exit {rc})")
    if skipped := [p.name for p in use if p.id not in patches.applied(new)]:
        return fail(f"build of {ref} left out: {', '.join(skipped)}")
    version = _version(ctx, eng, new)
    if not version:
        return fail(f"build of {ref} finished, but the engine doesn't report a version")
    if test:
        err = load_test(ctx, eng, new, job, limit)
        if err:
            return fail("cancelled" if job.cancel.is_set() else f"{version} was built but failed its load test: {err}")
    # switch
    snapshot = {k: v for k, v in asdict(st).items() if k != "previous_state"}
    if before:
        _point(eng, "previous", old)
        st.previous, st.previous_state = before, {**snapshot, "version": before}
    _point(eng, "current", new)
    st.ref, st.version, st.status, st.installed_at = ref, version, "ok", time.time()
    st.gpu_vendor, st.gpu_arch = (ctx.gpu.vendor, ctx.gpu.arch) if ctx.gpu else ("", "")
    st.failed_ref, st.failed_at, st.failed_why = "", 0.0, ""
    updates.save_state(eng, st)
    _activated(ctx, eng, job.log)
    prune(eng, job.log)
    job.log(f"Switched to {version}." + (f" {before} is kept: switch back any time." if before else ""))
    legacy = eng.configured_src(ctx.cfg)
    if legacy.is_dir() and legacy.resolve() not in kept_dirs(eng):
        job.log(f"note: {legacy} holds an older build that is no longer used; you can delete it")
    return None


def _activated(ctx: Context, eng: Engine, log) -> None:
    """Things outside the build folder that follow the active build (the helper's `activate`)."""
    if not eng.build_activate:
        return
    r = eng.run(["activate"], ctx.env_for(eng), timeout=60)
    if r.returncode:
        log(f"warning: {(r.stderr or r.stdout).strip()[:200]}")


def rollback(ctx: Context, eng: Engine, log=lambda s: None) -> str | None:
    """Swap `current` and `previous`; nothing is rebuilt. Returns an error or None."""
    from . import updates
    try:
        with lock(eng):
            cur, prev = current(eng), previous(eng)
            if not prev or not cur:
                return f"no previous {eng.name} build is kept"
            version = _version(ctx, eng, prev)
            if not version:
                return f"the kept build in {prev} doesn't work any more; install the version again"
            st = updates.load_state(eng)
            now = {k: v for k, v in asdict(st).items() if k != "previous_state"}
            back = {k: v for k, v in st.previous_state.items() if k in updates.EngineState.__dataclass_fields__}
            _point(eng, "current", prev)
            _point(eng, "previous", cur)
            new = updates.EngineState(**{**back, "version": version, "previous": now["version"], "status": "ok",
                                         "previous_state": now})
            updates.save_state(eng, new)
            _activated(ctx, eng, log)
            log(f"{eng.name}: {now['version']} -> {version} (kept build)")
            return None
    except BlockingIOError:
        return f"an install of {eng.name} is running"


def follow_gpu(ctx: Context) -> tuple[list[str], list[str]]:
    """After another GPU was selected: switch back to the kept build that was made for it. Returns the names of the
    engines that switched and of those that must be installed again."""
    from . import updates
    switched, install = [], []
    for eng in ctx.engines.values():
        if eng.scaffold or not updates.built_for_other_gpu(ctx, eng):
            continue
        old = updates.load_state(eng).previous_state
        kept = eng.isolated and (old.get("gpu_vendor"), old.get("gpu_arch")) == (ctx.gpu.vendor, ctx.gpu.arch)
        (switched if kept and not rollback(ctx, eng) else install).append(eng.name)
    return switched, install


def uninstall(ctx: Context, eng: Engine, job: Job) -> int:
    """The helper's uninstall for every build of the engine, then the links."""
    legacy = eng.configured_src(ctx.cfg)
    dirs = list(dict.fromkeys([*kept_dirs(eng), *([legacy.resolve()] if legacy.is_dir() else [])])) or [legacy]
    rc = 0
    for d in dirs:
        rc = job.run_cmd([str(eng.helper), "uninstall", "-y"], {**ctx.env_for(eng), "ENGINE_SRC": str(d)},
                         cwd=eng.dir) or rc
    if rc == 0 and eng.isolated:
        for name in ("current", "previous"):
            (root(eng) / name).unlink(missing_ok=True)
        shutil.rmtree(root(eng) / "versions", ignore_errors=True)
    return rc


def install(ctx: Context, eng: Engine, ref: str, job: Job, test: bool = True) -> str | None:
    """Install `ref` (job thread): side by side when the engine supports it, else in place.
    Updates state.json; returns an error or None."""
    from . import catalog, updates
    if eng.isolated:
        err = _install_apart(ctx, eng, ref, job, test)
    else:
        err = updates.install_in_place(ctx, eng, ref, job)
    if err:
        return err
    # engines that run listed models only: take the model list from the build just installed
    err = catalog.refresh(ctx, eng, log=job.log)
    if err:
        job.log(f"warning: {err} (the guided setup uses the catalog shipped with this repo)")
    return None
