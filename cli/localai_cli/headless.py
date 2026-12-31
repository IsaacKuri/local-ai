"""Headless mode: no UI, runs in the foreground.

    ik-local-ai-cli --headless                       model provider only (loads on request)
    ik-local-ai-cli --headless --preset xe-agents [--idle 30m] [--gpu gpu0]
    ik-local-ai-cli --headless --engine xe-serve [--model qwen4-35b-a3b-xebit4.3]

Same behaviour as the UI: servers are bound to this process (Ctrl+C or SIGTERM
stops them), the model provider routes requests to the preset they name (see
provider.py), the engine's own port stays available through the wake proxy, and
the model is unloaded after the idle time and reloaded on the next request.
Engine output is mirrored to stdout (--quiet to silence it).
"""
from __future__ import annotations

import contextlib
import os
import signal
import sys
import threading
import time

from .modelsetup import apply_overrides
from . import cliutil
from . import models as mdl
from . import updates
from .config import SUPPORTED, Context, Engine, Preset
from . import safeguards
from .headroom import mem_gib
from .idle import Settings, fmt_minutes, parse_minutes
from .controller import Controller, MainThreadQueue
from .entries import catalog, pick_default
from .provider import make_router
from .platforms import HOST
from .server import ServerManager
from .power import PowerMeter, Sessions, session_text
from .stats import gpu_sampler, scrape


def say(msg: str) -> None:
    with contextlib.suppress(OSError):          # the terminal is gone: what follows, such as stopping the engine, must still happen
        print(f"[ik-local-ai {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve(ctx: Context, preset_id: str | None, engine_id: str | None, model_id: str | None
            ) -> tuple[Engine, Preset] | str:
    if preset_id:
        found = ctx.find_preset(preset_id)
        if not found:
            ids = ", ".join(p.id for _, _, p in ctx.presets()) or "none for this GPU"
            return f"unknown preset '{preset_id}' (available: {ids})"
        eng, prof, p = found
        if ctx.gpu and prof.score(ctx.gpu) == 0:
            say(f"warning: preset '{p.id}' is from the '{prof.name}' profile, not for {ctx.gpu.label}")
        return eng, p
    if engine_id:
        eng = ctx.engines.get(engine_id)
        if not eng:
            return f"unknown engine '{engine_id}' (available: {', '.join(ctx.engines)})"
        prof = eng.profile_for(ctx.gpu)
        if not prof:
            return f"{eng.name} has no GPU profile for {ctx.gpu.label if ctx.gpu else 'this machine'}"
        cands = [p for p in prof.presets if not model_id or p.model == model_id]
        if not cands:
            return f"no {eng.name} preset uses model '{model_id}' (models: {', '.join(eng.models)})"
        default = prof.preset(prof.default_preset)
        return eng, (default if default in cands else cands[0])
    return "give --preset <id>, or --engine <id> [--model <id>]  (see --list presets)"


def preflight(ctx: Context, eng: Engine, p: Preset, force: bool) -> str | None:
    sup = eng.support_for(ctx.gpu)
    if sup.status != SUPPORTED:
        msg = f"{eng.name} is {sup.status} on {ctx.gpu.label if ctx.gpu else 'this machine'}: {sup.notes}"
        if not force:
            return msg + "  (--force to run anyway)"
        say("warning: " + msg)
    if not updates.installed_version(ctx, eng):
        return f"{eng.name} is not installed (install it from the UI: Engine settings -> {eng.name})"
    if other := updates.built_for_other_gpu(ctx, eng):
        say("warning: " + other)
    m = eng.models.get(p.model)
    if p.model and not m:
        return f"preset '{p.id}' uses unknown model '{p.model}'"
    if m and not mdl.status(m, ctx.cfg.models_dir).present:
        return f"model '{m.name}' is not downloaded (UI: Model profiles, or Models & storage)"
    return None


class LogMirror:
    """Copies what is added to the engine's log to stdout."""

    def __init__(self) -> None:
        self.path, self.pos = None, 0

    def follow(self, path) -> None:
        if path != self.path:
            self.path, self.pos = path, 0
        if not path or not path.exists():
            return
        size = path.stat().st_size
        if size < self.pos:
            self.pos = 0
        if size > self.pos:
            with open(path, errors="replace") as fh:
                fh.seek(self.pos)
                sys.stdout.write(fh.read())
                self.pos = fh.tell()
            sys.stdout.flush()


def choose(args, ctx: Context) -> Preset | None:
    """Select --gpu, and return the preset of --preset or --engine with its --set values. ValueError: what is wrong."""
    if args.gpu:
        if not any(g.id == args.gpu for g in ctx.gpus):
            raise ValueError(f"unknown GPU '{args.gpu}' (registered: {', '.join(g.id for g in ctx.gpus) or 'none'})")
        ctx.gpu = next(g for g in ctx.gpus if g.id == args.gpu)
    if not (args.preset or args.engine):
        if args.set:
            raise ValueError("--set needs --preset <id> or --engine <id>")
        return None
    got = resolve(ctx, args.preset, args.engine, args.model)
    if isinstance(got, str):
        raise ValueError(got)
    eng, preset = got
    if args.set:
        try:
            preset, done = apply_overrides(ctx, eng, preset, cliutil.kv(args.set))
        except ValueError as exc:
            raise ValueError(f"--set: {exc}") from None
        say(f"this run only: {' '.join(f'{k}={v}' for k, v in done.items())}  ->  {preset.name}")
    if err := preflight(ctx, eng, preset, args.force):
        raise ValueError(err)
    return preset


def run(args) -> int:
    ctx = Context()
    for w in ctx.warnings:
        say("warning: " + w)
    try:
        preset = choose(args, ctx)
    except ValueError as exc:
        say(str(exc))
        return 2
    settings = Settings.load()
    idle = settings.idle_unload_minutes
    if args.idle is not None:
        v = parse_minutes(args.idle)
        if v is None:
            say(f"invalid --idle '{args.idle}' (examples: off, 15, 30m, 2h, 1h30m)")
            return 2
        idle = v

    mgr = ServerManager(ctx)
    stopping = threading.Event()
    mainq = MainThreadQueue()
    ctl = Controller(ctx, mgr, start_on_main=lambda p: mainq.call(mgr.start, p), say=say, quitting=stopping.is_set)

    # safeguards, as in the UI (safeguards.py)
    limits = safeguards.any_enforced(settings, ctx)
    if limits or HOST.windows_driver:     # there the self-test needs the GPU counters (selftest.py)
        mgr.sampler = gpu_sampler(ctx.gpu)
        mgr.sampler.start()
    # energy per session, as in the UI. A trial measures itself (tune.py)
    sessions = None
    if not os.environ.get("IK_TRIAL"):
        if not mgr.sampler:
            mgr.sampler = gpu_sampler(ctx.gpu)
            mgr.sampler.start()
        sessions = Sessions(PowerMeter(ctx.gpu, mgr.sampler))
        sessions.meter.start()
    if limits:
        now = safeguards.effective(settings, ctx, safeguards.scope_of(preset))
        say(f"safeguards: {safeguards.summary({k: v for k, (v, _) in now.items() if safeguards.BY_KEY[k].group == safeguards.MEMORY})}")

    def on_signal(signum, frame) -> None:
        stopping.set()
    signal.signal(signal.SIGINT, on_signal)
    for sig in HOST.exit_signals:
        if sig == signal.SIGTERM or signal.getsignal(sig) != signal.SIG_IGN:      # SIGHUP ignored: started with nohup, keep running
            signal.signal(sig, on_signal)

    say(f"GPU {ctx.gpu.label if ctx.gpu else '-'}"
        + (f" · engine {ctx.engines[preset.engine].name} · preset {preset.id} ({preset.name})" if preset else ""))
    say(f"auto-unload: {'off' if not idle else 'after ' + fmt_minutes(idle) + ' without requests'}")

    def tell_wsl_disk() -> None:
        from .diskspace import wsl_disk
        if (d := wsl_disk()) and d.excessive:
            say(f"note: {d.summary}; `ik-local-ai-cli settings disk` shows how")
    threading.Thread(target=tell_wsl_disk, daemon=True).start()      # asks Windows, which can take seconds

    router = None
    if preset:
        ctl.hold().acquire()              # before the port opens: early requests wait for this load
    port = ctx.cfg.provider_port
    if port:
        other = HOST.port_pid(port)
        if other:
            say(f"provider port {port} is used by pid {other} ({HOST.port_users}): not serving the provider from this process")
        else:
            def default_id() -> str | None:
                if mgr.state.preset:
                    return mgr.state.preset.id
                return pick_default(router_entries(), settings.last_preset)
            router, invalidate = make_router(ctx, mgr, ctl.ensure, default_id, mgr.touch, unload=ctl.unload,
                                             idle_minutes=lambda: idle or 0)
            router_entries = router.entries
            if err := router.start():
                say(f"provider not available: {err}")
                router = None
            else:
                ids = [e.id for e in router.entries()]
                say(f"model provider: {router.url}  models: {', '.join(ids) or 'none ready yet'}")
                from . import lanwin
                if problem := lanwin.apply(router, settings):
                    say(f"LAN access not open: {problem}")
                if router.lan_port:
                    say(f"LAN access open (API key required): Windows port {settings.lan_port} -> gateway "
                        f"127.0.0.1:{router.lan_port}")
                if router.require_key_local:
                    say("API key required on this computer too")
    if not preset and not router:
        say("nothing to serve: no --preset/--engine and the provider is off or its port is busy")
        return 2

    if preset:
        mgr.await_vram(preset)
        if advice := mgr.advise(preset):
            say(f"warning: memory: {advice.text}"
                + (f"; {advice.context // 1024}K of context would fit" if advice.context else ""))
        err = mgr.start(preset)                 # main thread (PR_SET_PDEATHSIG)
        if err:
            stopping.set()
            mainq.close()
        ctl.hold().release()
        if err:
            say(f"cannot start: {err}")
            mgr.shutdown()
            if router:
                router.stop()
            return 1
        say(f"loading… clients use {mgr.state.url}  (engine log: {mgr.state.log_file})")

    mirror, last_phase, last_metrics, last_guard = LogMirror(), "", 0.0, 0.0
    rc = 0
    try:
        while not stopping.is_set():
            mainq.run_pending()
            mgr.poll()
            st = mgr.state
            if not args.quiet:
                mirror.follow(st.log_file)
            if st.phase != last_phase:
                last_phase = st.phase
                name = st.preset.id if st.preset else "-"
                if st.phase == "ready":
                    say(f"ready: {name} on {st.url}  (engine pid {st.pid} on port {st.port})")
                elif st.phase == "crashed":
                    say(f"engine ({name}) {st.crash_text}")
                    if not router or getattr(args, "exit_on_crash", False):
                        rc = 1
                        break
                elif st.phase == "unloaded":
                    say(f"{name} unloaded (idle); VRAM freed. The next request loads it again.")
            # activity: proxy bytes touch the timer; long prefills move no bytes, so read the gauge
            if st.phase == "ready" and time.time() - last_metrics > 2:
                last_metrics = time.time()
                m = scrape(st) or {}
                if m.get("running") or m.get("waiting"):
                    mgr.touch()
                if sessions:
                    sessions.update(st, bool(m.get("running")), int(m.get("gen_tokens", 0)), int(m.get("prompt_tokens", 0)))
            elif sessions and st.phase != "ready":
                before = sessions.now
                sessions.update(st, False)
                if before and sessions.last is before and before["joules"]:
                    say(f"energy of this session: {session_text(before)}")
            if router:
                router.memory_moved()
            if router and (router.inflight or router.waiting):
                mgr.touch()
            if limits and time.time() - last_guard >= 1:
                last_guard = time.time()
                avail, total = mem_gib()
                vram = mgr.sampler.vram_bytes
                over = mgr.check_memory(total - avail, total, vram / 2**30 if vram is not None else None, ctx.vram_gib)
                if over and st.owned and st.preset and st.phase in ("starting", "ready"):
                    say(f"safeguard: {over}: {'stopping the load of' if st.phase == 'starting' else 'unloading'} "
                        f"{st.preset.id}")
                    mgr.unload() if st.phase == "ready" else mgr.stop()
            if idle and st.phase == "ready" and mgr.idle_seconds() >= idle * 60:
                say(f"no requests for {fmt_minutes(idle)}: unloading {st.preset.id if st.preset else ''}")
                mgr.unload()
            time.sleep(0.2)
    finally:
        say("stopping…")
        stopping.set()
        mainq.close()
        if router:
            router.stop()
        mgr.shutdown()
        if sessions:
            sessions.close()
            sessions.meter.stop()
            if sessions.last and sessions.last["joules"]:
                say(f"energy of this session: {session_text(sessions.last)}")
        if mgr.sampler:
            mgr.sampler.stop()
        say("stopped")
    return rc


def list_items(what: str) -> int:
    ctx = Context()
    for w in ctx.warnings:
        print(f"warning: {w}", file=sys.stderr)
    if what == "gpus":
        for g in ctx.gpus:
            mark = "*" if ctx.gpu and g.id == ctx.gpu.id else " "
            print(f"{mark} {g.id:<6} {g.vendor:<7} {g.arch:<9} {g.pci:<10} {g.name}")
        if not ctx.gpus:
            print(f"no GPUs registered: run {HOST.installer} gpus")
    elif what == "engines":
        for e in ctx.engines.values():
            sup = e.support_for(ctx.gpu)
            ver = updates.installed_version(ctx, e) or ("scaffold" if e.scaffold else "not installed")
            print(f"{e.id:<10} {sup.status:<12} {ver:<24} {e.summary}")
    elif what == "models":
        for e in ctx.engines.values():
            for m in e.models.values():
                st = mdl.status(m, ctx.cfg.models_dir)
                print(f"{e.id:<10} {m.id:<30} {'present' if st.present else 'missing':<8} "
                      f"{mdl.fmt_size(st.size):>10}  {m.name}")
    elif what == "recommend":
        from .recommend import report
        print(report(ctx, {e.id: bool(updates.installed_version(ctx, e)) for e in ctx.engines.values()
                           if not e.scaffold}))
    elif what == "provider":
        entries = catalog(ctx)
        print(f"endpoint: http://127.0.0.1:{ctx.cfg.provider_port}/v1" if ctx.cfg.provider_port else "provider: off")
        for e in entries:
            ctxlen = f"{e.context_length // 1024}K" if e.context_length else "-"
            print(f"  {e.id:<28} {e.engine.id:<10} ctx {ctxlen:<5} slots {e.slots or '-':<2} "
                  f"{'text+image' if e.vision else 'text only ':<10}  {e.display_name}")
        if not entries:
            print("  no models ready: install an engine and download a model (Engine settings, Model setup)")
    else:
        for eng, prof, p in ctx.presets():
            default = "*" if p.id == prof.default_preset else " "
            print(f"{default} {p.id:<14} {eng.id:<10} {'customized' if p.base else 'ai-tuned' if p.ai_tuned else 'curated' if p.origin == 'default' else 'yours':<10} {p.model:<30} {p.name}")
        if not ctx.presets():
            print(f"no presets for {ctx.gpu.label if ctx.gpu else 'this machine'}")
    return 0
