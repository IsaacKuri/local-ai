"""Start/stop engine servers.

A server started from the GUI is *bound* to it:
  * it runs in its own process group, so stop() terminates the whole tree;
  * PR_SET_PDEATHSIG makes the kernel send SIGTERM to it if the GUI process
    dies for any reason (crash, kill -9, terminal closed);
  * the app also stops it on normal quit and on SIGHUP/SIGTERM.
Servers started outside the GUI (tmux via engines/<id>/helpers/engine.sh start)
are detected by their port and can be stopped through the helper's `stop`.

GUI-started servers sit behind a WakeProxy (see idle.py): clients use the
engine's normal port, the engine itself listens on PORT+1. That lets the GUI
unload the model when idle and load it again on the next request.
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import resource
import signal
import subprocess
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from . import enginelog, gpulock, headroom, patches, safeguards, sandbox
from .config import DATA_DIR, Context, Engine, Preset, helper_argv, mem_gib
from .health import CrashLimiter
from .idle import Settings, WakeProxy

PR_SET_PDEATHSIG = 1
# Engines open many GPU handles. Under WSL, xe-serve's first big Level Zero
# allocation fails with OUT_OF_DEVICE_MEMORY (0x70000003) when the soft open-file
# limit is systemd's default 1024; interactive WSL shells use 10240 and work.
NOFILE_MIN, NOFILE_MAX = 10240, 65536


def _bind_to_parent() -> None:  # runs in the child between fork and exec
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
    except OSError:
        pass
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        cap = hard if hard != resource.RLIM_INFINITY else NOFILE_MAX
        want = min(max(soft, NOFILE_MIN), NOFILE_MAX, cap)
        if want != soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    except (OSError, ValueError):
        pass


def port_pid(port: int) -> int | None:
    """PID listening on 127.0.0.1:port (own processes only), or None."""
    try:
        out = subprocess.run(["ss", "-ltnpH", f"sport = :{port}"], capture_output=True,
                             text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    for tok in out.replace(",", " ").split():
        if tok.startswith("pid="):
            return int(tok[4:])
    return None


def is_engine(pid: int, eng: Engine, paths: dict[str, str]) -> bool:
    """The process runs from the engine's folders, or is ik-local-ai-cli serving it. Any program may use the port."""
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
        args.append(os.readlink(f"/proc/{pid}/exe"))
    except OSError:
        return False
    dirs = {str(eng.dir), str(DATA_DIR / "engines" / eng.id), *(paths.get(k, "") for k in ("ENGINE_DIR", "BIN"))} - {""}
    dirs |= {os.path.realpath(d) for d in dirs}
    return any("localai_cli" in a or any(a == d or a.startswith(d + "/") for d in dirs) for a in args)


def http_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


@dataclass
class ServerState:
    engine: Engine | None = None
    preset: Preset | None = None
    port: int = 0                # where the engine listens (metrics/health are read here)
    public_port: int = 0         # where clients connect (the wake proxy), 0 = same as port
    host: str = "127.0.0.1"
    pid: int | None = None
    owned: bool = False          # started (and bound) by this GUI
    phase: str = "stopped"       # stopped | starting | ready | stopping | external | crashed | unloaded
    started_at: float = 0.0
    log_file: Path | None = None
    exit_code: int | None = None
    unloaded_at: float = 0.0
    reloads: int = 0             # times the model was loaded again after an idle unload
    error: str = ""              # after a crash: the most telling error line of the engine output
    edited: Preset | None = None # the preset as saved while it ran: the next load takes it
    ram_limit_gib: float = 0.0   # host RAM the engine may use (headroom.py), 0 = no limit

    @property
    def reload_preset(self) -> Preset | None:
        """What loads again after an unload or a crash: the same settings, also those of this run only (--set)."""
        return self.edited or self.preset

    @property
    def crash_text(self) -> str:
        """One line for crash messages: exit code, the cause if one was printed, where to look."""
        where = f"; full history: {self.engine.log_dir / enginelog.NAME}" if self.engine else ""
        cause = f": {self.error}" if self.error else ""
        if self.exit_code in (-9, 137) and self.ram_limit_gib:
            cause = (f": killed, most likely at its RAM limit of {self.ram_limit_gib:.0f} GiB "
                     f"(Safeguards → Keep RAM free){cause}")
        return f"exited with code {self.exit_code}" + cause + where

    @property
    def url(self) -> str:
        port = self.public_port or self.port
        return f"http://{self.host}:{port}/v1" if port else ""


def _key_ok(req) -> bool:
    """The engine's own port follows the "key on this computer" setting too."""
    from . import lanwin, security
    ks = security.store()
    return not lanwin.effective(Settings.load())[1] or bool(ks.check(ks.presented(req.header)))

EXIT_WAIT_S = 20         # how long an engine that stopped answering, or was killed, may take to exit


class ServerManager:
    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.state = ServerState()
        self.proc: subprocess.Popen | None = None
        self.lost_at = 0.0                    # when the engine stopped answering
        self.dying = False                    # killed, but still there: poll() notices when it is gone
        self.stops = 0                        # stops asked for (not model switches): requests that waited give up
        self.run_lines: deque[str] = deque(maxlen=300)      # output of the current run, for the cause of a crash
        self.lines: deque[str] = deque(maxlen=5000)
        self._lock = threading.Lock()
        self._paths_cache: dict[tuple, dict[str, str]] = {}
        self.proxy: WakeProxy | None = None
        self.last_activity = time.time()
        # set by the app: blocking call that loads the model again (main-thread start)
        self.wake_cb = lambda: "not available"
        self.watchdog = safeguards.Watchdog()
        # preset id -> what ran short when it last ran, and the limits it had: it stays blocked until they change
        self.short: dict[str, tuple[str, safeguards.Limits]] = {}
        self.limiter = CrashLimiter()   # automatic reloads of a preset that keeps failing
        self.sampler = None             # a stats.gpu_sampler when the owner runs one (VRAM in use)
        self.last_exit = 0.0            # when our last engine ended: older VRAM samples still contain it

    @property
    def engines(self) -> dict[str, Engine]:
        return self.ctx.engines

    # ---------------------------------------------------------------- info --
    def engine_paths(self, engine: Engine, preset: Preset | None = None) -> dict[str, str]:
        """`engine.sh info` (KEY=VALUE) under a preset's env; cached."""
        gpu = self.ctx.gpu
        key = (engine.id, preset.id if preset else "", tuple(sorted(preset.env.items())) if preset else (),
               gpu.id if gpu else "", str(self.ctx.cfg.models_dir))
        if key not in self._paths_cache:
            info: dict[str, str] = {}
            try:
                r = engine.run(["info"], self.ctx.env_for(engine, preset), timeout=15)
                for line in r.stdout.splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        info[k.strip()] = v.strip()
                if r.returncode or not info.get("PORT"):
                    return info                 # a failed call is asked again
            except Exception:
                return info
            self._paths_cache[key] = info
        return self._paths_cache[key]

    def serves(self, eng: Engine) -> bool:
        """The current server is of this engine. By id: a config reload makes new Engine objects."""
        return self.state.engine is not None and self.state.engine.id == eng.id

    def clear_cache(self) -> None:
        self._paths_cache.clear()

    def scan_external(self) -> None:
        """If no GUI-owned server runs, look for one started elsewhere (tmux)."""
        if self.state.owned and self.proc and self.proc.poll() is None:
            return
        for eng in self.engines.values():
            p = self.engine_paths(eng)
            port = int(p.get("PORT", 0) or 0)
            pid = port_pid(port) if port else None
            if pid == os.getpid():          # our own wake proxy, not an external server
                return
            if pid and is_engine(pid, eng, p):
                if not (self.state.phase == "external" and self.state.pid == pid):
                    self.state = ServerState(engine=eng, port=port, host=p.get("HOST", "127.0.0.1"),
                                             pid=pid, owned=False, phase="external",
                                             started_at=_proc_start_time(pid),
                                             log_file=Path(p["LOG_FILE"]) if p.get("LOG_FILE") else None)
                return
        if self.state.phase == "external":
            self.state = ServerState()

    def poll(self) -> None:
        """Advance the state machine; called about once a second by the UI."""
        st = self.state
        proc = self.proc
        if self.dying:
            if proc is None or proc.poll() is not None:
                self.dying, self.proc, self.last_exit = False, None, time.time()
                self.close_proxy()
                self.state = ServerState(phase="stopped", engine=st.engine, preset=st.preset)
        elif st.owned and proc is not None:
            rc = proc.poll()
            if rc is not None and st.phase not in ("stopped", "stopping"):
                st.exit_code = rc
                st.error = enginelog.last_error(list(self.run_lines))
                st.phase = "crashed"
                st.pid = None
                self.last_exit = time.time()
                if st.preset:
                    self.limiter.failed(st.preset.id)
                self.proc = None
            elif rc is None and st.phase == "starting" and st.engine:
                if http_ok(f"http://{st.host}:{st.port}{st.engine.health}"):
                    st.phase = "ready"
                    self.touch()
        elif not st.owned:
            self.scan_external()

    def died(self) -> bool:
        """The engine of a ready model is gone and poll() hasn't seen it yet. Freeing tens of GiB keeps the process
        there for seconds after it stopped answering (lost_at, set by the provider)."""
        proc = self.proc
        return (self.state.owned and self.state.phase == "ready" and proc is not None
                and (proc.poll() is not None or time.time() - self.lost_at < EXIT_WAIT_S))

    def touch(self) -> None:
        self.last_activity = time.time()

    def idle_seconds(self) -> float:
        return time.time() - self.last_activity

    def vram_in_use(self) -> float | None:
        """GiB other programs hold on the GPU, or None when unknown (no sampler, or no sample yet since our
        last engine ended)."""
        s = self.sampler
        if s is None or s.vram_bytes is None or s.updated < max(self.last_exit + 2.5, time.time() - 30):
            return None
        return s.vram_bytes / 2**30

    def vram_pending(self, preset: Preset) -> bool:
        """This load needs to know what other programs hold on the GPU, and the next sample will tell."""
        lim, s = self.limits(preset), self.sampler
        asks = (lim.enforce and lim.room.vram) or self.engines[preset.engine].headroom_vram == "share"
        return bool(asks and s and s.available and self.vram_in_use() is None)

    def await_vram(self, preset: Preset, timeout: float = 10) -> None:
        """Blocks until that is known. Without it, a load right after another engine ended would be checked as if
        the card were empty."""
        end = time.time() + timeout
        while self.vram_pending(preset) and time.time() < end:
            time.sleep(0.1)

    def limits(self, preset: Preset | None) -> safeguards.Limits:
        return safeguards.limits(Settings.load(), self.ctx, preset)

    def memory_env(self, preset: Preset, room: headroom.Values, limit: float) -> dict[str, str]:
        fills = self.engines[preset.engine].headroom_vram == "share"
        return headroom.engine_env(room, limit, headroom.vram_room(self.ctx, preset, room, self.vram_in_use()) if fills else 0)

    def advise(self, preset: Preset) -> headroom.Advice | None:
        """What loading `preset` now would leave too little of (headroom.py), or None."""
        return headroom.check(self.ctx, preset, self.limits(preset).room, self.vram_in_use())

    def refusal(self, preset: Preset) -> str | None:
        """Why the safeguards don't allow this load, or None. Only with Enforce the limits on."""
        lim = self.limits(preset)
        if not lim.enforce:
            return None
        msg, before = self.short.get(preset.id, ("", None))
        if msg and lim == before:
            return (f"safeguard: {preset.name} ran short of memory when it last ran ({msg}). "
                    "Change one of its memory limits to allow it again.")
        self.short.pop(preset.id, None)
        return safeguards.refusal(lim, self.advise(preset))

    def hopeless(self, preset: Preset) -> str | None:
        """Why `preset` can't load even on an empty card, or None. Asked before a running model is given up for it."""
        lim = self.limits(preset)
        if job := gpulock.holder():
            return f"the GPU is busy: {job}"
        if err := patches.blocker(self.ctx, self.engines[preset.engine], preset.model):
            return err
        if preset.id in self.short:
            return self.refusal(preset)
        return safeguards.refusal(lim, headroom.check(self.ctx, preset, lim.room, None, avail=mem_gib()[1]))

    def check_memory(self, ram_used: float, ram_total: float, vram_used: float | None, vram_total: float | None) -> str | None:
        """Call once a second. A message when memory stayed short: the caller then stops or unloads our model."""
        st = self.state
        msg = self.watchdog.feed(self.limits(st.preset), ram_used, ram_total, vram_used, vram_total)
        if msg and st.owned and st.preset and st.phase in ("starting", "ready"):
            self.short[st.preset.id] = msg, self.limits(st.preset)      # its next load would run short again
        return msg

    # --------------------------------------------------------------- start --
    def start(self, preset: Preset) -> str | None:
        """Start a preset bound to this process. Returns an error string or None.

        Must be called from the main thread: PR_SET_PDEATHSIG fires when the
        *thread* that forked the child exits.
        """
        if self.state.phase in ("starting", "ready", "stopping"):
            return f"{self.state.engine.name if self.state.engine else 'A server'} is already running"
        if job := gpulock.holder():
            return f"the GPU is busy: {job}. Wait for it, or stop it in Downloads (it resumes later)"
        if err := self.refusal(preset):
            return err
        reload = self.state.phase == "unloaded"
        if reload and self.state.preset and self.state.preset.id != preset.id:
            reload = False
        self.scan_external()
        if self.state.phase == "external":
            return f"{self.state.engine.name} is running outside the GUI (pid {self.state.pid}); stop it first"
        engine = self.engines[preset.engine]
        if engine.scaffold:
            return f"{engine.name} is a scaffold module and cannot run yet"
        if err := patches.blocker(self.ctx, engine, preset.model):
            return err
        p = self.engine_paths(engine, preset)
        public = int(p.get("PORT", 0) or 0)
        if not public:
            return "the engine script reports no PORT"
        backend = public + 1
        host = p.get("HOST", "127.0.0.1")
        # every check comes before the proxy is closed: a refused start leaves an unloaded model reachable
        moved = self.proxy and (self.proxy.port, self.proxy.backend_port, self.proxy.host) != (public, backend, host)
        if port_pid(backend):
            return f"port {backend} (engine behind the proxy) is busy"
        if (moved or self.proxy is None) and port_pid(public) not in ((None, os.getpid()) if moved else (None,)):
            return f"port {public} is busy"
        if moved:
            self.close_proxy()
        if self.proxy is None:
            proxy = WakeProxy(host, public, backend, is_ready=lambda: self.state.phase == "ready",
                              wake=lambda: self.wake_cb(), on_activity=self.touch, key_ok=_key_ok)
            err = proxy.start()
            if err:
                return err
            self.proxy = proxy
        log_file = Path(p.get("LOG_FILE") or (engine.log_dir / "server.log"))
        log_file.parent.mkdir(parents=True, exist_ok=True)
        room = self.limits(preset).room
        limit = headroom.ram_limit(room.ram_gib)
        scope = sandbox.memory_scope(limit)
        limit = limit if scope else 0.0
        env = {**self.ctx.env_for(engine, preset), **self.memory_env(preset, room, limit), "PORT": str(backend)}
        reloads = self.state.reloads + 1 if reload else 0
        elog = enginelog.for_dir(engine.log_dir)
        if advice := self.advise(preset):
            elog.write("server", f"headroom: {advice.text}", "W")
        try:
            self.lost_at = 0.0
            self.proc = subprocess.Popen(
                [*scope, *helper_argv([str(engine.helper), "serve"])], cwd=engine.dir, env=env,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                start_new_session=True, preexec_fn=_bind_to_parent, bufsize=1, text=True, errors="replace")
        except OSError as exc:
            elog.write("server", f"cannot start {engine.helper}: {exc}", "E")
            return f"cannot start {engine.name}: {exc} (see {elog.path})"
        self.state = ServerState(engine=engine, preset=preset, port=backend, public_port=public, host=host,
                                 pid=self.proc.pid, owned=True, phase="starting",
                                 started_at=time.time(), log_file=log_file, reloads=reloads, ram_limit_gib=limit)
        self.touch()
        self.run_lines = deque(maxlen=300)
        threading.Thread(target=self._pump, args=(self.proc, log_file, preset, reload, self.run_lines), daemon=True).start()
        return None

    def _pump(self, proc: subprocess.Popen, log_file: Path, preset: Preset, append: bool, run_lines: deque[str]) -> None:
        """Copy server output to the ring buffers, logs/server.log (this run) and logs/engine.log (history)."""
        log_dir = self._log_dir_for(preset)
        elog = enginelog.for_dir(log_dir) if log_dir else None
        fh = None
        with contextlib.suppress(OSError):
            fh = open(log_file, "a" if append else "w", buffering=1)

        def write(text: str) -> None:
            # A full disk must not end this thread: an engine whose output nobody reads blocks.
            if fh:
                with contextlib.suppress(OSError):
                    fh.write(text)
        why = "reloaded on request after idle unload" if append else "started"
        gpu = self.ctx.gpu.label if self.ctx.gpu else "no GPU registered"
        head = (f"=== {why} by ik-local-ai-cli {time.strftime('%F %T')} preset={preset.id} "
                f"model={preset.model or '-'} gpu={gpu} env={preset.env}\n")
        write(head)
        self.lines.append(head.rstrip())
        if elog:
            elog.write("server", head, "I")
        assert proc.stdout is not None
        for line in proc.stdout:
            write(line)
            self.lines.append(line.rstrip("\n"))
            run_lines.append(line.rstrip("\n"))
            if elog:
                elog.write("server", line)
        rc = proc.wait()
        write(f"=== server exited with code {rc}\n")
        if fh:
            with contextlib.suppress(OSError):
                fh.close()
        if elog:
            stopped = rc == 0 or self.state.phase in ("stopping", "stopped", "unloaded")
            cause = "" if stopped else enginelog.last_error(list(run_lines)) or "no error line printed"
            elog.write("server", f"=== server exited with code {rc}" + (" (stopped)" if stopped else f" (crash: {cause})"),
                       "I" if stopped else "E")

    def _log_dir_for(self, preset: Preset) -> Path | None:
        eng = self.engines.get(preset.engine) if preset else None
        return eng.log_dir if eng else None

    # ---------------------------------------------------------------- stop --
    def _terminate(self, timeout: float) -> int | None:
        proc = self.proc
        if proc is None:                       # it ended (and was noticed) while we were about to stop it
            return self.state.exit_code
        # start_new_session made the pid the group id; the group may be gone already
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            try:
                proc.wait(EXIT_WAIT_S)
            except subprocess.TimeoutExpired:   # the driver is still giving its memory back: poll() finishes this
                self.dying = True
                return None
        rc = proc.returncode
        self.proc = None
        self.last_exit = time.time()
        return rc

    def close_proxy(self) -> None:
        if self.proxy:
            self.proxy.stop()
            self.proxy = None

    def unload(self, timeout: float = 20.0) -> bool:
        """Stop the engine to free VRAM but keep the proxy, so the next request reloads it."""
        with self._lock:
            st = self.state
            if not (st.owned and st.phase == "ready" and self.proxy and self.proc and self.proc.poll() is None):
                return False
            st.phase = "stopping"
            rc = self._terminate(timeout)
            if self.dying:
                return False
            self.state = ServerState(engine=st.engine, preset=st.reload_preset, port=st.port, public_port=st.public_port,
                                     host=st.host, owned=True, phase="unloaded", exit_code=rc,
                                     log_file=st.log_file, unloaded_at=time.time(), reloads=st.reloads)
            return True

    def recover(self, reason: str, started_at: float) -> bool:
        """The engine answers, but wrongly (noise, a stall): unload it, so the next request starts it
        fresh. `started_at` says which run was seen failing; a newer one is left alone."""
        st = self.state
        if not st.engine or not st.preset or st.phase != "ready" or st.started_at != started_at:
            return False
        enginelog.for_dir(st.engine.log_dir).write("server", f"engine unloaded by ik-local-ai: {reason}", "E")
        self.limiter.failed(st.preset.id)
        return self.unload()

    def stop(self, timeout: float = 20.0, switching: bool = False) -> str:
        """Stop the current server (blocking). Safe to call from a worker thread."""
        self.stops += not switching
        with self._lock:                       # not while unload() is ending the same engine
            return self._stop(timeout)

    def _stop(self, timeout: float) -> str:
        st = self.state
        if st.owned and st.phase == "unloaded":
            self.close_proxy()
            self.state = ServerState(phase="stopped", engine=st.engine, preset=st.preset)
            return "Server stopped (model was unloaded)"
        if st.owned and self.proc is not None and self.proc.poll() is None:
            st.phase = "stopping"
            rc = self._terminate(timeout)
            if self.dying:
                return "The engine was killed but hasn't ended yet; it is still freeing its memory"
            self.close_proxy()
            self.state = ServerState(phase="stopped", exit_code=rc, engine=st.engine, preset=st.preset)
            return "Server stopped"
        if st.phase == "external" and st.engine:
            try:
                r = st.engine.run(["stop"], self.ctx.env_for(st.engine, st.preset), timeout=60)
            except subprocess.TimeoutExpired:
                return "The external server did not stop within 60 s"
            if r.returncode:
                return f"Not stopped: {enginelog.last_error((r.stderr + r.stdout).splitlines()) or (r.stderr or r.stdout).strip()[-200:]}"
            self.state = ServerState()
            return "External server stopped"
        self.close_proxy()              # e.g. after a crash the proxy may still hold the port
        return "Server was not running"

    def shutdown(self) -> None:
        """Stop a GUI-owned server; leave external ones alone. Idempotent."""
        if self.state.owned and self.proc is not None and self.proc.poll() is None:
            self.stop()
        self.close_proxy()


def _proc_start_time(pid: int) -> float:
    try:
        start_ticks = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
        uptime = float(Path("/proc/uptime").read_text().split()[0])
        return time.time() - uptime + start_ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return 0.0


def running_engines(ctx: Context) -> list[dict]:
    """Engines listening on their ports (the UI's, a headless run, or one started by hand)."""
    mgr = ServerManager(ctx)
    out = []
    for e in ctx.engines.values():
        if e.scaffold:
            continue
        try:
            paths = mgr.engine_paths(e)
            port = int(paths.get("PORT", 0) or 0)
        except (ValueError, OSError):
            continue
        for p in {port, port + 1} - {0, 1}:
            pid = port_pid(p)
            if pid and is_engine(pid, e, paths):
                out.append({"engine": e.id, "port": p, "pid": pid})
    return out
