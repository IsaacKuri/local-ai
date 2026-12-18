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

from . import enginelog
from .config import Context, Engine, Preset, helper_argv
from .idle import WakeProxy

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

    @property
    def crash_text(self) -> str:
        """One line for crash messages: exit code, the cause if one was printed, where to look."""
        where = f"; full history: {self.engine.log_dir / enginelog.NAME}" if self.engine else ""
        return (f"exited with code {self.exit_code}" + (f": {self.error}" if self.error else "") + where)

    @property
    def url(self) -> str:
        port = self.public_port or self.port
        return f"http://{self.host}:{port}/v1" if port else ""


class ServerManager:
    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.state = ServerState()
        self.proc: subprocess.Popen | None = None
        self.lines: deque[str] = deque(maxlen=5000)
        self._lock = threading.Lock()
        self._paths_cache: dict[tuple, dict[str, str]] = {}
        self.proxy: WakeProxy | None = None
        self.last_activity = time.time()
        # set by the app: blocking call that loads the model again (main-thread start)
        self.wake_cb = lambda: "not available"
        # set by the app when safeguards are on: preset -> reason to refuse the load, or None
        self.guard = lambda preset: None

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
                out = engine.run(["info"], self.ctx.env_for(engine, preset), timeout=15).stdout
                for line in out.splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        info[k.strip()] = v.strip()
            except Exception:
                pass
            self._paths_cache[key] = info
        return self._paths_cache[key]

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
            if pid:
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
        if st.owned and proc is not None:
            rc = proc.poll()
            if rc is not None and st.phase not in ("stopped", "stopping"):
                st.exit_code = rc
                st.error = enginelog.last_error(list(self.lines)[-300:])
                st.phase = "crashed"
                st.pid = None
                self.proc = None
            elif rc is None and st.phase == "starting" and st.engine:
                if http_ok(f"http://{st.host}:{st.port}{st.engine.health}"):
                    st.phase = "ready"
                    self.touch()
        elif not st.owned:
            self.scan_external()

    def touch(self) -> None:
        self.last_activity = time.time()

    def idle_seconds(self) -> float:
        return time.time() - self.last_activity

    # --------------------------------------------------------------- start --
    def start(self, preset: Preset) -> str | None:
        """Start a preset bound to this process. Returns an error string or None.

        Must be called from the main thread: PR_SET_PDEATHSIG fires when the
        *thread* that forked the child exits.
        """
        if self.state.phase in ("starting", "ready", "stopping"):
            return f"{self.state.engine.name if self.state.engine else 'A server'} is already running"
        if err := self.guard(preset):
            return err
        reload = self.state.phase == "unloaded"
        if reload and self.state.preset and self.state.preset.id != preset.id:
            self.close_proxy()          # a different preset may use a different port
            reload = False
        self.scan_external()
        if self.state.phase == "external":
            return f"{self.state.engine.name} is running outside the GUI (pid {self.state.pid}); stop it first"
        engine = self.engines[preset.engine]
        if engine.scaffold:
            return f"{engine.name} is a scaffold module and cannot run yet"
        p = self.engine_paths(engine, preset)
        public = int(p.get("PORT", 0) or 0)
        if not public:
            return "the engine script reports no PORT"
        backend = public + 1
        host = p.get("HOST", "127.0.0.1")
        if self.proxy and (self.proxy.port, self.proxy.backend_port, self.proxy.host) != (public, backend, host):
            self.close_proxy()
        if port_pid(backend):
            return f"port {backend} (engine behind the proxy) is busy"
        if self.proxy is None:
            if port_pid(public):
                return f"port {public} is busy"
            proxy = WakeProxy(host, public, backend, is_ready=lambda: self.state.phase == "ready",
                              wake=lambda: self.wake_cb(), on_activity=self.touch)
            err = proxy.start()
            if err:
                return err
            self.proxy = proxy
        log_file = Path(p.get("LOG_FILE") or (engine.log_dir / "server.log"))
        log_file.parent.mkdir(parents=True, exist_ok=True)
        env = {**self.ctx.env_for(engine, preset), "PORT": str(backend)}
        reloads = self.state.reloads + 1 if reload else 0
        elog = enginelog.for_dir(engine.log_dir)
        try:
            self.proc = subprocess.Popen(
                helper_argv([str(engine.helper), "serve"]), cwd=engine.dir, env=env,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                start_new_session=True, preexec_fn=_bind_to_parent, bufsize=1, text=True, errors="replace")
        except OSError as exc:
            elog.write("server", f"cannot start {engine.helper}: {exc}", "E")
            return f"cannot start {engine.name}: {exc} (see {elog.path})"
        self.state = ServerState(engine=engine, preset=preset, port=backend, public_port=public, host=host,
                                 pid=self.proc.pid, owned=True, phase="starting",
                                 started_at=time.time(), log_file=log_file, reloads=reloads)
        self.touch()
        threading.Thread(target=self._pump, args=(self.proc, log_file, preset, reload), daemon=True).start()
        return None

    def _pump(self, proc: subprocess.Popen, log_file: Path, preset: Preset, append: bool = False) -> None:
        """Copy server output to the ring buffer, logs/server.log (this run) and logs/engine.log (history)."""
        log_dir = self._log_dir_for(preset)
        elog = enginelog.for_dir(log_dir) if log_dir else None
        with open(log_file, "a" if append else "w", buffering=1) as fh:
            why = "reloaded on request after idle unload" if append else "started"
            gpu = self.ctx.gpu.label if self.ctx.gpu else "no GPU registered"
            head = (f"=== {why} by ik-local-ai-cli {time.strftime('%F %T')} preset={preset.id} "
                    f"model={preset.model or '-'} gpu={gpu} env={preset.env}\n")
            fh.write(head)
            self.lines.append(head.rstrip())
            if elog:
                elog.write("server", head, "I")
            assert proc.stdout is not None
            for line in proc.stdout:
                fh.write(line)
                self.lines.append(line.rstrip("\n"))
                if elog:
                    elog.write("server", line)
            rc = proc.wait()
            fh.write(f"=== server exited with code {rc}\n")
            if elog:
                stopped = rc == 0 or self.state.phase in ("stopping", "stopped", "unloaded")
                cause = "" if stopped else enginelog.last_error(list(self.lines)[-300:]) or "no error line printed"
                elog.write("server", f"=== server exited with code {rc}" + (" (stopped)" if stopped else f" (crash: {cause})"),
                           "I" if stopped else "E")

    def _log_dir_for(self, preset: Preset) -> Path | None:
        eng = self.engines.get(preset.engine) if preset else None
        return eng.log_dir if eng else None

    # ---------------------------------------------------------------- stop --
    def _terminate(self, timeout: float) -> int | None:
        assert self.proc is not None
        pgid = os.getpgid(self.proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        try:
            self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            os.killpg(pgid, signal.SIGKILL)
            self.proc.wait(5)
        rc = self.proc.returncode
        self.proc = None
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
            self.state = ServerState(engine=st.engine, preset=st.preset, port=st.port, public_port=st.public_port,
                                     host=st.host, owned=True, phase="unloaded", exit_code=rc,
                                     log_file=st.log_file, unloaded_at=time.time(), reloads=st.reloads)
            return True

    def stop(self, timeout: float = 20.0) -> str:
        """Stop the current server (blocking). Safe to call from a worker thread."""
        st = self.state
        if st.owned and st.phase == "unloaded":
            self.close_proxy()
            self.state = ServerState(phase="stopped", engine=st.engine, preset=st.preset)
            return "Server stopped (model was unloaded)"
        if st.owned and self.proc is not None and self.proc.poll() is None:
            st.phase = "stopping"
            rc = self._terminate(timeout)
            self.close_proxy()
            self.state = ServerState(phase="stopped", exit_code=rc, engine=st.engine, preset=st.preset)
            return "Server stopped"
        if st.phase == "external" and st.engine:
            st.engine.run(["stop"], self.ctx.env_for(st.engine, st.preset), timeout=60)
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
