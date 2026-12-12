"""Start/stop engine servers.

A server started from the GUI is *bound* to it:
  * it runs in its own process group, so stop() terminates the whole tree;
  * PR_SET_PDEATHSIG makes the kernel send SIGTERM to it if the GUI process
    dies for any reason (crash, kill -9, terminal closed);
  * the app also stops it on normal quit and on SIGHUP/SIGTERM.
Servers started outside the GUI (tmux via the engine scripts) are detected by
their port and can be stopped through the script's `stop` command.
"""
from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from .config import Engine, Preset

PR_SET_PDEATHSIG = 1


def _bind_to_parent() -> None:  # runs in the child between fork and exec
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
    except OSError:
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
    port: int = 0
    host: str = "127.0.0.1"
    pid: int | None = None
    owned: bool = False          # started (and bound) by this GUI
    phase: str = "stopped"       # stopped | starting | ready | stopping | external | crashed
    started_at: float = 0.0
    log_file: Path | None = None
    exit_code: int | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/v1" if self.port else ""


class ServerManager:
    def __init__(self, engines: dict[str, Engine]):
        self.engines = engines
        self.state = ServerState()
        self.proc: subprocess.Popen | None = None
        self.lines: deque[str] = deque(maxlen=5000)
        self._lock = threading.Lock()
        self._paths_cache: dict[tuple, dict[str, str]] = {}

    # ---------------------------------------------------------------- info --
    def engine_paths(self, engine: Engine, env: dict[str, str] | None = None) -> dict[str, str]:
        key = (engine.key, tuple(sorted((env or {}).items())))
        if key not in self._paths_cache:
            self._paths_cache[key] = engine.paths(env or {})
        return self._paths_cache[key]

    def scan_external(self) -> None:
        """If no GUI-owned server runs, look for one started elsewhere (tmux)."""
        if self.state.owned and self.proc and self.proc.poll() is None:
            return
        for eng in self.engines.values():
            p = self.engine_paths(eng)
            port = int(p.get("PORT", 0) or 0)
            pid = port_pid(port) if port else None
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
                st.phase = "crashed"
                st.pid = None
                self.proc = None
            elif rc is None and st.phase == "starting" and st.engine:
                if http_ok(f"http://{st.host}:{st.port}{st.engine.health}"):
                    st.phase = "ready"
        elif not st.owned:
            self.scan_external()

    # --------------------------------------------------------------- start --
    def start(self, preset: Preset) -> str | None:
        """Start a preset bound to this process. Returns an error string or None.

        Must be called from the main thread: PR_SET_PDEATHSIG fires when the
        *thread* that forked the child exits.
        """
        if self.state.phase in ("starting", "ready", "stopping"):
            return f"{self.state.engine.name if self.state.engine else 'A server'} is already running"
        self.scan_external()
        if self.state.phase == "external":
            return f"{self.state.engine.name} is running outside the GUI (pid {self.state.pid}); stop it first"
        engine = self.engines[preset.engine]
        p = self.engine_paths(engine, preset.env)
        port = int(p.get("PORT", 0) or 0)
        if port and port_pid(port):
            return f"port {port} is busy"
        log_file = Path(p.get("LOG_FILE") or (engine.script.parent / "logs" / "server.log"))
        log_file.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, **preset.env, "PYTHONUNBUFFERED": "1"}
        self.proc = subprocess.Popen(
            [str(engine.script), "serve"], cwd=engine.script.parent, env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            start_new_session=True, preexec_fn=_bind_to_parent, bufsize=1, text=True, errors="replace")
        self.state = ServerState(engine=engine, preset=preset, port=port, host=p.get("HOST", "127.0.0.1"),
                                 pid=self.proc.pid, owned=True, phase="starting",
                                 started_at=time.time(), log_file=log_file)
        threading.Thread(target=self._pump, args=(self.proc, log_file, preset), daemon=True).start()
        return None

    def _pump(self, proc: subprocess.Popen, log_file: Path, preset: Preset) -> None:
        """Copy server output to the ring buffer and logs/server.log."""
        with open(log_file, "w", buffering=1) as fh:
            head = f"=== started by local-ai CLI {time.strftime('%F %T')} preset={preset.id} env={preset.env}\n"
            fh.write(head)
            self.lines.append(head.rstrip())
            assert proc.stdout is not None
            for line in proc.stdout:
                fh.write(line)
                self.lines.append(line.rstrip("\n"))
            fh.write(f"=== server exited with code {proc.wait()}\n")

    # ---------------------------------------------------------------- stop --
    def stop(self, timeout: float = 20.0) -> str:
        """Stop the current server (blocking). Safe to call from a worker thread."""
        st = self.state
        if st.owned and self.proc is not None and self.proc.poll() is None:
            st.phase = "stopping"
            pgid = os.getpgid(self.proc.pid)
            os.killpg(pgid, signal.SIGTERM)
            try:
                self.proc.wait(timeout)
            except subprocess.TimeoutExpired:
                os.killpg(pgid, signal.SIGKILL)
                self.proc.wait(5)
            self.state = ServerState(phase="stopped", exit_code=self.proc.returncode,
                                     engine=st.engine, preset=st.preset)
            self.proc = None
            return "Server stopped"
        if st.phase == "external" and st.engine:
            env = dict(st.preset.env) if st.preset else {}
            subprocess.run([str(st.engine.script), "stop"], env={**os.environ, **env},
                           capture_output=True, text=True, timeout=60)
            self.state = ServerState()
            return "External server stopped"
        return "Server was not running"

    def shutdown(self) -> None:
        """Stop a GUI-owned server; leave external ones alone. Idempotent."""
        if self.state.owned and self.proc is not None and self.proc.poll() is None:
            self.stop()


def _proc_start_time(pid: int) -> float:
    try:
        start_ticks = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
        uptime = float(Path("/proc/uptime").read_text().split()[0])
        return time.time() - uptime + start_ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return 0.0
