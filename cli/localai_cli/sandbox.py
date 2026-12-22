"""Isolation for engine builds, and memory limits for builds and engines.

Builds run in a bubblewrap sandbox [ref: bubblewrap]: the system is read-only, the home folder is
an empty temporary one, Windows drives and the desktop/systemd sockets are hidden, and only the new
version's folder can be written. The network stays on: builds download sources and kernel packs.
It protects your files and the working engine from a bad build. It isn't a defence against a
malicious engine: the program that comes out runs as your user afterwards.

Memory limits are cgroup scopes from `systemd-run --user --scope` [ref: systemd-run]: the command
keeps its pid and process group, and only it is stopped when it goes over.

Both are optional: where bwrap or a systemd user session is missing, the command runs without them
and the log says so. IK_BUILD_SANDBOX=off turns the sandbox off, =require fails without it.
"""
from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
from pathlib import Path

GIB = 1 << 30
# never handed to a build: credentials, and the ways out of the sandbox
_SECRET_ENV = re.compile(r"(TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|API_?KEY|ACCESS_KEY|PRIVATE_KEY)", re.I)
_DROP_ENV = {"SSH_AUTH_SOCK", "SSH_AGENT_PID", "GPG_AGENT_INFO", "DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR",
             "WSL_INTEROP", "DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "TMPDIR", "TMP", "TEMP"}


def _works(argv: list[str]) -> bool:
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@functools.lru_cache(maxsize=1)
def can_limit_memory() -> bool:
    """A systemd user session that can put a command in its own memory-limited scope."""
    return bool(shutil.which("systemd-run")) and _works([*_scope_argv(GIB), "true"])


def _scope_argv(limit: int) -> list[str]:
    return ["systemd-run", "--user", "--scope", "--quiet", "--collect", "-p", f"MemoryMax={limit}",
            "-p", "MemorySwapMax=0", "--"]


def memory_scope(limit_gib: float) -> list[str]:
    """Command prefix that caps host RAM ([] when no limit is wanted or possible)."""
    return _scope_argv(int(limit_gib * GIB)) if limit_gib > 0 and can_limit_memory() else []


@functools.lru_cache(maxsize=1)
def can_isolate() -> bool:
    return bool(shutil.which("bwrap")) and _works(
        ["bwrap", "--ro-bind", "/", "/", "--proc", "/proc", "--dev", "/dev", "--unshare-pid", "true"])


def mode() -> str:
    m = os.environ.get("IK_BUILD_SANDBOX", "auto").strip().lower()
    return m if m in ("off", "require") else "auto"


def clean_env(env: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in env.items() if k not in _DROP_ENV and not _SECRET_ENV.search(k)}


def bwrap(argv: list[str], *, writable: list[Path], readable: list[Path], cwd: Path) -> list[str]:
    """`argv` inside the sandbox. `readable` paths are shown read-only (they may be under $HOME)."""
    out = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev"]
    for dev in ("/dev/dri", "/dev/dxg", "/dev/kfd"):     # installers check that they see the GPU
        out += ["--dev-bind-try", dev, dev]
    out += ["--proc", "/proc"]
    hide = [Path("/tmp"), Path.home(), Path("/run/user"), Path("/run/WSL"), Path("/mnt/wslg")]
    hide += [p for p in sorted(Path("/mnt").glob("?")) if p.name.isalpha()] if Path("/mnt").is_dir() else []
    for p in hide:
        if p.is_dir():
            out += ["--tmpfs", str(p)]
    for sock in ("/run/docker.sock", "/run/podman/podman.sock"):
        if os.path.exists(sock):
            out += ["--ro-bind", "/dev/null", sock]
    for p in readable:
        if p.exists():
            out += ["--ro-bind", str(p), str(p)]
    for p in writable:
        out += ["--bind", str(p), str(p)]
    return [*out, "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--die-with-parent", "--new-session",
            "--chdir", str(cwd), "--", *argv]
