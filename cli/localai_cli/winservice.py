"""The model provider in the background on Windows: `install.ps1 service`, like the systemd service on Linux and WSL2.

Windows starts background.pyw when the user signs in, from the same registry key as other programs of the user, so it
needs no administrator rights. It has no window, keeps `ik-local-ai-cli --headless` running and starts it again after a
failure. Both end together, and the engine with them.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from .config import CLI_DIR, DATA_DIR
from .platforms import HOST

RUN_KEY, NAME = r"Software\Microsoft\Windows\CurrentVersion\Run", "ik-local-ai"
SCRIPT = CLI_DIR / "background.pyw"
LOG, PID = DATA_DIR / "service.log", DATA_DIR / "service.pid"
LOG_MAX = 1 << 20
PAUSE_S = 10                 # before it starts again; longer each time while it keeps failing
ACTIONS = ("install", "remove", "start", "stop", "restart", "status")


def _python(name: str) -> Path:
    """Of the environment this runs in."""
    return Path(sys.executable).with_name(name)


# ---------------------------------------------------------------- sign-in --
def registered() -> str:
    """The command Windows runs at sign-in, or ""."""
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
            return winreg.QueryValueEx(k, NAME)[0]
    except FileNotFoundError:
        return ""


def register(on: bool) -> None:
    import winreg
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as k:
        if on:
            command = subprocess.list2cmdline([str(_python("pythonw.exe")), str(SCRIPT)])
            if len(command) > 260:           # Windows ignores longer ones
                raise SystemExit("error: the path of this folder is too long for Windows' sign-in programs; move it to a shorter one")
            winreg.SetValueEx(k, NAME, 0, winreg.REG_SZ, command)
        elif registered():
            winreg.DeleteValue(k, NAME)


# ----------------------------------------------------------------- process --
def running() -> int | None:
    """The service's process. It holds a lock on its file, so an old number in there doesn't count."""
    try:
        with open(PID, "r+") as fh:
            try:
                HOST.lock(fh)
            except BlockingIOError:
                return int(fh.read() or 0) or None
            HOST.unlock(fh)
    except (OSError, ValueError):
        pass
    return None


def _until(cond, seconds: float = 10) -> bool:
    end = time.time() + seconds
    while not cond():
        if time.time() > end:
            return False
        time.sleep(0.1)
    return True


def start() -> None:
    """Not tied to this process, which ends right away."""
    if running():
        return
    subprocess.Popen([str(_python("pythonw.exe")), str(SCRIPT)], cwd=CLI_DIR, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
    if not _until(running):
        raise SystemExit(f"error: the service didn't start; see {LOG}")


def stop() -> None:
    """Its job object ends the provider and the engine with it."""
    if pid := running():
        HOST.end(pid, kill=True)
        if not _until(lambda: not running()):
            raise SystemExit(f"error: the service (pid {pid}) didn't end")


def serve() -> None:
    """background.pyw: until the provider ends by itself without an error."""
    PID.parent.mkdir(parents=True, exist_ok=True)
    with open(PID, "a+") as fh:
        try:
            HOST.lock(fh)
        except BlockingIOError:
            return                           # one is enough
        fh.truncate(0)
        fh.write(str(os.getpid()))
        fh.flush()
        env = {**os.environ, "PYTHONPATH": str(CLI_DIR), "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
        pause = PAUSE_S
        while True:
            if LOG.is_file() and LOG.stat().st_size > LOG_MAX:
                HOST.replace(LOG, LOG.with_suffix(".log.1"))
            how = HOST.spawn(group=True, tied=True)
            how["creationflags"] |= subprocess.CREATE_NO_WINDOW          # a hidden console, which everything it starts shares
            began = time.time()
            with open(LOG, "ab") as out:
                rc = subprocess.Popen([str(_python("python.exe")), "-m", "localai_cli", "--headless", "--quiet"], cwd=CLI_DIR, env=env,
                                      stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, **how).wait()
            if rc == 0:
                return
            pause = PAUSE_S if time.time() - began > 60 else pause
            time.sleep(pause)
            pause = min(pause * 2, 60)


# ------------------------------------------------------------ command line --
def status() -> str:
    if not registered():
        return f"not installed ({HOST.service.format('install')})"
    pid = running()
    return (f"running (pid {pid})" if pid else "stopped") + f"; starts when you sign in; log: {LOG}"


def command(action: str) -> None:
    if action == "install":
        if not _python("pythonw.exe").is_file():
            raise SystemExit(f"error: the Python environment is missing: run {HOST.installer} first")
        register(True)
    elif action != "remove" and not registered():
        print(f"The service is {status()}")
        sys.exit(0 if action == "status" else 1)
    if action in ("remove", "stop", "restart", "install"):       # install again: with the files as they are now
        stop()
    if action == "remove":
        register(False)
        print("Removed the background service.")
        return
    if action in ("install", "start", "restart"):
        start()
    print(f"The service is {status()}")
