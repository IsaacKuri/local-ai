"""Native Linux."""
from __future__ import annotations

import ctypes
import fcntl
import os
import re
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .base import output

PR_SET_PDEATHSIG = 1
# Engines open many GPU handles. Under WSL, xe-serve's first big Level Zero
# allocation fails with OUT_OF_DEVICE_MEMORY (0x70000003) when the soft open-file
# limit is systemd's default 1024; interactive WSL shells use 10240 and work.
NOFILE_MIN, NOFILE_MAX = 10240, 65536


def _tie_to_parent() -> None:  # runs in the child between fork and exec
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


class Linux:
    id = "linux"                     # as in `platforms` of deps.toml and [[patch]]
    label = "native Linux"
    windows_driver = False           # the graphics driver, and what it measures, belong to Windows
    windows_tools = False            # powershell.exe can be called
    windows_network = False          # other devices reach this PC through Windows (lanwin.py)
    installer = "./install.sh"
    exe = ""                         # what program files end with
    venv_bin = "bin"                 # the folder with the programs of a Python environment
    opencl = "libOpenCL.so.1"
    reuse_address = True             # a port that was just closed can be used again at once
    service = "systemctl --user {} ik-local-ai"
    port_users = "another ik-local-ai-cli, e.g. the background service: systemctl --user stop ik-local-ai"
    editor_waits = True              # the editor's command ends when the file is closed
    exit_signals = (signal.SIGHUP, signal.SIGTERM)       # besides Ctrl+C

    def prepare(self) -> None:
        """Called first by every program of ours."""

    def install_cmd(self, repo: Path, *args: str) -> list[str]:
        return [str(repo / "install.sh"), *args]

    # ------------------------------------------------------------ processes --
    def spawn(self, group: bool = False, tied: bool = False) -> dict:
        """Arguments for subprocess.Popen. group: the child leads a group of its own, for end_group. tied: it is stopped
        when this process ends in any way, even by a kill. The *thread* that starts a tied child must live as long."""
        return {"start_new_session": group, "preexec_fn": _tie_to_parent if tied else None}

    def end_group(self, pid: int, kill: bool = False) -> None:
        """Stop a child started with group=True and everything it started. OSError when it is gone already."""
        os.killpg(pid, signal.SIGKILL if kill else signal.SIGTERM)

    def end(self, pid: int, kill: bool = False) -> None:
        """Stop one process, if it is still there."""
        try:
            os.kill(pid, signal.SIGKILL if kill else signal.SIGTERM)
        except OSError:
            pass

    def become(self, argv: list[str]) -> None:
        """Replace this process by the command: it keeps the pid, so signals reach it."""
        sys.stdout.flush()
        sys.stderr.flush()
        for name in ("SIGPIPE", "SIGXFSZ"):              # Python ignores these, and the command would inherit that
            signal.signal(getattr(signal, name), signal.SIG_DFL)
        os.execvp(argv[0], argv)

    def port_pids(self, port: int) -> list[int]:
        """The processes of this user that listen on the port."""
        try:
            out = subprocess.run(["ss", "-ltnpH", f"sport = :{port}"], capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.TimeoutExpired):
            return []
        return list(dict.fromkeys(int(p) for p in re.findall(r"\bpid=(\d+)", out)))

    def port_pid(self, port: int) -> int | None:
        return next(iter(self.port_pids(port)), None)

    def command(self, pid: int) -> list[str]:
        """The arguments and the program file of a process ([] when it is gone)."""
        try:
            args = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
            return [*args, os.readlink(f"/proc/{pid}/exe")]
        except OSError:
            return []

    def _stat(self, pid: int) -> list[str]:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()

    def started_at(self, pid: int) -> float:
        try:
            uptime = float(Path("/proc/uptime").read_text().split()[0])
            return time.time() - uptime + int(self._stat(pid)[19]) / os.sysconf("SC_CLK_TCK")
        except (OSError, ValueError, IndexError):
            return 0.0

    def usage(self, pid: int) -> tuple[float, float] | None:
        """(GiB of RAM, seconds of processor time) of a process, or None when it is gone."""
        try:
            m = re.search(r"VmRSS:\s+(\d+)", Path(f"/proc/{pid}/status").read_text())
            f = self._stat(pid)
            return int(m[1]) * 1024 / 2**30 if m else 0.0, (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
        except (OSError, ValueError, IndexError):
            return None

    # ---------------------------------------------------------------- files --
    def folders(self) -> tuple[Path, Path, Path]:
        """Where programs keep (settings, data, caches) of this user."""
        home = Path.home()
        return (Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config"), Path(os.environ.get("XDG_DATA_HOME") or home / ".local/share"),
                Path(os.environ.get("XDG_CACHE_HOME") or home / ".cache"))

    def lock(self, fh, shared: bool = False, wait: bool = False) -> None:
        """Lock an open file against other processes; closing it, or the end of the process, frees it.
        BlockingIOError when another one has it, unless `wait`."""
        fcntl.flock(fh, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | (0 if wait else fcntl.LOCK_NB))

    def unlock(self, fh) -> None:
        fcntl.flock(fh, fcntl.LOCK_UN)

    def replace(self, new: Path, old: Path) -> None:
        """Put a finished file in the place of another one, at once."""
        os.replace(new, old)

    def read_text(self, path: Path) -> str:
        """The text of a file that others may replace at any time."""
        return path.read_text()

    def is_link(self, path: Path) -> bool:
        return path.is_symlink()

    def remove(self, path: Path) -> None:
        """Delete a file, a folder with all in it, or a link (never what it points to)."""
        shutil.rmtree(path) if path.is_dir() and not self.is_link(path) else path.unlink()

    def append_to(self, path: Path):
        """A log file, opened for adding to its end."""
        return open(path, "a", encoding="utf-8", errors="replace")

    def point(self, link: Path, target: Path) -> None:
        """Make `link` lead to the folder. Atomic: there is a valid link at every moment."""
        tmp = link.with_name(f".{link.name}.new")
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(target)
        tmp.replace(link)

    def dir_size(self, path: Path) -> int:
        """Bytes in a folder or a file, links followed. ValueError or OSError when it can't be read."""
        return int((subprocess.run(["du", "-sbL", str(path)], capture_output=True, text=True, timeout=120).stdout.split() or [""])[0])

    def open_direct(self, path: Path) -> tuple[int, bool]:
        """(file, whether it is read without the system's cache)"""
        try:
            return os.open(path, os.O_RDONLY | os.O_DIRECT), True
        except OSError:                              # a file system without direct reads
            fd = os.open(path, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            return fd, False

    def read_at(self, fd: int, buf, offset: int) -> int:
        return os.preadv(fd, [buf], offset)

    # -------------------------------------------------------------- machine --
    def libc(self):
        return ctypes.CDLL(None)

    def mem_gib(self) -> tuple[float, float]:
        """(available, total) host RAM."""
        v = {"MemAvailable": 0.0, "MemTotal": 0.0}
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                k, _, rest = line.partition(":")
                if k in v:
                    v[k] = int(rest.split()[0]) / 2**20
        except (OSError, ValueError, IndexError):
            pass
        return v["MemAvailable"], v["MemTotal"]

    def cpu(self) -> tuple[str, list[str]]:
        """(name, instruction set flags) of the processor."""
        try:
            text = Path("/proc/cpuinfo").read_text()
        except OSError:
            return "", []
        name, flags = (re.search(rf"(?m)^{k}\s*:[ \t]*(.*)$", text) for k in ("model name", "flags"))
        return name[1].strip() if name else "", flags[1].split() if flags else []

    def cores(self) -> int:
        """The processor threads this process may use."""
        return len(os.sched_getaffinity(0))

    def driver_version(self, pci: str) -> str:
        """The version of the graphics driver of a card (vendor:device). It comes with the kernel."""
        return f"kernel {output('uname', '-r')}"

    # -------------------------------------------------------------- desktop --
    def editor(self) -> list[str]:
        """The command that edits a text file."""
        return shlex.split(os.environ.get("VISUAL") or os.environ.get("EDITOR") or ("nano" if shutil.which("nano") else "vi"))

    _openers = (["xdg-open"],)
    _clipboards = ((["wl-copy"], "utf-8"), (["xclip", "-selection", "clipboard"], "utf-8"))

    def desktop_path(self, path: str) -> str:
        """A file's path as the desktop's programs know it."""
        return path

    def open(self, target: str) -> bool:
        """Open an address or a file in the browser. False when nothing here can."""
        for cmd in self._openers:
            if shutil.which(cmd[0]):
                try:
                    subprocess.Popen([*cmd, target], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, **self.spawn(group=True))
                    return True
                except OSError:
                    continue
        return False

    def copy(self, text: str) -> bool:
        """Put text on the clipboard. False when nothing here can."""
        for cmd, encoding in self._clipboards:
            if shutil.which(cmd[0]):
                try:
                    subprocess.run(cmd, input=text.encode(encoding), timeout=5, check=True)
                    return True
                except (OSError, subprocess.SubprocessError):
                    continue
        return False
