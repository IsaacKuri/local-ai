"""Free disk space, also under WSL.

WSL's Linux disk is a file (ext4.vhdx) on a Windows drive. It grows as it fills, up to a size it reports
as the disk's size (1 TB by default), so Linux can show hundreds of GiB free that the Windows drive doesn't have.
It doesn't shrink when files are deleted: Linux reuses that space, but Windows gets it back only when the file
is compacted (wsl-settings.MD, "Disk space") [ref: wsl-compact].
"""
from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import is_wsl

GIB = 1 << 30
SLACK_GIB = 50              # tell the user from here on
SLACK_LOW_GIB = 10          # already from here when the Windows drive is nearly full
DRIVE_LOW = 0.10


def host_disk_uncached() -> Path | None:
    """The file on a mounted Windows drive that is this distribution's disk (None: not WSL, or not known)."""
    name = os.environ.get("WSL_DISTRO_NAME", "")
    if not is_wsl() or not re.fullmatch(r"[\w .-]+", name):
        return None
    script = ("Get-ChildItem HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Lxss | Get-ItemProperty | "
              f"Where-Object DistributionName -eq '{name}' | ForEach-Object {{ $_.BasePath + '|' + $_.VhdFileName }}")
    try:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], text=True,
                             capture_output=True, timeout=20, stdin=subprocess.DEVNULL, errors="replace").stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"([A-Za-z]):\\([^|\r\n]*)\|([^\r\n]*)", out)
    if not m or not Path(f"/mnt/{m[1].lower()}").is_mount():
        return None
    return Path(f"/mnt/{m[1].lower()}", *m[2].split("\\"), m[3].strip() or "ext4.vhdx")


@functools.cache
def host_disk() -> Path | None:
    return host_disk_uncached()


@dataclass(frozen=True)
class WslDisk:
    distro: str
    file: Path
    file_bytes: int         # what the file takes on the Windows drive
    used_bytes: int         # what Linux has in it
    drive_free: int
    drive_total: int

    @property
    def slack(self) -> int:
        """Space in the file that Linux doesn't use: Linux can reuse it, Windows could get it back."""
        return max(0, self.file_bytes - self.used_bytes)

    @property
    def excessive(self) -> bool:
        low = self.drive_free < DRIVE_LOW * self.drive_total
        return self.slack >= (SLACK_LOW_GIB if low else SLACK_GIB) * GIB

    @property
    def drive(self) -> str:
        return f"{self.file.parts[2].upper()}:"

    @property
    def summary(self) -> str:
        return (f"WSL's disk file takes {self.file_bytes / GIB:.0f} GiB on {self.drive} but holds "
                f"{self.used_bytes / GIB:.0f} GiB: Windows could get back about {self.slack / GIB:.0f} GiB")

    @property
    def commands(self) -> str:
        name = f'"{self.distro}"' if " " in self.distro else self.distro
        return f"wsl --shutdown\nwsl --manage {name} --compact"


def wsl_disk() -> WslDisk | None:
    """Sizes of this distribution's disk file (None: not WSL, or the file can't be read)."""
    f = host_disk()
    if not f:
        return None
    try:
        size, linux, drive = f.stat().st_size, shutil.disk_usage("/"), shutil.disk_usage(Path(*f.parts[:3]))
    except OSError:
        return None
    return WslDisk(os.environ["WSL_DISTRO_NAME"], f, size, linux.used, drive.free, drive.total)


def free_bytes(path: Path) -> int:
    """What can really be written at `path`. Under WSL: the unused space in the disk file plus what the Windows
    drive has left for it to grow, if that is less than Linux reports."""
    while not path.exists():
        path = path.parent
    free = shutil.disk_usage(path).free
    if os.stat(path).st_dev == os.stat("/").st_dev and (d := wsl_disk()):
        free = min(free, d.drive_free + d.slack)
    return free


WARNINGS = (
    "It stops everything in WSL: this program, engines, downloads, other distributions and Docker Desktop. "
    "Save your work and close them first.",
    "Back up what you can't replace (push your commits). Compacting keeps your files, but it rewrites the disk file.",
    "Don't turn off the PC, start WSL or stop the command while it runs. It takes minutes, longer on a hard disk.",
    "Don't turn on sparse mode (--set-sparse) instead: WSL's own warning is possible data corruption.",
)


def shrink_help(d: WslDisk) -> str:
    """What to run, and what to know first. The user runs it: WSL can't compact the disk it is running from."""
    return (f"{d.summary}.\n\nLinux reuses that space, but Windows doesn't get it back by itself.\n\nBefore you start\n"
            + "\n".join(f"  • {w}" for w in WARNINGS)
            + "\n\nThen, in PowerShell on Windows (no administrator needed)\n\n"
            + "\n".join(f"    {c}" for c in d.commands.splitlines())
            + "\n\nIf --compact isn't recognized, run `wsl --update` first. Details: wsl-settings.MD, \"Disk space\".")
