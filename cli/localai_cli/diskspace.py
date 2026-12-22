"""Free disk space, also under WSL.

WSL's Linux disk is a file (ext4.vhdx) on a Windows drive. It grows as it fills, up to a size it reports
as the disk's size (1 TB by default), so Linux can show hundreds of GiB free that the Windows drive doesn't have.
"""
from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
from pathlib import Path

from .config import is_wsl


@functools.cache
def host_drive() -> Path | None:
    """The mounted Windows drive that holds this distribution's disk (None: not WSL, or not known)."""
    name = os.environ.get("WSL_DISTRO_NAME", "")
    if not is_wsl() or not re.fullmatch(r"[\w .-]+", name):
        return None
    script = ("Get-ChildItem HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Lxss | Get-ItemProperty | "
              f"Where-Object DistributionName -eq '{name}' | ForEach-Object BasePath")
    try:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], text=True,
                             capture_output=True, timeout=20, stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"([A-Za-z]):\\", out)
    drive = Path(f"/mnt/{m[1].lower()}") if m else None
    return drive if drive and drive.is_mount() else None


def free_bytes(path: Path) -> int:
    """What can really be written at `path`: the smaller of what Linux and the Windows drive have left."""
    while not path.exists():
        path = path.parent
    free = shutil.disk_usage(path).free
    if os.stat(path).st_dev == os.stat("/").st_dev and (drive := host_drive()):
        free = min(free, shutil.disk_usage(drive).free)
    return free
