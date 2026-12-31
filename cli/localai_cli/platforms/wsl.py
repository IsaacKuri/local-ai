"""WSL2: Linux on a Windows PC. The graphics driver, the desktop and the network belong to Windows.

What engines need there is in helper.py, the reasons are in docs/WSL2.md.
"""
from __future__ import annotations

import shutil

from .base import WindowsDriver, output
from .linux import Linux


class Wsl(WindowsDriver, Linux):
    id = "wsl"
    label = "WSL2"

    @property
    def windows_tools(self) -> bool:
        return shutil.which("powershell.exe") is not None

    _openers = (["wslview"], ["explorer.exe"])
    _clipboards = ((["clip.exe"], "utf-16-le"), *Linux._clipboards)

    def desktop_path(self, path: str) -> str:
        return output("wslpath", "-w", path) or path
