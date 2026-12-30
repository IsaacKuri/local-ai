"""WSL2: Linux on a Windows PC. The graphics driver, the desktop and the network belong to Windows.

What engines need there is in lib/wsl.sh and helper.py, the reasons are in docs/WSL2.md.
"""
from __future__ import annotations

import shutil

from .linux import Linux, output


class Wsl(Linux):
    id = "wsl"
    label = "WSL2"
    windows_driver = True

    @property
    def windows_tools(self) -> bool:
        return shutil.which("powershell.exe") is not None

    def powershell(self, script: str) -> list[str]:
        """The command that runs a script in Windows' PowerShell."""
        return ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script]

    def driver_version(self, pci: str) -> str:
        rows = output(*self.powershell("Get-CimInstance Win32_VideoController | ForEach-Object { $_.PNPDeviceID + '|' + $_.DriverVersion }"))
        vendor, _, device = pci.upper().partition(":")
        return next((r.split("|")[1].strip() for r in rows.splitlines() if f"VEN_{vendor}&DEV_{device}" in r.upper()), "")

    _openers = (["wslview"], ["explorer.exe"])
    _clipboards = ((["clip.exe"], "utf-16-le"), *Linux._clipboards)

    def desktop_path(self, path: str) -> str:
        return output("wslpath", "-w", path) or path
