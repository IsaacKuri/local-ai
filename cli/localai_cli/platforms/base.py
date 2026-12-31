"""What several platforms share."""
from __future__ import annotations

import subprocess


def output(*cmd: str) -> str:
    """What a command prints, or "" when it can't run."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=20, stdin=subprocess.DEVNULL).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


class WindowsDriver:
    """The graphics driver, the desktop and the network belong to Windows: WSL2 and Windows itself."""
    windows_driver = True
    windows_network = True

    def powershell(self, script: str) -> list[str]:
        """The command that runs a script in Windows' PowerShell."""
        return ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script]

    def driver_version(self, pci: str) -> str:
        rows = output(*self.powershell("Get-CimInstance Win32_VideoController | ForEach-Object { $_.PNPDeviceID + '|' + $_.DriverVersion }"))
        vendor, _, device = pci.upper().partition(":")
        return next((r.split("|")[1].strip() for r in rows.splitlines() if f"VEN_{vendor}&DEV_{device}" in r.upper()), "")
