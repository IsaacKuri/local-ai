"""What depends on the operating system: one class per platform, and HOST, the one this program runs on.

    linux.py    native Linux
    wsl.py      WSL2: Linux plus what is different there

The rest of the code asks HOST instead of testing for a platform itself. A platform that works differently gets its own
class with the same methods. Nothing here imports other modules of the program.
"""
from __future__ import annotations

import sys
from pathlib import Path


def _detect():
    if sys.platform == "win32":
        raise SystemExit("error: ik-local-ai-cli doesn't run on Windows itself yet; run it in WSL2 (docs/WSL2.md)")
    from .linux import Linux
    from .wsl import Wsl
    try:
        return Wsl() if "microsoft" in Path("/proc/version").read_text().lower() else Linux()
    except OSError:
        return Linux()


HOST = _detect()
