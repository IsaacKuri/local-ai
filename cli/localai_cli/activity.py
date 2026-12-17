"""Activity log: one line per change to what is installed or stored (engine installs, updates
and uninstalls, model downloads, verifications and deletes, CLI updates and rollbacks).

The UI, headless commands and the engine helpers (when run by hand) write to the same file,
so afterwards it is clear what changed on disk, when, and from where. Lines are plain text;
the file rotates at ROTATE_BYTES (one previous file kept as activity.log.1).
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from .config import DATA_DIR

LOG = DATA_DIR / "activity.log"
ROTATE_BYTES = 2 << 20
_lock = threading.Lock()


def _size(n: float | None) -> str:
    if not n:
        return ""
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return ""


def record(action: str, what: str, *, engine: str = "", size: float | None = None, path: Path | str | None = None,
           result: str = "ok", detail: str = "", source: str = "ui") -> None:
    """Append one line. Never raises: a full disk must not break a delete or an install."""
    home = str(Path.home())
    parts = [time.strftime("%Y-%m-%d %H:%M:%S"), f"{source:8}", f"{result:9}", f"{action:10}", f"{engine or '-':10}", what]
    if size:
        parts.append(f"[{_size(size)}]")
    if path:
        parts.append(str(path).replace(home, "~"))
    if detail:
        parts.append(f"— {' '.join(detail.split())[:300]}")
    line = "  ".join(parts) + "\n"
    try:
        with _lock:
            LOG.parent.mkdir(parents=True, exist_ok=True)
            if LOG.exists() and LOG.stat().st_size > ROTATE_BYTES:
                os.replace(LOG, LOG.with_suffix(".log.1"))
            with open(LOG, "a", encoding="utf-8") as fh:
                fh.write(line)
    except OSError:
        pass


def tail(n: int = 5) -> list[str]:
    """The last n lines, newest last."""
    try:
        with open(LOG, encoding="utf-8", errors="replace") as fh:
            return [line.rstrip("\n") for line in fh.readlines()[-n:]]
    except OSError:
        return []
