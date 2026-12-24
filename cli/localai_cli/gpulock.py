"""One long job at a time may have the GPU to itself: converting a model needs all of its memory for hours.

The lock belongs to the open file, so it also works between the UI and the command line, and the system
frees it when a process ends in any way.
"""
from __future__ import annotations

import contextlib
import fcntl
from collections.abc import Iterator

from .config import DATA_DIR

LOCK = DATA_DIR / "gpu-job.lock"


@contextlib.contextmanager
def hold(what: str) -> Iterator[None]:
    """Keep the GPU for `what` until the block ends. BlockingIOError when another job has it."""
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fh.truncate(0)
        fh.write(what)
        fh.flush()
        yield


def holder() -> str:
    """What has the GPU now, or ""."""
    try:
        with open(LOCK) as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return fh.read().strip() or "another job"
    except OSError:
        pass
    return ""
