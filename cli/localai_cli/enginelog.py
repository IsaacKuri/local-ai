"""Persistent per-engine debug log: `engines/<id>/logs/engine.log`.

Everything an engine does goes here, tagged and timestamped: server output (every start,
reload and exit), builds, downloads, verifications and uninstalls. The per-run files
(server.log, install.log, models.log) are views of the latest run; this file keeps the
history, so an engine that failed yesterday can still be debugged today.

Line format (one per output line, ANSI colours stripped):

    2026-12-17 18:10:12.345 E [server] Level Zero error 0x70000001 in d2h

Level is I (info), W (warning) or E (error); `grep ' E \\['` finds the errors.

Size: each file is capped at IK_ENGINE_LOG_MAX_MB (default 100 MiB); when full it is
rotated, keeping IK_ENGINE_LOG_FILES files in total (default 3: engine.log, .1, .2).
Rotation is safe across processes (the UI, a headless run and a helper started by hand
may write at the same time): writers hold an flock and reopen when the file was rotated.

Standard library only; also runnable as a script so the shell helpers can use it:
    some-command 2>&1 | python3 enginelog.py tee <file> <source>
"""
from __future__ import annotations

import fcntl
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

NAME = "engine.log"
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
# Errors: what engines, drivers and runtimes print when something really went wrong.
# Kept specific: "error" alone matches too much harmless text (e.g. "-Werror", "0 errors").
ERROR_RE = re.compile(
    r"\b(error|fatal|panic|abort(ed)?|segmentation fault|segfault|core dumped|traceback|exception|"
    r"out of memory|oom|cannot allocate|failed|failure|killed|device lost|not found|permission denied|"
    r"no such file)\b|\bERROR\b|^E\d{4}|exited with (code )?[1-9]",
    re.I)
NOT_ERROR_RE = re.compile(r"\b(0 errors?|no errors?|-Werror|error_?handling|on_error|errors?=0|"
                          r"warning: .*deprecated)\b", re.I)
WARN_RE = re.compile(r"\bwarn(ing)?\b|\bdeprecated\b", re.I)
ENGINE_LEVEL_RE = re.compile(r"^\d+\.\d+\.\d+\.\d+ ([IWE]) ")   # llama.cpp's own "0.04.341.864 E ..." prefix
LINE_RE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}) ([IWE]) \[([^\]]*)\] ?(.*)$")


def max_bytes() -> int:
    try:
        return max(1, int(float(os.environ.get("IK_ENGINE_LOG_MAX_MB", "100")) * 2**20))
    except ValueError:
        return 100 * 2**20


def keep_files() -> int:
    try:
        return max(1, int(os.environ.get("IK_ENGINE_LOG_FILES", "3")))
    except ValueError:
        return 3


def level(text: str) -> str:
    if m := ENGINE_LEVEL_RE.match(text):     # the engine said which level it is
        return m[1]
    if WARN_RE.search(text):            # "warning: x not found" is a warning, not an error
        return "W"
    if ERROR_RE.search(text) and not NOT_ERROR_RE.search(text):
        return "E"
    return "I"


def files(path: Path) -> list[Path]:
    """The log and its rotated files, newest first (only those that exist)."""
    out = [path] + [path.with_name(f"{path.name}.{i}") for i in range(1, keep_files())]
    return [p for p in out if p.exists()]


class RotatingLog:
    """Append-only log file capped in size, rotated across `keep` files. Thread- and process-safe."""

    def __init__(self, path: Path, cap: int | None = None, keep: int | None = None, stamp: bool = True):
        self.path = Path(path)
        self.cap = cap or max_bytes()
        self.keep = keep or keep_files()
        self.stamp = stamp
        self._lock = threading.Lock()
        self._fh = None
        self._ino = None
        self._writes = 0

    # -- file handling
    def _open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8", errors="replace")
        self._ino = os.fstat(self._fh.fileno()).st_ino

    def _rotate(self) -> None:
        """Called with the flock held: shift .1 -> .2 …, current -> .1, drop the oldest."""
        last = self.path.with_name(f"{self.path.name}.{self.keep - 1}") if self.keep > 1 else self.path
        if self.keep == 1:
            self.path.unlink(missing_ok=True)
        else:
            last.unlink(missing_ok=True)
            for i in range(self.keep - 2, 0, -1):
                src = self.path.with_name(f"{self.path.name}.{i}")
                if src.exists():
                    src.rename(self.path.with_name(f"{self.path.name}.{i + 1}"))
            if self.path.exists():
                self.path.rename(self.path.with_name(f"{self.path.name}.1"))
        self._fh.close()
        self._open()

    def _check(self, incoming: int) -> None:
        """Reopen if another process rotated the file; rotate if this write would cross the cap."""
        try:
            st = os.stat(self.path)
        except FileNotFoundError:
            self._fh.close()
            self._open()
            return
        if st.st_ino != self._ino:
            self._fh.close()
            self._open()
            st = os.stat(self.path)
        if st.st_size and st.st_size + incoming > self.cap:
            self._rotate()

    # -- writing
    def format(self, source: str, text: str, lvl: str | None = None) -> str:
        text = ANSI_RE.sub("", text.rstrip("\n")).replace("\r", "")
        if not self.stamp:
            return text + "\n"
        now = time.time()
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)) + f".{int(now % 1 * 1000):03d}"
        return f"{ts} {lvl or level(text)} [{source}] {text}\n"

    def write_lines(self, source: str, lines: list[str], lvl: str | None = None) -> None:
        if not lines:
            return
        data = "".join(self.format(source, ln, lvl) for ln in lines)
        with self._lock:
            try:
                if self._fh is None:
                    self._open()
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)
                try:
                    self._check(len(data.encode("utf-8", "replace")))
                    self._fh.write(data)
                    self._fh.flush()
                finally:
                    if self._fh:
                        fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass        # a full disk or a read-only checkout must never break the engine or the UI

    def write(self, source: str, text: str, lvl: str | None = None) -> None:
        self.write_lines(source, [text], lvl)

    def close(self) -> None:
        with self._lock:
            if self._fh:
                self._fh.close()
                self._fh = None


_logs: dict[Path, RotatingLog] = {}
_logs_lock = threading.Lock()


def for_dir(log_dir: Path) -> RotatingLog:
    """The shared engine log of an engine's logs/ folder (one writer per file in this process)."""
    path = (Path(log_dir) / NAME).resolve()
    with _logs_lock:
        if path not in _logs:
            _logs[path] = RotatingLog(path)
        return _logs[path]


# ------------------------------------------------------------------ reading --
@dataclass
class Entry:
    time: str
    level: str
    source: str
    text: str
    file: Path

    def __str__(self) -> str:
        return f"{self.time} {self.level} [{self.source}] {self.text}"


def read(path: Path, errors_only: bool = False, source: str | None = None, since: str | None = None,
         limit: int = 200) -> list[Entry]:
    """The last `limit` entries across the log and its rotated files, oldest first."""
    out: list[Entry] = []
    for f in files(Path(path)):                    # newest file first
        try:
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        chunk: list[Entry] = []
        for ln in lines:
            m = LINE_RE.match(ln)
            if not m:
                continue
            e = Entry(m[1], m[2], m[3], m[4], f)
            if errors_only and e.level != "E":
                continue
            if source and not e.source.startswith(source):
                continue
            if since and e.time < since:
                continue
            chunk.append(e)
        out = chunk + out
        if len(out) >= limit:
            break
    return out[-limit:]


def last_error(lines: list[str]) -> str:
    """The most telling error line among recent output (for crash and failure messages)."""
    errs = [ANSI_RE.sub("", ln).strip() for ln in lines if level(ANSI_RE.sub("", ln)) == "E"]
    errs = [e for e in errs if e and not e.startswith("===")]
    if not errs:
        return ""
    # prefer the root cause over the generic trailer ("exited with code 1", "Aborted")
    generic = re.compile(r"exited with|^aborted|core dumped|^error: process", re.I)
    specific = [e for e in errs if not generic.search(e)]
    return (specific or errs)[-1][:300]


# ------------------------------------------------------------------- script --
def _tee(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: enginelog.py tee <file> <source>", file=sys.stderr)
        return 2
    log = RotatingLog(Path(argv[0]))
    src = argv[1]
    rest, out = b"", sys.stdout.buffer
    # As it comes, not by line: a question has no line end. Engines may also print bytes that aren't UTF-8.
    while chunk := sys.stdin.buffer.read1(1 << 16):
        if out:
            try:
                out.write(chunk)
                out.flush()
            except OSError:
                out = None                  # the terminal is gone; the writer must not block
        *lines, rest = re.split(rb"\r\n|\r|\n", rest + chunk)
        for line in filter(None, lines):
            log.write(src, line.decode(errors="replace") + "\n")
    if rest:
        log.write(src, rest.decode(errors="replace") + "\n")
    log.close()
    return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["tee"]:
        return _tee(argv[1:])
    if argv[:1] == ["write"] and len(argv) >= 4:          # write <file> <source> <text...>
        RotatingLog(Path(argv[1])).write(argv[2], " ".join(argv[3:]))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
