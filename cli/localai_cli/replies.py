"""What the engine is writing right now: the text of the last replies, for the Live output view.

Kept in memory only (never in a log or a file) and capped, because it holds the user's conversations.
The provider reads every reply anyway to check it, so recording costs a list append per event.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

KEEP = 20                 # replies
MAX_CHARS = 64 * 1024     # per reply; the oldest text goes first
PIECE = 2000              # text is stored in pieces of about this size


@dataclass
class Reply:
    n: int
    model: str
    path: str
    asked: str                          # the start of the last user message
    t0: float = field(default_factory=time.time)
    t_first: float = 0.0
    t_end: float = 0.0                  # 0 = still running
    parts: list[list[str]] = field(default_factory=list)   # [kind, text]; kind: text | reasoning | tool | note
    chars: int = 0                      # everything written, including what was dropped
    kept: int = 0
    note: str = ""                      # why it ended early
    odd: bool = False                   # the text looks like garbage
    version: int = 0                    # grows with every change

    @property
    def running(self) -> bool:
        return not self.t_end


class Tape:
    """The last replies, newest last. Written by the provider's thread, read by the UI's."""

    def __init__(self) -> None:
        self._replies: deque[Reply] = deque(maxlen=KEEP)
        self._lock = threading.Lock()
        self._n = 0

    def start(self, model: str, path: str, asked: str) -> Reply:
        with self._lock:
            self._n += 1
            r = Reply(self._n, model, path, asked)
            self._replies.append(r)
            return r

    def write(self, r: Reply, parts: list[tuple[str, str]]) -> None:
        with self._lock:
            for kind, text in parts:
                if not text:
                    continue
                r.t_first = r.t_first or time.time()
                r.chars += len(text)
                r.kept += len(text)
                if r.parts and r.parts[-1][0] == kind and len(r.parts[-1][1]) < PIECE:
                    r.parts[-1][1] += text
                else:
                    r.parts.append([kind, text])
            while r.kept > MAX_CHARS and len(r.parts) > 1:
                r.kept -= len(r.parts.pop(0)[1])
            if r.kept > MAX_CHARS:                    # one huge piece (a reply that wasn't streamed)
                r.parts[0][1] = r.parts[0][1][-MAX_CHARS:]
                r.kept = MAX_CHARS
            r.version += 1

    def end(self, r: Reply, note: str = "") -> None:
        with self._lock:
            r.t_end = r.t_end or time.time()
            r.note = r.note or note
            r.version += 1

    def list(self) -> list[Reply]:
        with self._lock:
            return list(self._replies)

    def text(self, r: Reply, last: int = MAX_CHARS) -> list[tuple[str, str]]:
        """A copy of the last `last` characters."""
        with self._lock:
            out: list[tuple[str, str]] = []
            for kind, text in reversed(r.parts):
                if last <= 0:
                    break
                out.append((kind, text[-last:]))
                last -= len(text)
            return out[::-1]


def asked(data: dict) -> str:
    """The start of the last user message of a request (OpenAI chat, completions, Responses, Messages)."""
    def plain(v) -> str:
        if isinstance(v, str):
            return v
        if isinstance(v, list):
            return " ".join(p if isinstance(p, str) else str(p.get("text") or "") for p in v if isinstance(p, (str, dict)))
        return ""
    msgs = data.get("messages") or data.get("input") or data.get("prompt") or ""
    if isinstance(msgs, list):
        users = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
        msgs = users[-1].get("content") if users else msgs
    return " ".join(plain(msgs)[:400].split())[:120]
