"""Is the engine still well? Noise in replies, stalls and crash loops.

An engine can break without crashing: `/health` stays green while every reply is noise
[ref: m-muse-noise], or a request never ends. The provider watches replies with these pieces;
when one trips, the reply ends with an error and the engine is unloaded, so the next request
starts it fresh.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import AsyncIterator, Awaitable, Callable

WINDOW = 256                      # characters looked at together
MIN_BAD, MAX_SHARE = 48, 0.20     # noise: this many unreadable characters and this share of the window
SAME_RUN, SAME_REPLY = 1000, 200  # one character over and over: inside a reply, or as the whole reply
EMPTY_TOKENS = 64                 # a finished reply of this many tokens without any text
HOLLOW_TOKENS, HOLLOW_CHECK_S = 8192, 5   # a running reply: tokens without new text (an engine may hold a tool call
                                          # back until it is whole, so this is generous)
HOLLOW_MOVED = 3000                       # the same once GPU memory was moved while the reply ran
CRASH_WINDOW_S, CRASH_MAX = 600, 3
CRASH_WAIT_S = (0, 15)            # pause before the 1st and 2nd automatic reload after a failure

STALL_CHOICES = [0, 5, 10, 20, 30]            # minutes without new text once a reply has started (0 = off)
FIRST_CHOICES = [0, 30, 60, 120]              # minutes until the first text (long prompts take a while)


@dataclass
class Watch:
    """Reply checks (settings.json `reply_checks`)."""
    noise: bool = True
    stall_min: int = 10
    first_min: int = 60
    selftest: bool = True            # ask the model known questions when it may be damaged (selftest.py)

    @classmethod
    def from_dict(cls, d: object) -> "Watch":
        w = cls()
        if isinstance(d, dict):
            w.noise, w.selftest = bool(d.get("noise", w.noise)), bool(d.get("selftest", w.selftest))
            for k in ("stall_min", "first_min"):
                v = d.get(k, getattr(w, k))
                if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 24 * 60:
                    setattr(w, k, v)
        return w

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        parts = (["self-test"] if self.selftest else []) + (["unreadable output"] if self.noise else [])
        parts += [f"stall {self.stall_min} min"] if self.stall_min else []
        parts += [f"first text {self.first_min} min"] if self.first_min else []
        return " · ".join(parts) or "Off"


def _bad(c: str) -> bool:
    return c == "\ufffd" or (c < " " and c not in "\t\n\r")


class NoiseDetector:
    """Counts characters no model writes on purpose: U+FFFD (bytes that aren't text) and control codes."""

    def __init__(self) -> None:
        self.recent: deque[bool] = deque(maxlen=WINDOW)
        self.bad = self.total = self.bad_total = 0
        self.last, self.run, self.other = "", 0, False       # repeats of one character

    def feed(self, text: str) -> bool:
        """True once the recent output is noise."""
        for c in text:
            b = _bad(c)
            if len(self.recent) == WINDOW:
                self.bad -= self.recent[0]
            self.recent.append(b)
            self.bad += b
            self.total += 1
            self.bad_total += b
            if c == self.last:
                self.run += 1
            else:
                self.other = self.other or bool(self.last)
                self.last, self.run = c, 1
            if self.run >= SAME_RUN and not c.isspace():
                return True
            if self.bad >= MIN_BAD and self.bad >= MAX_SHARE * len(self.recent):
                return True
        return False

    def finish(self) -> bool:
        """True when a finished short reply was mostly noise, or one character all along."""
        same = not self.other and self.run >= SAME_REPLY and not self.last.isspace()
        return same or (self.bad_total >= 4 and self.bad_total * 2 >= self.total)


def reply_parts(obj: object) -> list[tuple[str, str]]:
    """What the model wrote in one engine message, as (reasoning | text | tool, text): a stream event or a whole
    reply, in the OpenAI chat, completions, Responses or Anthropic Messages shape."""
    out: list[tuple[str, str]] = []
    kinds = {"reasoning_content": "reasoning", "reasoning": "reasoning", "text": "text", "thinking": "reasoning",
             "partial_json": "tool", "arguments": "tool"}

    def add(v, kind: str = "text") -> None:
        if isinstance(v, str) and v:
            out.append((kind, v))

    def message(m) -> None:
        if not isinstance(m, dict):
            return
        for k, kind in kinds.items():
            add(m.get(k), kind)
        content = m.get("content")
        add(content)
        for part in content if isinstance(content, list) else []:
            message(part)
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict):
                add(fn.get("name"), "tool")
                add(fn.get("arguments"), "tool")

    if not isinstance(obj, dict):
        return out
    for c in obj.get("choices") or []:
        if isinstance(c, dict):
            add(c.get("text"))
            message(c.get("delta"))
            message(c.get("message"))
    d = obj.get("delta")                                  # Responses: a string, Messages: an object
    kind = str(obj.get("type", ""))
    add(d, "reasoning" if "reasoning" in kind else "tool" if "arguments" in kind else "text") if isinstance(d, str) else message(d)
    if "choices" not in obj and "delta" not in obj and not kind.startswith("response."):
        for item in obj.get("output") or []:              # Responses, whole
            message(item)
        if isinstance(obj.get("content"), list):          # Messages, whole
            message(obj)
    return out


def reply_texts(obj: object) -> list[str]:
    return [t for _, t in reply_parts(obj)]


def visible_tokens(obj: object) -> int:
    """Tokens a finished OpenAI chat or completions reply should have shown: written, minus reasoning (may be hidden)."""
    u = obj.get("usage") if isinstance(obj, dict) and "choices" in obj else None
    if not isinstance(u, dict):
        return 0
    d = u.get("completion_tokens_details")
    n, r = u.get("completion_tokens"), d.get("reasoning_tokens") if isinstance(d, dict) else 0
    return n - (r if isinstance(r, int) else 0) if isinstance(n, int) else 0


def quotes_noise(body: bytes) -> bool:
    """The request itself carries unreadable characters, so a reply may repeat them."""
    return body.count(b"\xef\xbf\xbd") + body.lower().count(b"\\ufffd") >= 8


class Stalled(Exception):
    pass


async def timed(aw, minutes: float, what: str):
    if not minutes:
        return await aw
    try:
        return await asyncio.wait_for(aw, minutes * 60)
    except asyncio.TimeoutError:
        raise Stalled(f"{what} for {minutes:g} min") from None


class Deadline:
    """Time allowed until the next text: `first_min` before the reply starts, `stall_min` after."""

    def __init__(self, w: Watch, tokens: Callable[[], Awaitable[float | None]] | None = None,
                 moved: Callable[[], bool] = lambda: False) -> None:
        """`tokens` reads the engine's count of generated tokens, or None while other requests add to it."""
        self.moved = moved
        self.w, self.started = w, False
        self.tokens, self.base = tokens if w.noise else None, None
        self.at = time.monotonic() + w.first_min * 60 if w.first_min else 0.0

    def progress(self) -> None:
        self.started, self.base = True, None
        self.at = time.monotonic() + self.w.stall_min * 60 if self.w.stall_min else 0.0

    async def _hollow(self) -> None:
        n = await self.tokens() if self.tokens else None
        if n is None or self.base is None or n < self.base:
            self.base = n
        elif n - self.base >= HOLLOW_TOKENS or (n - self.base >= HOLLOW_MOVED and self.moved()):
            raise Stalled(f"the engine generated {n - self.base:.0f} tokens without any {'new ' if self.started else ''}text")

    async def items(self, it: AsyncIterator) -> AsyncIterator:
        """Relay `it`; raise Stalled when the deadline passes. Keep-alive pings don't extend it."""
        ait = it.__aiter__()
        check = time.monotonic() + HOLLOW_CHECK_S
        while True:
            step = asyncio.ensure_future(ait.__anext__())
            try:
                while True:
                    now = time.monotonic()
                    hollow = self.tokens is not None
                    if hollow and now >= check:
                        await self._hollow()
                        check = time.monotonic() + HOLLOW_CHECK_S
                    waits = ([self.at - now] if self.at else []) + ([check - now] if hollow else [])
                    done, _ = await asyncio.wait({step}, timeout=max(0.0, min(waits)) if waits else None)
                    if done:
                        break
                    if self.at and time.monotonic() >= self.at:
                        n = self.w.stall_min if self.started else self.w.first_min
                        raise Stalled(f"the engine wrote nothing {'new ' if self.started else ''}for {n:g} min")
            finally:
                if not step.done():
                    step.cancel()
                    await asyncio.gather(step, return_exceptions=True)
            try:
                item = step.result()
            except StopAsyncIteration:
                return
            yield item


class CrashLimiter:
    """Stops automatic reloads of a preset that keeps failing. Starting it by hand clears the count."""

    def __init__(self, clock=time.time) -> None:
        self.clock = clock
        self.fails: dict[str, deque[float]] = {}

    def failed(self, pid: str) -> None:
        self.fails.setdefault(pid, deque(maxlen=20)).append(self.clock())

    def clear(self, pid: str) -> None:
        self.fails.pop(pid, None)

    def _recent(self, pid: str) -> list[float]:
        return [t for t in self.fails.get(pid, ()) if self.clock() - t < CRASH_WINDOW_S]

    def blocked(self, pid: str) -> str | None:
        r = self._recent(pid)
        if len(r) < CRASH_MAX:
            return None
        until = time.strftime("%H:%M", time.localtime(r[-CRASH_MAX] + CRASH_WINDOW_S))
        return (f"'{pid}' failed {len(r)} times in the last {CRASH_WINDOW_S // 60} min, so it isn't loaded "
                f"automatically until {until}. Start it by hand to try now, or use another model")

    def wait_s(self, pid: str) -> float:
        """Seconds to wait before the next automatic reload."""
        r = self._recent(pid)
        if not r:
            return 0.0
        pause = CRASH_WAIT_S[min(len(r), len(CRASH_WAIT_S)) - 1]
        return max(0.0, r[-1] + pause - self.clock())
