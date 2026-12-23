"""Is the loaded model still intact? A few questions with known answers, asked again when something looks wrong.

A model damaged in GPU memory can write readable nonsense that no text filter tells from a real answer
[ref: m-wsl-evict]. It does fail questions it answered right after loading. Asking them can cost a
single-slot engine its prompt cache, so they are asked once per load, and again only with a reason:
  * shared GPU memory grew or VRAM use fell: Windows moved something out of VRAM, perhaps the model;
  * a reply used only a handful of different characters (Gibberish).
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field

from .entries import prepare_openai
from .health import reply_texts
from .httpio import engine_request

QUESTIONS = {   # id: (question, what the answer contains)
    "count": ("Write the numbers from 1 to 20 separated by single spaces. Nothing else.", "9 10 11 12 13 14 15 16 17 18 19 20"),
    "facts": ("Capital of France, capital of Japan, and the Spanish word for dog. Three words separated by commas, nothing else.",
              "paris, tokyo, perro"),
    "copy": ("Repeat exactly: The quick brown fox jumps over the lazy dog.", "quick brown fox jumps over the lazy dog"),
}
MOVED_BYTES = 512 << 20          # growth of shared GPU memory that is worth a test
FELL_BYTES = 1 << 30             # fall of the VRAM in use that is worth one (also when another program closes)
THIN_TOKENS = 256                # a reply this long with less than a character per token is suspicious
TIMEOUT_S = 120                  # for each question; a busy engine answers it after its other requests
LOOK, FEW = 300, 12              # Gibberish: this many characters made of so few different ones


class Gibberish:
    """Notices text like '99999a1a1a18888'. Tables of numbers look the same, so it is only a reason to test."""

    def __init__(self) -> None:
        self.tail, self.new = "", 0

    def feed(self, text: str) -> bool:
        self.tail = (self.tail + text)[-LOOK:]
        self.new += len(text)
        if self.new < LOOK // 2 or len(self.tail) < LOOK:
            return False
        self.new = 0
        solid = "".join(self.tail.split())
        return len(solid) > LOOK * 2 // 3 and len(set(solid)) <= FEW


@dataclass
class SelfTest:
    """The state of one engine run."""
    run: float
    passed: list[str] = field(default_factory=list)    # questions it got right after loading
    shared: float | None = None                        # shared GPU memory (bytes): the lowest since the last test
    vram: float | None = None                          # VRAM in use (bytes): the highest since the last test
    hit: bool = False                                  # memory was moved since the last test (peaks pass quickly)
    odd: bool = False                                  # a reply looked like garbage since then

    def moved(self, shared: float | None, vram: float | None) -> bool:
        if shared is not None and (self.shared is None or shared < self.shared):
            self.shared = shared
        if vram is not None and (self.vram is None or vram > self.vram):
            self.vram = vram
        self.hit = (self.hit or (shared is not None and shared - self.shared >= MOVED_BYTES)
                    or (vram is not None and self.vram - vram >= FELL_BYTES))
        return self.hit

    def reason(self, shared: float | None, vram: float | None) -> str:
        if self.moved(shared, vram):
            return "GPU memory was moved to RAM"
        return "a reply looked like garbage" if self.odd else ""

    def done(self, shared: float | None, vram: float | None) -> None:
        self.shared, self.vram, self.hit, self.odd = shared, vram, False, False


def failed(asked: list[str], right: list[str]) -> bool:
    """More than half wrong. One wrong answer can be chance on engines that don't repeat exactly."""
    return bool(asked) and (len(asked) - len(right)) * 2 > len(asked)


async def ask(router, entry, which: list[str], show) -> list[str] | None:
    """The questions answered correctly, or None if the engine couldn't be asked. show(question, answer, right)."""
    host, port = router.engine_addr()
    right = []
    for qid in which:
        question, want = QUESTIONS[qid]
        path = "/v1/chat/completions"
        body = prepare_openai(router, entry, path, {
            "model": entry.id, "messages": [{"role": "user", "content": question}], "temperature": 0, "stream": False,
            "max_tokens": 600 if entry.thinking_always else 120, "reasoning_effort": "off"})

        async def one() -> tuple[int, bytes]:
            resp = await engine_request(host, port, "POST", path, json.dumps(body).encode())
            try:
                return resp.status, await resp.read()
            finally:
                resp.close()
        try:
            status, raw = await asyncio.wait_for(one(), TIMEOUT_S)
            answer = " ".join(reply_texts(json.loads(raw))) if status == 200 else raw.decode(errors="replace")[:200]
        except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, ValueError):
            return None
        ok = status == 200 and want in " ".join(answer.lower().split())
        show(question, answer, ok)
        if ok:
            right.append(qid)
    return right
