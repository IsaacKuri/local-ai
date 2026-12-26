"""Shared pieces of the Ollama and LM Studio dialects: run one generation on
the engine through its OpenAI streaming API and collect / relay the pieces.
"""
from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from .entries import prepare_openai
from .health import (DAMAGED, EMPTY, EMPTY_TOKENS, NOISE, Deadline, NoiseDetector, Stalled, Watch, quotes_noise, reply_parts,
                     timed, visible_tokens)
from .httpio import EngineError, engine_request, error_message, fetch
from . import replies
from .selftest import Gibberish

Delta = Callable[[str, object], Awaitable[None]]   # (kind, value): reasoning | content | tool_calls


@dataclass
class Generation:
    content: str = ""
    reasoning: str = ""
    tool_calls: list = field(default_factory=list)     # OpenAI shape
    finish: str = "stop"
    usage: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)        # llama.cpp: prompt_ms, predicted_ms
    t_start: float = 0.0
    t_first: float = 0.0
    t_end: float = 0.0

    @property
    def prompt_tokens(self) -> int:
        return int(self.usage.get("prompt_tokens") or self.usage.get("input_tokens") or 0)

    @property
    def output_tokens(self) -> int:
        return int(self.usage.get("completion_tokens") or self.usage.get("output_tokens") or 0)

    @property
    def cached_tokens(self) -> int:
        d = self.usage.get("prompt_tokens_details") or {}
        return int(d.get("cached_tokens") or 0) if isinstance(d, dict) else 0

    @property
    def reasoning_tokens(self) -> int:
        d = self.usage.get("completion_tokens_details") or {}
        return int(d.get("reasoning_tokens") or 0) if isinstance(d, dict) else 0

    @property
    def prefill_seconds(self) -> float:
        if self.timings.get("prompt_ms"):
            return float(self.timings["prompt_ms"]) / 1000
        return max(0.0, (self.t_first or self.t_end) - self.t_start)

    @property
    def decode_seconds(self) -> float:
        if self.timings.get("predicted_ms"):
            return float(self.timings["predicted_ms"]) / 1000
        return max(0.0, self.t_end - (self.t_first or self.t_end))


def oai_error(message: str, etype: str = "invalid_request_error", code: str | None = None) -> dict:
    return {"error": {"message": message, "type": etype, "code": code}}


class ReplyGuard:
    """Watches one reply of the engine, whatever dialect the client speaks: records it for the Live output view and
    says when it shows a broken engine (health.py, selftest.py). The methods return the reason, or ""."""

    def __init__(self, router, body: bytes, rec: replies.Reply | None, passive: bool = False) -> None:
        self.router, self.rec, self.run = router, rec, router.engine_run()
        self.watch = Watch(False, 0, 0) if passive else router.watch()
        self.deadline = Deadline(self.watch, None if passive else router.live_tokens, router.memory_moved)
        self.noise = NoiseDetector() if self.watch.noise and not quotes_noise(body) else None
        self.odd = Gibberish() if rec else None
        self.wrote = False

    def feed(self, parts: list[tuple[str, str]], tokens: int) -> str:
        """What the model wrote since the last call, and the tokens of the whole reply (0 = not said)."""
        if not parts:
            if self.noise and not self.wrote and tokens >= EMPTY_TOKENS:
                return EMPTY
            self.router.check_thin(self.rec, tokens, self.run)
            return ""
        self.wrote = True
        self.deadline.progress()
        if self.rec:
            self.router.tape.write(self.rec, parts)
        if self.odd and any([self.odd.feed(t) for _, t in parts]):
            self.rec.odd = True
            if why := self.router.suspect(self.run):
                return why
        return NOISE if self.noise and any([self.noise.feed(t) for _, t in parts]) else ""

    def finish(self) -> str:
        return NOISE if self.noise and self.noise.finish() else ""

    def error(self, status: int, raw: bytes) -> str:
        """The engine answered with an error that means its model is damaged."""
        return DAMAGED if self.watch.noise and self.router.damaged(status, raw.decode(errors="replace")) else ""

    async def cut(self, why: str) -> str:
        """The connection to the engine broke. If the engine is gone, new requests wait until it is loaded again."""
        eng = self.router.engine()
        if eng and await fetch(*self.router.engine_addr(), eng.health, 1) is None:
            self.router.lost()
        return why

    def sick(self, why: str) -> str:
        """Have the engine started fresh; returns what to tell the client."""
        self.router.sick(why, self.run)
        return f"{why}; it is restarted, try again"


async def run(router, entry, path: str, body: dict, on_delta: Delta | None = None) -> Generation:
    """Stream one OpenAI request through the engine. Raises EngineError.
    Tools for models without native tool calling go through the prompt (toolemu)."""
    rec, note = router.tape.start(entry.id, path, replies.asked(body)), "the client closed the connection"
    try:
        g = await _run(router, entry, path, body, on_delta, rec)
        note = ""
        return g
    except EngineError as exc:
        note = exc.message
        raise
    finally:
        router.tape.end(rec, note)


async def _run(router, entry, path: str, body: dict, on_delta: Delta | None, rec) -> Generation:
    from . import toolemu
    parser = None
    if path.endswith("/chat/completions") and entry.tool_mode == "prompt" and toolemu.wants(body):
        parser = toolemu.Parser([] if body.get("tool_choice") == "none" else body.get("tools") or [], body.get("parallel_tool_calls") is not False)
        body = toolemu.rewrite(body)
    body = dict(body, stream=True, stream_options={"include_usage": True})
    body = prepare_openai(router, entry, path, body)
    host, port = router.engine_addr()
    g = Generation(t_start=time.time())
    raw_body = json.dumps(body).encode()
    guard = ReplyGuard(router, raw_body, rec)
    try:
        resp = await timed(engine_request(host, port, "POST", path, raw_body), guard.watch.first_min, "the engine did not answer")
    except Stalled as exc:
        raise EngineError(504, guard.sick(str(exc))) from None
    except (OSError, asyncio.IncompleteReadError) as exc:
        raise EngineError(502, await guard.cut(f"engine not reachable: {exc}")) from exc
    calls: dict[int, dict] = {}
    try:
        if resp.status != 200:
            raw = await resp.read()
            if why := guard.error(resp.status, raw):
                raise EngineError(502, guard.sick(why))
            raise EngineError(resp.status, error_message(raw))
        async for _, data in guard.deadline.items(resp.events()):
            if data.strip() == "[DONE]":
                break
            try:
                d = json.loads(data)
            except ValueError:
                continue
            router.on_activity()
            if isinstance(d.get("error"), (dict, str)):
                if why := guard.error(500, data.encode()):
                    raise EngineError(502, guard.sick(why))
                raise EngineError(500, error_message(data.encode()))
            if why := guard.feed(reply_parts(d), visible_tokens(d)):
                raise EngineError(502, guard.sick(why))
            if d.get("usage"):
                g.usage = d["usage"]
            if isinstance(d.get("timings"), dict):
                g.timings = d["timings"]
            for c in d.get("choices") or []:
                delta = c.get("delta") or {}
                r = delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(r, str) and r:
                    g.t_first = g.t_first or time.time()
                    g.reasoning += r
                    if on_delta:
                        await on_delta("reasoning", r)
                t = c.get("text") if "text" in c else delta.get("content")
                if isinstance(t, str) and t:
                    g.t_first = g.t_first or time.time()
                    if parser:
                        t = parser.feed(t)
                    g.content += t
                    if on_delta and t:
                        await on_delta("content", t)
                for tc in delta.get("tool_calls") or []:
                    g.t_first = g.t_first or time.time()
                    slot = calls.setdefault(int(tc.get("index", len(calls))),
                                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function") or {}
                    slot["function"]["name"] += fn.get("name") or ""
                    args = fn.get("arguments")
                    slot["function"]["arguments"] += args if isinstance(args, str) else (json.dumps(args) if args else "")
                if c.get("finish_reason"):
                    g.finish = c["finish_reason"]
        if why := guard.finish():
            raise EngineError(502, guard.sick(why))
    except Stalled as exc:
        raise EngineError(504, guard.sick(str(exc))) from None
    except asyncio.IncompleteReadError:
        raise EngineError(502, await guard.cut("the engine closed the connection before the reply was complete")) from None
    finally:
        resp.close()
    g.t_end = time.time()
    g.tool_calls = [calls[i] for i in sorted(calls)]
    if parser:
        rest = parser.finish()
        parser.from_reasoning(g.reasoning)
        g.content += rest
        if rest and on_delta:
            await on_delta("content", rest)
        if parser.calls:
            g.tool_calls, g.finish = parser.calls, "tool_calls" if g.finish == "stop" else g.finish
    for i, tc in enumerate(g.tool_calls):
        tc["id"] = tc["id"] or f"call_{int(g.t_start * 1000) % 10**8}_{i}"
    if g.tool_calls and on_delta:
        await on_delta("tool_calls", g.tool_calls)
    return g


# ------------------------------------------------------------------ images --
def sniff_mime(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG"):
        return "image/png"
    if raw.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def data_url(img: str) -> str:
    """Ollama images are bare base64; OpenAI wants data URLs."""
    if img.startswith(("data:", "http://", "https://")):
        return img
    try:
        head = base64.b64decode(img[:64] + "=" * (-len(img[:64]) % 4), validate=False)
    except (ValueError, TypeError):
        head = b""
    return f"data:{sniff_mime(head)};base64,{img}"


def parse_args(args) -> dict | str:
    """Tool-call arguments as an object (Ollama / LM Studio), keeping bad JSON as text."""
    if isinstance(args, dict):
        return args
    try:
        v = json.loads(args or "{}")
        return v if isinstance(v, dict) else {"value": v}
    except ValueError:
        return args or ""


def ns(seconds: float) -> int:
    return int(max(0.0, seconds) * 1e9)


def sampling(body: dict, asked: dict, e, keys: tuple, limit: str) -> None:
    """Copy the sampling options of a request, without those the engine lacks. `limit` is the dialect's name for max_tokens."""
    for k in (*keys, *(k for k in ("min_p", "repeat_penalty") if e.has(k))):
        if asked.get(k) is not None:
            body[k] = asked[k]
    if isinstance(asked.get(limit), int) and asked[limit] > 0:
        body["max_tokens"] = asked[limit]
