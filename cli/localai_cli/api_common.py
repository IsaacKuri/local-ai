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

from .health import EMPTY_TOKENS, Deadline, NoiseDetector, Stalled, quotes_noise, reply_parts, timed, visible_tokens
from .httpio import EngineError, engine_request, error_message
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
        parser = toolemu.Parser(body.get("tools") or [], body.get("parallel_tool_calls") is not False)
        body = toolemu.rewrite(body)
    body = dict(body, stream=True, stream_options={"include_usage": True})
    body = router.prepare_openai(entry, path, body)
    host, port = router.engine_addr()
    g = Generation(t_start=time.time())
    from .provider import DAMAGED, EMPTY, NOISE
    raw_body = json.dumps(body).encode()
    watch, engine_run = router.watch(), router.engine_run()
    deadline, wrote = Deadline(watch, router.live_tokens, router.memory_moved), False
    noise = NoiseDetector() if watch.noise and not quotes_noise(raw_body) else None
    odd = Gibberish() if watch.selftest else None

    def sick(why: str, status: int) -> EngineError:
        router.sick(why, engine_run)
        return EngineError(status, f"{why}; it is restarted, try again")
    try:
        resp = await timed(engine_request(host, port, "POST", path, raw_body), watch.first_min, "the engine did not answer")
    except Stalled as exc:
        raise sick(str(exc), 504) from None
    except (OSError, asyncio.IncompleteReadError) as exc:
        raise EngineError(502, f"engine not reachable: {exc}") from exc
    calls: dict[int, dict] = {}
    try:
        if resp.status != 200:
            raw = await resp.read()
            if watch.noise and router.damaged(resp.status, raw.decode(errors="replace")):
                raise sick(DAMAGED, 502)
            raise EngineError(resp.status, error_message(raw), raw)
        async for _, data in deadline.items(resp.events()):
            if data.strip() == "[DONE]":
                break
            try:
                d = json.loads(data)
            except ValueError:
                continue
            router.on_activity()
            if texts := reply_parts(d):
                wrote = True
                deadline.progress()
                router.tape.write(rec, texts)
                if odd and any([odd.feed(t) for _, t in texts]):
                    rec.odd = True
                    if why := router.suspect(engine_run):
                        raise sick(why, 502)
                if noise and any([noise.feed(t) for _, t in texts]):
                    raise sick(NOISE, 502)
            if isinstance(d.get("error"), (dict, str)):
                raise EngineError(500, error_message(data.encode()))
            if noise and not wrote and visible_tokens(d) >= EMPTY_TOKENS:
                raise sick(EMPTY, 502)
            if d.get("usage") and not texts:
                router.check_thin(rec, visible_tokens(d), engine_run)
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
        if noise and noise.finish():
            raise sick(NOISE, 502)
    except Stalled as exc:
        raise sick(str(exc), 504) from None
    except asyncio.IncompleteReadError:
        raise EngineError(502, "the engine closed the connection before the reply was complete") from None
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
