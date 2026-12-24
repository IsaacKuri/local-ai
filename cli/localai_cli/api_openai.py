"""The OpenAI and Anthropic APIs (/v1/…) on the model provider: the model list, and requests forwarded to the engine,
which speaks them itself. Only tools for models without native tool calling are translated (toolemu.py)."""
from __future__ import annotations

import asyncio
import json
import re
import secrets
import time
from urllib.parse import unquote

from . import replies, toolemu
from .api_common import ReplyGuard, oai_error, run
from .entries import OWNER, ModelEntry, has_images, has_tools, json_format, prepare_openai
from .health import Stalled, reply_parts, timed, visible_tokens
from .httpio import EngineError, Request, engine_request, sse

# POST paths that need a loaded model, and the engine feature each one needs
# (engine.toml [provider] features). Anything else never loads a model.
INFERENCE_PATHS = {
    "/v1/chat/completions": "chat", "/chat/completions": "chat",
    "/v1/completions": "completions", "/completions": "completions",
    "/v1/responses": "responses", "/v1/responses/input_tokens": "responses",
    "/v1/messages": "messages", "/v1/messages/count_tokens": "count_tokens",
    "/tokenize": "tokenize", "/detokenize": "tokenize",
    "/v1/embeddings": "embeddings", "/embeddings": "embeddings",
    "/v1/rerank": "rerank", "/rerank": "rerank",
}
# Other engine paths reachable through the provider (forwarded to the loaded model,
# never loading one): stored Responses (GET/DELETE /v1/responses/{id}). Everything
# else is a 404, so the provider looks the same whichever engine is loaded.
# The id's characters are checked: "../" would reach the engine's other endpoints.
PASSIVE_PATH = re.compile(r"/v1/responses/[A-Za-z0-9_-]+(/cancel|/input_items)?")


async def handle(router, req: Request, writer) -> bool:
    """False = not a path of this API."""
    path, get = req.path, req.method in ("GET", "HEAD")
    if get and path in ("/v1/models", "/models"):
        router.reply(req, writer, 200, {"object": "list", "data": [e.card(router.state_of(e), router.efforts(e))
                                                                   for e in await router.catalog()]})
    elif get and path.startswith(("/v1/models/", "/models/")):
        mid = unquote(path.split("/models/", 1)[1])
        if e := router.find(mid, await router.catalog()):
            router.reply(req, writer, 200, e.card(router.state_of(e), router.efforts(e)))
        else:
            router.reply(req, writer, 404, oai_error(f"model '{mid}' is not available", code="model_not_found"))
    elif req.method == "POST" and path in INFERENCE_PATHS:
        data = req.json()
        if isinstance(data, dict):
            await route(router, req, writer, path, data)
        else:
            router.reply(req, writer, 400, oai_error("the request body must be a JSON object"))
    elif PASSIVE_PATH.fullmatch(path):
        cur, phase, _, _ = router.current()
        if phase != "ready":
            router.reply(req, writer, 404, oai_error(f"{path}: no model is loaded", code="not_found"))
            return True
        e = next((x for x in await router.catalog() if x.preset.id == cur), None)
        await forward(router, req, writer, req.target, req.body, e.id if e else None, passive=True)
    else:
        return False
    return True


async def route(router, req: Request, writer, path: str, data: dict, target: str | None = None) -> None:
    """OpenAI-style request -> the model it names (loaded on demand) -> the engine."""
    entries = await router.catalog()
    asked = data.get("model")
    e = router.find(asked, entries)
    if e is None:
        avail = ", ".join(x.id for x in entries) or "none (install an engine and download a model)"
        router.reply(req, writer, 404, oai_error(f"model '{asked}' is not available from {OWNER}. "
                                               f"Available: {avail}", code="model_not_found"))
        return
    need = INFERENCE_PATHS.get(path, "")
    if (need and not e.has(need)) or (need == "embeddings" and not e.embeddings):
        why = ("it is a chat model, not an embedding model" if need == "embeddings"
               else f"{e.engine.name} does not offer it")
        router.reply(req, writer, 400, oai_error(f"model '{e.id}' does not support {path}: {why}",
                                               code="unsupported_endpoint"))
        return
    if not e.vision and has_images(data):
        seeing = ", ".join(x.id for x in entries if x.vision) or "none"
        router.reply(req, writer, 400, oai_error(f"model '{e.id}' cannot read images (no vision weights for "
                                               f"{e.engine.name}). Models with image input: {seeing}",
                                               code="image_input_not_supported"))
        return
    if has_tools(data) and not e.tools:
        router.reply(req, writer, 400, oai_error(f"model '{e.id}' does not support tools",
                                               code="tools_not_supported"))
        return
    emulate = e.tool_mode == "prompt" and toolemu.wants(data)
    if emulate and not path.endswith("/chat/completions"):
        router.reply(req, writer, 400, oai_error(
            f"model '{e.id}' has no native tool calling on {e.engine.name}; {OWNER} provides tools for it "
            f"on /v1/chat/completions (and the Ollama / LM Studio chat APIs), not on {path}",
            code="tools_not_supported"))
        return
    if (fmt := json_format(data)) and not e.has(fmt):
        router.reply(req, writer, 400, oai_error(f"model '{e.id}' does not support structured output "
                                               f"({fmt})", code="response_format_not_supported"))
        return
    err, _ = await router.lease(e)
    if err:
        router.reply(req, writer, 503, oai_error(f"{OWNER}: could not load '{e.id}': {err}", "server_unavailable"))
        return
    try:
        name = asked if isinstance(asked, str) and asked else e.id
        if emulate:
            await chat_with_prompt_tools(router, req, writer, e, data, name)
            return
        data = prepare_openai(router, e, path, data)
        rec = router.tape.start(e.id, path, replies.asked(data)) if need in ("chat", "completions", "responses", "messages") else None
        try:
            await forward(router, req, writer, target or req.target, json.dumps(data).encode(), name, rec)
        finally:
            if rec:
                router.tape.end(rec)
    finally:
        router.release()


async def chat_with_prompt_tools(router, req: Request, writer, e: ModelEntry, data: dict, name: str) -> None:
    """Chat completions with tools for a model without native tool calling (see toolemu)."""
    stream = bool(data.get("stream"))
    include_usage = bool((data.get("stream_options") or {}).get("include_usage"))
    cid, created = f"chatcmpl-{secrets.token_hex(8)}", int(time.time())
    started = False

    def chunk(delta: dict, finish: str | None = None) -> bytes:
        return sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    async def on_delta(kind: str, v) -> None:
        nonlocal started
        if not stream:
            return
        if not started:
            router.start_stream(req, writer, "text/event-stream")
            writer.write(chunk({"role": "assistant", "content": ""}))
            started = True
        if kind == "reasoning":
            writer.write(chunk({"reasoning_content": v}))
        elif kind == "content":
            writer.write(chunk({"content": v}))
        elif kind == "tool_calls":
            for i, tc in enumerate(v):
                writer.write(chunk({"tool_calls": [dict(tc, index=i)]}))
        await writer.drain()

    try:
        g = await run(router, e, "/v1/chat/completions", data, on_delta)
    except EngineError as exc:
        if started:
            writer.write(sse({"error": {"message": exc.message, "type": "server_error"}}))
        else:
            router.reply(req, writer, exc.status if 400 <= exc.status < 600 else 500,
                       oai_error(exc.message, "server_error"))
        return
    if not stream:
        msg = {"role": "assistant", "content": g.content or (None if g.tool_calls else "")}
        if g.reasoning:
            msg["reasoning_content"] = g.reasoning
        if g.tool_calls:
            msg["tool_calls"] = g.tool_calls
        router.reply(req, writer, 200, {"id": cid, "object": "chat.completion", "created": created, "model": name,
                                      "choices": [{"index": 0, "message": msg, "finish_reason": g.finish}],
                                      "usage": g.usage})
        return
    if not started:
        router.start_stream(req, writer, "text/event-stream")
        writer.write(chunk({"role": "assistant", "content": ""}))
    writer.write(chunk({}, g.finish))
    if include_usage and g.usage:
        writer.write(sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": name,
                          "choices": [], "usage": g.usage}))
    writer.write(b"data: [DONE]\n\n")


# ----------------------------------------------------------------- forward --
def _rewrite_model(obj, name: str):
    """Report the model id the client used (engines report their own names / file paths)."""
    if isinstance(obj, dict):
        if isinstance(obj.get("model"), str):
            obj["model"] = name
        for k in ("response", "message"):
            v = obj.get(k)
            if isinstance(v, dict) and isinstance(v.get("model"), str):
                v["model"] = name
    return obj


def _sse_line(line: bytes, name: str) -> tuple[bytes, list[tuple[str, str]], int]:
    """(the line with the client's model name, what the model wrote in it, the tokens of the whole reply)."""
    if not name or not line.startswith(b"data:"):
        return line, [], 0
    payload = line[5:].strip()
    if not payload.startswith(b"{"):
        return line, [], 0
    try:
        obj = _rewrite_model(json.loads(payload), name)
        return b"data: " + json.dumps(obj).encode(), reply_parts(obj), visible_tokens(obj)
    except (ValueError, UnicodeDecodeError):
        return line, [], 0


def _error_event(path: str, why: str) -> bytes:
    """An error inside a running stream, in the shape of the API that was called."""
    why = f"{OWNER}: {why}"
    if path == "/v1/messages":
        return sse({"type": "error", "error": {"type": "api_error", "message": why}}, "error")
    if path == "/v1/responses":
        return sse({"type": "error", "code": "server_error", "message": why}, "error")
    return sse(oai_error(why, "server_error", "engine_failure"))


async def forward(router, req: Request, writer, target: str, body: bytes, model_name: str | None,
                  rec: replies.Reply | None = None, passive: bool = False) -> None:
    """Send to the engine and relay the answer. JSON and SSE bodies get the client's model name; anything else is
    piped unchanged."""
    host, port = router.engine_addr()
    guard = ReplyGuard(router, body, rec, passive)

    def ended(why: str) -> None:
        if rec:
            router.tape.end(rec, why)

    def refuse(code: int, why: str) -> None:
        ended(why)
        router.reply(req, writer, code, oai_error(f"{OWNER}: {why}", "server_error"))
    try:
        resp = await timed(engine_request(host, port, req.method, target,
                                          body if (body or req.method not in ("GET", "HEAD")) else None,
                                          req.headers), guard.watch.first_min, "the engine did not answer")
    except Stalled as exc:
        refuse(504, guard.sick(str(exc)))
        return
    except (OSError, asyncio.IncompleteReadError) as exc:
        refuse(502, await guard.cut(f"engine not reachable: {exc}"))
        return
    started = False
    req.answered = True               # from here on this function answers

    async def broken(why: str, code: int = 502) -> None:
        """End the reply with an error the client can see (a cut stream looks like a finished one)."""
        ended(why)
        if not started:
            router.reply(req, writer, code, oai_error(f"{OWNER}: {why}", "server_error", "engine_failure"))
        elif resp.is_sse:
            writer.write(_error_event(req.path, why))
            await writer.drain()

    head = [resp.head_lines[0]] + [ln for ln in resp.head_lines[1:] if ln.split(":", 1)[0].strip().lower()
                                   not in ("connection", "keep-alive", "content-length", "transfer-encoding")
                                   and not ln.lower().startswith("access-control-")] + req.cors()

    def send_head(*more: str) -> None:
        writer.write("\r\n".join([*head, *more, "Connection: close", "", ""]).encode("latin-1"))
    try:
        if model_name and resp.is_json and not resp.is_sse:
            raw = b"".join([c async for c in guard.deadline.items(resp.chunks())])
            try:
                obj = _rewrite_model(json.loads(raw), model_name)
                raw = json.dumps(obj).encode()
            except (ValueError, UnicodeDecodeError):
                obj = None
            why = guard.feed(reply_parts(obj), visible_tokens(obj)) or guard.finish()
            router.check_thin(rec, visible_tokens(obj), guard.run)
            if resp.status >= 400:
                ended(f"error {resp.status}: {raw.decode(errors='replace')[:300]}")
                why = guard.error(resp.status, raw) or why
            if why:
                await broken(guard.sick(why))
                return
            send_head(f"Content-Length: {len(raw)}")
            writer.write(raw)
            return
        send_head()
        await writer.drain()
        started = True
        buf = b""
        async for chunk in guard.deadline.items(resp.chunks()):
            if not passive:
                router.on_activity()
            if model_name and resp.is_sse:
                buf += chunk
                if b"\n" not in buf:
                    continue
                done, buf = buf.rsplit(b"\n", 1)
                failed = [ln for ln in done.split(b"\n") if ln[5:].lstrip().startswith(b'{"error"')]
                if failed and (why := guard.error(500, b"".join(failed))):
                    await broken(guard.sick(why))
                    return
                lines = [_sse_line(ln, model_name) for ln in done.split(b"\n")]
                if why := guard.feed([t for _, ts, _ in lines for t in ts], max(n for _, _, n in lines)):
                    await broken(guard.sick(why))
                    return
                chunk = b"\n".join(ln for ln, _, _ in lines) + b"\n"
            writer.write(chunk)
            try:
                await writer.drain()      # raises if the client went away -> engine connection closes
            except (ConnectionError, OSError):
                ended("the client closed the connection")
                return
        if buf:
            writer.write(_sse_line(buf, model_name or "")[0])
        if why := guard.finish():         # a short reply, already sent: only the engine can be fixed
            guard.sick(why)
    except asyncio.CancelledError:
        ended("the client closed the connection")
        raise
    except Stalled as exc:
        await broken(guard.sick(str(exc)), 504)
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
        await broken(await guard.cut("the engine closed the connection before the reply was complete"))
    finally:
        resp.close()
