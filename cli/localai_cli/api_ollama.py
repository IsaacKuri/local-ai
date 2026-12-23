"""Ollama-compatible API on the model provider [ref: ollama-api].

Served: GET /api/tags, /api/ps, /api/version; POST /api/show, /api/chat,
/api/generate (incl. load / unload with an empty prompt and keep_alive 0),
/api/pull (succeeds for models that are already here). /api/embed and
/api/embeddings answer that the chat models can't embed. Model management
(/api/create, /api/copy, /api/delete, /api/push, /api/blobs) is refused:
ik-local-ai-cli manages models.

Model names: `qwen4-35b-a3b:128k-xebit4.3-int8-4slots` (base model : context, quant,
slots). The ids from /v1/models and the older `qwen4-35b-a3b:xe-agents` work too.
"""
from __future__ import annotations

import json
import time

from . import __version__
from .api_common import Generation, data_url, ns, parse_args, run
from .httpio import EngineError, Request, ndjson
from .entries import OWNER, ModelEntry, has_images, iso_time

# The Ollama API level this implements (clients gate features on /api/version:
# thinking, tool calling and capabilities in /api/show are all there).
OLLAMA_COMPAT_VERSION = "0.12.0"
NDJSON = "application/x-ndjson"
NOT_MANAGED = "is not supported: ik-local-ai-cli manages the models (Models & storage)"


def _err(router, req: Request, writer, code: int, message: str) -> None:
    router.reply(req, writer, code, {"error": message})


async def handle(router, req: Request, writer) -> bool:
    m, p = req.method, req.path
    get = m in ("GET", "HEAD")
    if get and p == "/api/version":
        router.reply(req, writer, 200, {"version": OLLAMA_COMPAT_VERSION, "ik_local_ai": __version__})
    elif get and p == "/api/tags":
        entries = await router.catalog()
        router.reply(req, writer, 200, {"models": [_summary(e) for e in entries]})
    elif get and p == "/api/ps":
        await _ps(router, req, writer)
    elif m == "POST" and p == "/api/show":
        await _show(router, req, writer)
    elif m == "POST" and p == "/api/chat":
        await _generate(router, req, writer, chat=True)
    elif m == "POST" and p == "/api/generate":
        await _generate(router, req, writer, chat=False)
    elif m == "POST" and p in ("/api/embed", "/api/embeddings"):
        data = req.json() if isinstance(req.json(), dict) else {}
        e = router.find(data.get("model"), await router.catalog())
        name = data.get("model") or (e.ollama_name if e else "")
        _err(router, req, writer, 404 if e is None else 400,
             f"model '{name}' not found" if e is None else f"\"{name}\" does not support embeddings")
    elif m == "POST" and p == "/api/pull":
        await _pull(router, req, writer)
    elif p in ("/api/create", "/api/copy", "/api/delete", "/api/push") or p.startswith("/api/blobs"):
        if m == "HEAD":
            router.reply(req, writer, 404)
        else:
            _err(router, req, writer, 403, f"{p} {NOT_MANAGED}")
    else:
        return False
    return True


# ---------------------------------------------------------------- listings --
def _summary(e: ModelEntry) -> dict:
    return {"name": e.ollama_name, "model": e.ollama_name, "modified_at": iso_time(e.modified),
            "size": e.size_bytes, "digest": e.digest, "details": e.details()}


def _caps(e: ModelEntry) -> list[str]:
    caps = ["completion"]
    if e.tools:
        caps.append("tools")
    if e.reasoning:
        caps.append("thinking")
    if e.vision:
        caps.append("vision")
    if e.embeddings:
        caps.append("embedding")
    return caps


async def _ps(router, req: Request, writer) -> None:
    out = []
    for e in await router.catalog():
        if router.is_loaded(e):
            exp = router.idle_expiry()
            out.append({**_summary(e), "expires_at": iso_time(exp) if exp else "2318-11-30T00:00:00Z",
                        "size_vram": e.vram_estimate, "context_length": e.context_length})
    router.reply(req, writer, 200, {"models": out})


async def _show(router, req: Request, writer) -> None:
    data = req.json() if isinstance(req.json(), dict) else {}
    name = data.get("model") or data.get("name")
    e = router.find(name, await router.catalog()) if name else None
    if e is None:
        _err(router, req, writer, 404, f"model '{name}' not found")
        return
    m = e.manifest
    arch = (m.arch if m else "") or "unknown"
    params = [f"num_ctx {e.context_length}"]
    info = {"general.architecture": arch, "general.basename": e.base_model or e.id,
            "general.size_label": (m.params if m else "") or "", "general.quantization": (m.quant if m else "") or "",
            f"{arch}.context_length": e.context_length}
    router.reply(req, writer, 200, {
        "modelfile": (f"# Served by {OWNER} ({e.engine.name}). Presets are edited in ik-local-ai-cli.\n"
                      f"FROM {e.ollama_name}\n" + "".join(f"PARAMETER {x}\n" for x in params)),
        "parameters": "\n".join(params), "template": "", "license": "", "licenses": [],
        "details": e.details(), "model_info": info, "capabilities": _caps(e),
        "modified_at": iso_time(e.modified),
        "ik_local_ai": e.card(router.state_of(e), router.efforts(e))["ik_local_ai"],
    })


async def _pull(router, req: Request, writer) -> None:
    data = req.json() if isinstance(req.json(), dict) else {}
    name = data.get("model") or data.get("name")
    e = router.find(name, await router.catalog()) if name else None
    if e is None:
        _err(router, req, writer, 404, f"model '{name}' is not available here: models are downloaded in "
                                       "ik-local-ai-cli (Models & storage)")
        return
    if data.get("stream", True):
        router.start_stream(req, writer, NDJSON)
        writer.write(ndjson({"status": "pulling manifest"}) + ndjson({"status": "success"}))
    else:
        router.reply(req, writer, 200, {"status": "success"})


# -------------------------------------------------------------- generation --
def _options(body: dict, opts: dict, e: ModelEntry) -> None:
    for k in ("temperature", "top_p", "top_k", "seed", "presence_penalty", "frequency_penalty"):
        if opts.get(k) is not None:
            body[k] = opts[k]
    if opts.get("min_p") is not None and e.has("min_p"):
        body["min_p"] = opts["min_p"]
    if opts.get("repeat_penalty") is not None and e.has("repeat_penalty"):
        body["repeat_penalty"] = opts["repeat_penalty"]
    if opts.get("stop"):
        body["stop"] = opts["stop"]
    n = opts.get("num_predict")
    if isinstance(n, int) and n > 0:
        body["max_tokens"] = n


def _format(body: dict, fmt) -> None:
    if fmt == "json":
        body["response_format"] = {"type": "json_object"}
    elif isinstance(fmt, dict):
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "response", "schema": fmt}}


def _think(body: dict, think) -> None:
    if think is False:
        body["reasoning_effort"] = "none"
    elif think is True:
        body["reasoning_effort"] = "on"           # engine default, or a real level when that default is off
    elif isinstance(think, str) and think:
        body["reasoning_effort"] = think          # mapped onto the engine's levels in prepare_openai


def _chat_messages(msgs: list) -> list:
    out, pending = [], []          # pending: (call id, tool name) awaiting a tool result
    for n, m in enumerate(msgs):
        if not isinstance(m, dict):
            continue
        role, content = m.get("role", "user"), m.get("content") or ""
        images = m.get("images") or []
        if images:
            parts = [{"type": "text", "text": content}] if content else []
            parts += [{"type": "image_url", "image_url": {"url": data_url(i)}} for i in images if isinstance(i, str)]
            content = parts
        msg: dict = {"role": role, "content": content}
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for i, tc in enumerate(m["tool_calls"]):
                fn = tc.get("function") or {}
                cid = tc.get("id") or f"call_{n}_{i}"
                args = fn.get("arguments")
                calls.append({"id": cid, "type": "function", "function": {
                    "name": fn.get("name", ""), "arguments": args if isinstance(args, str) else json.dumps(args or {})}})
                pending.append((cid, fn.get("name", "")))
            msg["tool_calls"] = calls
        if role == "tool":
            cid, tname = m.get("tool_call_id"), m.get("tool_name") or m.get("name")
            if not cid and pending:
                hit = next((x for x in pending if tname and x[1] == tname), pending[0])
                cid, tname = hit[0], tname or hit[1]
            pending = [x for x in pending if x[0] != cid]
            msg["tool_call_id"] = cid or f"call_{n}"
            if tname:
                msg["name"] = tname
        out.append(msg)
    return out


def _ollama_calls(calls: list) -> list:
    return [{"id": c.get("id"), "function": {"index": i, "name": c["function"]["name"],
                                              "arguments": parse_args(c["function"]["arguments"])}}
            for i, c in enumerate(calls)]


def _stats(g: Generation, load_s: float, t_req: float) -> dict:
    out = {"total_duration": ns(g.t_end - t_req), "load_duration": ns(load_s),
           "prompt_eval_count": g.prompt_tokens, "prompt_eval_duration": ns(g.prefill_seconds),
           "eval_count": g.output_tokens, "eval_duration": ns(g.decode_seconds)}
    if g.cached_tokens:
        out["prompt_eval_cached_count"] = g.cached_tokens
    return out


def _keep_alive_zero(v) -> bool:
    return v in (0, "0", "0s", "0m", 0.0)


async def _generate(router, req: Request, writer, chat: bool) -> None:
    t_req = time.time()
    data = req.json()
    if not isinstance(data, dict):
        _err(router, req, writer, 400, "invalid JSON body")
        return
    name = data.get("model")
    if not name:
        _err(router, req, writer, 400, "model is required")
        return
    e = router.find(name, await router.catalog())
    if e is None:
        _err(router, req, writer, 404, f"model '{name}' not found")
        return
    unload_after = _keep_alive_zero(data.get("keep_alive"))
    msgs = data.get("messages") or []
    prompt = data.get("prompt") or ""
    base = {"model": name, "created_at": iso_time()}
    empty = (not msgs) if chat else (not prompt and not data.get("images"))
    if empty:                                     # load / unload request
        if unload_after:
            err = await router.unload(e)
            reason = "unload"
        else:
            err, _ = await router.lease(e)
            if not err:
                router.release()
            reason = "load"
        if err:
            _err(router, req, writer, 500, err)
            return
        router.reply(req, writer, 200, {**base, **({"message": {"role": "assistant", "content": ""}} if chat
                                                    else {"response": ""}), "done": True, "done_reason": reason})
        return
    if has_images(data) and not e.vision:
        _err(router, req, writer, 400, f"\"{name}\" does not support image input")
        return
    if data.get("tools") and not e.tools:
        _err(router, req, writer, 400, f"\"{name}\" does not support tools")
        return
    fmt = data.get("format")
    if fmt and not e.has("json_schema" if isinstance(fmt, dict) else "json_object"):
        _err(router, req, writer, 400, f"\"{name}\" does not support structured output (format)")
        return
    if data.get("think") not in (None, False) and not e.reasoning:
        _err(router, req, writer, 400, f"\"{name}\" does not support thinking")
        return

    if not chat and (data.get("raw") or data.get("suffix")) and not e.has("completions"):
        _err(router, req, writer, 400, f"\"{name}\" does not support raw prompts or a suffix")
        return

    path, body = "/v1/chat/completions", {"model": e.id}
    if chat:
        body["messages"] = _chat_messages(msgs)
        if data.get("tools"):
            body["tools"] = data["tools"]
    elif data.get("raw") or data.get("suffix"):
        if data.get("images"):
            _err(router, req, writer, 400, "images can't be combined with raw or suffix")
            return
        path, body["prompt"] = "/v1/completions", prompt
        if data.get("suffix"):
            body["suffix"] = data["suffix"]
    else:
        content = prompt
        if data.get("images"):
            content = [{"type": "text", "text": prompt}] + [
                {"type": "image_url", "image_url": {"url": data_url(i)}} for i in data["images"] if isinstance(i, str)]
        body["messages"] = ([{"role": "system", "content": data["system"]}] if data.get("system") else []) + \
                           [{"role": "user", "content": content}]
    _options(body, data.get("options") or {}, e)
    _format(body, data.get("format"))
    _think(body, data.get("think"))

    stream = data.get("stream", True) is not False
    err, load_s = await router.lease(e)
    if err:
        _err(router, req, writer, 500, err)
        return
    started = False
    try:
        async def on_delta(kind: str, v) -> None:
            nonlocal started
            if not stream:
                return
            if not started:
                router.start_stream(req, writer, NDJSON)
                started = True
            if chat:
                msg = {"role": "assistant", "content": v if kind == "content" else ""}
                if kind == "reasoning":
                    msg["thinking"] = v
                if kind == "tool_calls":
                    msg["tool_calls"] = _ollama_calls(v)
                out = {"model": name, "created_at": iso_time(), "message": msg, "done": False}
            else:
                out = {"model": name, "created_at": iso_time(), "response": v if kind == "content" else "",
                       "done": False}
                if kind == "reasoning":
                    out["thinking"] = v
                if kind == "tool_calls":
                    return
            writer.write(ndjson(out))
            await writer.drain()

        try:
            g = await run(router, e, path, body, on_delta)
        except EngineError as exc:
            if started:
                writer.write(ndjson({"error": exc.message}))
            else:
                _err(router, req, writer, exc.status if 400 <= exc.status < 600 else 500, exc.message)
            return
        reason = "length" if g.finish == "length" else "stop"
        final = {"model": name, "created_at": iso_time(), "done": True, "done_reason": reason,
                 **_stats(g, load_s, t_req)}
        if chat:
            msg = {"role": "assistant", "content": "" if stream else g.content}
            if not stream and g.reasoning:
                msg["thinking"] = g.reasoning
            if not stream and g.tool_calls:
                msg["tool_calls"] = _ollama_calls(g.tool_calls)
            final["message"] = msg
        else:
            final["response"] = "" if stream else g.content
            if not stream and g.reasoning:
                final["thinking"] = g.reasoning
        if stream:
            if not started:
                router.start_stream(req, writer, NDJSON)
            writer.write(ndjson(final))
        else:
            router.reply(req, writer, 200, final)
    finally:
        router.release()
        if unload_after:
            await writer.drain()
            await router.unload(e)
