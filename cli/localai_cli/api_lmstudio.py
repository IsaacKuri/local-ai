"""LM Studio-compatible API on the model provider [ref: lmstudio-rest].

v1 (LM Studio 0.4+):  GET  /api/v1/models          models with loaded instances and capabilities
                      POST /api/v1/models/load     load a model (the preset's context is fixed)
                      POST /api/v1/models/unload   unload it
                      POST /api/v1/chat            chat, optionally stateful (previous_response_id)
                                                   and streamed as LM Studio's named SSE events
                      /api/v1/models/download*     refused: ik-local-ai-cli downloads models
v0 (older):           GET  /api/v0/models[/{id}]   POST /api/v0/chat/completions, /completions,
                      /embeddings (OpenAI bodies, forwarded like /v1/...)

The model key is the provider's model id (e.g. `qwen4-35b-a3b-128k-xebit4.3-int8-4slots`).
"""
from __future__ import annotations

import secrets
import time
from collections import OrderedDict
from urllib.parse import unquote

from . import api_openai
from .api_common import Generation, run
from .httpio import EngineError, Request, sse
from .entries import ModelEntry

MAX_STORED_CHATS = 256
NOT_MANAGED = "is not supported: ik-local-ai-cli downloads and manages the models (Models & storage)"


def _err(router, req: Request, writer, code: int, etype: str, message: str, param: str | None = None) -> None:
    err = {"type": etype, "message": message}
    if param:
        err["param"] = param
    router.reply(req, writer, code, {"error": err})


async def handle(router, req: Request, writer) -> bool:
    m, p = req.method, req.path
    get = m in ("GET", "HEAD")
    if get and p == "/api/v1/models":
        entries = await router.catalog()
        router.reply(req, writer, 200, {"models": [_v1_model(router, e) for e in entries]})
    elif m == "POST" and p == "/api/v1/models/load":
        await _load(router, req, writer)
    elif m == "POST" and p == "/api/v1/models/unload":
        await _unload(router, req, writer)
    elif p.startswith("/api/v1/models/download"):
        _err(router, req, writer, 403, "not_implemented", f"{p} {NOT_MANAGED}")
    elif m == "POST" and p == "/api/v1/chat":
        await _chat(router, req, writer)
    elif get and p == "/api/v0/models":
        entries = await router.catalog()
        router.reply(req, writer, 200, {"object": "list", "data": [_v0_model(router, e) for e in entries]})
    elif get and p.startswith("/api/v0/models/"):
        key = unquote(p.split("/api/v0/models/", 1)[1])
        e = router.find(key, await router.catalog())
        if e:
            router.reply(req, writer, 200, _v0_model(router, e))
        else:
            _err(router, req, writer, 404, "model_not_found", f"model '{key}' not found", "model")
    elif m == "POST" and p in ("/api/v0/chat/completions", "/api/v0/completions", "/api/v0/embeddings"):
        data = req.json()
        if not isinstance(data, dict):
            _err(router, req, writer, 400, "invalid_request", "the request body must be a JSON object")
        else:
            path = "/v1/" + p.split("/api/v0/", 1)[1]
            await api_openai.route(router, req, writer, path, data, target=path + (f"?{req.query}" if req.query else ""))
    else:
        return False
    return True


# ---------------------------------------------------------------- listings --
def _reasoning_options(router, e: ModelEntry) -> list[str]:
    """LM Studio vocabulary (off / low / medium / high / on) the engine honours distinctly."""
    if e.thinking_always:
        return ["on"]
    levels = router.efforts(e)
    return ["off"] + [x for x in ("low", "medium", "high") if x in levels] + ["on"]   # thinking can always be off


def _v1_model(router, e: ModelEntry) -> dict:
    m = e.manifest
    caps = {"vision": e.vision, "trained_for_tool_use": e.tools}
    if e.reasoning:
        caps["reasoning"] = {"allowed_options": _reasoning_options(router, e),
                             "default": "off" if router.thinking_default_off(e) else "on"}
    loaded = [{"id": e.id, "config": {"context_length": e.context_length, "parallel": max(e.slots, 1)}}] \
        if router.is_loaded(e) else []
    return {"type": "llm", "publisher": (m.publisher if m else "") or "ik-local-ai", "key": e.id,
            "display_name": e.display_name, "name": e.display_name, "architecture": (m.arch if m else None) or None,
            "quantization": {"name": (m.quant if m else None) or None, "bits_per_weight": (m.bits if m else None) or None},
            "size_bytes": e.size_bytes, "params_string": (m.params if m else None) or None,
            "loaded_instances": loaded, "max_context_length": e.context_length,
            "format": (m.format if m else None) or None, "capabilities": caps,
            "description": e.preset.description or None}


def _v0_model(router, e: ModelEntry) -> dict:
    m = e.manifest
    out = {"id": e.id, "object": "model", "type": "vlm" if e.vision else "llm",
           "publisher": (m.publisher if m else "") or "ik-local-ai", "arch": (m.arch if m else "") or "",
           "compatibility_type": (m.format if m else "") or "", "quantization": (m.quant if m else "") or "",
           "state": "loaded" if router.is_loaded(e) else "not-loaded", "max_context_length": e.context_length}
    if router.is_loaded(e):
        out["loaded_context_length"] = e.context_length
    if e.tools:
        out["capabilities"] = ["tool_use"]
    return out


# ----------------------------------------------------------- load / unload --
async def _load(router, req: Request, writer) -> None:
    data = req.json() if isinstance(req.json(), dict) else {}
    key = data.get("model")
    if not key:
        _err(router, req, writer, 400, "invalid_request", "\"model\" is required", "model")
        return
    entries = await router.catalog()
    e = router.find(key, entries)
    if e is None:
        _err(router, req, writer, 404, "model_not_found", f"model '{key}' not found", "model")
        return
    want = data.get("context_length")
    if isinstance(want, int) and want > e.context_length:
        bigger = ", ".join(f"{x.id} ({x.context_length})" for x in entries if x.context_length >= want) or "none"
        _err(router, req, writer, 400, "invalid_request",
             f"'{e.id}' has a fixed context of {e.context_length} tokens (set by its preset); "
             f"models with at least {want}: {bigger}", "context_length")
        return
    t0 = time.time()
    err, _ = await router.lease(e)
    if err:
        _err(router, req, writer, 500, "internal_error", err)
        return
    router.release()
    out = {"type": "llm", "instance_id": e.id, "load_time_seconds": round(time.time() - t0, 3), "status": "loaded"}
    if data.get("echo_load_config"):
        out["load_config"] = {"context_length": e.context_length, "parallel": max(e.slots, 1)}
    router.reply(req, writer, 200, out)


async def _unload(router, req: Request, writer) -> None:
    data = req.json() if isinstance(req.json(), dict) else {}
    iid = data.get("instance_id") or data.get("model")
    e = router.find(iid, await router.catalog()) if iid else None
    if e is None or not router.is_loaded(e):
        _err(router, req, writer, 404, "model_not_found", f"no loaded instance '{iid}'", "instance_id")
        return
    err = await router.unload(e)
    if err:
        _err(router, req, writer, 500, "internal_error", err)
        return
    router.reply(req, writer, 200, {"instance_id": e.id})


# -------------------------------------------------------------------- chat --
def _user_content(inp):
    if isinstance(inp, str):
        return inp
    parts = []
    for item in inp if isinstance(inp, list) else [inp]:
        if isinstance(item, str):
            parts.append({"type": "text", "text": item})
        elif isinstance(item, dict):
            if item.get("type") in ("text", "message"):
                parts.append({"type": "text", "text": item.get("content") or item.get("text") or ""})
            elif item.get("type") == "image":
                parts.append({"type": "image_url", "image_url": {"url": item.get("data_url") or item.get("url", "")}})
    return parts


def _stats(g: Generation, load_s: float) -> dict:
    out = {"input_tokens": g.prompt_tokens, "total_output_tokens": g.output_tokens,
           "reasoning_output_tokens": g.reasoning_tokens,
           "tokens_per_second": round(g.output_tokens / g.decode_seconds, 3) if g.decode_seconds > 0 else 0.0,
           "time_to_first_token_seconds": round(g.prefill_seconds, 3)}
    if load_s:
        out["model_load_time_seconds"] = round(load_s, 3)
    return out


async def _chat(router, req: Request, writer) -> None:
    data = req.json()
    if not isinstance(data, dict):
        _err(router, req, writer, 400, "invalid_request", "the request body must be a JSON object")
        return
    key = data.get("model")
    if not key:
        _err(router, req, writer, 400, "invalid_request", "\"model\" is required", "model")
        return
    if data.get("integrations"):
        _err(router, req, writer, 400, "not_implemented",
             "integrations (MCP servers / plugins) are not supported; use tools with /v1/chat/completions",
             "integrations")
        return
    if "input" not in data:
        _err(router, req, writer, 400, "invalid_request", "\"input\" is required", "input")
        return
    entries = await router.catalog()
    e = router.find(key, entries)
    if e is None:
        _err(router, req, writer, 404, "model_not_found", f"model '{key}' not found", "model")
        return
    want = data.get("context_length")
    if isinstance(want, int) and want > e.context_length:
        _err(router, req, writer, 400, "invalid_request",
             f"'{e.id}' has a fixed context of {e.context_length} tokens (set by its preset)", "context_length")
        return
    history: list = []
    prev = data.get("previous_response_id")
    if prev:
        if prev not in router.responses:
            _err(router, req, writer, 404, "invalid_request", f"previous_response_id '{prev}' not found",
                 "previous_response_id")
            return
        history = list(router.responses[prev])
    content = _user_content(data["input"])
    if isinstance(content, list) and any(x.get("type") == "image_url" for x in content) and not e.vision:
        _err(router, req, writer, 400, "invalid_request", f"model '{e.id}' does not support images", "input")
        return
    reasoning = data.get("reasoning")
    if reasoning not in (None, "off") and not e.reasoning:
        _err(router, req, writer, 400, "invalid_request", f"model '{e.id}' does not support reasoning", "reasoning")
        return
    messages = ([{"role": "system", "content": data["system_prompt"]}]
                if data.get("system_prompt") and not history else []) + history + \
               [{"role": "user", "content": content}]
    body: dict = {"model": e.id, "messages": messages}
    for k in ("temperature", "top_p", "top_k"):
        if data.get(k) is not None:
            body[k] = data[k]
    if data.get("min_p") is not None and e.has("min_p"):
        body["min_p"] = data["min_p"]
    if data.get("repeat_penalty") is not None and e.has("repeat_penalty"):
        body["repeat_penalty"] = data["repeat_penalty"]
    if isinstance(data.get("max_output_tokens"), int) and data["max_output_tokens"] > 0:
        body["max_tokens"] = data["max_output_tokens"]
    if reasoning:
        body["reasoning_effort"] = reasoning          # off/on/low/... -> engine levels in prepare_openai

    stream = bool(data.get("stream"))
    state = {"phase": ""}

    async def emit(event: str, payload: dict | None = None) -> None:
        if stream:
            writer.write(sse({"type": event, **(payload or {})}, event))
            await writer.drain()

    async def on_delta(kind: str, v) -> None:
        if kind not in ("reasoning", "content"):
            return
        phase = "reasoning" if kind == "reasoning" else "message"
        if state["phase"] != phase:
            if state["phase"] == "":
                await emit("prompt_processing.end")
            elif state["phase"]:
                await emit(f"{state['phase']}.end")
            await emit(f"{phase}.start")
            state["phase"] = phase
        await emit(f"{phase}.delta", {"content": v})

    if stream:
        router.start_stream(req, writer, "text/event-stream")
        await emit("chat.start", {"model_instance_id": e.id})
    loading = not router.is_loaded(e)
    if loading:
        await emit("model_load.start", {"model_instance_id": e.id})
    err, load_s = await router.lease(e)
    if err:
        if stream:
            await emit("error", {"error": {"type": "internal_error", "message": err}})
            await emit("chat.end", {"result": {"model_instance_id": e.id, "output": [], "stats": {}}})
        else:
            _err(router, req, writer, 500, "internal_error", err)
        return
    try:
        if loading:
            await emit("model_load.end", {"model_instance_id": e.id, "load_time_seconds": round(load_s, 3)})
        await emit("prompt_processing.start")
        try:
            g = await run(router, e, "/v1/chat/completions", body, on_delta)
        except EngineError as exc:
            if stream:
                await emit("error", {"error": {"type": "invalid_request" if exc.status == 400 else "internal_error",
                                               "message": exc.message}})
                await emit("chat.end", {"result": {"model_instance_id": e.id, "output": [], "stats": {}}})
            else:
                _err(router, req, writer, exc.status if 400 <= exc.status < 600 else 500,
                     "invalid_request" if exc.status == 400 else "internal_error", exc.message)
            return
        if state["phase"]:
            await emit(f"{state['phase']}.end")
        output = ([{"type": "reasoning", "content": g.reasoning}] if g.reasoning else []) + \
                 [{"type": "message", "content": g.content}]
        result = {"model_instance_id": e.id, "output": output, "stats": _stats(g, load_s)}
        if data.get("store", True):
            rid = "resp_" + secrets.token_hex(24)
            router.responses[rid] = messages + [{"role": "assistant", "content": g.content}]
            if not isinstance(router.responses, OrderedDict):
                router.responses = OrderedDict(router.responses)
            while len(router.responses) > MAX_STORED_CHATS:
                router.responses.popitem(last=False)
            result["response_id"] = rid
        if stream:
            await emit("chat.end", {"result": result})
        else:
            router.reply(req, writer, 200, result)
    finally:
        router.release()
