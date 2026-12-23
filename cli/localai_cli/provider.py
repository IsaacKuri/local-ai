"""Model provider: one local endpoint for every ready preset.

ik-local-ai-cli (the UI or --headless) listens on 127.0.0.1:<provider port>
(default 18740, `[provider] port` in config.toml) and acts as a model router.
Every preset of an installed engine whose model is downloaded is one model;
a request naming a model loads it on demand (one GPU, one model: the loaded
one is swapped out once its running requests finish; others wait in line).

Three API dialects are served, so agents and tools written for OpenAI,
Ollama or LM Studio work unchanged:

  OpenAI    GET  /v1/models, /v1/models/{id}     catalog with capabilities
            POST /v1/chat/completions, /v1/completions, /v1/responses,
                 /v1/messages (Anthropic), /v1/messages/count_tokens,
                 /tokenize, /detokenize          forwarded to the engine
  Ollama    /api/tags, /api/show, /api/ps, /api/version, /api/chat,
            /api/generate, /api/pull, ...        (api_ollama.py)
  LM Studio /api/v1/models, /api/v1/models/load|unload, /api/v1/chat,
            /api/v0/models, /api/v0/chat/completions, ...  (api_lmstudio.py)
  Own       GET /health, /status                 provider state; never loads

Responses report the model id the client asked for, not the engine's name.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import queue
import re
import secrets
import threading
import time
import urllib.request
from concurrent.futures import Future
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from . import __version__
from . import describe
from . import models as mdl
from . import replies, safeguards, security, selftest, toolemu
from . import updates
from .health import EMPTY_TOKENS, Deadline, NoiseDetector, Stalled, Watch, quotes_noise, reply_parts, timed, visible_tokens
from .config import UNSUPPORTED, Context, Engine, GpuProfile, ModelManifest, Preset
from .idle import Settings
from .httpio import (MAX_REQUEST_HEAD, BadRequest, EngineError, Request, engine_request, linger, local_host, read_body,
                     read_head, response, sse, stream_head)

OWNER = "ik-local-ai"
DRAIN_TIMEOUT = 30 * 60          # max wait for running requests before a model switch
LOAD_TIMEOUT = 15 * 60
RECOVER_GRACE_S = 10
CATALOG_TTL = 15.0
GIB = 1 << 30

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
LAN_PENDING_MAX = 64             # network connections that haven't shown a valid key yet
LAN_REFUSE_DELAY_S = 0.3         # before a 401 to the network: slows down guessing
TRACE_FILE = os.environ.get("IK_PROVIDER_TRACE", "")     # append one JSON line per request (debugging)
EFFORT_ORDER = ["minimal", "low", "medium", "high", "xhigh", "max"]
EFFORT_OFF = {"none", "off", "disabled", "false"}
EFFORT_DEFAULT = {"on", "auto", "default", "true"}


def _printable(s: str, limit: int = 80) -> str:
    """Client text for messages and the UI: no control characters (terminal escapes), limited length."""
    return "".join(c if c.isprintable() else "?" for c in s[:limit])


def iso_time(t: float | None = None) -> str:
    return datetime.fromtimestamp(t if t is not None else time.time(), timezone.utc).isoformat().replace("+00:00", "Z")


# ================================================================= catalog ==
def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", s.lower()).strip("-")


@dataclass
class ModelEntry:
    id: str                       # what clients put in "model": the preset title as a slug
                                  # (qwen4-35b-a3b-128k-xebit4.3-int8-4slots); older names stay as aliases
    engine: Engine
    profile: GpuProfile
    preset: Preset
    model_id: str
    model_name: str
    support: str
    context_length: int
    slots: int
    base_model: str = ""          # e.g. "Qwen4-35B-A3B"
    vision: bool = False          # accepts images (vision weights on disk and not turned off)
    manifest: ModelManifest | None = None
    size_bytes: int = 0
    modified: float = 0.0
    summary: str = ""             # describe.summary(): capabilities, context, preset note, where the weights are from
    aliases: list[str] = field(default_factory=list)   # older ids (<base>-<preset id>, <base>:<preset id>) that still resolve

    # ------------------------------------------------------------ naming --
    @property
    def display_name(self) -> str:
        # the preset title, e.g. "Qwen4-35B-A3B · 128K · XeBit4.3+INT8 · 4 slots"
        return self.preset.name

    @property
    def ollama_name(self) -> str:
        """Ollama-style `model:tag`: the base model, then context, quant and slots as the tag
        (qwen4-35b-a3b:128k-xebit4.3-int8-4slots)."""
        prefix = _slug(self.base_model)
        if prefix and self.id.startswith(prefix + "-"):
            return f"{prefix}:{self.id[len(prefix) + 1:]}"
        return f"{self.id}:latest"

    # ------------------------------------------------------- capabilities --
    def has(self, feature: str) -> bool:
        return feature in self.engine.features and not (self.manifest and feature in self.manifest.features_off)

    @property
    def thinking_always(self) -> bool:
        """Reasons on every request; reasoning effort / thinking switches have no effect."""
        return self.reasoning and bool(self.manifest and self.manifest.thinking == "always")

    @property
    def tools_native(self) -> bool:
        """The engine itself renders tools and parses tool calls for this model."""
        m = self.manifest
        return (self.has("tools") and bool(m and "tools" in m.capabilities)
                and not (m and m.tool_mode in ("prompt", "off")))

    @property
    def tool_mode(self) -> str:
        """native | prompt (the provider does tool calling through the prompt) | off"""
        if self.manifest and self.manifest.tool_mode == "off":
            return "off"
        if self.tools_native:
            return "native"
        return "prompt" if self.has("chat") else "off"

    @property
    def tools(self) -> bool:
        return self.tool_mode != "off"

    @property
    def reasoning(self) -> bool:
        return self.has("reasoning") and bool(self.manifest and "reasoning" in self.manifest.capabilities) \
            and self.preset.env.get("REASONING", "") != "off"          # the preset turned it off

    @property
    def embeddings(self) -> bool:
        return self.has("embeddings") and bool(self.manifest and "embeddings" in self.manifest.capabilities)

    def capabilities(self, efforts: list[str] | None = None) -> dict:
        efforts = efforts if efforts is not None else self.engine.reasoning_efforts
        return {
            "chat": self.has("chat"), "completion": self.has("completions"), "responses": self.has("responses"),
            "anthropic_messages": self.has("messages"),
            "vision": self.vision, "image_input": self.vision,
            "tools": self.tools, "tool_calls": self.tools, "function_calling": self.tools,
            "tool_mode": self.tool_mode,
            "reasoning": self.reasoning, "thinking": self.reasoning,
            "reasoning_efforts": (["none"] + [e for e in efforts if e not in EFFORT_OFF])
                                 if self.reasoning and not self.thinking_always else [],
            "reasoning_always": self.thinking_always,
            "structured_outputs": self.has("json_schema"), "json_mode": self.has("json_object"),
            "logprobs": self.has("logprobs"), "embeddings": self.embeddings,
            "streaming": True, "parallel_requests": max(self.slots, 1),
        }

    def supported_parameters(self) -> list[str]:
        """OpenRouter-style list of request parameters the model honours."""
        out = ["max_tokens", "max_completion_tokens", "temperature", "top_p", "top_k", "stop", "seed",
               "presence_penalty", "frequency_penalty", "stream", "stream_options"]
        if self.has("min_p"):
            out.append("min_p")
        if self.has("repeat_penalty"):
            out.append("repeat_penalty")
        if self.tools:
            out += ["tools", "tool_choice", "parallel_tool_calls"]
        if self.reasoning:
            out += ["include_reasoning"] if self.thinking_always else ["reasoning", "reasoning_effort", "include_reasoning"]
        if self.has("json_schema"):
            out += ["response_format", "structured_outputs"]
        if self.has("logprobs"):
            out += ["logprobs", "top_logprobs"]
        return out

    # --------------------------------------------------------- model card --
    @property
    def digest(self) -> str:
        return hashlib.sha256(f"{self.id}|{self.model_id}|{self.size_bytes}|{int(self.modified)}".encode()).hexdigest()

    @property
    def vram_estimate(self) -> int:
        return int((self.manifest.min_vram_gib if self.manifest else 0) * GIB)

    def details(self) -> dict:
        m = self.manifest
        arch = m.arch if m and m.arch else ""
        return {"parent_model": "", "format": (m.format if m else "") or "", "family": arch,
                "families": [arch] if arch else [], "parameter_size": (m.params if m else "") or "",
                "quantization_level": (m.quant if m else "") or ""}

    def card(self, state: str = "available", efforts: list[str] | None = None) -> dict:
        """OpenAI /v1/models entry, with capabilities for agents (OpenRouter-style fields)."""
        inputs = ["text", "image"] if self.vision else ["text"]
        card = {"id": self.id, "object": "model", "created": int(self.modified), "owned_by": OWNER,
                "name": self.display_name, "description": self.summary or self.preset.description,
                "capabilities": self.capabilities(efforts),
                "supported_parameters": self.supported_parameters(),
                "architecture": {"input_modalities": inputs, "output_modalities": ["text"],
                                 "modality": "+".join(inputs) + "->text"},
                "modalities": {"input": inputs, "output": ["text"]}}
        if self.context_length:
            card["context_length"] = card["max_model_len"] = self.context_length
            card["top_provider"] = {"context_length": self.context_length, "is_moderated": False}
        m = self.manifest
        card["ik_local_ai"] = {"engine": self.engine.id, "engine_name": self.engine.name,
                               "base_model": self.base_model, "model": self.model_id, "model_name": self.model_name,
                               "architecture": m.arch if m else "", "parameters": m.params if m else "",
                               "quantization": m.quant if m else "", "format": m.format if m else "",
                               "preset_id": self.preset.id, "preset": self.preset.variant, "title": self.preset.name,
                               "aliases": self.aliases,
                               "ollama_name": self.ollama_name,
                               "origin": self.preset.origin, "gpu_support": self.support, "slots": self.slots,
                               "ai_tuned": self.preset.ai_tuned, "tuning": self.preset.tuning or None,
                               "vision": self.vision, "state": state, "size_bytes": self.size_bytes,
                               "description": self.summary}
        return card


def _int(v: str | None) -> int:
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return 0


def _mtime(m: ModelManifest | None, models_dir) -> float:
    if not m:
        return 0.0
    try:
        return max((d.stat().st_mtime for d in m.dirs(models_dir) if d.exists()), default=0.0)
    except OSError:
        return 0.0


def catalog(ctx: Context) -> list[ModelEntry]:
    """Presets that can be served right now: installed engine, downloaded model,
    engine not marked unsupported on the selected GPU."""
    out: list[ModelEntry] = []
    installed: dict[str, bool] = {}
    for eng, prof, p in ctx.presets():
        sup = eng.support_for(ctx.gpu)
        if sup.status == UNSUPPORTED:
            continue
        if eng.id not in installed:
            installed[eng.id] = bool(updates.installed_version(ctx, eng))
        if not installed[eng.id]:
            continue
        m = eng.models.get(p.model)
        if p.model and not m:
            continue
        st = mdl.status(m, ctx.cfg.models_dir) if m else None
        if st and not st.present:
            continue
        env = {**(m.env(ctx.cfg.models_dir) if m else {}), **p.env}
        base = m.base_model if m else ""
        prefix = _slug(base)
        legacy = p.id if not prefix or p.id.startswith(prefix) else f"{prefix}-{p.id}"   # ids before 0.1.0-beta.2
        mid = p.model_key or legacy
        if any(e.id == mid for e in out):          # titles are unique per card; this is only a safety net
            mid = f"{mid}-{p.id}"
        aliases = [a for a in dict.fromkeys([legacy, f"{prefix}:{p.id}" if prefix else ""]) if a and a != mid]
        out.append(ModelEntry(
            id=mid, aliases=aliases,
            engine=eng, profile=prof, preset=p, model_id=m.id if m else "", model_name=m.name if m else p.name,
            support=sup.status,
            context_length=(_int(env.get(eng.context_env)) if eng.context_env else 0) or eng.context_default,
            slots=_int(env.get(eng.slots_env)) if eng.slots_env else 0,
            base_model=base,
            vision=bool(m and m.has_vision(ctx.cfg.models_dir)) and env.get("VISION", "1") != "0",
            manifest=m, size_bytes=st.size if st else 0, modified=_mtime(m, ctx.cfg.models_dir),
            summary=describe.summary(describe.facts(eng, p, ctx.gpu, ctx.cfg.models_dir))))
    return out


def has_images(data: dict) -> bool:
    """True when a chat / responses / messages body carries image parts."""
    def walk(v) -> bool:
        if isinstance(v, dict):
            if v.get("type") in ("image_url", "input_image", "image"):
                return True
            if v.get("images"):                       # Ollama message
                return True
            return any(walk(x) for x in v.values() if isinstance(x, (dict, list)))
        if isinstance(v, list):
            return any(walk(x) for x in v)
        return False
    return walk(data.get("messages")) or walk(data.get("input")) or bool(data.get("images"))


def json_format(data: dict) -> str:
    """The structured-output feature a request needs: json_schema, json_object or ""."""
    rf = data.get("response_format")
    if rf is None and isinstance(data.get("text"), dict):      # Responses API: text.format
        rf = data["text"].get("format")
    t = rf.get("type") if isinstance(rf, dict) else ""
    return t if t in ("json_schema", "json_object") else ""


def has_tools(data: dict) -> bool:
    return bool(data.get("tools"))


def resolve(model: str | None, entries: list[ModelEntry], loaded: str | None, default: str | None
            ) -> ModelEntry | None:
    """'model' from a request -> entry. Accepts the model id, the bare preset id,
    the older ids (`qwen4-35b-a3b-xe-agents`, `qwen4-35b-a3b:xe-agents`), the Ollama
    name (`qwen4-35b-a3b:128k-xebit4.3-int8-4slots`, `<id>:latest`),
    `ik-local-ai/<id>` or `<publisher>/<id>`, the display name, or a model manifest
    id (prefers the loaded preset, then the profile default). With no model: the
    loaded preset, else the default. `loaded` / `default` are preset ids."""
    by_preset = {e.preset.id.lower(): e for e in entries}
    by_id = {**by_preset, **{a.lower(): e for e in entries for a in e.aliases}, **{e.id.lower(): e for e in entries},
             **{e.ollama_name.lower(): e for e in entries}, **{e.display_name.lower(): e for e in entries}}
    if not model:
        for pid in (loaded, default):
            if pid and pid.lower() in by_preset:
                return by_preset[pid.lower()]
        return entries[0] if entries else None
    key = model.strip().lower()
    candidates = [key]
    if "/" in key:
        candidates.append(key.split("/", 1)[1])
    for k in list(candidates):
        if k.endswith(":latest"):
            candidates.append(k[:-7])
        elif ":" in k:
            candidates.append(k.replace(":", "-", 1))
    for k in candidates:
        if k in by_id:
            return by_id[k]
    for k in candidates:
        same = [e for e in entries if e.model_id.lower() == k or e.model_name.lower() == k]
        if same:
            return (next((e for e in same if e.preset.id == loaded), None)
                    or next((e for e in same if e.preset.id == e.profile.default_preset), None) or same[0])
    return None


def normalize_effort(value, levels: list[str]) -> str | None:
    """Map a requested reasoning effort onto the engine's accepted values.
    Returns the value to send, or None to drop the field (engine default)."""
    if value is None or value is True:
        return None
    v = "none" if value is False else str(value).strip().lower()
    if v in EFFORT_DEFAULT or not v:
        return None
    if v in EFFORT_OFF:
        return next((x for x in levels if x in EFFORT_OFF), "none")
    if not levels or v in levels:
        return v
    graded = [x for x in levels if x in EFFORT_ORDER]
    if not graded or v not in EFFORT_ORDER:
        return None
    rank = EFFORT_ORDER.index(v)
    above = [x for x in graded if EFFORT_ORDER.index(x) >= rank]
    return min(above, key=EFFORT_ORDER.index) if above else max(graded, key=EFFORT_ORDER.index)


def _dig(d, dotted: str):
    for part in dotted.split("."):
        if not isinstance(d, dict):
            return None
        d = d.get(part)
    return d


# ============================================================== controller ==
class MainThreadQueue:
    """Run callables on the main thread (headless loop). Popen must happen there (PDEATHSIG)."""

    def __init__(self) -> None:
        self.q: queue.Queue = queue.Queue()

    def call(self, fn, *args, timeout: float = 120):
        fut: Future = Future()
        self.q.put((fn, args, fut))
        return fut.result(timeout)

    def run_pending(self) -> None:
        while True:
            try:
                fn, args, fut = self.q.get_nowait()
            except queue.Empty:
                return
            try:
                fut.set_result(fn(*args))
            except Exception as exc:     # report to the waiting thread
                fut.set_exception(exc)


class Controller:
    """Make a preset the loaded one (blocking; runs in router worker threads)."""

    def __init__(self, ctx: Context, mgr, start_on_main: Callable[[Preset], str | None],
                 say: Callable[[str], None], quitting: Callable[[], bool] = lambda: False) -> None:
        self.ctx, self.mgr, self.start_on_main, self.say, self.quitting = ctx, mgr, start_on_main, say, quitting
        self._lock = threading.Lock()

    def _backend_busy(self) -> bool:
        """Requests running on the engine that did not come through the provider
        (e.g. clients using the engine's own port)."""
        from .stats import parse_prometheus
        st = self.mgr.state
        names = st.engine.metric_names if st.engine else {}
        if st.phase != "ready" or not names.get("running"):
            return False
        try:
            with urllib.request.urlopen(f"http://{st.host}:{st.port}{st.engine.metrics_path}", timeout=2) as r:
                raw = parse_prometheus(r.read().decode())
            return bool(raw.get(names["running"], 0))
        except Exception:
            return False

    def ensure(self, pid: str) -> str | None:
        with self._lock:
            return self._ensure(pid)

    def unload(self) -> str | None:
        """Free the GPU now (the next request for the model loads it again)."""
        with self._lock:
            st = self.mgr.state
            if not st.owned or st.phase != "ready":
                return None
            waited = time.time()
            while self._backend_busy() and time.time() - waited < DRAIN_TIMEOUT:
                time.sleep(1)
            self.say(f"unloading '{st.preset.id if st.preset else '?'}' (API request)")
            return None if self.mgr.unload() else "the model could not be unloaded"

    def _ensure(self, pid: str) -> str | None:
        found = self.ctx.find_preset(pid)
        if not found:
            return f"unknown model '{pid}'"
        eng, _, p = found
        attempted = False
        deadline = time.time() + LOAD_TIMEOUT
        while time.time() < deadline:
            if self.quitting():
                return "ik-local-ai is shutting down"
            st = self.mgr.state
            same = st.owned and st.preset is not None and st.preset.id == pid
            if st.phase == "external":
                who = st.engine.name if st.engine else "a server"
                return (f"{who} was started outside ik-local-ai-cli (pid {st.pid}) and holds the GPU; "
                        "stop it so the provider can load models")
            if same and st.phase == "ready":
                return None
            if st.phase in ("starting", "stopping") and (same or not st.owned):
                time.sleep(0.25)
                continue
            if st.owned and not same and st.phase in ("starting", "ready", "unloaded"):
                waited = time.time()
                while self._backend_busy() and time.time() - waited < DRAIN_TIMEOUT:
                    time.sleep(1)
                self.say(f"switching model: {st.preset.id if st.preset else '?'} -> {pid}")
                self.mgr.stop()
                continue
            if attempted and st.phase == "crashed":
                return f"{eng.name} {st.crash_text} (while loading '{pid}')"
            if attempted and st.phase == "stopped":
                return "the server was stopped while the model was loading"
            if st.phase in ("stopped", "crashed") or (same and st.phase == "unloaded"):
                if blocked := self.mgr.limiter.blocked(pid):
                    return blocked
                if self.mgr.limiter.wait_s(pid) > 0:
                    time.sleep(0.25)
                    continue
                self.say(f"loading '{pid}' ({eng.name}) for a request")
                try:
                    err = self.start_on_main(p)
                except Exception as exc:
                    err = str(exc)
                attempted = True
                if err:
                    return err
            time.sleep(0.25)
        return f"timed out after {LOAD_TIMEOUT // 60} min waiting for '{pid}' to load"


# ================================================================== router ==
SELF_ID = secrets.token_urlsafe(24)   # this process's own callers (benchmark page) skip the key check
INTERNAL_HEADER = "X-IK-Internal"


def _asks_reasoning(data: dict) -> bool:
    """The request says something about reasoning itself (any of the usual switches)."""
    kw = data.get("chat_template_kwargs")
    return any(k in data for k in ("reasoning_effort", "reasoning", "thinking", "think", "enable_thinking")) \
        or (isinstance(kw, dict) and "enable_thinking" in kw)


def oai_error(message: str, etype: str = "invalid_request_error", code: str | None = None) -> dict:
    return {"error": {"message": message, "type": etype, "code": code}}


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


NOISE = "the engine's output became unreadable"
DAMAGED = "the model in GPU memory is damaged"
EMPTY = "the engine generated tokens without any text"


class ProviderRouter:
    def __init__(self, host: str, port: int, *, entries: Callable[[], list[ModelEntry]],
                 current: Callable[[], tuple[str | None, str, str, int]], ensure: Callable[[str], str | None],
                 default_id: Callable[[], str | None], on_activity: Callable[[], None],
                 unload: Callable[[], str | None] | None = None,
                 idle_expiry: Callable[[], float | None] | None = None) -> None:
        self.host, self.port = host, port
        self.entries, self.current, self.ensure = entries, current, ensure
        self.default_id, self.on_activity = default_id, on_activity
        self._unload = unload
        self.idle_expiry = idle_expiry or (lambda: None)
        # reply checks (health.py): settings, which engine run is loaded, and what ends a broken run
        self.watch: Callable[[], Watch] = Watch
        self.engine_run: Callable[[], float] = lambda: 0.0
        self.recover: Callable[[str, float], bool] = lambda reason, run: False
        self.engine: Callable[[], Engine | None] = lambda: None
        self.shared: Callable[[], float | None] = lambda: None     # shared GPU memory in bytes, where known
        self.vram: Callable[[], float | None] = lambda: None       # VRAM in use in bytes, where known
        self.tape = replies.Tape()                                  # the last replies, for the Live output view
        self.test: selftest.SelfTest | None = None                  # of the engine run it names
        self._testing = asyncio.Lock()
        self.recoveries = 0
        self.inflight = 0              # requests being answered by the loaded model
        self.waiting = 0               # requests waiting for a load / switch
        self.swapping = False
        self.requests = 0
        self.switches = 0
        self.last_error = ""
        self.last_model = ""
        self.live_efforts: dict[str, list[str]] = {}   # preset id -> efforts reported by the running engine
        self.live_default: dict[str, str] = {}         # preset id -> the engine's default effort
        self.served_name: dict[str, str] = {}          # preset id -> the model name the engine insists on
        self.responses: dict = {}                       # LM Studio stateful chats (api_lmstudio)
        self._lock: asyncio.Lock | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server = None
        self._thread: threading.Thread | None = None
        # security (ui/headless set these from Settings): keys always on the LAN gateway, optional here
        self.require_key_local = False
        self._recovering = 0.0            # the engine run being replaced
        self._recovery: asyncio.Task | None = None
        self._lan_server = None
        self.lan_port = 0                 # gateway port in WSL while LAN access is open, else 0
        self.lan_requests = 0
        self._lan_pending = 0

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    # ------------------------------------------------------------ lifecycle --
    def start(self) -> str | None:
        started = threading.Event()
        err: list[str] = []

        def run() -> None:
            loop = asyncio.new_event_loop()
            self._loop = loop
            self._lock = asyncio.Lock()
            try:
                self._server = loop.run_until_complete(
                    asyncio.start_server(self._handle, self.host, self.port, reuse_address=True, limit=MAX_REQUEST_HEAD))
            except OSError as exc:
                err.append(f"cannot listen on {self.host}:{self.port}: {exc.strerror or exc}")
                started.set()
                loop.close()
                return
            started.set()
            try:
                loop.run_forever()
            finally:
                loop.close()

        self._thread = threading.Thread(target=run, name="provider", daemon=True)
        self._thread.start()
        started.wait(10)
        return err[0] if err else None

    def open_lan(self, port: int) -> str | None:
        """Open the LAN gateway: a second listener on 127.0.0.1:<port> where every request needs a key
        (Windows forwards the LAN port to it, see lanwin.py). Returns an error or None."""
        if self._lan_server and self.lan_port == port:
            return None
        self.close_lan()
        if not self._loop or self._loop.is_closed():
            return "the model provider is not running"
        if not security.store().keys:
            return "create an API key first: the network needs one"

        async def _open():
            return await asyncio.start_server(lambda r, w: self._handle(r, w, lan=True), "127.0.0.1", port,
                                              reuse_address=True, limit=MAX_REQUEST_HEAD)
        try:
            self._lan_server = asyncio.run_coroutine_threadsafe(_open(), self._loop).result(10)
        except OSError as exc:
            return f"cannot listen on 127.0.0.1:{port}: {exc.strerror or exc}"
        except Exception as exc:  # timeout or a closed loop: report, don't crash the UI
            return f"cannot open the LAN gateway: {exc}"
        self.lan_port = port
        return None

    def close_lan(self) -> None:
        srv, loop = self._lan_server, self._loop
        self._lan_server, self.lan_port = None, 0
        if srv and loop and not loop.is_closed():
            loop.call_soon_threadsafe(srv.close)

    def stop(self) -> None:
        self.close_lan()
        security.store().flush()
        loop, srv = self._loop, self._server
        if not loop or loop.is_closed():
            return

        async def _close() -> None:
            if srv:
                srv.close()
            for t in asyncio.all_tasks():
                if t is not asyncio.current_task():
                    t.cancel()
        try:
            asyncio.run_coroutine_threadsafe(_close(), loop).result(5)
        except Exception:
            pass
        loop.call_soon_threadsafe(loop.stop)
        if self._thread:
            self._thread.join(5)
        self._server = self._loop = None

    # ------------------------------------------------- state for the APIs --
    async def catalog(self) -> list[ModelEntry]:
        return await asyncio.get_running_loop().run_in_executor(None, self.entries)

    def find(self, model, entries: list[ModelEntry]) -> ModelEntry | None:
        return resolve(model if isinstance(model, str) else None, entries, self.current()[0], self.default_id())

    def is_loaded(self, e: ModelEntry) -> bool:
        cur, phase, _, _ = self.current()
        return cur == e.preset.id and phase == "ready"

    def state_of(self, e: ModelEntry) -> str:
        cur, phase, _, _ = self.current()
        if cur != e.preset.id:
            return "available"
        return {"ready": "loaded", "starting": "loading", "unloaded": "unloaded (idle)"}.get(phase, phase)

    def engine_addr(self) -> tuple[str, int]:
        _, _, host, port = self.current()
        return host, port

    def efforts(self, e: ModelEntry) -> list[str]:
        return self.live_efforts.get(e.preset.id) or e.engine.reasoning_efforts

    def thinking_default_off(self, e: ModelEntry) -> bool:
        """The model doesn't reason unless asked (engine report once loaded, else the manifest)."""
        live = self.live_default.get(e.preset.id)
        if live is not None:
            return live.lower() in EFFORT_OFF
        return bool(e.manifest and e.manifest.thinking == "off-by-default")

    def reasoning_by_default(self, e: ModelEntry) -> bool:
        """The preset asks for reasoning (REASONING=on) but the model only reasons when a request asks."""
        return e.reasoning and not e.thinking_always and e.preset.env.get("REASONING", "") == "on" \
            and self.thinking_default_off(e)

    async def lease(self, e: ModelEntry) -> tuple[str | None, float]:
        """Wait until `e` is loaded and ready; count the caller as in flight.
        Returns (error, seconds spent loading). Call release() when done."""
        self.requests += 1
        self.last_model = e.id
        self.on_activity()
        t0 = time.time()
        loaded_before = self.is_loaded(e)
        while True:
            err = await self._acquire(e.preset.id)
            if err:
                self.last_error = err
                return err, 0.0
            await self._learn(e)
            if await self._intact(e):
                return None, (0.0 if loaded_before else time.time() - t0)
            self.release()                    # damaged: it is being replaced, then this request goes to the fresh one
            loaded_before = False
            if self._recovery:
                await asyncio.shield(self._recovery)

    async def _learn(self, e: ModelEntry) -> None:
        """What only the running engine can say."""
        if e.engine.live_caps and e.preset.id not in self.live_efforts:
            await self._fetch_live_caps(e)
        if e.engine.served_model and e.preset.id not in self.served_name:
            await self._fetch_served_name(e)

    async def _intact(self, e: ModelEntry) -> bool:
        """Self-test (selftest.py): once per load to learn what the model answers, then only with a reason.
        False = the model is damaged and its engine is being restarted."""
        if not self.watch().selftest:
            return True
        async with self._testing:
            run = self.engine_run()
            t = self.test
            fresh = t is None or t.run != run
            if fresh:
                t = self.test = selftest.SelfTest(run)
                why, which = "after loading", list(selftest.QUESTIONS)
            else:
                why, which = t.reason(self.shared(), self.vram()), t.passed
                if not why or not which:
                    return True
            rec = self.tape.start(e.id, "self-test", f"({why})")
            show = lambda q, a, ok: self.tape.write(rec, [("note", f"{q}\n"), ("text", a + "\n"), ("note", "right\n" if ok else "wrong\n")])
            try:
                right = await selftest.ask(self, e, which, show)
            finally:
                self.tape.end(rec)
            if right is None:                 # no answer: the request itself will show what is wrong
                return True
            t.done(self.shared(), self.vram())
            if fresh:
                t.passed = right
                return True
            if not selftest.failed(which, right):
                return True
            self.tape.end(rec, f"{DAMAGED} ({why})")
            rec.note = f"{DAMAGED} ({why}); the engine is restarted"
            self.sick(f"{DAMAGED} ({why}; {len(which) - len(right)} of {len(which)} self-test answers wrong)", run)
            return False

    def suspect(self, run: float) -> str:
        """A reply looks like garbage: test before the next request. Returns a reason to stop it at once."""
        t = self.test
        if t is None or t.run != run or not t.passed:
            return ""
        t.odd = True
        return f"{DAMAGED} (GPU memory was moved to RAM and the reply is garbage)" if self.memory_moved() else ""

    def memory_moved(self) -> bool:
        """Since the last self-test of the running engine. The UI and headless mode ask every second: a peak
        between two requests would be missed otherwise."""
        t = self.test
        return t is not None and t.run == self.engine_run() and t.moved(self.shared(), self.vram())

    def check_thin(self, rec: replies.Reply | None, tokens: int, run: float) -> None:
        """Far more tokens than text: the reply went silent on the way, so test before the next request."""
        if rec and tokens >= selftest.THIN_TOKENS and rec.chars < tokens:
            rec.odd = True
            self.suspect(run)

    async def _fetch_served_name(self, e: ModelEntry) -> None:
        """Engines that reject any other model name (Strata) get the one their /v1/models lists."""
        host, port = self.engine_addr()
        try:
            resp = await asyncio.wait_for(engine_request(host, port, "GET", "/v1/models"), 5)
            data = await asyncio.wait_for(resp.json(), 5)
            resp.close()
            name = (data.get("data") or [{}])[0].get("id")
        except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, ValueError, AttributeError, IndexError):
            return
        if isinstance(name, str) and name:
            self.served_name[e.preset.id] = name

    def release(self) -> None:
        self.inflight = max(0, self.inflight - 1)
        self.on_activity()

    async def unload(self, e: ModelEntry | None = None) -> str | None:
        """Unload the loaded model (if `e` is given, only when it is the loaded one),
        after its running requests finish."""
        if not self._unload:
            return "unloading is not available here"
        assert self._lock is not None
        async with self._lock:
            cur, phase, _, _ = self.current()
            if phase != "ready" or (e is not None and cur != e.preset.id):
                return None
            t0 = time.time()
            self.swapping = True
            try:
                while self.inflight > 0 and time.time() - t0 < DRAIN_TIMEOUT:
                    await asyncio.sleep(0.2)
                return await asyncio.get_running_loop().run_in_executor(None, self._unload)
            finally:
                self.swapping = False

    async def live_tokens(self) -> float | None:
        """Tokens the engine generated so far; None if it doesn't say or answers several requests."""
        from .stats import parse_prometheus
        eng = self.engine()
        names = eng.metric_names if eng else {}
        if not names.get("live_tokens") or self.inflight != 1:
            return None
        host, port = self.engine_addr()
        try:
            resp = await asyncio.wait_for(engine_request(host, port, "GET", eng.metrics_path), 3)
            try:
                raw = parse_prometheus((await asyncio.wait_for(resp.read(), 3)).decode())
            finally:
                resp.close()
        except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, ValueError):
            return None
        return raw.get(names["live_tokens"])

    def damaged(self, status: int, text: str) -> bool:
        """The engine's error reply means its loaded model is damaged (engine.toml `broken_errors`)."""
        eng = self.engine()
        return status >= 500 and eng is not None and any(x in text for x in eng.broken_errors)

    def sick(self, reason: str, run: float) -> None:
        """A reply showed that engine run `run` is broken: unload it once its other requests ended
        (they get a few seconds: their replies come from the same broken engine)."""
        self.last_error = f"{reason}; the engine is restarted"
        if self._recovering != run:
            self._recovering = run
            self._recovery = asyncio.get_running_loop().create_task(self._recover(reason, run))

    async def _recover(self, reason: str, run: float) -> None:
        assert self._lock is not None
        async with self._lock:                 # new requests wait here and then load a fresh engine
            self.swapping = True
            try:
                t0 = time.time()
                while self.inflight > 0 and time.time() - t0 < RECOVER_GRACE_S:
                    await asyncio.sleep(0.1)
                if await asyncio.get_running_loop().run_in_executor(None, self.recover, reason, run):
                    self.recoveries += 1
            finally:
                self.swapping = False

    async def _fetch_live_caps(self, e: ModelEntry) -> None:
        host, port = self.engine_addr()
        try:
            resp = await asyncio.wait_for(engine_request(host, port, "GET", e.engine.live_caps), 5)
            data = await asyncio.wait_for(resp.json(), 5)
            resp.close()
        except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, ValueError):
            return
        default = _dig(data, e.engine.live_default) if e.engine.live_default else None
        if isinstance(default, str):
            self.live_default[e.preset.id] = default
        levels = _dig(data, e.engine.live_efforts) if e.engine.live_efforts else None
        if isinstance(levels, list) and levels:
            live = [str(x) for x in levels]
            off = [x for x in e.engine.reasoning_efforts if x in EFFORT_OFF]
            self.live_efforts[e.preset.id] = ([] if any(x in EFFORT_OFF for x in live) else off) + live

    def prepare_openai(self, e: ModelEntry, path: str, data: dict) -> dict:
        """Adapt a request to what the engine accepts: the model name, reasoning effort names,
        /tokenize field names."""
        if e.preset.id in self.served_name and "model" in data:
            data["model"] = self.served_name[e.preset.id]
        levels = self.efforts(e)
        if e.thinking_always:           # nothing to switch: drop the knobs instead of tripping the engine
            data.pop("reasoning_effort", None)
            if isinstance(data.get("reasoning"), dict):
                data["reasoning"].pop("effort", None)
            if isinstance(data.get("chat_template_kwargs"), dict):
                data["chat_template_kwargs"].pop("enable_thinking", None)
        # "on" means the engine's default, unless that default is off (Gemma-4 on xe-serve): then a real level
        def on(v):
            if (v is True or (isinstance(v, str) and v.strip().lower() in EFFORT_DEFAULT)) \
                    and self.thinking_default_off(e):
                return "medium"
            return v
        if self.reasoning_by_default(e) and not _asks_reasoning(data):
            # the preset turns reasoning on, the model's default is off (Gemma-4 on xe-serve): ask for it
            if path in ("/v1/responses", "/responses"):
                data["reasoning"] = {**(data.get("reasoning") or {}), "effort": "on"}
            elif path not in ("/tokenize", "/detokenize", "/v1/completions", "/completions"):
                data["reasoning_effort"] = "on"
        if "reasoning_effort" in data:
            v = normalize_effort(on(data.get("reasoning_effort")), levels)
            if v is None:
                data.pop("reasoning_effort")
            else:
                data["reasoning_effort"] = v
        r = data.get("reasoning")
        if isinstance(r, dict) and "effort" in r:
            v = normalize_effort(on(r.get("effort")), levels)
            if path in ("/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions"):
                data.pop("reasoning")            # chat completions take reasoning_effort
                if v is not None and "reasoning_effort" not in data:
                    data["reasoning_effort"] = v
            elif v is None:
                r.pop("effort")
            else:
                r["effort"] = v
        if path == "/v1/messages":
            th = data.get("thinking")
            if isinstance(th, dict) and th.get("type") == "disabled":
                # llama.cpp's Messages endpoint ignores `thinking`; the template switch works everywhere
                kw = data.setdefault("chat_template_kwargs", {})
                if isinstance(kw, dict):
                    kw.setdefault("enable_thinking", False)
        if path == "/tokenize":
            if "content" in data and "prompt" not in data:
                data["prompt"] = data["content"]
            elif "prompt" in data and "content" not in data:
                data["content"] = data["prompt"]
        return data

    async def _status(self) -> dict:
        cur, phase, _, _ = self.current()
        entries = await self.catalog()
        loaded = next((e.id for e in entries if e.preset.id == cur), cur)
        return {"status": "ok", "provider": OWNER, "version": __version__, "url": self.url,
                "loaded": loaded, "loaded_preset": cur, "phase": phase,
                "models": [e.id for e in entries], "inflight": self.inflight, "waiting": self.waiting,
                "switching": self.swapping, "requests": self.requests, "switches": self.switches,
                "last_model": self.last_model, "last_error": self.last_error, "recoveries": self.recoveries,
                "apis": {"openai": "/v1", "ollama": "/api", "lmstudio": "/api/v1 (and /api/v0)"}}

    async def _acquire(self, pid: str) -> str | None:
        """Wait until `pid` is the loaded, ready model; count the request as in flight."""
        assert self._lock is not None
        loop = asyncio.get_running_loop()
        self.waiting += 1
        try:
            while True:
                cur, phase, _, _ = self.current()
                if cur == pid and phase == "ready" and not self.swapping:
                    self.inflight += 1
                    return None
                async with self._lock:           # one load/switch at a time, FIFO
                    cur, phase, _, _ = self.current()
                    if cur == pid and phase == "ready":
                        continue
                    self.swapping = True
                    try:
                        t0 = time.time()
                        while self.inflight > 0:   # let running requests on the old model finish
                            if time.time() - t0 > DRAIN_TIMEOUT:
                                return f"timed out waiting for running requests on '{cur}' to finish"
                            await asyncio.sleep(0.2)
                        err = await loop.run_in_executor(None, self.ensure, pid)
                        if cur and cur != pid and not err:
                            self.switches += 1
                            self.live_efforts.pop(cur, None)
                            self.live_default.pop(cur, None)
                    finally:
                        self.swapping = False
                    if err:
                        return err
        finally:
            self.waiting -= 1

    # -------------------------------------------------------------- serving --
    def reply(self, req: Request, writer, code: int, body: object = b"", ctype: str | None = None,
              extra: list[str] | None = None) -> None:
        req.answered = True
        writer.write(response(code, body, ctype, (extra or []) + req.cors(), head_only=req.method == "HEAD"))

    def start_stream(self, req: Request, writer, ctype: str, code: int = 200) -> None:
        req.answered = True
        writer.write(stream_head(code, ctype, req.cors()))

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, lan: bool = False) -> None:
        pending = False
        req = None
        try:
            if lan:
                if self._lan_pending >= LAN_PENDING_MAX:
                    return
                self._lan_pending += 1
                pending = True
            try:
                req = await read_head(reader)
                if not req:
                    return
                if lan:
                    self.lan_requests += 1
                if refused := self._gate(req, lan):          # before the body: strangers can't fill the memory
                    code, body, extra = refused
                    if lan:
                        await asyncio.sleep(LAN_REFUSE_DELAY_S)
                    self.reply(req, writer, code, body, extra=extra)
                    await linger(reader, writer)
                    return
                if pending:
                    self._lan_pending -= 1
                    pending = False
                if req.method != "OPTIONS":
                    await read_body(req, reader, writer)
            except BadRequest as exc:
                req = req or Request("GET", "/", [], b"")
                self.reply(req, writer, exc.code, oai_error(exc.message))
                await linger(reader, writer)
                return
            try:
                await self._dispatch(req, writer)
            except (RecursionError, TypeError, AttributeError, KeyError) as exc:
                # a field of the wrong type, or nested too deeply
                if req.answered:
                    raise
                self.reply(req, writer, 400, oai_error(f"malformed request ({type(exc).__name__})"))
        except asyncio.CancelledError:
            pass
        except (ConnectionError, OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError,
                ValueError):
            pass
        finally:
            if pending:
                self._lan_pending -= 1
            try:
                await writer.drain()
            except (ConnectionError, OSError):
                pass
            writer.close()

    def _gate(self, req: Request, lan: bool) -> tuple[int, dict, list[str]] | None:
        """None when the request may pass, else the refusal: a browser page from elsewhere, no valid key
        (always needed from the network), or a foreign host name (DNS rebinding) without one."""
        origin = req.header("origin")
        if origin and not req.cors():
            return 403, oai_error(f"origin {_printable(origin)} is not allowed (local pages only)", "permission_error"), []
        if req.method == "OPTIONS":
            return None
        if err := self._auth(req, lan):
            return 401, oai_error(err, "authentication_error", "invalid_api_key"), ['WWW-Authenticate: Bearer realm="ik-local-ai"']
        if not lan and not self.require_key_local and not local_host(req.header("host")):
            ks = security.store()
            if not ks.check(ks.presented(req.header)):
                return 403, oai_error(f"host name {_printable(req.header('host'))} is not allowed without an API key; "
                                      "use 127.0.0.1 or localhost", "permission_error"), []
        return None

    def _auth(self, req: Request, lan: bool) -> str | None:
        """None when the request may pass. Keys: always from the network, here only when required."""
        if not lan and not self.require_key_local:
            return None
        if not lan and secrets.compare_digest(req.header(INTERNAL_HEADER.lower()).encode(), SELF_ID.encode()):
            return None
        ks = security.store()
        if ks.check(ks.presented(req.header)):
            return None
        ks.failures += 1
        ks.last_failure = (f"{time.strftime('%H:%M:%S')} {'network' if lan else 'this computer'} "
                           f"{_printable(req.method, 10)} {_printable(req.path)}")
        if not ks.keys:
            return "this provider requires an API key, and none exists yet (ik-local-ai-cli provider key new NAME)"
        return ("missing or invalid API key: send it as 'Authorization: Bearer <key>' "
                "(or 'x-api-key: <key>' for Anthropic clients)")

    def _trace(self, req: Request) -> None:
        data = req.json() if req.body else None
        rec = {"t": round(time.time(), 3), "method": req.method, "path": req.path,
               "ua": req.header("user-agent")[:60]}
        if isinstance(data, dict):
            rec["model"] = data.get("model")
            rec["keys"] = sorted(data)
            for k in ("reasoning_effort", "reasoning", "think", "stream", "max_tokens", "keep_alive"):
                if k in data:
                    rec[k] = data[k]
        try:
            with open(TRACE_FILE, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except OSError:
            pass

    async def _dispatch(self, req: Request, writer) -> None:
        from . import api_lmstudio, api_ollama
        method, path = req.method, req.path
        if TRACE_FILE:
            self._trace(req)
        if method == "OPTIONS":
            allow = req.header("access-control-request-headers") or "Authorization, Content-Type"
            self.reply(req, writer, 204, extra=["Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS, HEAD",
                                                f"Access-Control-Allow-Headers: {allow}",
                                                "Access-Control-Max-Age: 86400"])
            return
        if method in ("GET", "HEAD") and path == "/":
            self.reply(req, writer, 200, f"{OWNER} is running (OpenAI /v1, Ollama /api, LM Studio /api/v1)")
            return
        if path.startswith(("/api/v0/", "/api/v1/")):
            if await api_lmstudio.handle(self, req, writer):
                return
        elif path.startswith("/api/"):
            if await api_ollama.handle(self, req, writer):
                return
        if method in ("GET", "HEAD") and path in ("/v1/models", "/models"):
            entries = await self.catalog()
            self.reply(req, writer, 200, {"object": "list", "data": [e.card(self.state_of(e), self.efforts(e))
                                                                       for e in entries]})
            return
        if method in ("GET", "HEAD") and path.startswith(("/v1/models/", "/models/")):
            mid = path.split("/models/", 1)[1]
            entries = await self.catalog()
            e = self.find(mid, entries)
            if e:
                self.reply(req, writer, 200, e.card(self.state_of(e), self.efforts(e)))
            else:
                self.reply(req, writer, 404, oai_error(f"model '{mid}' is not available", code="model_not_found"))
            return
        if method in ("GET", "HEAD") and path in ("/health", "/v1/health", "/status", "/v1/status"):
            self.reply(req, writer, 200, await self._status())
            return
        data = req.json()
        if method == "POST" and path in INFERENCE_PATHS:
            if not isinstance(data, dict):
                self.reply(req, writer, 400, oai_error("the request body must be a JSON object"))
                return
            await self.route_openai(req, writer, path, data)
            return
        cur, phase, host, port = self.current()
        if not PASSIVE_PATH.fullmatch(path):
            self.reply(req, writer, 404, oai_error(f"unknown endpoint {method} {path}", code="unknown_endpoint"))
            return
        if phase != "ready":
            self.reply(req, writer, 404, oai_error(f"{path}: no model is loaded", code="not_found"))
            return
        e = next((x for x in await self.catalog() if x.preset.id == cur), None)
        await self.forward(req, writer, req.target, req.body, host, port, e.id if e else None, passive=True)

    async def route_openai(self, req: Request, writer, path: str, data: dict, target: str | None = None) -> None:
        """OpenAI-style request -> the model it names (loaded on demand) -> the engine."""
        entries = await self.catalog()
        asked = data.get("model")
        e = self.find(asked, entries)
        if e is None:
            avail = ", ".join(x.id for x in entries) or "none (install an engine and download a model)"
            self.reply(req, writer, 404, oai_error(f"model '{asked}' is not available from {OWNER}. "
                                                   f"Available: {avail}", code="model_not_found"))
            return
        need = INFERENCE_PATHS.get(path, "")
        if (need and not e.has(need)) or (need == "embeddings" and not e.embeddings):
            why = ("it is a chat model, not an embedding model" if need == "embeddings"
                   else f"{e.engine.name} does not offer it")
            self.reply(req, writer, 400, oai_error(f"model '{e.id}' does not support {path}: {why}",
                                                   code="unsupported_endpoint"))
            return
        if not e.vision and has_images(data):
            seeing = ", ".join(x.id for x in entries if x.vision) or "none"
            self.reply(req, writer, 400, oai_error(f"model '{e.id}' cannot read images (no vision weights for "
                                                   f"{e.engine.name}). Models with image input: {seeing}",
                                                   code="image_input_not_supported"))
            return
        if has_tools(data) and not e.tools:
            self.reply(req, writer, 400, oai_error(f"model '{e.id}' does not support tools",
                                                   code="tools_not_supported"))
            return
        emulate = e.tool_mode == "prompt" and toolemu.wants(data)
        if emulate and not path.endswith("/chat/completions"):
            self.reply(req, writer, 400, oai_error(
                f"model '{e.id}' has no native tool calling on {e.engine.name}; {OWNER} provides tools for it "
                f"on /v1/chat/completions (and the Ollama / LM Studio chat APIs), not on {path}",
                code="tools_not_supported"))
            return
        if (fmt := json_format(data)) and not e.has(fmt):
            self.reply(req, writer, 400, oai_error(f"model '{e.id}' does not support structured output "
                                                   f"({fmt})", code="response_format_not_supported"))
            return
        err, _ = await self.lease(e)
        if err:
            self.reply(req, writer, 503, oai_error(f"{OWNER}: could not load '{e.id}': {err}", "server_unavailable"))
            return
        try:
            name = asked if isinstance(asked, str) and asked else e.id
            if emulate:
                await self.chat_with_prompt_tools(req, writer, e, data, name)
                return
            host, port = self.engine_addr()
            data = self.prepare_openai(e, path, data)
            rec = self.tape.start(e.id, path, replies.asked(data)) if need in ("chat", "completions", "responses", "messages") else None
            try:
                await self.forward(req, writer, target or req.target, json.dumps(data).encode(), host, port, name,
                                   passive=False, rec=rec)
            finally:
                if rec:
                    self.tape.end(rec)
        finally:
            self.release()

    async def chat_with_prompt_tools(self, req: Request, writer, e: ModelEntry, data: dict, name: str) -> None:
        """Chat completions with tools for a model without native tool calling (see toolemu)."""
        from .api_common import run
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
                self.start_stream(req, writer, "text/event-stream")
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
            g = await run(self, e, "/v1/chat/completions", data, on_delta)
        except EngineError as exc:
            if started:
                writer.write(sse({"error": {"message": exc.message, "type": "server_error"}}))
            else:
                self.reply(req, writer, exc.status if 400 <= exc.status < 600 else 500,
                           oai_error(exc.message, "server_error"))
            return
        if not stream:
            msg = {"role": "assistant", "content": g.content or (None if g.tool_calls else "")}
            if g.reasoning:
                msg["reasoning_content"] = g.reasoning
            if g.tool_calls:
                msg["tool_calls"] = g.tool_calls
            self.reply(req, writer, 200, {"id": cid, "object": "chat.completion", "created": created, "model": name,
                                          "choices": [{"index": 0, "message": msg, "finish_reason": g.finish}],
                                          "usage": g.usage})
            return
        if not started:
            self.start_stream(req, writer, "text/event-stream")
            writer.write(chunk({"role": "assistant", "content": ""}))
        writer.write(chunk({}, g.finish))
        if include_usage and g.usage:
            writer.write(sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": name,
                              "choices": [], "usage": g.usage}))
        writer.write(b"data: [DONE]\n\n")

    async def forward(self, req: Request, writer, target: str, body: bytes, host: str, port: int,
                      model_name: str | None, passive: bool, rec: replies.Reply | None = None) -> None:
        """Send to the engine and relay the answer. JSON and SSE bodies get the
        client's model name; anything else is piped unchanged."""
        watch = Watch(False, 0, 0) if passive else self.watch()
        run, deadline = self.engine_run(), Deadline(watch, None if passive else self.live_tokens, self.memory_moved)
        noise = NoiseDetector() if watch.noise and not quotes_noise(body) else None
        odd = selftest.Gibberish() if watch.selftest and rec else None

        def saw(parts: list[tuple[str, str]]) -> str:
            """Record what the model wrote; a reason to stop the reply, or ""."""
            if rec:
                self.tape.write(rec, parts)
            if odd and any([odd.feed(t) for _, t in parts]):
                rec.odd = True
                return self.suspect(run)
            return ""

        def ended(why: str) -> None:
            if rec:
                self.tape.end(rec, why)
        try:
            resp = await timed(engine_request(host, port, req.method, target,
                                              body if (body or req.method not in ("GET", "HEAD")) else None,
                                              req.headers), watch.first_min, "the engine did not answer")
        except Stalled as exc:
            self.sick(str(exc), run)
            ended(str(exc))
            self.reply(req, writer, 504, oai_error(f"{OWNER}: {exc}; it is restarted, try again", "server_error"))
            return
        except (OSError, asyncio.IncompleteReadError) as exc:
            ended(f"engine not reachable: {exc}")
            self.reply(req, writer, 502, oai_error(f"{OWNER}: engine not reachable: {exc}", "server_error"))
            return
        started = False
        req.answered = True               # from here on this function answers

        async def broken(why: str, code: int) -> None:
            """End the reply with an error the client can see (a cut stream looks like a finished one)."""
            ended(why)
            err = oai_error(f"{OWNER}: {why}", "server_error", "engine_failure")
            if not started:
                self.reply(req, writer, code, err)
            elif resp.is_sse:
                if req.path == "/v1/messages":
                    writer.write(sse({"type": "error", "error": {"type": "api_error", "message": f"{OWNER}: {why}"}},
                                     "error"))
                elif req.path == "/v1/responses":
                    writer.write(sse({"type": "error", "code": "server_error", "message": f"{OWNER}: {why}"}, "error"))
                else:
                    writer.write(sse(err))
                await writer.drain()

        try:
            keep = [resp.head_lines[0]] + [ln for ln in resp.head_lines[1:] if ln.split(":", 1)[0].strip().lower()
                                           not in ("connection", "keep-alive", "content-length", "transfer-encoding")
                                           and not ln.lower().startswith("access-control-")]
            keep += req.cors()
            if model_name and resp.is_json and not resp.is_sse:
                raw = b"".join([c async for c in deadline.items(resp.chunks())])
                try:
                    obj = _rewrite_model(json.loads(raw), model_name)
                    raw = json.dumps(obj).encode()
                except (ValueError, UnicodeDecodeError):
                    obj = None
                parts = reply_parts(obj)
                why = saw(parts)
                self.check_thin(rec, visible_tokens(obj), run)
                if resp.status >= 400:
                    ended(f"error {resp.status}: {raw.decode(errors='replace')[:300]}")
                if watch.noise and self.damaged(resp.status, raw.decode(errors="replace")):
                    why = DAMAGED
                elif noise and visible_tokens(obj) >= EMPTY_TOKENS and not parts:
                    why = EMPTY
                if why:
                    self.sick(why, run)
                    await broken(f"{why}; it is restarted, try again", 502)
                    return
                if noise and any([noise.feed(x) for _, x in parts] + [noise.finish()]):
                    self.sick(NOISE, run)
                    await broken(f"{NOISE}; it is restarted, try again", 502)
                    return
                writer.write(("\r\n".join(keep + [f"Content-Length: {len(raw)}", "Connection: close", "", ""])
                              ).encode("latin-1") + raw)
                return
            writer.write(("\r\n".join(keep + ["Connection: close", "", ""])).encode("latin-1"))
            await writer.drain()
            started = True
            buf, wrote = b"", False
            async for chunk in deadline.items(resp.chunks()):
                if not passive:
                    self.on_activity()
                if model_name and resp.is_sse:
                    buf += chunk
                    if b"\n" not in buf:
                        continue
                    done, buf = buf.rsplit(b"\n", 1)
                    lines = [_sse_line(ln, model_name) for ln in done.split(b"\n")]
                    texts = [t for _, ts, _ in lines for t in ts]       # (kind, text)
                    wrote = wrote or bool(texts)
                    if noise and not wrote and max(n for _, _, n in lines) >= EMPTY_TOKENS:
                        self.sick(EMPTY, run)
                        await broken(f"{EMPTY}; it is restarted, try again", 502)
                        return
                    if not texts:
                        self.check_thin(rec, max(n for _, _, n in lines), run)
                    if texts:
                        deadline.progress()
                        if why := saw(texts):
                            self.sick(why, run)
                            await broken(f"{why}; it is restarted, try again", 502)
                            return
                        if noise and any([noise.feed(t) for _, t in texts]):
                            self.sick(NOISE, run)
                            await broken(f"{NOISE}; it is restarted, try again", 502)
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
            if noise and noise.finish():      # a short reply, already sent: only the engine can be fixed
                self.sick(NOISE, run)
        except Stalled as exc:
            self.sick(str(exc), run)
            await broken(f"{exc}; it is restarted, try again", 504)
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
            await broken("the engine closed the connection before the reply was complete", 502)
        finally:
            resp.close()


def pick_default(entries: list[ModelEntry], last: str = "") -> str | None:
    """Model used when a request names none: the last used preset, else the
    default preset of the preferred engine (engine.toml priority)."""
    if not entries:
        return None
    if last and any(e.preset.id == last for e in entries):
        return last
    ranked = sorted(entries, key=lambda e: (e.support != "supported", -e.engine.priority,
                                            e.preset.id != e.profile.default_preset))
    return ranked[0].preset.id


# ============================================================ owner helper ==
def make_router(ctx: Context, mgr, ensure: Callable[[str], str | None], default_id: Callable[[], str | None],
                on_activity: Callable[[], None], unload: Callable[[], str | None] | None = None,
                idle_minutes: Callable[[], int] | None = None) -> tuple[ProviderRouter, Callable[[], None]]:
    """Router bound to a ServerManager, with a cached catalog. Returns (router, invalidate)."""
    cache: dict = {"t": 0.0, "v": []}
    lock = threading.Lock()

    def entries() -> list[ModelEntry]:
        with lock:
            if time.time() - cache["t"] > CATALOG_TTL:
                cache["v"] = catalog(ctx)
                cache["t"] = time.time()
            return cache["v"]

    def invalidate() -> None:
        cache["t"] = 0.0

    def current() -> tuple[str | None, str, str, int]:
        st = mgr.state
        pid = st.preset.id if (st.owned and st.preset) else None
        return pid, st.phase, st.host, st.port

    def idle_expiry() -> float | None:
        minutes = idle_minutes() if idle_minutes else 0
        if not minutes:
            return None
        return time.time() + max(0.0, minutes * 60 - mgr.idle_seconds())

    router = ProviderRouter("127.0.0.1", ctx.cfg.provider_port, entries=entries, current=current, ensure=ensure,
                            default_id=default_id, on_activity=on_activity, unload=unload, idle_expiry=idle_expiry)
    router.engine_run = lambda: mgr.state.started_at
    router.recover = mgr.recover
    router.engine = lambda: mgr.state.engine
    router.watch = lambda: safeguards.watch(Settings.load(), ctx, mgr.state.preset)
    router.shared = lambda: getattr(mgr.sampler, "shared_bytes", None)
    router.vram = lambda: getattr(mgr.sampler, "vram_bytes", None) if router.shared() is not None else None     # the same counters
    return router, invalidate
