"""The models the provider offers: which presets can be served, their names, what they can do, and how a request
has to look for the engine behind them."""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import describe, updates
from . import models as mdl
from .config import UNSUPPORTED, Context, Engine, GpuProfile, ModelManifest, Preset

OWNER = "ik-local-ai"
GIB = 1 << 30
EFFORT_ORDER = ["minimal", "low", "medium", "high", "xhigh", "max"]
EFFORT_OFF = {"none", "off", "disabled", "false"}
EFFORT_DEFAULT = {"on", "auto", "default", "true"}


def iso_time(t: float | None = None) -> str:
    return datetime.fromtimestamp(t if t is not None else time.time(), timezone.utc).isoformat().replace("+00:00", "Z")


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
            out += [] if self.thinking_always else ["reasoning", "reasoning_effort"]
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
                               "setup": hashlib.sha256(json.dumps([self.model_id, self.preset.env], sort_keys=True).encode()).hexdigest()[:12],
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
    """True when a chat / responses / messages body carries image parts. Tool calls and their arguments are not
    looked at: they may hold a field with the same name."""
    def walk(v) -> bool:
        if isinstance(v, list):
            return any(walk(x) for x in v)
        return isinstance(v, dict) and (v.get("type") in ("image_url", "input_image", "image") or bool(v.get("images"))
                                        or walk(v.get("content")) or walk(v.get("output")))
    return walk(data.get("messages")) or walk(data.get("input")) or bool(data.get("images"))


def json_format(data: dict) -> str:
    """The structured-output feature a request needs: json_schema, json_object or ""."""
    rf = data.get("response_format")
    if rf is None and isinstance(data.get("text"), dict):      # Responses API: text.format
        rf = data["text"].get("format")
    t = rf.get("type") if isinstance(rf, dict) else ""
    return t if t in ("json_schema", "json_object") else ""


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


def dig(d, dotted: str):
    for part in dotted.split("."):
        if not isinstance(d, dict):
            return None
        d = d.get(part)
    return d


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


def _asks_reasoning(data: dict) -> bool:
    """The request says something about reasoning itself (any of the usual switches)."""
    kw = data.get("chat_template_kwargs")
    return any(k in data for k in ("reasoning_effort", "reasoning", "thinking", "think", "enable_thinking")) \
        or (isinstance(kw, dict) and "enable_thinking" in kw)


def prepare_openai(router, e: ModelEntry, path: str, data: dict) -> dict:
    """Adapt a request to what the engine accepts: the model name, reasoning effort names,
    /tokenize field names."""
    if e.preset.id in router.served_name and "model" in data:
        data["model"] = router.served_name[e.preset.id]
    levels = router.efforts(e)
    if e.thinking_always:           # nothing to switch: drop the knobs instead of tripping the engine
        data.pop("reasoning_effort", None)
        if isinstance(data.get("reasoning"), dict):
            data["reasoning"].pop("effort", None)
        if isinstance(data.get("chat_template_kwargs"), dict):
            data["chat_template_kwargs"].pop("enable_thinking", None)
    # "on" means the engine's default, unless that default is off (Gemma-4 on xe-serve): then a real level
    def on(v):
        if (v is True or (isinstance(v, str) and v.strip().lower() in EFFORT_DEFAULT)) \
                and router.thinking_default_off(e):
            return "medium"
        return v
    if router.reasoning_by_default(e) and not _asks_reasoning(data):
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
    if path == "/v1/messages" and not e.thinking_always:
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
