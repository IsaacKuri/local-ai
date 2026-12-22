"""What a preset is, in the same words everywhere: the Server view, Recommended
and the model provider's listings.

Facts come from data only: the model manifest (capabilities, vision files,
`[fit]` memory data, where the weights come from), the engine (`[provider]`
features, `[fit]` KV settings) and the preset (context, slots, measurements and
its own short note).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .config import Engine, Gpu, ModelManifest, Preset, quant_label
from .recommend import COMFORT


@dataclass
class Facts:
    title: str
    variant: str
    model: ModelManifest | None
    tools: str                     # native | prompt | off
    reasoning: str                 # "" | always | on request | adjustable | turned off
    vision: str                    # yes | not downloaded | turned off | no
    json: bool
    context: int
    slots: int
    per_slot: bool
    vram_gib: float                # 0 = unknown
    vram_measured: bool
    plan_gib: float                # what a model may plan to use on this GPU (0 = no GPU)
    host_gib: float
    origins: list[str] = field(default_factory=list)
    decode_tps: float = 0
    prefill_tps: float = 0
    notes: str = ""
    adaptive: bool = False         # the engine sizes itself to the card (vram_gib = its minimum)
    offload_note: str = ""         # weights kept in host RAM by the preset (CPU offload)

    @property
    def comfortable(self) -> bool | None:
        if not self.vram_gib or not self.plan_gib:
            return None
        return self.vram_gib <= self.plan_gib


def facts(eng: Engine, p: Preset, gpu: Gpu | None, models_dir: Path) -> Facts:
    m = eng.models.get(p.model)
    env = {**(m.env(models_dir) if m else {}), **p.env}
    caps = set(m.capabilities) if m else set()
    feats = set(eng.features)
    if (m and m.tool_mode == "off") or "chat" not in feats:
        tools = "off"
    elif "tools" in caps and "tools" in feats and not (m and m.tool_mode == "prompt"):
        tools = "native"
    else:
        tools = "prompt"
    reasoning = ""
    if "reasoning" in caps and "reasoning" in feats:
        reasoning = {"always": "always", "off-by-default": "on request"}.get(m.thinking if m else "", "adjustable")
        if env.get("REASONING", "") == "off" and reasoning != "always":
            reasoning = "turned off"
        elif env.get("REASONING", "") == "on" and reasoning == "on request":
            reasoning = "adjustable"          # the preset turns it on by default (the provider asks for it)
    if not (m and m.can_see):
        vision = "no"
    elif env.get("VISION", "1") == "0":
        vision = "turned off"
    else:
        vision = "yes" if m.has_vision(models_dir) else "not downloaded"
    json_ok = "json_schema" in feats and not (m and "json_schema" in m.features_off)
    # memory: measured for this preset, else the manifest's line (KV x context, scaled by the KV type)
    vram, measured = p.vram_gib, bool(p.vram_gib)
    if not vram and m and m.fit and m.fit.base_gib:
        tokens = p.context * (p.slots if eng.context_per_slot else 1)
        scale = eng.kv_scale.get(env.get(eng.kv_env, ""), 1.0) if eng.kv_env else 1.0
        vram = m.fit.base_gib + m.fit.kv_kib_per_token * scale * tokens / 2**20
    host = m.fit.host_gib if m and m.fit else (m.min_ram_gib if m else 0)
    offload_note = ""
    try:
        n = int(env.get(eng.cpu_offload, "0") or 0) if eng.cpu_offload else 0
    except ValueError:
        n = 0
    if n > 0 and m and m.fit and m.fit.layers and m.fit.file_gib:
        moved = min(n, m.fit.layers) * m.fit.file_gib * m.fit.offload_share / m.fit.layers
        host += moved
        if not measured:
            vram = max(0.0, vram - moved)
        offload_note = f"experts of {n} layers in host RAM ({moved:.1f} GiB): slower decode"
    return Facts(
        title=p.name, variant=p.variant, model=m, tools=tools, reasoning=reasoning, vision=vision, json=json_ok,
        context=p.context, slots=p.slots, per_slot=eng.context_per_slot, vram_gib=vram, vram_measured=measured,
        plan_gib=(gpu.vram_gib * COMFORT) if gpu and gpu.vram_gib else 0.0,
        host_gib=host, origins=m.origins if m else [], decode_tps=p.decode_tps, prefill_tps=p.prefill_tps,
        notes=" ".join(p.description.split()), adaptive=eng.fit_adaptive, offload_note=offload_note)


TOOLS = {"native": "tool calling (native)", "prompt": "tool calling (through the provider)", "off": ""}
REASONING = {"always": "reasoning (always on)", "on request": "reasoning (when a request asks)",
             "adjustable": "reasoning (effort adjustable)", "turned off": "reasoning (turned off)"}


def capability_list(f: Facts) -> list[tuple[str, bool]]:
    """[(label, available)] in a fixed order: tools, reasoning, vision, JSON."""
    return [(TOOLS[f.tools] or "tool calling", f.tools != "off"),
            (REASONING.get(f.reasoning, "reasoning"), f.reasoning not in ("", "turned off")),
            ("vision" + {"not downloaded": " (files not downloaded)", "turned off": " (turned off)"}.get(f.vision, ""),
             f.vision == "yes"),
            ("JSON mode", f.json)]


def context_text(f: Facts) -> str:
    ctx = f"{f.context // 1024}K tokens" if f.context else "engine default"
    if f.slots <= 1:
        return f"{ctx} · 1 request at a time"
    return f"{ctx} {'per slot' if f.per_slot else 'shared'} · {f.slots} requests at once"


def memory_text(f: Facts) -> str:
    if f.adaptive:
        return (f"adapts to the card (needs at least ~{f.vram_gib:.0f} GiB VRAM)"
                + (f" · {f.host_gib:.0f} GiB host RAM" if f.host_gib else ""))
    if not f.vram_gib:
        return "not measured"
    s = f"~{f.vram_gib:.1f} GiB VRAM ({'measured' if f.vram_measured else 'estimated'})"
    if f.plan_gib:
        s += f" of {f.plan_gib:.1f} planned"
    if f.host_gib:
        s += f" · {f.host_gib:.1f} GiB host RAM"
    return s


def summary(f: Facts) -> str:
    """One paragraph for the provider's model listings."""
    m = f.model
    caps = [c for c, ok in capability_list(f) if ok]
    parts = []
    if m:
        parts.append(f"{m.base_model} ({m.params or '?'} parameters, {quant_label(m)}"
                     + (f", {m.format}" if m.format else "") + ").")
    parts.append(("Capabilities: " + ", ".join(caps) + "." if caps else "Text chat only.")
                 + ("" if f.vision == "yes" else " Text only."))
    parts.append(f"Context: {context_text(f)}.")
    if f.variant:
        parts.append(f"Preset: {f.variant}." + (f" {f.notes}" if f.notes else ""))
    if f.origins:
        parts.append("Weights: " + ", ".join(f.origins) + ".")
    return " ".join(parts)
