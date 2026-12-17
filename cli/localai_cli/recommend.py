"""Which models fit this machine, and how well.

For every registered GPU, each model's quantizations are checked against the
card's VRAM and the host RAM with the memory model in its manifest
(`[fit]`: measured VRAM before context, KV cache per token, host-RAM tables).
Each quantization gets a fit and the largest context that leaves headroom:

- fits on GPU:      weights and at least MIN_CONTEXT tokens of KV within COMFORT of VRAM
- partially fits:   only with part of the weights in host RAM (engines with CPU offload),
                    or only with a short context
- doesn't fit:      not even that, with any quantization

All knowledge comes from data files (support matrices, manifests, presets).
Nothing here knows a specific card, engine or model.
"""
from __future__ import annotations

import math
import os
import platform
from dataclasses import dataclass, field
from pathlib import Path

from . import models as mdl
from .config import (EXPERIMENTAL, SUPPORTED, Context, Engine, Gpu, ModelFit, ModelManifest, Preset, QuantFit,
                     platform_id)

# Applications: id -> (label, what makes a model good at it)
USES: dict[str, str] = {
    "agents": "Agents & tool use",
    "coding": "Coding",
    "chat": "Chat & writing",
    "reasoning": "Math & reasoning",
    "long-context": "Long documents",
    "vision": "Images (vision)",
    "parallel": "Several clients at once",
}
COMFORT = 0.88                # share of VRAM a model may plan to use; the rest is for the driver, the display,
                              # other apps (2.1 GiB of a B60 in use with no model, on WSL) and compute spikes
RAM_RESERVE_GIB = 6.0         # host RAM kept for the OS and your tools
MIN_CONTEXT = 16_384          # below this a model is only usable for short chats
OFFLOAD_CONTEXT = 32_768      # context planned for a partial (offloaded) fit
LONG_CONTEXT = 120_000
CTX_STEP = 4096

GPU, PARTIAL, NONE = "gpu", "partial", "none"
FIT_LABEL = {GPU: "Fits on GPU", PARTIAL: "Partially fits", NONE: "Doesn't fit"}
FIT_ICON = {GPU: "✔", PARTIAL: "◐", NONE: "✖"}
FIT_STYLE = {GPU: "green", PARTIAL: "yellow", NONE: "red"}
FIT_RANK = {GPU: 0, PARTIAL: 1, NONE: 2}


@dataclass
class System:
    platform: str                  # wsl | linux
    arch: str
    cpu: str
    cores: int
    cpu_flags: list[str]
    ram_gib: float
    gpus: list[Gpu]

    def cpu_features(self) -> str:
        want = ("avx2", "avx512f", "avx_vnni", "amx_tile")
        got = [f for f in want if f in self.cpu_flags]
        return ", ".join(got) if got else "none of avx2/avx512/amx"


@dataclass
class QuantResult:
    quant: QuantFit
    gpu: Gpu
    fit: str                       # GPU | PARTIAL | NONE
    vram_gib: float                # planned VRAM at `context` (on the GPU)
    host_gib: float                # planned host RAM (tables + offloaded weights)
    context: int                   # largest recommended context (0 = none)
    estimated: bool                # True = from file sizes; False = this quant was measured
    note: str = ""
    offload_layers: int = 0        # for PARTIAL via CPU offload

    @property
    def manifest(self) -> str:
        return self.quant.model_id


@dataclass
class ModelEntry:
    engine: Engine
    family: str
    manifests: list[ModelManifest]
    fit_data: ModelFit | None
    results: list[QuantResult] = field(default_factory=list)
    presets: list[tuple[Gpu, Preset]] = field(default_factory=list)
    uses: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)   # e.g. engine unsupported on every GPU

    @property
    def key(self) -> str:
        return f"{self.engine.id}/{self.family}"

    @property
    def fit(self) -> str:
        if not self.results:
            return NONE
        return min((r.fit for r in self.results), key=FIT_RANK.get)

    def best(self) -> QuantResult | None:
        """The highest-quality quantization with the best fit (largest files among them)."""
        if not self.results:
            return None
        top = [r for r in self.results if r.fit == self.fit]
        roomy = min(65_536, self.fit_data.max_context if self.fit_data and self.fit_data.max_context else 65_536)
        # packaged first, then one that leaves a useful window, then the largest (highest quality) files
        return max(top, key=lambda r: (bool(r.manifest), r.context >= roomy, r.quant.file_gib, r.quant.host_gib,
                                       r.context))


def system_info(ctx: Context) -> System:
    cpu, flags = "", []
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name") and not cpu:
                cpu = line.split(":", 1)[1].strip()
            elif line.startswith("flags"):
                flags = line.split(":", 1)[1].split()
                break
    except OSError:
        pass
    ram = 0.0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                ram = int(line.split()[1]) / 2**20
                break
    except OSError:
        pass
    return System(platform=platform_id(), arch=platform.machine(), cpu=cpu or "unknown CPU", cores=os.cpu_count() or 0,
                  cpu_flags=flags, ram_gib=ram, gpus=list(ctx.gpus))


def _round_ctx(tokens: float, cap: int) -> int:
    n = int(tokens // CTX_STEP * CTX_STEP)
    return max(0, min(n, cap)) if cap else max(0, n)


def evaluate(q: QuantFit, fd: ModelFit, eng: Engine, gpu: Gpu, ram_gib: float, measured: bool) -> QuantResult:
    """Fit of one quantization on one GPU (see the module docstring)."""
    budget = gpu.vram_gib * COMFORT
    ram_budget = max(0.0, ram_gib - RAM_RESERVE_GIB)
    base = q.file_gib + fd.overhead_gib                      # VRAM before any context
    if eng.fit_adaptive:      # the engine fills the card with what fits and keeps the rest in host RAM
        cap = fd.max_context or OFFLOAD_CONTEXT
        if q.host_gib > ram_budget:
            return QuantResult(q, gpu, NONE, base, q.host_gib, 0, True,
                               f"needs {q.host_gib:.0f} GiB host RAM, {ram_budget:.0f} GiB is free for models")
        if base > budget:
            return QuantResult(q, gpu, NONE, base, q.host_gib, 0, True,
                               f"needs at least {base:.0f} GiB VRAM; {budget:.1f} of {gpu.vram_gib:.0f} GiB is usable")
        return QuantResult(q, gpu, GPU, budget, q.host_gib, cap, True,
                           f"{eng.name} sizes its expert cache to the card; the rest stays in host RAM")
    kv = fd.kv_kib_per_token / 2**20                         # GiB per token
    cap = fd.max_context or 0
    est = not measured

    def ctx_for(free_gib: float) -> int:
        if free_gib <= 0:
            return 0
        return _round_ctx(free_gib / kv, cap) if kv else cap

    if q.host_gib > ram_budget:
        return QuantResult(q, gpu, NONE, base, q.host_gib, 0, est,
                           f"needs {q.host_gib:.0f} GiB host RAM, {ram_budget:.0f} GiB is free for models")
    ctx = ctx_for(budget - base)
    if ctx >= MIN_CONTEXT or (cap and ctx >= cap):
        return QuantResult(q, gpu, GPU, base + ctx * kv, q.host_gib, ctx, est)
    # Partial 1: offload MoE experts to host RAM, keep the KV cache on the GPU.
    if eng.cpu_offload and fd.layers:
        want = min(OFFLOAD_CONTEXT, cap) if cap else OFFLOAD_CONTEXT
        spill = base + want * kv - budget
        per_layer = q.file_gib * fd.offload_share / fd.layers
        n = min(fd.layers, math.ceil(spill / per_layer)) if per_layer else fd.layers
        spill_gib = n * per_layer
        if q.host_gib + spill_gib <= ram_budget and n < fd.layers:
            return QuantResult(q, gpu, PARTIAL, base - spill_gib + want * kv, q.host_gib + spill_gib, want, est,
                               f"{spill_gib:.0f} GiB of experts in host RAM ({eng.cpu_offload}={n}): "
                               "slower decode, mostly limited by RAM bandwidth", offload_layers=n)
    # Partial 2: the weights fit but only a short context does.
    if ctx > 0:
        return QuantResult(q, gpu, PARTIAL, base + ctx * kv, q.host_gib, ctx, est,
                           f"only {ctx // 1024}K tokens of context fit")
    why = f"needs ~{base:.1f} GiB VRAM before any context; {budget:.1f} of {gpu.vram_gib:.0f} GiB is usable"
    if eng.cpu_offload and fd.layers:
        why += f", and offloading needs more than the {ram_budget:.0f} GiB of free host RAM"
    elif not eng.cpu_offload:
        why += f" ({eng.name} can't keep weights in host RAM)"
    return QuantResult(q, gpu, NONE, base, q.host_gib, 0, est, why)


def _uses(fd: ModelFit | None, manifests: list[ModelManifest], presets: list[Preset]) -> list[str]:
    got: list[str] = list(fd.uses) if fd and fd.uses else []
    for p in presets:
        got += [u for u in p.uses if u not in got]
    if not got:
        caps = {c for m in manifests for c in m.capabilities}
        got = ["chat"] + (["agents", "coding"] if "tools" in caps else []) + (["reasoning"] if "reasoning" in caps else [])
    if any(m.vision_raw for m in manifests) and "vision" not in got:
        got.append("vision")
    return [u for u in USES if u in got]


def entries(ctx: Context, sysinfo: System, installed: dict[str, bool] | None = None) -> list[ModelEntry]:
    """Every model family per engine, with each quantization's fit on each GPU."""
    out: list[ModelEntry] = []
    for eng in sorted(ctx.engines.values(), key=lambda e: (-e.priority, e.name)):
        if eng.scaffold or not eng.models:
            continue
        fams: dict[str, list[ModelManifest]] = {}
        for m in eng.models.values():
            fams.setdefault(m.base_model, []).append(m)
        for fam, ms in fams.items():
            fits = [m.fit for m in ms if m.fit]
            fd = max(fits, key=lambda f: (len(f.quants), len(f.uses))) if fits else None
            e = ModelEntry(eng, fam, ms, fd)
            for gpu in sysinfo.gpus:
                support = eng.support_for(gpu).status
                prof = eng.profile_for(gpu)
                if prof:
                    e.presets += [(gpu, p) for p in prof.presets if p.model in {m.id for m in ms}]
                if support not in (SUPPORTED, EXPERIMENTAL):
                    e.blockers.append(f"{eng.name} is {support} on {gpu.name} ({gpu.arch})")
                    continue
                if not fd:
                    e.blockers.append("no memory data in the manifest ([fit])")
                    continue
                seen = set()
                dup = {m.quant for m in ms if sum(x.quant == m.quant for x in ms) > 1}
                for m in ms:          # the installable quants, each with its own measured numbers if any
                    if not m.fit:
                        continue
                    if m.vendors and gpu.vendor not in m.vendors:
                        e.blockers.append(f"{m.name}: {eng.name} runs it on {'/'.join(m.vendors)} GPUs only")
                        continue
                    name = m.fit.label or (m.name.split(" · ", 1)[-1] if m.quant in dup or not m.quant else m.quant)
                    q = QuantFit(name, m.fit.file_gib, m.fit.host_gib, model_id=m.id)
                    seen.add(m.quant)
                    seen.add(q.name)
                    e.results.append(evaluate(q, m.fit, eng, gpu, sysinfo.ram_gib, measured=bool(m.fit.gpu_gib)))
                for q in fd.quants:   # published alternatives (no manifest yet): estimated from file sizes
                    if q.name not in seen:
                        seen.add(q.name)
                        e.results.append(evaluate(q, fd, eng, gpu, sysinfo.ram_gib, measured=False))
            e.results.sort(key=lambda r: (r.gpu.id, r.quant.file_gib))
            e.uses = _uses(fd, ms, [p for _, p in e.presets])
            out.append(e)
    return out


def use_reason(use: str, e: ModelEntry) -> str:
    """Why the model is good for `use`, from its data."""
    caps = {c for m in e.manifests for c in m.capabilities}
    best = e.best()
    ctxk = f"{best.context // 1024}K" if best and best.context else ""
    tools = ("native tool calling" if "tools" in caps and "tools" in e.engine.features
             else "tool calling through the provider's prompt emulation")
    return {
        "agents": f"{tools}; long histories fit ({ctxk} window)" if ctxk else tools,
        "coding": f"{tools}; code and diffs in a {ctxk} window" if ctxk else tools,
        "chat": "general conversation and writing",
        "reasoning": "thinks before answering (reasoning mode)" if "reasoning" in caps else "step-by-step answers",
        "long-context": f"windows up to {ctxk} on this machine" if ctxk else "long windows",
        "vision": "image input (needs the vision files)",
        "parallel": "batches several requests at once (multi-slot presets)",
    }.get(use, "")


def next_step(e: ModelEntry, r: QuantResult, installed: dict[str, bool], models_dir: Path) -> str:
    if not r.manifest:
        return f"not packaged yet: published at {r.quant.repo or 'upstream'}; add a manifest to use it"
    if not installed.get(e.engine.id):
        return f"Engines → {e.engine.name} → Install"
    m = e.engine.models[r.manifest]
    if not mdl.status(m, models_dir).present:
        return f"Engines → {e.engine.name} → Models → {m.name}"
    return "ready: pick a preset below and Start, or request it through the provider"


def report(ctx: Context, installed: dict[str, bool]) -> str:
    """Plain-text version of the view (headless: --list recommend)."""
    si = system_info(ctx)
    lines = [f"System: {si.platform} · {si.arch} · {si.cpu} ({si.cores} threads; {si.cpu_features()}) · "
             f"{si.ram_gib:.0f} GiB RAM"]
    for g in si.gpus:
        lines.append(f"GPU {g.id}: {g.name} · {g.vendor}/{g.arch} · {g.vram_gib:.0f} GiB "
                     f"(plans use up to {g.vram_gib * COMFORT:.1f})")
    if not si.gpus:
        lines.append("No GPUs registered: run ./install.sh gpus")
    ents = entries(ctx, si, installed)
    for eng_id in dict.fromkeys(e.engine.id for e in ents):
        group = [e for e in ents if e.engine.id == eng_id]
        lines.append(f"\n{group[0].engine.name}")
        for fit in (GPU, PARTIAL, NONE):
            for e in [x for x in group if x.fit == fit]:
                b = e.best()
                lines.append(f"  {FIT_ICON[fit]} {FIT_LABEL[fit]:<15} {e.family}"
                             + (f"  (best: {b.quant.name}, {b.context // 1024}K)" if b and b.context else ""))
                lines.append(f"      good for: {', '.join(USES[u] for u in e.uses)}")
                for r in e.results:
                    mark = "" if r.manifest else "  [not packaged]"
                    lines.append(f"      {FIT_ICON[r.fit]} {r.quant.name:<16} GPU {r.vram_gib:5.1f} GiB  RAM "
                                 f"{r.host_gib:5.1f} GiB  context {(str(r.context // 1024) + 'K') if r.context else '-':>5}"
                                 f"{'  ~' if r.estimated else '   '}{mark}{('  ' + r.note) if r.note else ''}")
                for b in dict.fromkeys(e.blockers):
                    lines.append(f"      {b}")
    lines.append("\n~ = estimated from file sizes; the others are measured with that engine. "
                 "Context = the largest that keeps the model within the plan.")
    return "\n".join(lines)
