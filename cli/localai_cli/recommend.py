"""Recommended models and engines for this machine.

Looks at every registered GPU, host RAM and the CPU platform, and ranks the
presets that fit for each application (agents, chat, long documents, ...).
All knowledge comes from the data files: engine support matrices, model
manifests (capabilities, minimum VRAM/RAM) and the presets' measured numbers
and curated `uses`. Nothing here knows a specific card, engine or model.
"""
from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field
from pathlib import Path

from . import models as mdl
from .config import EXPERIMENTAL, SUPPORTED, Context, Engine, Gpu, ModelManifest, Preset, platform_id

# Applications a preset can be recommended for: id -> label shown in the UI.
USES: dict[str, str] = {
    "agents": "Agents & tool use",
    "coding": "Coding",
    "chat": "Chat & writing",
    "reasoning": "Math & reasoning",
    "long-context": "Long documents",
    "vision": "Images (vision)",
    "parallel": "Several clients at once",
}
LONG_CONTEXT = 120_000        # tokens; "long documents" needs at least this window
AGENT_CONTEXT = 32_000        # agents and coding tools send long histories
TOP_N = 3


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
class Candidate:
    gpu: Gpu
    engine: Engine
    preset: Preset
    model: ModelManifest | None
    support: str
    context: int
    slots: int
    vision: bool
    tool_mode: str                 # native | prompt | off
    installed: bool
    downloaded: bool
    blockers: list[str] = field(default_factory=list)   # why it can't run here (excluded)
    notes: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.installed and self.downloaded

    def next_step(self) -> str:
        if not self.installed:
            return f"Engines → {self.engine.name} → Install"
        if not self.downloaded and self.model:
            return f"Engines → {self.engine.name} → Models → {self.model.name}"
        return "ready: select it and Start, or request it through the provider"


@dataclass
class Pick:
    use: str
    cand: Candidate
    score: float
    why: list[str]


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


def _int(v) -> int:
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return 0


def candidates(ctx: Context, installed: dict[str, bool], sysinfo: System) -> list[Candidate]:
    """Every preset for every registered GPU, with what blocks it here."""
    out: list[Candidate] = []
    for gpu in sysinfo.gpus:
        for eng in ctx.engines.values():
            prof = eng.profile_for(gpu)
            if eng.scaffold or not prof:
                continue
            support = eng.support_for(gpu).status
            for p in prof.presets:
                m = eng.models.get(p.model)
                env = {**(m.env(ctx.cfg.models_dir) if m else {}), **p.env}
                tools_native = bool(m and "tools" in m.capabilities and "tools" in eng.features)
                mode = ("off" if m and m.tool_mode == "off" else
                        "prompt" if (m and m.tool_mode == "prompt") or not tools_native else "native")
                c = Candidate(
                    gpu=gpu, engine=eng, preset=p, model=m, support=support,
                    context=(_int(env.get(eng.context_env)) if eng.context_env else 0) or eng.context_default,
                    slots=(_int(env.get(eng.slots_env)) if eng.slots_env else 0) or 1,
                    vision=bool(m and m.vision_raw), tool_mode=mode, installed=installed.get(eng.id, False),
                    downloaded=bool(m and mdl.status(m, ctx.cfg.models_dir).present))
                if support not in (SUPPORTED, EXPERIMENTAL):
                    c.blockers.append(f"{eng.name} is {support} on {gpu.arch}")
                need = p.vram_gib or (m.min_vram_gib if m else 0)
                if gpu.vram_gib and need > gpu.vram_gib:
                    c.blockers.append(f"needs ~{need:.0f} GiB VRAM, {gpu.name} has {gpu.vram_gib:.0f}")
                if m and m.min_ram_gib and sysinfo.ram_gib and m.min_ram_gib > sysinfo.ram_gib + 0.5:
                    c.blockers.append(f"needs {m.min_ram_gib:.0f} GiB host RAM, {sysinfo.ram_gib:.0f} GiB visible"
                                      + (" (raise it in .wslconfig)" if sysinfo.platform == "wsl" else ""))
                if support == EXPERIMENTAL:
                    c.notes.append(f"{eng.name} is experimental on {gpu.arch}")
                out.append(c)
    return out


def _eligible(use: str, c: Candidate) -> bool:
    caps = c.model.capabilities if c.model else []
    return {
        "agents": c.tool_mode != "off" and c.context >= AGENT_CONTEXT,
        "coding": c.tool_mode != "off" and c.context >= AGENT_CONTEXT,
        "chat": True,
        "reasoning": "reasoning" in caps,
        "long-context": c.context >= LONG_CONTEXT,
        "vision": c.vision,
        "parallel": c.slots >= 2,
    }.get(use, False)


def _score(use: str, c: Candidate) -> tuple[float, list[str]]:
    p, why, s = c.preset, [], 0.0
    if use in p.uses:
        s += 100
        why.append("curated for this use on this card")
    if c.support == SUPPORTED:
        s += 10
    if c.ready:
        s += 5
        why.append("installed and downloaded")
    if use in ("agents", "coding"):
        if c.tool_mode == "native":
            s += 20
            why.append("native tool calling")
        else:
            why.append("tool calling through the provider's prompt emulation")
    if use == "long-context":
        s += c.context / 16_384 + p.prefill_tps / 1000
        why.append(f"{c.context // 1024}K window")
    elif use == "parallel":
        s += c.slots * 5
        why.append(f"{c.slots} parallel slots")
    else:
        s += p.decode_tps / 10
    if p.decode_tps:
        why.append(f"~{p.decode_tps:.0f} tok/s decode" + (f", ~{p.prefill_tps:,.0f} tok/s prefill" if p.prefill_tps else "")
                   + " measured")
    return s, why


def recommend(cands: list[Candidate]) -> dict[str, list[Pick]]:
    out: dict[str, list[Pick]] = {}
    for use in USES:
        picks = []
        for c in cands:
            if c.blockers or not _eligible(use, c):
                continue
            score, why = _score(use, c)
            picks.append(Pick(use, c, score, why))
        picks.sort(key=lambda k: -k.score)
        out[use] = picks[:TOP_N]
    return out


def report(ctx: Context, installed: dict[str, bool]) -> str:
    """Plain-text recommendations (headless: --list recommend)."""
    si = system_info(ctx)
    cands = candidates(ctx, installed, si)
    lines = [f"System: {si.platform} · {si.arch} · {si.cpu} ({si.cores} threads; {si.cpu_features()}) · "
             f"{si.ram_gib:.0f} GiB RAM"]
    for g in si.gpus:
        lines.append(f"GPU {g.id}: {g.name} · {g.vendor}/{g.arch} · {g.vram_gib:.0f} GiB")
    if not si.gpus:
        lines.append("No GPUs registered: run ./install.sh gpus")
    for use, picks in recommend(cands).items():
        lines.append(f"\n{USES[use]}")
        for i, pk in enumerate(picks, 1):
            c = pk.cand
            lines.append(f"  {i}. {c.preset.id:<18} {c.engine.id:<10} {c.gpu.id:<5} "
                         f"{(c.model.name if c.model else c.preset.model)} — {c.preset.name}")
            lines.append(f"     {'; '.join(pk.why) or 'fits this machine'}")
            if not c.ready:
                lines.append(f"     next: {c.next_step()}")
        if not picks:
            lines.append("  nothing that fits here")
    blocked = [c for c in cands if c.blockers]
    if blocked:
        lines.append("\nNot recommended here")
        for c in blocked:
            lines.append(f"  {c.preset.id:<18} {'; '.join(c.blockers)}")
    return "\n".join(lines)
