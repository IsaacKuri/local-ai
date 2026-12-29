"""Memory to keep free: what a load would leave, the RAM an engine may use, and what the helper is told.

The amounts are safeguards (safeguards.py): for all models, one engine or one model.

VRAM  Before a load the preset's need is compared with what is free now. Too little is a question in the UI,
      a warning for loads that programs request, or a refusal (Enforce the limits). The context is never
      reduced silently. A value you set is also handed to the helper as IK_VRAM_RESERVE_MB, for engines
      that can keep it free themselves (engine.toml `[headroom] vram = "engine"`). An engine that fills the
      card (`vram = "share"`) gets IK_VRAM_ROOM_MB, what it may take now.
      WSL2 can't use the last part of a card (`wsl_reserved_gib` in the card header): what goes past it lands in
      RAM without an error, many times slower.
RAM   The engine runs in a memory scope (sandbox.py) of what is available now minus the amount: past it
      the engine is stopped, not the machine. Helpers get it as IK_RAM_LIMIT_MB.
"""
from __future__ import annotations

from dataclasses import dataclass
from .config import mem_gib

VRAM_AUTO_GIB = 1.0
RAM_AUTO_GIB, RAM_AUTO_SHARE = 6.0, 0.2
BUSY_DESKTOP_GIB = 4.0           # assumed under WSL2 while the counters haven't told what other programs hold
MIN_LIMIT_GIB = 2.0               # below this a limit would only break the load


@dataclass
class Values:
    """GiB to keep free. None = automatic (VRAM_AUTO_GIB, ram_reserve), 0 = off."""
    vram_gib: float | None = None
    ram_gib: float | None = None

    @property
    def vram(self) -> float:
        return VRAM_AUTO_GIB if self.vram_gib is None else self.vram_gib


def ram_reserve(value: float | None, total: float | None = None) -> float:
    if value is not None:
        return value
    total = mem_gib()[1] if total is None else total
    return min(RAM_AUTO_GIB, total * RAM_AUTO_SHARE)


def ram_limit(value: float | None, avail: float | None = None, total: float | None = None) -> float:
    """GiB an engine or a build may use now; 0 = no limit."""
    a, t = mem_gib()
    avail, total = a if avail is None else avail, t if total is None else total
    keep = ram_reserve(value, total)
    return max(MIN_LIMIT_GIB, avail - keep) if keep and avail else 0.0


def vram_room(ctx, preset, v: Values, vram_used: float | None) -> float:
    """GiB an engine that fills the card may take now; 0 = unknown. The amount to keep free gives way when the preset
    itself needs it: a load that is too small for its context would fail."""
    reserved = ctx.wsl_reserved_gib
    if vram_used is None:
        if not reserved:
            return 0
        vram_used = BUSY_DESKTOP_GIB
    most = ctx.vram_gib - reserved - vram_used
    return max(0.0, most - v.vram, min(vram_need(ctx, preset), most))


def engine_env(v: Values, limit_gib: float, room_gib: float = 0) -> dict[str, str]:
    env = {}
    if room_gib:
        env["IK_VRAM_ROOM_MB"] = str(int(room_gib * 1024))
    if v.vram_gib is not None:
        env["IK_VRAM_RESERVE_MB"] = str(int(v.vram_gib * 1024))
    if limit_gib:
        env["IK_RAM_LIMIT_MB"] = str(int(limit_gib * 1024))
    return env


@dataclass
class Advice:
    text: str
    context: int = 0              # largest context that keeps the headroom (0 = unknown, or none does)


def vram_need(ctx, preset, estimate: float = 0) -> float:
    """GiB a preset needs: measured or estimated, else the model's minimum; 0 when nothing is known."""
    eng = ctx.engines.get(preset.engine)
    m = eng.models.get(preset.model) if eng else None
    return preset.vram_gib or estimate or (m.min_vram_gib if m else 0)


def check(ctx, preset, v: Values, vram_used: float | None, avail: float | None = None,
          total: float | None = None) -> Advice | None:
    """What a load of `preset` would leave too little of, or None. `vram_used` is what other programs
    hold now (None = unknown: the whole card counts as free)."""
    from .describe import facts
    eng = ctx.engines.get(preset.engine)
    if not eng:
        return None
    f = facts(eng, preset, ctx.gpu, ctx.cfg.models_dir)
    a, t = mem_gib()
    avail, total = a if avail is None else avail, t if total is None else total
    card = ctx.gpu.vram_gib if ctx.gpu else 0
    need = vram_need(ctx, preset, f.vram_gib)
    if card and need and v.vram:
        free = card - (vram_used or 0)
        if need + v.vram > free + 0.05:
            now = f"{free:.1f} GiB is free" if vram_used is not None else f"the card has {card:.0f} GiB"
            text = f"{preset.name} needs ~{need:.1f} GiB VRAM and {v.vram:g} GiB should stay free, but {now}"
            return Advice(text, _context_for(eng, preset, f, free - v.vram) if f.vram_gib else 0)
        usable = free - ctx.wsl_reserved_gib
        if preset.vram_gib > usable + 0.05:            # measured only: an estimate shouldn't stop a model that runs
            return Advice(f"{preset.name} needs ~{need:.1f} GiB VRAM, but WSL2 can use only {usable:.1f} GiB of the card now: "
                          "the rest would go to RAM, which makes it many times slower",
                          _context_for(eng, preset, f, usable) if f.vram_gib else 0)
    keep = ram_reserve(v.ram_gib, total)
    if keep and avail and f.host_gib + keep > avail:
        needs = f"{preset.name} needs ~{f.host_gib:.1f} GiB host RAM and " if f.host_gib else ""
        return Advice(f"{needs}{keep:.1f} GiB {'' if needs else 'of host RAM '}should stay free, but {avail:.1f} GiB is "
                      "available: the engine is stopped if it goes over")
    return None


def _context_for(eng, preset, f, budget: float) -> int:
    """Largest context (whole 4K steps) whose estimate stays inside `budget`, from the model's KV size."""
    from .describe import kv_gib
    m = eng.models.get(preset.model)
    if not (m and m.fit and m.fit.kv_kib_per_token and eng.context_env and f.context):
        return 0
    env = {**m.env_raw, **preset.env}
    per = kv_gib(eng, m, env, 1, f.slots)              # GiB per token of context
    n = int((f.context - (f.vram_gib - budget) / per) // 4096 * 4096)
    return n if 4096 <= n < f.context else 0
