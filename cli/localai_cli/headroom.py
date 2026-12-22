"""Headroom: VRAM and host RAM an engine must leave free for everything else.

One default for all engines and optional values per engine (settings.json `headroom`).

VRAM  Before a load the preset's need is compared with what is free now. Too little is a warning
      (the UI offers a smaller context), or a refusal when safeguards are on. The context is never
      reduced silently. A value you set is also handed to the helper as IK_VRAM_RESERVE_MB, for
      engines that can keep it free themselves (engine.toml `[headroom] vram = "engine"`).
RAM   The engine runs in a memory scope (sandbox.py) of what is available now minus the headroom:
      past it the engine is stopped, not the machine. Helpers get it as IK_RAM_LIMIT_MB.

`None` means automatic: 1 GiB of VRAM, and 6 GiB of RAM or a fifth of it on small machines. 0 = off.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

VRAM_AUTO_GIB = 1.0
RAM_AUTO_GIB, RAM_AUTO_SHARE = 6.0, 0.2
MIN_LIMIT_GIB = 2.0               # below this a limit would only break the load
VRAM_CHOICES = [None, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
RAM_CHOICES = [None, 0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0]
MAX_GIB = {"vram": 16.0, "ram": 1024.0}


def mem_gib() -> tuple[float, float]:
    """(available, total) host RAM."""
    v = {"MemAvailable": 0.0, "MemTotal": 0.0}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, rest = line.partition(":")
            if k in v:
                v[k] = int(rest.split()[0]) / 2**20
    except (OSError, ValueError, IndexError):
        pass
    return v["MemAvailable"], v["MemTotal"]


def _num(v, kind: str) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= MAX_GIB[kind] else None


@dataclass
class Values:
    vram_gib: float | None = None
    ram_gib: float | None = None

    @classmethod
    def from_dict(cls, d: object) -> "Values":
        d = d if isinstance(d, dict) else {}
        return cls(_num(d.get("vram_gib"), "vram"), _num(d.get("ram_gib"), "ram"))

    def to_dict(self) -> dict:
        return {k: v for k, v in (("vram_gib", self.vram_gib), ("ram_gib", self.ram_gib)) if v is not None}

    @property
    def vram(self) -> float:
        return VRAM_AUTO_GIB if self.vram_gib is None else self.vram_gib


@dataclass
class Headroom:
    default: Values = field(default_factory=Values)
    engines: dict[str, Values] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: object) -> "Headroom":
        d = d if isinstance(d, dict) else {}
        eng = d.get("engines") if isinstance(d.get("engines"), dict) else {}
        return cls(Values.from_dict(d), {str(k): Values.from_dict(v) for k, v in eng.items()})

    def to_dict(self) -> dict:
        eng = {k: v.to_dict() for k, v in self.engines.items() if v.to_dict()}
        return {**self.default.to_dict(), **({"engines": eng} if eng else {})}

    def for_engine(self, eid: str) -> Values:
        own = self.engines.get(eid, Values())
        return Values(self.default.vram_gib if own.vram_gib is None else own.vram_gib,
                      self.default.ram_gib if own.ram_gib is None else own.ram_gib)


def load() -> Headroom:
    from .idle import Settings
    return Headroom.from_dict(Settings.load().headroom)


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


def engine_env(v: Values, limit_gib: float) -> dict[str, str]:
    env = {}
    if v.vram_gib is not None:
        env["IK_VRAM_RESERVE_MB"] = str(int(v.vram_gib * 1024))
    if limit_gib:
        env["IK_RAM_LIMIT_MB"] = str(int(limit_gib * 1024))
    return env


@dataclass
class Advice:
    text: str
    context: int = 0              # largest context that keeps the headroom (0 = unknown, or none does)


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
    if card and f.vram_gib and v.vram:
        free = card - (vram_used or 0)
        if f.vram_gib + v.vram > free + 0.05:
            now = f"{free:.1f} GiB is free" if vram_used is not None else f"the card has {card:.0f} GiB"
            text = f"{preset.name} needs ~{f.vram_gib:.1f} GiB VRAM and {v.vram:g} GiB should stay free, but {now}"
            return Advice(text, _context_for(eng, preset, f, free - v.vram))
    keep = ram_reserve(v.ram_gib, total)
    if keep and f.host_gib and avail and f.host_gib + keep > avail:
        return Advice(f"{preset.name} needs ~{f.host_gib:.1f} GiB host RAM and {keep:.1f} GiB should stay free, but "
                      f"{avail:.1f} GiB is available: the engine is stopped if it goes over")
    return None


def _context_for(eng, preset, f, budget: float) -> int:
    """Largest context (whole 4K steps) whose estimate stays inside `budget`, from the model's KV size."""
    m = eng.models.get(preset.model)
    if not (m and m.fit and m.fit.kv_kib_per_token and eng.context_env and f.context):
        return 0
    env = {**m.env_raw, **preset.env}
    scale = eng.kv_scale.get(env.get(eng.kv_env, ""), 1.0) if eng.kv_env else 1.0
    slots = f.slots if eng.context_per_slot else 1
    per = m.fit.kv_kib_per_token * scale * slots / 2**20              # GiB per token of context
    n = int((f.context - (f.vram_gib - budget) / per) // 4096 * 4096)
    return n if 4096 <= n < f.context else 0
