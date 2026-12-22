"""Hardware safeguards: keep loads under VRAM and RAM limits. Off by default.

Two checks, both only when the user turns safeguards on, in the UI and in --headless:
  * before a load (ServerManager.guard): refuse a preset whose measured or
    declared VRAM need is over the VRAM limit, that wouldn't leave the headroom
    free (headroom.py, counting what other programs use now), or any load while
    host RAM is already over the RAM limit;
  * while running (Watchdog, fed once a second): when RAM or VRAM stays over its
    limit for `sustain_s` seconds, a load in progress is aborted or the model is
    unloaded, so the machine does not swap or crash.

VRAM in use is only known where the stats sampler can read it (WSL through the
Windows GPU counters); without it the VRAM limit applies to the pre-load check only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

VRAM_CHOICES = [80, 85, 90, 95, 98]
RAM_CHOICES = [70, 80, 85, 90, 95]


@dataclass
class Safeguards:
    enabled: bool = False
    vram_max_pct: int = 95
    ram_max_pct: int = 90
    sustain_s: int = 5            # seconds over a limit before acting (ignores short spikes)

    @classmethod
    def from_dict(cls, d: dict) -> "Safeguards":
        sg = cls()
        try:
            sg.enabled = bool(d.get("enabled", False))
            sg.vram_max_pct = min(100, max(50, int(d.get("vram_max_pct", sg.vram_max_pct))))
            sg.ram_max_pct = min(100, max(50, int(d.get("ram_max_pct", sg.ram_max_pct))))
            sg.sustain_s = min(120, max(1, int(d.get("sustain_s", sg.sustain_s))))
        except (TypeError, ValueError):
            return cls()
        return sg

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        if not self.enabled:
            return "Off"
        return f"VRAM ≤ {self.vram_max_pct}% · RAM ≤ {self.ram_max_pct}%"


def vram_need(ctx, preset) -> tuple[float, str]:
    """(GiB, where the number comes from) for a preset; 0 when nothing is known."""
    if preset.vram_gib:
        return preset.vram_gib, "measured for this preset"
    eng = ctx.engines.get(preset.engine)
    m = eng.models.get(preset.model) if eng else None
    if m and m.min_vram_gib:
        return m.min_vram_gib, "model minimum"
    return 0.0, ""


def check_load(sg: Safeguards, ctx, preset, ram_used_gib: float, ram_total_gib: float, advice=None) -> str | None:
    """Reason to refuse loading `preset`, or None. `advice` is headroom.check's result for it."""
    if not sg.enabled:
        return None
    gpu_gib = ctx.gpu.vram_gib if ctx.gpu else 0
    need, src = vram_need(ctx, preset)
    if gpu_gib and need:
        limit = gpu_gib * sg.vram_max_pct / 100
        if need > limit:
            return (f"safeguard: {preset.name} needs ~{need:.1f} GiB VRAM ({src}), over the "
                    f"{sg.vram_max_pct}% limit ({limit:.1f} of {gpu_gib:.0f} GiB). Raise the limit or turn safeguards off.")
    if ram_total_gib:
        pct = ram_used_gib / ram_total_gib * 100
        if pct > sg.ram_max_pct:
            return (f"safeguard: host RAM is at {pct:.0f}%, over the {sg.ram_max_pct}% limit; "
                    "free some memory before loading a model.")
    if advice:
        fits = f" A context of {advice.context // 1024}K would fit." if advice.context else ""
        return f"safeguard: {advice.text}.{fits} Lower the headroom or turn safeguards off to load it anyway."
    return None


class Watchdog:
    """Counts consecutive seconds over a limit; trips once per episode."""

    def __init__(self) -> None:
        self.over = {"ram": 0, "vram": 0}
        self.tripped = False

    def feed(self, sg: Safeguards, ram_used: float, ram_total: float,
             vram_used: float | None, vram_total: float | None) -> str | None:
        """Returns a message when a limit has been exceeded for sg.sustain_s samples."""
        if not sg.enabled:
            self.over = {"ram": 0, "vram": 0}
            self.tripped = False
            return None
        checks = {"ram": (ram_used, ram_total, sg.ram_max_pct, "host RAM"),
                  "vram": (vram_used, vram_total, sg.vram_max_pct, "VRAM")}
        msg = None
        for key, (used, total, limit, label) in checks.items():
            if used is None or not total:
                self.over[key] = 0
                continue
            pct = used / total * 100
            self.over[key] = self.over[key] + 1 if pct > limit else 0
            if self.over[key] >= sg.sustain_s and msg is None:
                msg = f"{label} at {pct:.0f}% for {self.over[key]} s (limit {limit}%)"
        if msg is None:
            self.tripped = False
            return None
        if self.tripped:
            return None
        self.tripped = True
        return msg
