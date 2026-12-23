"""Safeguards and reply checks for one model. They win over the global values, setting by setting.

Order, last one wins: the global settings, `[safeguards]` in the model's manifest, the user's own values
for the model (settings.json `model_safeguards`, keyed "<engine>/<model id>"). Everything not set for a
model follows the global value, also when that changes later. To add a setting, add a row to SETTINGS:
the UI, the command line and the manifest use this table.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .guard import RAM_CHOICES, VRAM_CHOICES, Safeguards
from .health import FIRST_CHOICES, STALL_CHOICES, Watch

_onoff = lambda v: "on" if v else "off"
_pct = lambda v: f"{v}%"
_min = lambda v: f"{v} min" if v else "off"
_sec = lambda v: f"{v} s"


@dataclass(frozen=True)
class Setting:
    key: str
    group: str                    # safeguards | reply_checks
    label: str
    choices: tuple
    show: Callable[[object], str]
    low: int = 0
    high: int = 0                 # 0 = on/off

    def valid(self, v: object) -> bool:
        if not self.high:
            return isinstance(v, bool)
        return isinstance(v, int) and not isinstance(v, bool) and self.low <= v <= self.high


SETTINGS = (
    Setting("enabled", "safeguards", "Memory limits", (True, False), _onoff),
    Setting("vram_max_pct", "safeguards", "VRAM limit", tuple(VRAM_CHOICES), _pct, 50, 100),
    Setting("ram_max_pct", "safeguards", "RAM limit", tuple(RAM_CHOICES), _pct, 50, 100),
    Setting("sustain_s", "safeguards", "Act after", (3, 5, 10, 30), _sec, 1, 120),
    Setting("selftest", "reply_checks", "Damaged model (self-test)", (True, False), _onoff),
    Setting("noise", "reply_checks", "Unreadable or empty output", (True, False), _onoff),
    Setting("first_min", "reply_checks", "Longest wait for the first text", tuple(FIRST_CHOICES), _min, 0, 1440),
    Setting("stall_min", "reply_checks", "Longest pause inside a reply", tuple(STALL_CHOICES), _min, 0, 1440),
)
BY_KEY = {s.key: s for s in SETTINGS}


def clean(d: object) -> dict:
    """Only known settings with valid values: one bad value must not switch the others off."""
    return {k: v for k, v in d.items() if k in BY_KEY and BY_KEY[k].valid(v)} if isinstance(d, dict) else {}


def key(engine: str, model: str) -> str:
    return f"{engine}/{model}"


def _manifest(ctx, engine: str, model: str) -> dict:
    eng = ctx.engines.get(engine)
    m = eng.models.get(model) if eng else None
    return clean(m.safeguards) if m else {}


def own(settings, engine: str, model: str) -> dict:
    return clean(settings.model_safeguards.get(key(engine, model)))


def save(settings, engine: str, model: str, values: dict) -> None:
    """Replace the model's own values ({} = follow the global ones). The caller saves the settings file."""
    values = clean(values)
    settings.model_safeguards.pop(key(engine, model), None)
    if values:
        settings.model_safeguards[key(engine, model)] = values


def inherited(settings, ctx, engine: str, model: str) -> dict:
    """Every setting without the user's own values for this model."""
    return {**Safeguards.from_dict(settings.safeguards).to_dict(), **Watch.from_dict(settings.reply_checks).to_dict(),
            **_manifest(ctx, engine, model)}


def _all(settings, ctx, preset) -> dict:
    if preset is None:
        return {**Safeguards.from_dict(settings.safeguards).to_dict(), **Watch.from_dict(settings.reply_checks).to_dict()}
    return {**inherited(settings, ctx, preset.engine, preset.model), **own(settings, preset.engine, preset.model)}


def safeguards(settings, ctx, preset) -> Safeguards:
    """The memory limits for `preset`'s model (None = the global ones)."""
    return Safeguards.from_dict(_all(settings, ctx, preset))


def watch(settings, ctx, preset) -> Watch:
    """The reply checks for `preset`'s model (None = the global ones)."""
    return Watch.from_dict(_all(settings, ctx, preset))


def any_limits(settings, ctx) -> bool:
    """Do memory limits apply to any model of this card?"""
    return any(safeguards(settings, ctx, p).enabled for p in [None, *(p for _, _, p in ctx.presets())])


def summary(values: dict) -> str:
    """'VRAM limit 85% · Self-test off' for the values set on a model."""
    return " · ".join(f"{s.label} {s.show(values[s.key])}" for s in SETTINGS if s.key in values)
