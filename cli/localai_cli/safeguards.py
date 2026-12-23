"""Safeguards: memory to keep free, and when a reply counts as broken. One table for everything.

Each value is looked up from the general to the specific, and the last one set wins:
all models < one engine < `[safeguards]` in the model's manifest < one model. A scope is written "" (all
models), "<engine>" or "<engine>/<model id>". Stored in settings.json `guards`. To add a setting, add a row to
SETTINGS: the UI, the command line and the manifests use this table.

Memory has one number per kind: how much stays free for everything else.
  * Before a load that would leave less, you are asked (or the load is refused: `enforce`). headroom.check.
  * While running with `enforce`: when less than HALF of it is left for `sustain_s` seconds, the load is stopped
    or the model unloaded. Half, because an engine that fills the card leaves exactly the amount itself, and
    other programs take a little of it all the time.
  * RAM: the engine runs in a memory scope (sandbox.py), so it can't take what should stay free.
"auto" = 1 GiB of VRAM, 6 GiB of RAM (a fifth of it on small machines). 0 = off, for each kind on its own.
VRAM in use is only known where the stats sampler can read it (WSL); elsewhere only loads are checked.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields

from . import headroom as hr
from .health import FIRST_CHOICES, STALL_CHOICES, Watch

AUTO = "auto"
MEMORY, REPLIES = "memory", "replies"
GROUPS = {MEMORY: "Memory", REPLIES: "Broken replies"}


@dataclass(frozen=True)
class Setting:
    key: str
    group: str
    label: str
    kind: str                     # gib | onoff | min | s
    default: object
    choices: tuple
    help: str
    high: float = 0

    def valid(self, v: object) -> bool:
        if self.kind == "onoff":
            return isinstance(v, bool)
        if self.kind == "gib" and v == AUTO:
            return True
        types = (int, float) if self.kind == "gib" else int
        return isinstance(v, types) and not isinstance(v, bool) and (1 if self.kind == "s" else 0) <= v <= self.high

    def show(self, v: object) -> str:
        if self.kind == "onoff":
            return "on" if v else "off"
        if v == AUTO:
            return f"automatic ({hr.VRAM_AUTO_GIB if self.key == 'vram_free_gib' else hr.ram_reserve(None):.3g} GiB)"
        return "off" if not v else f"{v:g} GiB" if self.kind == "gib" else f"{v} {self.kind}"

    def parse(self, text: str) -> object:
        """A typed value, or ValueError with what is allowed."""
        t = text.strip().lower()
        v: object = {"on": True, "off": False}.get(t) if self.kind == "onoff" else AUTO if t == AUTO else 0 if t == "off" else None
        if v is None and self.kind != "onoff":
            for unit in ("gib", "gb", "g", "min", "m", "s"):
                t = t.removesuffix(unit).strip()
            try:
                v = float(t) if self.kind == "gib" else int(t)
            except ValueError:
                v = None
        if not self.valid(v):
            raise ValueError(f"{self.label}: " + ("on or off" if self.kind == "onoff" else f"auto, off or 0..{self.high:g} GiB"
                             if self.kind == "gib" else f"{'1' if self.kind == 's' else 'off or 0'}..{self.high:g} {self.kind}"))
        return v


SETTINGS = (
    Setting("vram_free_gib", MEMORY, "Keep VRAM free", "gib", AUTO, (AUTO, 0, 0.5, 1, 1.5, 2, 3, 4, 6, 8),
            "VRAM left for the desktop and other programs. If loading a model would leave less, you are asked first and offered "
            "a context that fits (or the load is refused: Enforce the limits). Engines that can also keep a value you set here free themselves.\n\n"
            "Off: VRAM isn't checked.", 16),
    Setting("ram_free_gib", MEMORY, "Keep RAM free", "gib", AUTO, (AUTO, 0, 2, 4, 6, 8, 12, 16),
            "Host RAM left for everything else. An engine that uses more than was available minus this is stopped, "
            "instead of the whole machine swapping.\n\nOff: engines may use all RAM.", 1024),
    Setting("enforce", MEMORY, "Enforce the limits", "onoff", False, (True, False),
            "Off: you are asked before a load that would leave too little. Loads that programs request can't ask: they go "
            "ahead with a warning.\n\nOn: such loads are refused. And when less than half of what should stay free is left "
            "while a model loads or runs, the load is stopped or the model unloaded. That profile then isn't loaded again "
            "until you change one of its memory limits."),
    Setting("sustain_s", MEMORY, "Unload when low for", "s", 5, (3, 5, 10, 30),
            "How many seconds in a row free memory must be too low before the running model is unloaded (or its load is "
            "stopped). A shorter peak doesn't count. Too low means less than half of what should stay free.\n\n"
            "The profile then isn't loaded again until you change one of its memory limits or restart the app. Unloading a "
            "model nobody uses is another setting: Engine settings → Unload when idle.", 120),
    Setting("selftest", REPLIES, "Self-test", "onoff", False, (True, False),
            "Another program that fills the card can damage the loaded model, which then writes readable nonsense. The "
            "model answers three easy questions after loading, and again when GPU memory was moved to RAM or a reply looks "
            "like garbage. If it fails, it is loaded again before your request is sent.\n\n"
            "Off: replies that look like garbage are only marked in Live output. Turn it on before the model is loaded: what "
            "it answers first is what later answers are compared with."),
    Setting("noise", REPLIES, "Unreadable or empty text", "onoff", True, (True, False),
            "Ends a reply that turns into unreadable characters, or that generates thousands of tokens without any text. "
            "The next request starts the engine fresh."),
    Setting("first_min", REPLIES, "Wait for the first text", "min", 60, tuple(FIRST_CHOICES),
            "How long a reply may take to start before the engine counts as stuck. Long prompts are slow to read.", 1440),
    Setting("stall_min", REPLIES, "Pause inside a reply", "min", 10, tuple(STALL_CHOICES),
            "How long a reply that has started may stand still before the engine counts as stuck.", 1440),
)
BY_KEY = {s.key: s for s in SETTINGS}
DEFAULTS = {s.key: s.default for s in SETTINGS}


def clean(d: object) -> dict:
    """Only known settings with valid values: one bad value must not switch the others off."""
    return {k: v for k, v in d.items() if k in BY_KEY and BY_KEY[k].valid(v)} if isinstance(d, dict) else {}


# ------------------------------------------------------------------- scopes --
def scope_of(preset) -> str:
    return f"{preset.engine}/{preset.model}" if preset else ""


def own(settings, scope: str) -> dict:
    """The values set for exactly this scope."""
    g = settings.guards
    where = g.get("all") if not scope else (g.get("models" if "/" in scope else "engines") or {}).get(scope)
    return clean(where)


def save(settings, scope: str, values: dict) -> None:
    """Replace the scope's values ({} = follow the more general ones). The caller saves the settings file."""
    values = clean(values)
    if not scope:
        settings.guards["all"] = values
        return
    group = settings.guards.setdefault("models" if "/" in scope else "engines", {})
    group.pop(scope, None)
    if values:
        group[scope] = values


def exceptions(settings) -> list[str]:
    """Scopes with values of their own, engines first."""
    return [s for g in ("engines", "models") for s in sorted(settings.guards.get(g) or {}) if own(settings, s)]


def chain(settings, ctx, scope: str) -> list[tuple[str, dict]]:
    """(where, values) from general to specific, the scope itself last."""
    out = [("default", DEFAULTS), ("all models", own(settings, ""))]
    engine, _, model = scope.partition("/")
    if engine:
        out.append((engine, own(settings, engine)))
    if model:
        eng = ctx.engines.get(engine) if ctx else None
        m = eng.models.get(model) if eng else None
        out += [("model file", clean(m.safeguards) if m else {}), ("this model", own(settings, scope))]
    return out


def effective(settings, ctx, scope: str, without_own: bool = False) -> dict[str, tuple[object, str]]:
    """setting -> (value, where it comes from)."""
    out: dict[str, tuple[object, str]] = {}
    for where, values in chain(settings, ctx, scope)[:-1 if without_own else None]:
        out.update({k: (v, where) for k, v in values.items()})
    return out


def summary(values: dict) -> str:
    """'Keep VRAM free 2 GiB · Self-test off'."""
    return " · ".join(f"{s.label} {s.show(values[s.key])}" for s in SETTINGS if s.key in values)


# -------------------------------------------------------------- what applies --
@dataclass
class Limits:
    room: hr.Values = field(default_factory=hr.Values)
    enforce: bool = False
    sustain_s: int = 5


def _values(settings, ctx, preset, engine: str) -> dict:
    return {k: v for k, (v, _) in effective(settings, ctx, scope_of(preset) or engine).items()}


def limits(settings, ctx=None, preset=None, engine: str = "") -> Limits:
    """The memory limits for a preset's model, or for an engine (builds)."""
    v = _values(settings, ctx, preset, engine)
    gib = lambda k: None if v[k] == AUTO else float(v[k])
    return Limits(hr.Values(gib("vram_free_gib"), gib("ram_free_gib")), v["enforce"], v["sustain_s"])


def watch(settings, ctx, preset) -> Watch:
    """The reply checks for a preset's model."""
    v = _values(settings, ctx, preset, "")
    return Watch(**{f.name: v[f.name] for f in fields(Watch)})


def low_marks(lim: Limits, ram_total: float | None = None) -> dict[str, float]:
    """GiB free under which memory counts as too low, per kind; 0 = that kind is off."""
    return {"VRAM": lim.room.vram / 2, "RAM": hr.ram_reserve(lim.room.ram_gib, ram_total) / 2}


def any_enforced(settings, ctx) -> bool:
    return any(limits(settings, ctx, p).enforce for p in [None, *(p for _, _, p in ctx.presets())])


def refusal(lim: Limits, advice) -> str | None:
    """Reason to refuse a load, or None. `advice` is headroom.check's result for it."""
    if not (lim.enforce and advice):
        return None
    fits = f" A context of {advice.context // 1024}K would fit." if advice.context else ""
    return f"safeguard: {advice.text}.{fits} Keep less free, or turn off Enforce the limits, to load it anyway (Safeguards)."


class Watchdog:
    """Counts consecutive seconds with too little memory left; trips once per episode."""

    def __init__(self) -> None:
        self.short = {"ram": 0, "vram": 0}
        self.tripped = False

    def feed(self, lim: Limits, ram_used: float, ram_total: float,
             vram_used: float | None, vram_total: float | None) -> str | None:
        """A message when memory has been short for lim.sustain_s samples."""
        msg = None
        marks = low_marks(lim, ram_total)
        for key, label, used, total in (("vram", "VRAM", vram_used, vram_total), ("ram", "RAM", ram_used, ram_total)):
            low = marks[label]
            keep = low * 2
            free = total - used if lim.enforce and total and low and used is not None else None
            self.short[key] = self.short[key] + 1 if free is not None and free < low else 0
            if self.short[key] >= lim.sustain_s and msg is None:
                msg = f"only {max(0.0, free):.1f} GiB of {label} left for {self.short[key]} s ({keep:.3g} GiB should stay free)"
        if msg is None:
            self.tripped = False
            return None
        if self.tripped:
            return None
        self.tripped = True
        return msg


# ---------------------------------------------------------------- migration --
def migrate(data: dict, vram_total: float, ram_total: float) -> dict:
    """`guards` from the settings of 0.1.0-beta.3 and older: safeguards (limits in percent), headroom (GiB to
    keep free) and reply_checks. Where both named an amount, the one that keeps more free wins."""
    pick = lambda k: data[k] if isinstance(data.get(k), dict) else {}
    old, room, replies = pick("safeguards"), pick("headroom"), pick("reply_checks")
    floor, everyone = {}, {}
    if old.get("enabled") is True:
        everyone = {"enforce": True, "sustain_s": old.get("sustain_s", 5)}
        for key, pct, total in (("vram_free_gib", old.get("vram_max_pct", 95), vram_total),
                                ("ram_free_gib", old.get("ram_max_pct", 90), ram_total)):
            if isinstance(pct, int) and 50 <= pct <= 100 and total:
                floor[key] = round(total * (100 - pct) / 100, 1)

    def gib(d: dict) -> dict:
        return clean({"vram_free_gib": d.get("vram_gib"), "ram_free_gib": d.get("ram_gib")})

    def raise_to_floor(d: dict) -> dict:
        return {k: max(v, floor.get(k, 0)) for k, v in d.items()}
    automatic = {"vram_free_gib": hr.VRAM_AUTO_GIB, "ram_free_gib": hr.ram_reserve(None, ram_total)}
    everyone |= {k: v for k, v in floor.items() if v > automatic[k]} | raise_to_floor(gib(room)) | replies
    engines = room.get("engines") if isinstance(room.get("engines"), dict) else {}
    out = {"all": {k: v for k, v in clean(everyone).items() if v != DEFAULTS[k]},
           "engines": {str(e): raise_to_floor(gib(v)) for e, v in engines.items() if isinstance(v, dict) and gib(v)}}
    return {k: v for k, v in out.items() if v}
