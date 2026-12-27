"""Where a model's memory goes with a profile: which parts and layers are in VRAM, in host RAM, or stay on disk.

The sizes are read from the headers of the downloaded files (safetensors, GGUF), so a layer's size is its real one.
What moves out of VRAM follows from the profile's settings and the engine's data files. The total is the one the rest
of the app shows (describe.facts): measured for the profile, else estimated. Without the files, the manifest's [fit]
numbers are used and the result says so.
"""
from __future__ import annotations

import functools
import json
import re
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rich.text import Text

from . import modelinfo
from .config import Context, Engine, Gpu, ModelManifest, Preset, mem_gib
from .describe import facts, kv_gib
from .recommend import COMFORT, MIN_CONTEXT, RAM_RESERVE_GIB, QuantResult

GIB = 2**30
VRAM, RAM, DISK = "vram", "ram", "disk"
PLACE = {VRAM: "VRAM", RAM: "Host RAM", DISK: "On disk only"}
# kind -> (label, colour); the order is the one of the bars
KINDS = {"layers": ("Layers", "#4f8fd0"), "experts": ("Experts", "#8a63c9"), "tables": ("Word tables", "#c98a2b"),
         "vision": ("Images", "#c2603a"), "drafter": ("Drafter and add-ons", "#3f9a63"), "lookup": ("Lookup table", "#2f9c9c"),
         "context": ("Context", "#c04f86"), "work": ("Working memory", "#7a8794")}
CONTEXTS = [2**n * 1024 for n in range(3, 11)]      # 8K .. 1M

LAYER = re.compile(r"(?:^|\.)(?:layers|blk|blocks|h)\.(\d+)\.")
EXPERT = re.compile(r"experts\.|_exps\b")
WORDS = re.compile(r"embed_tokens|token_embd|tok_embeddings")
OUTPUT = re.compile(r"lm_head|^output\.")
VISION = re.compile(r"vision|visual|audio|multi_modal|^(?:v|mm|a)\.")
DRAFTER = re.compile(r"(?:^|[._/-])(?:mtp|nextn|dflash|dspark)|draft", re.I)


@dataclass
class Part:
    kind: str                             # KINDS
    place: str                            # VRAM | RAM | DISK
    gib: float


@dataclass
class Layer:
    index: int
    gib: float
    vram_gib: float


@dataclass
class ContextRow:
    context: int
    kv_gib: float
    vram_gib: float
    fits: str                             # yes (within the plan) | tight (on the card, over the plan) | no
    measured: bool = False


@dataclass
class MemoryMap:
    title: str
    context: int
    card_gib: float
    plan_gib: float                       # what a model may plan to use on this card
    ram_gib: float
    vram_gib: float                       # what this profile uses (0 = unknown)
    measured: bool
    from_files: bool                      # sizes read from the files, not from the manifest
    parts: list[Part] = field(default_factory=list)
    layers: list[Layer] = field(default_factory=list)
    contexts: list[ContextRow] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def total(self, place: str) -> float:
        return sum(p.gib for p in self.parts if p.place == place)

    def dict(self) -> dict:
        return {**asdict(self), "kinds": {k: {"label": v[0], "color": v[1]} for k, v in KINDS.items()}, "places": PLACE,
                "totals": {k: self.total(k) for k in PLACE}}


# ------------------------------------------------------------------- files --
@functools.lru_cache(maxsize=512)
def _tensors(path: Path, size: int, mtime: int) -> dict[str, int]:
    """name -> bytes of every tensor in a file ({} when it isn't a tensor file). size and mtime are the cache key."""
    with open(path, "rb") as fh:
        if path.suffix == ".gguf":
            return modelinfo.gguf_tensors(fh, size)
        if path.suffix == ".safetensors":
            head = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
            return {k: v["data_offsets"][1] - v["data_offsets"][0] for k, v in head.items() if k != "__metadata__"}
    return {}


def _files(m: ModelManifest, md: Path) -> list[Path]:
    """The weight files the model loads: a folder shared with another model can hold more."""
    def inside(d: Path) -> list[Path]:
        return [d] if d.is_file() else [p for p in d.rglob("*") if p.is_file() and ".cache" not in p.parts]
    if m.paths_raw:
        found = [p for d in m.dirs(md) for p in inside(d)]
    else:
        found = inside(md / m.made) if m.made else []
        found += [p for s in m.sources if not s.temporary for p in inside(md / s.dest) if s.wants(p.relative_to(md / s.dest).as_posix())]
    return sorted({p for p in found if p.suffix in (".safetensors", ".gguf", ".bin")})


@dataclass
class _Sizes:
    """Bytes per part, and per layer split into experts and the rest."""
    parts: dict[str, int] = field(default_factory=dict)
    layers: dict[int, list[int]] = field(default_factory=dict)       # index -> [rest, experts]

    def add(self, kind: str, n: int) -> None:
        self.parts[kind] = self.parts.get(kind, 0) + n


def _measure(eng: Engine, files: list[Path]) -> _Sizes:
    held = {p: _tensors(p, p.stat().st_size, p.stat().st_mtime_ns) for p in files}
    main = {p.parent for p, t in held.items() if not DRAFTER.search(p.name) and any(WORDS.search(k) for k in t)}
    out, host = _Sizes(), re.compile(eng.host_tensors) if eng.host_tensors else None
    for p, tensors in held.items():
        if not tensors:
            out.add("lookup", p.stat().st_size)                       # not weights: a table the engine looks things up in
        extra = bool(DRAFTER.search(p.name)) or p.parent not in main
        for name, n in tensors.items():
            if host and host.search(name):
                out.add("lookup", n)
            elif VISION.search(name):
                out.add("vision", n)
            elif extra or DRAFTER.search(name):
                out.add("drafter", n)
            elif at := LAYER.search(name):
                out.layers.setdefault(int(at[1]), [0, 0])[bool(EXPERT.search(name))] += n
            else:
                out.add("tables" if WORDS.search(name) or OUTPUT.search(name) else "layers", n)
    return out


# --------------------------------------------------------------------- map --
def _number(env: dict[str, str], key: str) -> float:
    try:
        return float(env.get(key) or 0) if key else 0.0
    except ValueError:
        return 0.0


def _drafting(eng: Engine, m: ModelManifest, env: dict[str, str]) -> bool:
    values = [env.get(p.env, p.default) for p in eng.setup_params if p.needs == "mtp" and "mtp" in m.features]
    return not any(v in ("0", "off") for v in values)


def _measured(ctx: Context, eng: Engine, p: Preset) -> dict[int, float]:
    """context -> VRAM measured with this profile, or with one that differs only in its context."""
    rest = lambda x: {k: v for k, v in x.env.items() if k != eng.context_env}
    same = [x for e, _, x in ctx.presets() if e.id == eng.id and x.model == p.model and rest(x) == rest(p)]
    return {x.context: x.vram_gib for x in [*same, p] if x.vram_gib}


def build(ctx: Context, eng: Engine, p: Preset, context: int = 0, gpu: Gpu | None = None) -> MemoryMap:
    """The map of a profile, or of the same profile with another context length. `gpu`: another one than the selected."""
    md, m, gpu = ctx.cfg.models_dir, eng.models.get(p.model), gpu or ctx.gpu
    f = facts(eng, p, gpu, md)
    ram = mem_gib()[1]
    card = gpu.vram_gib if gpu else 0.0
    out = MemoryMap(p.name, context or p.context, card, card * COMFORT, ram, 0.0, f.vram_measured, False)
    if not m or not m.fit:
        out.notes.append("This model has no memory data ([fit] in its manifest).")
        return out
    env = {**m.env_raw, **p.env}
    kv = lambda tokens: kv_gib(eng, m, env, tokens, p.slots)
    before = f.vram_gib - kv(p.context) if f.vram_gib else 0.0         # VRAM without any context
    known = _measured(ctx, eng, p)
    vram_at = lambda tokens: known.get(tokens) or (before + kv(tokens) if before else 0.0)
    out.vram_gib, out.measured = vram_at(out.context), out.context in known
    files = _files(m, md)
    s = _measure(eng, files) if files else _Sizes()
    out.from_files = bool(s.layers)
    if not s.layers:
        n = m.fit.layers or 1
        each = m.fit.file_gib * GIB / n
        moved = m.fit.offload_share if eng.cpu_offload and m.fit.layers else 0
        s = _Sizes({}, {i: [int(each * (1 - moved)), int(each * moved)] for i in range(n)})
        out.notes.append("The model isn't downloaded: sizes are estimated from the file size, evenly per layer.")

    experts = {i: e / GIB for i, (_, e) in s.layers.items()}
    fixed = {k: n / GIB for k, n in s.parts.items()}
    fixed["layers"] = fixed.get("layers", 0) + sum(r for r, _ in s.layers.values()) / GIB
    unused = ({"vision"} if f.vision != "yes" else set()) | (set() if _drafting(eng, m, env) else {"drafter"})
    in_vram = {k: v for k, v in fixed.items() if k not in unused and k != "lookup"}
    total_e = sum(experts.values())
    # how much of each layer's experts stays in VRAM
    stay = dict.fromkeys(experts, 1.0)
    if eng.fit_adaptive:
        out.vram_gib = out.plan_gib
        room = out.plan_gib - sum(in_vram.values()) - kv(out.context) - m.fit.overhead_est
        stay = dict.fromkeys(experts, min(1.0, max(0.0, room / total_e)) if total_e else 1.0)
        out.notes.append(f"{eng.name} fills the card with the most used experts itself; the split is an estimate.")
    elif (moved := _number(env, eng.expert_host_env)) and total_e:
        stay = dict.fromkeys(experts, 1 - min(1.0, moved / total_e))
        out.notes.append(f"{eng.expert_host_env}={moved:g}: that many GiB of experts are in host RAM. The engine picks "
                         "which ones by use, so every layer is shown with the same share.")
    elif n := int(_number(env, eng.cpu_offload)):
        stay.update({i: 0.0 for i in sorted(experts) if i < n})
        out.notes.append(f"{eng.cpu_offload}={n}: the experts of the first {n} layers are in host RAM (slower).")

    in_vram["experts"] = sum(experts[i] * stay[i] for i in experts)
    in_vram["context"] = kv(out.context)
    in_ram = {"experts": total_e - in_vram["experts"], "lookup": fixed.get("lookup", 0)}
    on_disk = {k: fixed[k] for k in unused if k in fixed}
    if eng.fit_adaptive and ram and (over := sum(in_ram.values()) - max(0.0, ram - RAM_RESERVE_GIB)) > 0:
        in_ram["experts"] -= over
        on_disk["experts"] = over
        out.notes.append(f"Host RAM is too small for the rest: about {over:.0f} GiB are read from disk when needed.")
    if out.vram_gib:
        left = out.vram_gib - sum(in_vram.values())
        in_vram["work"] = max(0.0, left)
        if left < -0.1:
            out.notes.append(f"The files hold {-left:.1f} GiB more than the total for this profile: the engine doesn't keep "
                             "all of it in VRAM. The parts are shown with their size in the files.")
    # the manifest's number includes the engine's own buffers, and tables that couldn't be read
    in_ram["work"] = max(0.0, f.host_gib - sum(in_ram.values())) if m.fit.host_gib else 0.0
    out.parts = [Part(k, place, parts[k]) for place, parts in ((VRAM, in_vram), (RAM, in_ram), (DISK, on_disk))
                 for k in KINDS if parts.get(k, 0) > 0.005]
    if s.layers and (out.from_files or m.fit.layers):
        out.layers = [Layer(i, r / GIB + experts[i], r / GIB + experts[i] * stay[i]) for i, (r, _) in sorted(s.layers.items())]
    if before and not eng.fit_adaptive:
        cap = m.fit.max_context or CONTEXTS[-1]
        for c in sorted({*(c for c in CONTEXTS if c <= cap), out.context, p.context}):
            v = vram_at(c)
            out.contexts.append(ContextRow(c, kv(c), v, "yes" if v <= out.plan_gib else "tight" if v <= card else "no", c in known))
    return out


def recommended(ctx: Context, eng: Engine, r: QuantResult) -> MemoryMap | None:
    """The map of a recommendation: the engine's default settings with the context (and offload) recommend.py planned."""
    if not r.manifest:
        return None                                      # not packaged: only its file size is known
    context = r.context or MIN_CONTEXT                   # one that doesn't fit: what it would need
    env = {eng.context_env: str(context)} if eng.context_env else {}
    if r.offload_layers:
        env[eng.cpu_offload] = str(r.offload_layers)
    title = f"Memory · {r.quant.name} · {ctx_label(context)} context"
    return build(ctx, eng, Preset(f"model:{r.manifest}", eng.id, title, model=r.manifest, env=env, context=context), gpu=r.gpu)


# -------------------------------------------------------------------- text --
def ctx_label(tokens: int) -> str:
    return f"{tokens // 1024**2}M" if tokens % 1024**2 == 0 and tokens else f"{tokens // 1024}K"


def _bar(mm: MemoryMap, place: str, size: float, width: int) -> Text:
    """One line: a block of each part's colour, then what is free. Every part gets at least one character."""
    t, used = Text(), 0
    scale = max(size, mm.total(place)) or 1
    for p in (p for p in mm.parts if p.place == place):
        n = min(width - used, max(1, round(p.gib / scale * width)))
        t.append("█" * n, style=KINDS[p.kind][1])
        used += n
    return t.append("░" * (width - used), style="grey37")


def render(mm: MemoryMap, width: int = 72, layers: bool = True) -> Text:
    t = Text(f"{mm.title}\n", style="bold")
    sizes = {VRAM: mm.card_gib, RAM: mm.ram_gib}
    for place in PLACE:
        parts = [p for p in mm.parts if p.place == place]
        if not parts:
            continue
        t.append(f"\n{PLACE[place]}  ", style="bold")
        if place == DISK:
            t.append("in the files, not loaded", style="dim")
        else:
            used = mm.vram_gib if place == VRAM and mm.vram_gib else mm.total(place)
            t.append(f"{used:.1f} of {sizes[place]:.0f} GiB")
            if place == VRAM:
                t.append(f"  {'measured' if mm.measured else 'estimated'}" + (f" · plan {mm.plan_gib:.1f}" if width >= 48 else ""), style="dim")
            t.append("\n").append_text(_bar(mm, place, sizes[place], width))
        t.append("\n")
        for p in parts:
            t.append("  ■ ", style=KINDS[p.kind][1])
            t.append(f"{KINDS[p.kind][0]:<21}{p.gib:6.2f} GiB\n")
    if mm.layers and layers:
        t.append("\nLayers  ", style="bold")
        colours = [(KINDS["layers"][1], "VRAM"), ("#d9a441", "part in host RAM"), ("#b5533c", "mostly in host RAM")]
        kinds = [0 if s > 0.995 else 1 if s >= 0.5 else 2 for s in (x.vram_gib / x.gib if x.gib else 1 for x in mm.layers)]
        for k in sorted(set(kinds)):
            t.append(f"■ {colours[k][1]}  ", style=colours[k][0])
        t.append("\n")
        per = max(10, (width - 6) // 20 * 10)                        # two characters each, a round number per line
        for at in range(0, len(mm.layers), per):
            t.append(f"{mm.layers[at].index:>4}  ", style="dim")
            for k in kinds[at:at + per]:
                t.append("■ ", style=colours[k][0])
            t.append("\n")
        each = [x.gib for x in mm.layers]
        t.append(f"      {len(each)} layers, {min(each):.2f} to {max(each):.2f} GiB each\n", style="dim")
    if mm.contexts:
        t.append("\nContext  Cache  VRAM in total (GiB)\n", style="bold")
        for c in mm.contexts:
            icon, style = {"yes": ("✔ fits", "green"), "tight": ("◐ over the plan", "yellow"), "no": ("✖ too big", "red")}[c.fits]
            t.append(f"{'▸' if c.context == mm.context else ' '} {ctx_label(c.context):>5} {c.kv_gib:6.2f} {c.vram_gib:6.1f}  ",
                     style="bold" if c.context == mm.context else "")
            t.append(icon, style=style).append("  measured\n" if c.measured else "\n", style="dim")
    for n in mm.notes:
        t.append(f"\n{n}\n", style="dim")
    if mm.from_files:
        t.append("\nSizes of the parts are read from the model's files.\n", style="dim")
    return t
