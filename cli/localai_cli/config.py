"""Configuration: user config, the GPU registry and the engine modules.

Layout (see engines/README.md):
  ~/.config/ik-local-ai/config.toml     models_dir, per-engine source dirs (install.sh)
  ~/.config/ik-local-ai/gpus.toml       which GPU is which + the selected one (install.sh)
  engines/<id>/engine.toml              metadata, GitHub source, GPU support matrix
  engines/<id>/deps.toml                system dependencies per vendor/arch/platform
  engines/<id>/models/*.toml            model manifests
  engines/<id>/gpu-profiles/<card>/_default.toml + _custom.toml   presets
  gpu-db/cards/<card>.toml              card header, required by each gpu-profiles/<card>/

Yours (kept by updates, saved by `settings export`, see docs/MODEL-SETUP.md):
  ~/.config/ik-local-ai/models/<engine>/<id>.toml      models you added (guided model setup)
  ~/.config/ik-local-ai/profiles/<engine>/<card>.toml  your presets for a card
  ~/.config/ik-local-ai/cards/<card>.toml              card headers for GPUs gpu-db doesn't know
  engines/<id>/gpu-profiles/<card>/_custom.toml        older home of your presets (still read)
"""
from __future__ import annotations

import fnmatch
import os
import re
import subprocess
import threading
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CLI_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CLI_DIR.parent
ENGINES_DIR = Path(os.environ.get("IK_ENGINES_DIR") or REPO_ROOT / "engines")   # the variable is for tests
CARDS_DIR = REPO_ROOT / "gpu-db" / "cards"
GPU_DB_DIR = REPO_ROOT / "gpu-db"
CONFIG_DIR = Path(os.environ.get("IK_CONFIG_DIR") or
                  Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "ik-local-ai")
DATA_DIR = Path(os.environ.get("IK_DATA_DIR") or
                Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "ik-local-ai")
CACHE_DIR = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "ik-local-ai"
CONFIG_FILE = CONFIG_DIR / "config.toml"
GPUS_FILE = CONFIG_DIR / "gpus.toml"
USER_MODELS_DIR = CONFIG_DIR / "models"        # <engine>/<id>.toml: models added with the guided setup
USER_PROFILES_DIR = CONFIG_DIR / "profiles"    # <engine>/<card>.toml: your presets
USER_CARDS_DIR = CONFIG_DIR / "cards"          # <card>.toml: headers for cards gpu-db/cards lacks

SUPPORTED, EXPERIMENTAL, UNSUPPORTED = "supported", "experimental", "unsupported"


def is_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def platform_id() -> str:
    return "wsl" if is_wsl() else "linux"


def platform_label() -> str:
    return {"wsl": "WSL2", "linux": "native Linux"}[platform_id()]


def _read_toml(p: Path) -> dict:
    return tomllib.loads(p.read_text()) if p.is_file() else {}


# ================================================================ user config ==
DEFAULT_PROVIDER_PORT = 18740


@dataclass
class UserConfig:
    models_dir: Path
    engine_src: dict[str, str] = field(default_factory=dict)
    exists: bool = False
    provider_port: int = DEFAULT_PROVIDER_PORT     # 0 = provider off


def load_user_config() -> UserConfig:
    data = _read_toml(CONFIG_FILE)
    md = os.environ.get("MODELS_DIR") or data.get("models_dir") or str(Path.home() / "models")
    src = {k: v.get("src", "") for k, v in (data.get("engines") or {}).items() if isinstance(v, dict)}
    prov = data.get("provider") or {}
    port = int(prov.get("port", DEFAULT_PROVIDER_PORT) or 0) if prov.get("enabled", True) else 0
    if os.environ.get("IK_PROVIDER_PORT", "").isdigit():
        port = int(os.environ["IK_PROVIDER_PORT"])
    return UserConfig(models_dir=Path(os.path.expanduser(md)), engine_src={k: v for k, v in src.items() if v},
                      exists=CONFIG_FILE.is_file(), provider_port=port)


# =============================================================== GPU registry ==
@dataclass
class Gpu:
    id: str
    vendor: str
    name: str
    arch: str = "unknown"
    pci: str = ""
    family: str = ""
    kind: str = "discrete"
    vram_gib: float = 0
    profile: str = ""
    detected: bool = True

    @property
    def label(self) -> str:
        return f"{self.name} · {self.vendor}/{self.arch}"


def load_gpus() -> tuple[list[Gpu], str]:
    data = _read_toml(GPUS_FILE)
    gpus = []
    for g in data.get("gpu", []):
        try:
            gpus.append(Gpu(id=g["id"], vendor=g.get("vendor", "unknown"), name=g.get("name", g["id"]),
                            arch=g.get("arch", "unknown"), pci=g.get("pci", ""), family=g.get("family", ""),
                            kind=g.get("kind", "discrete"), vram_gib=float(g.get("vram_gib", 0) or 0),
                            profile=g.get("profile", ""), detected=bool(g.get("detected", True))))
        except KeyError:
            continue
    return gpus, data.get("selected", gpus[0].id if gpus else "")


def write_atomic(path: Path, text: str) -> None:
    """Write a whole file so that a crash or a full disk leaves the old one, never half of the new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")     # its own: others may write too
    try:
        tmp.write_text(text)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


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


def save_selected_gpu(gpu_id: str) -> None:
    text = GPUS_FILE.read_text()
    text, n = re.subn(r'(?m)^selected\s*=.*$', f'selected = "{gpu_id}"', text, count=1)
    if not n:
        text = f'selected = "{gpu_id}"\n' + text
    write_atomic(GPUS_FILE, text)


# ============================================================ engine modules ==
@dataclass
class Support:
    vendor: str
    archs: list[str]
    status: str
    notes: str = ""

    def matches(self, gpu: Gpu | None) -> bool:
        if gpu is None:
            return self.vendor == "*"
        return self.vendor in ("*", gpu.vendor) and ("*" in self.archs or gpu.arch in self.archs)


@dataclass
class DepSpec:
    id: str
    name: str
    vendors: list[str]
    archs: list[str]
    platforms: list[str]
    sudo: bool = True
    notes: str = ""

    def applies(self, gpu: Gpu | None, platform: str) -> bool:
        v = gpu.vendor if gpu else ""
        a = gpu.arch if gpu else ""
        return (("*" in self.vendors or v in self.vendors) and ("*" in self.archs or a in self.archs)
                and ("*" in self.platforms or platform in self.platforms))


@dataclass
class PatchSpec:
    """A source patch for engine builds (engine.toml [[patch]], patches.py)."""
    id: str
    name: str
    files: list[str]                      # relative to the module; variants for other versions follow, newest first
    vendors: list[str] = field(default_factory=lambda: ["*"])
    archs: list[str] = field(default_factory=lambda: ["*"])
    platforms: list[str] = field(default_factory=lambda: ["*"])
    notes: str = ""

    def applies(self, gpu: Gpu | None, platform: str) -> bool:
        return DepSpec(self.id, self.name, self.vendors, self.archs, self.platforms).applies(gpu, platform)


@dataclass
class ModelSource:
    repo: str
    dest: str
    include: list[str]
    revision: str = ""                    # branch, tag or commit on Hugging Face ("" = main)
    exclude: list[str] = field(default_factory=list)
    size_gib: float = 0                   # expected size of what it brings (0 = unknown); checks downloads
    temporary: bool = False               # only needed to make the model ([convert]); can go afterwards

    def wants(self, path: str) -> bool:
        return (not path.startswith(".") and any(fnmatch.fnmatch(path, pat) for pat in self.include)
                and not any(fnmatch.fnmatch(path, pat) for pat in self.exclude))

    @property
    def ref(self) -> str:
        return self.revision or "main"


@dataclass
class SetupParam:
    """One setting the guided model setup offers (engine.toml [[setup.param]]), stored as an env var."""
    id: str
    label: str
    env: str
    kind: str = "int"                     # context | int | bool | choice | text
    choices: list[str] = field(default_factory=list)
    default: str = ""                     # the helper's default ("" = leave the env var unset)
    min: int = 0
    max: int = 0
    needs: str = ""                       # model feature it requires (mtp, vision, offload); "" = always
    affects: str = ""                     # what the memory estimate uses it for: context | slots | kv | offload
    help: str = ""


@dataclass
class QuantFit:
    """One quantization of a model, for the fit estimate (manifest [fit] / [[fit.quant]])."""
    name: str
    file_gib: float                       # weights that go on the GPU, as files
    host_gib: float = 0                   # what stays in host RAM (n-gram/engram tables, CPU-side embeddings)
    repo: str = ""                        # where it is published (alternatives without a manifest)
    model_id: str = ""                    # the manifest that installs it, if any


@dataclass
class ModelFit:
    """Memory model of a model on its engine: VRAM = file + overhead + kv_kib_per_token x context."""
    gpu_gib: float = 0                    # measured VRAM before any context, for the manifest's own quant
    file_gib: float = 0                   # that quant's GPU files (overhead = gpu_gib - file_gib)
    host_gib: float = 0
    kv_kib_per_token: float = 0           # KV cache per token, one sequence, engine default KV type
    max_context: int = 0                  # model / engine limit
    layers: int = 0                       # for CPU offload advice (engines with cpu_offload)
    label: str = ""                       # short name of this manifest's quant when the family has several
    offload_share: float = 0.8            # share of a layer's weights that CPU offload moves (MoE experts)
    uses: list[str] = field(default_factory=list)       # good applications (recommend.USES ids)
    quants: list[QuantFit] = field(default_factory=list)  # other quantizations for this engine
    read_gib: float = 0                   # GPU weights read for one token; 0 = from the "35B-A3B" label, else unknown
    overhead_est: float = 0.75            # [fit] overhead_gib: compute buffers etc. until gpu_gib is measured

    @property
    def overhead_gib(self) -> float:
        return self.gpu_gib - self.file_gib if self.gpu_gib else self.overhead_est

    @property
    def base_gib(self) -> float:
        """VRAM before any context: measured, else files + estimated overhead."""
        return self.gpu_gib or ((self.file_gib + self.overhead_est) if self.file_gib else 0.0)


@dataclass
class ModelManifest:
    id: str
    engine: str
    name: str
    file: Path
    description: str = ""
    size_gib: float = 0
    min_vram_gib: float = 0
    min_ram_gib: float = 0
    method: str = "hf"                    # hf (generic downloader) | helper (engine.sh download)
    sources: list[ModelSource] = field(default_factory=list)
    env_raw: dict[str, str] = field(default_factory=dict)
    paths_raw: list[str] = field(default_factory=list)
    origin_raw: list[str] = field(default_factory=list)   # where the weights come from, when not [[source]]
    family: str = ""                      # base model, e.g. "Qwen4-35B-A3B" (model provider ids/names)
    vision_raw: list[str] = field(default_factory=list)  # files that enable image input
    # model card for the provider's Ollama / LM Studio style listings
    arch: str = ""                        # architecture, e.g. "qwen4moe"
    params: str = ""                      # parameter label, e.g. "35B-A3B"
    quant: str = ""                       # quantization label, e.g. "XeBit4.3"
    bits: float = 0                       # bits per weight
    format: str = ""                      # gguf | safetensors
    publisher: str = ""
    capabilities: list[str] = field(default_factory=list)  # tools, reasoning, vision (= built into the weights;
                                                           # separate vision files go in `vision`)
    features_off: list[str] = field(default_factory=list)  # engine [provider] features this model lacks
    thinking: str = ""                    # "always" = the model reasons on every request (can't be turned off)
    tool_mode: str = ""                   # "" = native when capabilities has "tools", else "prompt"; or "off"
    fit: ModelFit | None = None           # [fit]: memory model for recommendations
    vendors: list[str] = field(default_factory=list)   # GPU makes this model runs on with its engine ([] = all)
    features: list[str] = field(default_factory=list)  # what the setup can turn on: mtp, vision, offload
    needs_patches: list[str] = field(default_factory=list)  # engine [[patch]] ids it can't run without, where they apply
    origin: str = "repo"                  # repo (engines/<id>/models) | user (~/.config/ik-local-ai/models)
    defaults: dict[str, str] = field(default_factory=dict)  # [defaults]: env the engine recommends for this model
    license: str = ""
    safeguards: dict = field(default_factory=dict)       # [safeguards]: safeguards.SETTINGS for this model
    made: str = ""                        # [convert] to: the folder the engine's `prepare` makes from the sources
    made_note: str = ""                   # [convert] note: what that takes, for the user

    @property
    def base_model(self) -> str:
        return self.family or self.name.split(" · ")[0].strip()

    def vision_files(self, models_dir: Path) -> list[Path]:
        return [Path(p.replace("{models}", str(models_dir))) for p in self.vision_raw]

    @property
    def vision_builtin(self) -> bool:
        """The checkpoint itself carries the vision tower (no separate projector file)."""
        return "vision" in self.capabilities

    @property
    def can_see(self) -> bool:
        """The model takes images with this engine (built in, or with its vision files)."""
        return self.vision_builtin or bool(self.vision_raw)

    def has_vision(self, models_dir: Path) -> bool:
        if self.vision_builtin:
            return True
        files = self.vision_files(models_dir)
        return bool(files) and all(f.is_file() for f in files)

    @property
    def origins(self) -> list[str]:
        """Where the weights are downloaded from (Hugging Face repos as URLs)."""
        if self.origin_raw:
            return self.origin_raw
        return list(dict.fromkeys(f"https://huggingface.co/{s.repo}" for s in self.sources))

    def env(self, models_dir: Path) -> dict[str, str]:
        return {k: v.replace("{models}", str(models_dir)) for k, v in self.env_raw.items()}

    def dirs(self, models_dir: Path) -> list[Path]:
        if self.paths_raw:
            return [Path(p.replace("{models}", str(models_dir))) for p in self.paths_raw]
        return ([models_dir / self.made] if self.made else []) + [models_dir / s.dest for s in self.sources]


@dataclass
class Preset:
    id: str
    engine: str
    name: str                             # display title, built from data: "<model> · <ctx> · <quant> · <slots>"
    description: str = ""
    model: str = ""
    env: dict[str, str] = field(default_factory=dict)
    origin: str = "default"               # default | custom (yours: profiles/<engine>/<card>.toml or _custom.toml)
    profile_dir: Path | None = None
    # Measured on the profile's card (0 = not measured). Used by recommendations and safeguards.
    vram_gib: float = 0
    decode_tps: float = 0
    prefill_tps: float = 0
    uses: list[str] = field(default_factory=list)   # applications this preset is curated for (see USES)
    variant: str = ""                     # the profile's `name`: what this preset is for ("Agents", "DSpark")
    context: int = 0                      # tokens per request (engine context env, else its default)
    slots: int = 1                        # parallel requests
    model_key: str = ""                   # provider model id, the title as a slug: qwen4-35b-a3b-128k-xebit4.3-int8-4slots
    # Set when an AI agent tuned this preset (`ik-local-ai-cli tune save`, docs/AI-TUNING.md):
    # by = "ai", agent, at (date), trial (id of the measured trial), notes, baseline (trial id).
    tuning: dict[str, str] = field(default_factory=dict)
    base: "Preset | None" = None          # the curated preset this one of yours replaces (same id): "customized"

    @property
    def ai_tuned(self) -> bool:
        return self.tuning.get("by") == "ai"


@dataclass
class Card:
    """gpu-db/cards/<id>.toml: facts about one GPU model (required by its gpu-profiles)."""
    id: str
    name: str
    vendor: str = ""
    archs: list[str] = field(default_factory=list)
    pci_ids: list[str] = field(default_factory=list)
    vram_gib: float = 0
    bandwidth_gbs: float = 0
    verified: bool = False
    env: dict[str, str] = field(default_factory=dict)


def load_cards(warnings: list[str]) -> dict[str, Card]:
    """gpu-db/cards, then your own headers (~/.config/ik-local-ai/cards) for cards it lacks."""
    cards = {}
    files = sorted(CARDS_DIR.glob("*.toml")) + sorted(USER_CARDS_DIR.glob("*.toml"))
    for f in files:
        if f.name.startswith("_") or (f.parent == USER_CARDS_DIR and f.stem in cards):
            continue
        try:
            c = _read_toml(f).get("card", {})
            cards[f.stem] = Card(
                id=f.stem, name=c.get("name", f.stem), vendor=c.get("vendor", ""), archs=list(c.get("archs", [])),
                pci_ids=[i.lower() for i in c.get("pci_ids", [])], vram_gib=float(c.get("vram_gib", 0)),
                bandwidth_gbs=float(c.get("bandwidth_gbs", 0)), verified=bool(c.get("verified", False)),
                env={k: str(v) for k, v in _read_toml(f).get("env", {}).items()})
        except (tomllib.TOMLDecodeError, ValueError, TypeError) as exc:
            warnings.append(f"gpu-db/cards/{f.name}: {exc}")
    return cards


@dataclass
class GpuProfile:
    engine: str
    dir: Path
    card: Card
    default_preset: str = ""
    presets: list[Preset] = field(default_factory=list)
    also: list[Card] = field(default_factory=list)   # other cards of the same memory class ([profile] cards)

    # card facts, read through so callers don't care where they live
    name = property(lambda self: self.card.name)
    vendor = property(lambda self: self.card.vendor)
    archs = property(lambda self: self.card.archs)
    pci_ids = property(lambda self: self.card.pci_ids)
    vram_gib = property(lambda self: self.card.vram_gib)
    bandwidth_gbs = property(lambda self: self.card.bandwidth_gbs)

    @property
    def custom_file(self) -> Path:
        """Where your presets for this card live (the guided setup writes here too)."""
        return USER_PROFILES_DIR / self.engine / f"{self.dir.name}.toml"

    @property
    def legacy_custom_file(self) -> Path:
        return self.dir / "_custom.toml"

    @property
    def cards(self) -> list[Card]:
        return [self.card, *self.also]

    def score(self, gpu: Gpu | None) -> int:
        if gpu is None:
            return 0
        cards = self.cards
        if gpu.profile and gpu.profile in {c.id for c in cards}:
            return 3
        if gpu.pci and any(gpu.pci.lower() in c.pci_ids for c in cards):
            return 2
        # same vendor and arch: only when the GPU has about as much memory as the card (a 12 GB
        # card must not get presets made for 24 GB); unknown memory still matches
        if self.vendor == gpu.vendor and any(gpu.arch in c.archs for c in cards):
            if not gpu.vram_gib or not self.vram_gib or gpu.vram_gib >= 0.9 * self.vram_gib:
                return 1
        return 0

    def preset(self, pid: str) -> Preset | None:
        return next((p for p in self.presets if p.id == pid), None)


@dataclass
class Engine:
    id: str
    name: str
    dir: Path
    summary: str = ""
    homepage: str = ""
    helper: Path = Path()
    deps_helper: Path = Path()
    metrics_path: str = "/metrics"        # where the Prometheus text is ([metrics] path)
    metric_names: dict[str, str] = field(default_factory=dict)   # logical key -> Prometheus name ([metrics])
    health: str = "/health"
    default_port: int = 0
    default_src: str = ""
    scaffold: bool = False
    priority: int = 0
    github: str = ""
    prereleases: bool = False
    build_time: str = ""
    context_env: str = ""                 # preset/model env var holding the per-request context length
    context_default: int = 0
    slots_env: str = ""                   # env var holding the number of parallel slots
    cpu_offload: str = ""                 # env var that keeps part of the weights in host RAM ("" = can't)
    # model provider: what the engine's HTTP server can do (engine.toml [provider])
    features: list[str] = field(default_factory=list)           # chat, completions, responses, messages, ...
    reasoning_efforts: list[str] = field(default_factory=list)  # accepted reasoning_effort values, low -> high
    live_caps: str = ""                   # GET path with runtime capabilities (refines reasoning_efforts)
    served_model: bool = False            # [provider] served_model: the engine only accepts its own model name
                                          # (from its /v1/models); the provider rewrites "model" before forwarding
    broken_errors: list[str] = field(default_factory=list)      # error texts of an engine whose model is damaged
    live_efforts: str = ""                # dotted key of the effort list in that JSON
    live_default: str = ""                # dotted key of the default effort (when it is "off", "on" picks a level)
    support: list[Support] = field(default_factory=list)
    deps: list[DepSpec] = field(default_factory=list)
    models: dict[str, ModelManifest] = field(default_factory=dict)
    profiles: list[GpuProfile] = field(default_factory=list)
    # memory estimates (engine.toml [fit])
    context_per_slot: bool = False        # the context setting is per slot (KV = context x slots)
    kv_env: str = ""                      # env var choosing the KV cache type
    kv_scale: dict[str, float] = field(default_factory=dict)   # KV size per type, relative to the default
    fit_adaptive: bool = False            # the engine sizes its expert cache to the card (Strata): a model fits
                                          # when VRAM >= its [fit] minimum and host RAM holds the rest
    kv_bytes: float = 2.0                 # bytes per KV element with the default KV type (estimates from model configs)
    max_buffer_gib: float = 0             # largest single GPU buffer the engine handles here (0 = no known limit)
    max_buffer_note: str = ""
    max_buffer_ok: list[str] = field(default_factory=list)   # architectures known to run here although they go over it
    # guided model setup (engine.toml [setup]); see docs/MODEL-SETUP.md
    setup_models: str = "manifests"       # manifests | catalog (the build's own list) | gguf (any GGUF from Hugging Face)
    catalog_file: str = ""                # shipped list of the models the build supports (helper `catalog` refreshes it)
    setup_repos: bool = False             # the helper's `repo` says what it can run from a Hugging Face repository
    setup_search: list[str] = field(default_factory=lambda: ["gguf"])   # Hugging Face tags to search, best first ("" = any)
    setup_prepare: bool = False           # run the helper's `prepare` after a download
    setup_params: list[SetupParam] = field(default_factory=list)
    model_env: dict[str, str] = field(default_factory=dict)   # [setup.model_env]: env var per downloaded file role

    # builds (engine.toml [build], builds.py) and memory headroom ([headroom], headroom.py)
    isolated: bool = False                # every version is built in its own folder, tested, then switched to
    build_disk_gib: float = 2.0           # free disk space a build needs
    patches: list[PatchSpec] = field(default_factory=list)   # [[patch]]: source patches per platform and GPU (patches.py)
    build_activate: bool = False          # the helper has `activate` (things outside the build that follow it)
    headroom_vram: str = "check"          # engine: keeps IK_VRAM_RESERVE_MB free itself; check: only checked before a load

    @property
    def takes_repos(self) -> bool:
        """Models can be added straight from a Hugging Face repository."""
        return self.setup_models == "gguf" or self.setup_repos

    # ---- source / build location
    def src_dir(self, cfg: UserConfig) -> Path:
        """The active build: `current` once a version was installed side by side, else the configured folder."""
        link = DATA_DIR / "engines" / self.id / "current"
        if self.isolated and link.is_dir():
            return link.resolve()
        return self.configured_src(cfg)

    def configured_src(self, cfg: UserConfig) -> Path:
        if self.id in cfg.engine_src:
            return Path(os.path.expanduser(cfg.engine_src[self.id]))
        return Path(self.default_src.replace("{data}", str(DATA_DIR)))

    @property
    def log_dir(self) -> Path:
        return self.dir / "logs"

    # ---- GPU fit
    def support_for(self, gpu: Gpu | None) -> Support:
        for s in self.support:
            if s.matches(gpu):
                return s
        return Support("*", ["*"], UNSUPPORTED, "No support entry matches this GPU.")

    def profile_for(self, gpu: Gpu | None) -> GpuProfile | None:
        """Best match first; among equal matches (cards of one PCI id or arch with different
        memory), the largest memory class that fits the GPU, else the smallest."""
        def key(p: GpuProfile) -> tuple:
            g, v = (gpu.vram_gib if gpu else 0), p.vram_gib
            room = v if g and v <= g * 1.05 else -v - (1000 if g else 0)
            return p.score(gpu), room
        best = max(self.profiles, key=key, default=None)
        return best if best is not None and best.score(gpu) > 0 else None

    def deps_for(self, gpu: Gpu | None) -> list[DepSpec]:
        plat = platform_id()
        return [d for d in self.deps if d.applies(gpu, plat)]

    # ---- helpers
    def run(self, args: list[str], env: dict[str, str], timeout: float | None = 30,
            helper: Path | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(helper_argv([str(helper or self.helper), *args]), env=env, cwd=self.dir,
                              capture_output=True, text=True, timeout=timeout)


def helper_argv(args: list[str]) -> list[str]:
    """Run a shell helper through bash when it lost its executable bit (a copy or an edit from
    Windows resets file modes), instead of failing with PermissionError."""
    if args and args[0].endswith(".sh") and os.path.isfile(args[0]) and not os.access(args[0], os.X_OK):
        return ["bash", *args]
    return args


def _load_profiles(engine_id: str, d: Path, cards: dict[str, Card], warnings: list[str]) -> list[GpuProfile]:
    """Curated presets (gpu-profiles/<card>/_default.toml), then yours: the older _custom.toml next to
    them and ~/.config/ik-local-ai/profiles/<engine>/<card>.toml (also for cards with no curated profile)."""
    profiles = []
    repo_dirs = {p.name: p for p in (d / "gpu-profiles").glob("*") if p.is_dir()}
    user_files = {f.stem: f for f in (USER_PROFILES_DIR / engine_id).glob("*.toml")}
    for name in sorted(set(repo_dirs) | set(user_files)):
        pdir = repo_dirs.get(name) or (USER_PROFILES_DIR / engine_id / name)
        card = cards.get(name)
        if card is None:
            warnings.append(f"{engine_id}/gpu-profiles/{name}: no card header gpu-db/cards/{name}.toml (skipped)")
            continue
        try:
            base = _read_toml(pdir / "_default.toml") if name in repo_dirs else {}
            legacy = _read_toml(pdir / "_custom.toml") if name in repo_dirs else {}
            user = _read_toml(user_files[name]) if name in user_files else {}
        except tomllib.TOMLDecodeError as exc:
            warnings.append(f"{engine_id}/profiles/{name}: {exc}")
            continue
        if not base and not legacy and not user:
            continue
        custom = {"profile": {**legacy.get("profile", {}), **user.get("profile", {})},
                  "preset": [*legacy.get("preset", []), *user.get("preset", [])]}
        meta = {**base.get("profile", {}), **custom["profile"]}
        also = []
        for cid in meta.get("cards", []):
            if cid == pdir.name:
                continue
            if cid in cards:
                also.append(cards[cid])
            else:
                warnings.append(f"{engine_id}/gpu-profiles/{pdir.name}: [profile] cards: no header gpu-db/cards/{cid}.toml")
        presets: dict[str, Preset] = {}
        for origin, data in (("default", base), ("custom", custom)):
            for p in data.get("preset", []):
                if "id" not in p:
                    warnings.append(f"{engine_id}/{pdir.name}/_{origin}.toml: preset without id")
                    continue
                was = presets.get(p["id"])
                presets[p["id"]] = Preset(
                    base=(was.base if was.origin == "custom" else was) if was and origin == "custom" else None,
                    id=p["id"], engine=engine_id, name=p.get("name", p["id"]),
                    description=str(p.get("description", "")).strip(), model=p.get("model", ""),
                    env={k: str(v) for k, v in p.get("env", {}).items()}, origin=origin, profile_dir=pdir,
                    vram_gib=float(p.get("vram_gib", 0) or 0), decode_tps=float(p.get("decode_tps", 0) or 0),
                    prefill_tps=float(p.get("prefill_tps", 0) or 0), uses=[str(u) for u in p.get("uses", [])],
                    tuning={str(k): str(v) for k, v in (p.get("tuning") or {}).items()})
        profiles.append(GpuProfile(
            engine=engine_id, dir=pdir, card=card, also=also,
            default_preset=meta.get("default_preset", next(iter(presets), "")), presets=list(presets.values())))
    return profiles


def _parse_param(x: dict) -> SetupParam:
    return SetupParam(id=str(x["id"]), label=str(x.get("label", x["id"])), env=str(x["env"]),
                      kind=str(x.get("kind", "int")), choices=[str(c) for c in x.get("choices", [])],
                      default=str(x.get("default", "")), min=int(x.get("min", 0)), max=int(x.get("max", 0)),
                      needs=str(x.get("needs", "")), affects=str(x.get("affects", "")), help=str(x.get("help", "")).strip())


def _parse_fit(f) -> ModelFit | None:
    if not isinstance(f, dict):
        return None
    return ModelFit(
        gpu_gib=float(f.get("gpu_gib", 0)), file_gib=float(f.get("file_gib", 0)), host_gib=float(f.get("host_gib", 0)),
        kv_kib_per_token=float(f.get("kv_kib_per_token", 0)), max_context=int(f.get("max_context", 0)),
        layers=int(f.get("layers", 0)), uses=[str(u) for u in f.get("uses", [])], label=str(f.get("label", "")),
        offload_share=float(f.get("offload_share", 0.8)), overhead_est=float(f.get("overhead_gib", 0.75)),
        read_gib=float(f.get("read_gib", 0)),
        quants=[QuantFit(str(q["name"]), float(q["file_gib"]), float(q.get("host_gib", f.get("host_gib", 0))),
                         str(q.get("repo", ""))) for q in f.get("quant", [])])


def _load_models(engine_id: str, d: Path, warnings: list[str]) -> dict[str, ModelManifest]:
    """Curated manifests (engines/<id>/models), then the ones you added (~/.config/ik-local-ai/models/<id>)."""
    out = {}
    files = [(f, "repo") for f in sorted((d / "models").glob("*.toml"))]
    files += [(f, "user") for f in sorted((USER_MODELS_DIR / engine_id).glob("*.toml"))]
    for f, origin in files:
        try:
            data = tomllib.loads(f.read_text())
            m = data["model"]
            if origin == "user" and m["id"] in out:
                warnings.append(f"{f}: id {m['id']} is already a curated model (skipped)")
                continue
            out[m["id"]] = ModelManifest(
                id=m["id"], engine=engine_id, name=m.get("name", m["id"]), file=f,
                description=str(m.get("description", "")).strip(), size_gib=float(m.get("size_gib", 0)),
                min_vram_gib=float(m.get("min_vram_gib", 0)), min_ram_gib=float(m.get("min_ram_gib", 0)),
                method=m.get("method", "hf"),
                sources=[ModelSource(s["repo"], s["dest"], list(s.get("include", ["*"])), str(s.get("revision", "")),
                                     list(s.get("exclude", [])), float(s.get("size_gib", 0) or 0),
                                     bool(s.get("temporary", False)))
                         for s in data.get("source", [])],
                env_raw={k: str(v) for k, v in data.get("env", {}).items()},
                paths_raw=list(m.get("paths", [])), family=str(m.get("family", "")),
                origin_raw=[str(x) for x in (m.get("origin") if isinstance(m.get("origin"), list)
                                             else [m["origin"]] if m.get("origin") else [])],
                vision_raw=list(m.get("vision", [])),
                arch=str(m.get("arch", "")), params=str(m.get("params", "")), quant=str(m.get("quant", "")),
                bits=float(m.get("bits", 0) or 0), format=str(m.get("format", "")),
                publisher=str(m.get("publisher", "") or (data.get("source") or [{}])[0].get("repo", "/").split("/")[0]),
                capabilities=[str(x) for x in m.get("capabilities", [])],
                features_off=[str(x) for x in m.get("features_off", [])], thinking=str(m.get("thinking", "")),
                tool_mode=str(m.get("tool_mode", "")), fit=_parse_fit(data.get("fit")),
                vendors=[str(v) for v in m.get("vendors", [])],
                features=[str(x) for x in m.get("features", [])], origin=origin,
                needs_patches=[str(x) for x in m.get("needs_patches", [])],
                defaults={k: str(v) for k, v in data.get("defaults", {}).items()}, license=str(m.get("license", "")),
                safeguards=dict(data.get("safeguards", {})), made=str(data.get("convert", {}).get("to", "")),
                made_note=str(data.get("convert", {}).get("note", "")))
        except (tomllib.TOMLDecodeError, KeyError, ValueError, TypeError) as exc:
            warnings.append(f"{engine_id}/models/{f.name}: {exc}" if origin == "repo" else f"{f}: {exc}")
    return out


AI_TUNED = "AI-tuned"


def quant_label(m: ModelManifest) -> str:
    """Short quantization name; `[fit] label` tells apart manifests that share `quant`."""
    return (m.fit.label if m.fit and m.fit.label else "") or m.quant or m.id


def _name_preset(eng: Engine, p: Preset) -> None:
    """Title every preset the same way: <model> · <ctx> · <quant> · <slots>."""
    m = eng.models.get(p.model)
    env = {**(m.env_raw if m else {}), **p.env}
    def num(key: str) -> int:
        try:
            return int(str(env.get(key, "")).strip()) if key else 0
        except ValueError:
            return 0
    p.variant = p.variant or p.name
    p.context = num(eng.context_env) or eng.context_default
    p.slots = max(1, num(eng.slots_env))
    parts = [m.base_model if m else (p.model or p.id)]
    if p.context:
        parts.append(f"{p.context // 1024}K" if p.context % 1024 == 0 else f"{p.context / 1024:.0f}K")
    if m:
        parts.append(quant_label(m))
    parts.append(f"{p.slots} slot" + ("s" if p.slots > 1 else ""))
    p.name = " · ".join(parts)
    p.model_key = "-".join(slug(x) for x in parts[:-1]) + f"-{p.slots}slot" + ("s" if p.slots > 1 else "")
    if p.ai_tuned:                       # the identifier travels with the title and the provider model id
        p.name += f" · {AI_TUNED}"
        p.model_key += "-ai-tuned"


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9._]+", "-", s.lower()).strip("-")


def load_engines(warnings: list[str] | None = None) -> dict[str, Engine]:
    """Every engines/<id>/engine.toml. Broken modules are reported, not fatal."""
    warnings = warnings if warnings is not None else []
    engines: dict[str, Engine] = {}
    cards = load_cards(warnings)
    for d in sorted(p for p in ENGINES_DIR.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        f = d / "engine.toml"
        if not f.is_file():
            continue
        try:
            data = tomllib.loads(f.read_text())
            e, src, prov = data["engine"], data.get("source", {}), data.get("provider", {})
            eid = e.get("id", d.name)
            deps_data = _read_toml(d / "deps.toml")
            eng = Engine(
                id=eid, name=e.get("name", eid), dir=d, summary=e.get("summary", ""), homepage=e.get("homepage", ""),
                helper=d / e.get("helper", "helpers/engine.sh"), deps_helper=d / e.get("deps_helper", "helpers/deps.sh"),
                metrics_path=str(data.get("metrics", {}).get("path", "/metrics")),
                metric_names={k: str(v) for k, v in data.get("metrics", {}).items() if k != "path"},
                health=e.get("health", "/health"),
                default_port=int(e.get("default_port", 0)), default_src=e.get("default_src", "{data}/engines/" + eid + "/src"),
                scaffold=bool(e.get("scaffold", False)), priority=int(e.get("priority", 0)),
                github=src.get("github", ""),
                prereleases=bool(src.get("prereleases", False)), build_time=src.get("build_time", ""),
                context_env=prov.get("context_env", ""), context_default=int(prov.get("context_default", 0)),
                slots_env=prov.get("slots_env", ""), cpu_offload=str(e.get("cpu_offload", "")),
                features=[str(x) for x in prov.get("features", [])],
                reasoning_efforts=[str(x) for x in prov.get("reasoning_efforts", [])],
                live_caps=prov.get("live_caps", ""), served_model=bool(prov.get("served_model", False)), live_efforts=prov.get("live_efforts", ""),
                live_default=prov.get("live_default", ""), broken_errors=[str(x) for x in prov.get("broken_errors", [])],
                support=[Support(s.get("vendor", "*"), list(s.get("archs", ["*"])), s.get("status", UNSUPPORTED),
                                 str(s.get("notes", "")).strip()) for s in data.get("support", [])],
                deps=[DepSpec(x["id"], x.get("name", x["id"]), list(x.get("vendors", ["*"])), list(x.get("archs", ["*"])),
                              list(x.get("platforms", ["*"])), bool(x.get("sudo", True)), str(x.get("notes", "")).strip())
                      for x in deps_data.get("dep", [])],
                models=_load_models(eid, d, warnings), profiles=_load_profiles(eid, d, cards, warnings),
                context_per_slot=bool(data.get("fit", {}).get("context_per_slot", False)),
                kv_env=str(data.get("fit", {}).get("kv_env", "")),
                kv_scale={str(k): float(v) for k, v in data.get("fit", {}).get("kv_scale", {}).items()},
                fit_adaptive=bool(data.get("fit", {}).get("adaptive", False)),
                kv_bytes=float(data.get("fit", {}).get("kv_bytes", 2.0)),
                max_buffer_gib=float(data.get("fit", {}).get("max_buffer_gib", 0) or 0),
                max_buffer_note=str(data.get("fit", {}).get("max_buffer_note", "")),
                max_buffer_ok=[str(x) for x in data.get("fit", {}).get("max_buffer_ok", [])],
                isolated=bool(data.get("build", {}).get("isolated", False)),
                build_disk_gib=float(data.get("build", {}).get("disk_gib", 2.0)),
                build_activate=bool(data.get("build", {}).get("activate", False)),
                patches=[PatchSpec(x["id"], x.get("name", x["id"]), [str(f) for f in x["files"]], list(x.get("vendors", ["*"])),
                                   list(x.get("archs", ["*"])), list(x.get("platforms", ["*"])), str(x.get("notes", "")).strip())
                         for x in data.get("patch", [])],
                headroom_vram=str(data.get("headroom", {}).get("vram", "check")),
                setup_models=str(data.get("setup", {}).get("models", "manifests")),
                catalog_file=str(data.get("setup", {}).get("catalog", "")),
                setup_repos=bool(data.get("setup", {}).get("repos", False)),
                setup_search=[str(x) for x in data.get("setup", {}).get("search", ["gguf"])],
                setup_prepare=bool(data.get("setup", {}).get("prepare", False)),
                setup_params=[_parse_param(x) for x in data.get("setup", {}).get("param", [])],
                model_env={str(k): str(v) for k, v in data.get("setup", {}).get("model_env", {}).items()})
            warnings += [f"{eid}: patch '{p.id}' has no file {f}" for p in eng.patches for f in p.files if not (d / f).is_file()]
            for prof in eng.profiles:
                gone = [p for p in prof.presets if p.origin == "custom" and p.model not in eng.models]
                for p in gone:          # your preset for a model you removed: it can't run, so it isn't offered
                    warnings.append(f"{eid}: your preset '{p.id}' is hidden: its model '{p.model}' was removed "
                                    f"(ik-local-ai-cli model remove {eid} {p.model} also deletes the preset)")
                prof.presets = [p for p in prof.presets if p not in gone]
                for p in prof.presets:
                    _name_preset(eng, p)
                    if p.base:
                        _name_preset(eng, p.base)
            engines[eid] = eng
        except (tomllib.TOMLDecodeError, KeyError, ValueError) as exc:
            warnings.append(f"engines/{d.name}/engine.toml: {exc}")
    # runnable engines first, preferred (priority) first
    engines = dict(sorted(engines.items(), key=lambda kv: (kv[1].scaffold, -kv[1].priority, kv[0])))
    # preset ids must be unique on a card (--preset <id> picks the one for the selected GPU); the
    # same id on other cards is the same role there (llama-agent on a B60 and on an RTX 4090)
    seen: dict[tuple[str, str], str] = {}
    for eng in engines.values():
        for prof in eng.profiles:
            for card in prof.cards:
                for p in prof.presets:
                    key = (p.id, card.id)
                    if key in seen and seen[key] != f"{eng.id}/{prof.dir.name}":
                        warnings.append(f"preset id '{p.id}' is used twice for {card.id}: "
                                        f"{seen[key]} and {eng.id}/{prof.dir.name}")
                    seen.setdefault(key, f"{eng.id}/{prof.dir.name}")
    # titles must tell presets of one card apart: add the variant where two coincide
    by_card: dict[str, list[Preset]] = {}
    for eng in engines.values():
        for prof in eng.profiles:
            for p in prof.presets:
                by_card.setdefault(prof.dir.name, []).append(p)
    for group in by_card.values():
        titles = [p.name for p in group]
        for p in group:
            if titles.count(p.name) > 1 and p.variant and p.variant != p.name:
                p.name = f"{p.name} · {p.variant}"
                p.model_key = f"{p.model_key}-{slug(p.variant)}"
    return engines


# ================================================================== context ==
class Context:
    """Everything a run needs: engines, GPU registry, user config."""

    def __init__(self) -> None:
        self.warnings: list[str] = []
        self.reload()

    def reload(self) -> None:
        self.warnings.clear()
        self.cfg = load_user_config()
        self.gpus, sel = load_gpus()
        self.gpu: Gpu | None = next((g for g in self.gpus if g.id == sel), self.gpus[0] if self.gpus else None)
        self.engines = load_engines(self.warnings)
        if not self.gpus:
            self.warnings.append("No GPU registered: run ./install.sh gpus")

    def select_gpu(self, gpu_id: str) -> None:
        save_selected_gpu(gpu_id)
        self.gpu = next((g for g in self.gpus if g.id == gpu_id), self.gpu)

    def env_for(self, engine: Engine, preset: Preset | None = None) -> dict[str, str]:
        """Environment for an engine helper: GPU, paths, model env, then preset env."""
        env = {**os.environ, "ENGINE_SRC": str(engine.src_dir(self.cfg)), "MODELS_DIR": str(self.cfg.models_dir),
               "LOG_DIR": str(engine.log_dir), "PYTHONUNBUFFERED": "1",
               "IK_ACTIVITY_BY_CLI": "1"}   # the CLI logs the job itself; the helper's own line would repeat it
        if self.gpu:
            env.update(GPU_VENDOR=self.gpu.vendor, GPU_ARCH=self.gpu.arch, GPU_PCI=self.gpu.pci, GPU_NAME=self.gpu.name,
                       GPU_VRAM_GIB=f"{self.gpu.vram_gib:g}")
            prof = engine.profile_for(self.gpu)
            if prof:
                env.update(GPU_CARD=prof.card.id, **prof.card.env)
        if preset:
            m = engine.models.get(preset.model)
            if m:
                env.update(m.env(self.cfg.models_dir))
            env.update(preset.env)
        return env

    def presets(self) -> list[tuple[Engine, GpuProfile, Preset]]:
        """Presets for the selected GPU across every non-scaffold engine."""
        out = []
        for eng in self.engines.values():
            if eng.scaffold:
                continue
            prof = eng.profile_for(self.gpu)
            if prof:
                out.extend((eng, prof, p) for p in prof.presets)
        return out

    def find_preset(self, pid: str) -> tuple[Engine, GpuProfile, Preset] | None:
        """The preset for the selected GPU first (ids repeat across cards), then any card."""
        for eng in self.engines.values():
            prof = eng.profile_for(self.gpu)
            p = prof.preset(pid) if prof else None
            if p:
                return eng, prof, p
        for eng in self.engines.values():
            for prof in eng.profiles:
                p = prof.preset(pid)
                if p:
                    return eng, prof, p
        return None

    @property
    def vram_gib(self) -> float:
        if self.gpu and self.gpu.vram_gib:
            return self.gpu.vram_gib
        return max((prof.vram_gib for _, prof, _ in self.presets()), default=0)
