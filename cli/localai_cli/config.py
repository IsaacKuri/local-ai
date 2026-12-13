"""Configuration: user config, the GPU registry and the engine modules.

Layout (see engines/README.md):
  ~/.config/ik-local-ai/config.toml     models_dir, per-engine source dirs (install.sh)
  ~/.config/ik-local-ai/gpus.toml       which GPU is which + the selected one (install.sh)
  engines/<id>/engine.toml              metadata, GitHub source, GPU support matrix
  engines/<id>/deps.toml                system dependencies per vendor/arch/platform
  engines/<id>/models/*.toml            model manifests
  engines/<id>/gpu-profiles/<card>/_default.toml + _custom.toml   presets
"""
from __future__ import annotations

import fnmatch
import os
import re
import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CLI_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CLI_DIR.parent
ENGINES_DIR = REPO_ROOT / "engines"
GPU_DB_DIR = REPO_ROOT / "gpu-db"
CONFIG_DIR = Path(os.environ.get("IK_CONFIG_DIR") or
                  Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "ik-local-ai")
DATA_DIR = Path(os.environ.get("IK_DATA_DIR") or
                Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "ik-local-ai")
CACHE_DIR = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "ik-local-ai"
CONFIG_FILE = CONFIG_DIR / "config.toml"
GPUS_FILE = CONFIG_DIR / "gpus.toml"

SUPPORTED, EXPERIMENTAL, UNSUPPORTED = "supported", "experimental", "unsupported"


def is_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def platform_id() -> str:
    return "wsl" if is_wsl() else "linux"


def _read_toml(p: Path) -> dict:
    return tomllib.loads(p.read_text()) if p.is_file() else {}


# ================================================================ user config ==
@dataclass
class UserConfig:
    models_dir: Path
    engine_src: dict[str, str] = field(default_factory=dict)
    exists: bool = False


def load_user_config() -> UserConfig:
    data = _read_toml(CONFIG_FILE)
    md = os.environ.get("MODELS_DIR") or data.get("models_dir") or str(Path.home() / "models")
    src = {k: v.get("src", "") for k, v in (data.get("engines") or {}).items() if isinstance(v, dict)}
    return UserConfig(models_dir=Path(os.path.expanduser(md)), engine_src={k: v for k, v in src.items() if v},
                      exists=CONFIG_FILE.is_file())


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


def save_selected_gpu(gpu_id: str) -> None:
    text = GPUS_FILE.read_text()
    text, n = re.subn(r'(?m)^selected\s*=.*$', f'selected = "{gpu_id}"', text, count=1)
    if not n:
        text = f'selected = "{gpu_id}"\n' + text
    tmp = GPUS_FILE.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(GPUS_FILE)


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
class ModelSource:
    repo: str
    dest: str
    include: list[str]

    def wants(self, path: str) -> bool:
        return not path.startswith(".") and any(fnmatch.fnmatch(path, pat) for pat in self.include)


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

    def env(self, models_dir: Path) -> dict[str, str]:
        return {k: v.replace("{models}", str(models_dir)) for k, v in self.env_raw.items()}

    def dirs(self, models_dir: Path) -> list[Path]:
        if self.paths_raw:
            return [Path(p.replace("{models}", str(models_dir))) for p in self.paths_raw]
        return [models_dir / s.dest for s in self.sources]


@dataclass
class Preset:
    id: str
    engine: str
    name: str
    description: str = ""
    model: str = ""
    env: dict[str, str] = field(default_factory=dict)
    origin: str = "default"               # default | custom
    profile_dir: Path | None = None


@dataclass
class GpuProfile:
    engine: str
    dir: Path
    name: str
    vendor: str = ""
    archs: list[str] = field(default_factory=list)
    pci_ids: list[str] = field(default_factory=list)
    vram_gib: float = 0
    bandwidth_gbs: float = 0
    default_preset: str = ""
    presets: list[Preset] = field(default_factory=list)

    @property
    def custom_file(self) -> Path:
        return self.dir / "_custom.toml"

    def score(self, gpu: Gpu | None) -> int:
        if gpu is None:
            return 0
        if gpu.pci and gpu.pci.lower() in self.pci_ids:
            return 2
        if self.vendor == gpu.vendor and gpu.arch in self.archs:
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
    metrics: str = "none"
    health: str = "/health"
    default_port: int = 0
    default_src: str = ""
    scaffold: bool = False
    priority: int = 0
    github: str = ""
    prereleases: bool = False
    build_time: str = ""
    support: list[Support] = field(default_factory=list)
    deps: list[DepSpec] = field(default_factory=list)
    models: dict[str, ModelManifest] = field(default_factory=dict)
    profiles: list[GpuProfile] = field(default_factory=list)

    # ---- source / build location
    def src_dir(self, cfg: UserConfig) -> Path:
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
        best = max(self.profiles, key=lambda p: p.score(gpu), default=None)
        return best if best is not None and best.score(gpu) > 0 else None

    def deps_for(self, gpu: Gpu | None) -> list[DepSpec]:
        plat = platform_id()
        return [d for d in self.deps if d.applies(gpu, plat)]

    # ---- helpers
    def run(self, args: list[str], env: dict[str, str], timeout: float | None = 30,
            helper: Path | None = None) -> subprocess.CompletedProcess:
        return subprocess.run([str(helper or self.helper), *args], env=env, cwd=self.dir,
                              capture_output=True, text=True, timeout=timeout)


def _load_profiles(engine_id: str, d: Path, warnings: list[str]) -> list[GpuProfile]:
    profiles = []
    for pdir in sorted(p for p in (d / "gpu-profiles").glob("*") if p.is_dir()):
        try:
            base = _read_toml(pdir / "_default.toml")
            custom = _read_toml(pdir / "_custom.toml")
        except tomllib.TOMLDecodeError as exc:
            warnings.append(f"{engine_id}/gpu-profiles/{pdir.name}: {exc}")
            continue
        if not base and not custom:
            continue
        meta = {**base.get("profile", {}), **custom.get("profile", {})}
        presets: dict[str, Preset] = {}
        for origin, data in (("default", base), ("custom", custom)):
            for p in data.get("preset", []):
                if "id" not in p:
                    warnings.append(f"{engine_id}/{pdir.name}/_{origin}.toml: preset without id")
                    continue
                presets[p["id"]] = Preset(
                    id=p["id"], engine=engine_id, name=p.get("name", p["id"]),
                    description=str(p.get("description", "")).strip(), model=p.get("model", ""),
                    env={k: str(v) for k, v in p.get("env", {}).items()}, origin=origin, profile_dir=pdir)
        profiles.append(GpuProfile(
            engine=engine_id, dir=pdir, name=meta.get("name", pdir.name), vendor=meta.get("vendor", ""),
            archs=list(meta.get("archs", [])), pci_ids=[i.lower() for i in meta.get("pci_ids", [])],
            vram_gib=float(meta.get("vram_gib", 0)), bandwidth_gbs=float(meta.get("bandwidth_gbs", 0)),
            default_preset=meta.get("default_preset", next(iter(presets), "")), presets=list(presets.values())))
    return profiles


def _load_models(engine_id: str, d: Path, warnings: list[str]) -> dict[str, ModelManifest]:
    out = {}
    for f in sorted((d / "models").glob("*.toml")):
        try:
            data = tomllib.loads(f.read_text())
            m = data["model"]
            out[m["id"]] = ModelManifest(
                id=m["id"], engine=engine_id, name=m.get("name", m["id"]), file=f,
                description=str(m.get("description", "")).strip(), size_gib=float(m.get("size_gib", 0)),
                min_vram_gib=float(m.get("min_vram_gib", 0)), min_ram_gib=float(m.get("min_ram_gib", 0)),
                method=m.get("method", "hf"),
                sources=[ModelSource(s["repo"], s["dest"], list(s.get("include", ["*"]))) for s in data.get("source", [])],
                env_raw={k: str(v) for k, v in data.get("env", {}).items()},
                paths_raw=list(m.get("paths", [])))
        except (tomllib.TOMLDecodeError, KeyError) as exc:
            warnings.append(f"{engine_id}/models/{f.name}: {exc}")
    return out


def load_engines(warnings: list[str] | None = None) -> dict[str, Engine]:
    """Every engines/<id>/engine.toml. Broken modules are reported, not fatal."""
    warnings = warnings if warnings is not None else []
    engines: dict[str, Engine] = {}
    for d in sorted(p for p in ENGINES_DIR.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        f = d / "engine.toml"
        if not f.is_file():
            continue
        try:
            data = tomllib.loads(f.read_text())
            e, src = data["engine"], data.get("source", {})
            eid = e.get("id", d.name)
            deps_data = _read_toml(d / "deps.toml")
            eng = Engine(
                id=eid, name=e.get("name", eid), dir=d, summary=e.get("summary", ""), homepage=e.get("homepage", ""),
                helper=d / e.get("helper", "helpers/engine.sh"), deps_helper=d / e.get("deps_helper", "helpers/deps.sh"),
                metrics=e.get("metrics", "none"), health=e.get("health", "/health"),
                default_port=int(e.get("default_port", 0)), default_src=e.get("default_src", "{data}/engines/" + eid + "/src"),
                scaffold=bool(e.get("scaffold", False)), priority=int(e.get("priority", 0)),
                github=src.get("github", ""),
                prereleases=bool(src.get("prereleases", False)), build_time=src.get("build_time", ""),
                support=[Support(s.get("vendor", "*"), list(s.get("archs", ["*"])), s.get("status", UNSUPPORTED),
                                 str(s.get("notes", "")).strip()) for s in data.get("support", [])],
                deps=[DepSpec(x["id"], x.get("name", x["id"]), list(x.get("vendors", ["*"])), list(x.get("archs", ["*"])),
                              list(x.get("platforms", ["*"])), bool(x.get("sudo", True)), str(x.get("notes", "")).strip())
                      for x in deps_data.get("dep", [])],
                models=_load_models(eid, d, warnings), profiles=_load_profiles(eid, d, warnings))
            engines[eid] = eng
        except (tomllib.TOMLDecodeError, KeyError, ValueError) as exc:
            warnings.append(f"engines/{d.name}/engine.toml: {exc}")
    # runnable engines first, preferred (priority) first
    engines = dict(sorted(engines.items(), key=lambda kv: (kv[1].scaffold, -kv[1].priority, kv[0])))
    # preset ids must be unique across engines (--preset <id>)
    seen: dict[str, str] = {}
    for eng in engines.values():
        for prof in eng.profiles:
            for p in prof.presets:
                if p.id in seen and seen[p.id] != f"{eng.id}/{prof.dir.name}":
                    warnings.append(f"preset id '{p.id}' is used by {seen[p.id]} and {eng.id}/{prof.dir.name}")
                seen.setdefault(p.id, f"{eng.id}/{prof.dir.name}")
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
               "LOG_DIR": str(engine.log_dir), "PYTHONUNBUFFERED": "1"}
        if self.gpu:
            env.update(GPU_VENDOR=self.gpu.vendor, GPU_ARCH=self.gpu.arch, GPU_PCI=self.gpu.pci, GPU_NAME=self.gpu.name)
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
