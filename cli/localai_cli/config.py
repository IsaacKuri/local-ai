"""Load engines (cli/engines.toml) and card profiles (cli/profiles/*.toml),
and detect which Intel card is installed."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CLI_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CLI_DIR.parent
PROFILES_DIR = CLI_DIR / "profiles"
ENGINES_FILE = CLI_DIR / "engines.toml"


@dataclass
class Engine:
    key: str
    name: str
    script: Path
    metrics: str = "none"
    health: str = "/health"

    def paths(self, env: dict[str, str]) -> dict[str, str]:
        """Ask the engine script for its ports/paths under a preset's env."""
        out = subprocess.run([str(self.script), "paths"], env={**os.environ, **env},
                             capture_output=True, text=True, timeout=15)
        info: dict[str, str] = {}
        for line in out.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                info[k.strip()] = v.strip()
        return info


@dataclass
class Preset:
    id: str
    engine: str
    name: str
    description: str = ""
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class CardProfile:
    file: Path
    name: str
    pci_ids: list[str]
    arch: str = ""
    vram_gib: float = 0
    bandwidth_gbs: float = 0
    default_preset: str = ""
    presets: list[Preset] = field(default_factory=list)

    def preset(self, preset_id: str) -> Preset | None:
        return next((p for p in self.presets if p.id == preset_id), None)


def load_engines() -> dict[str, Engine]:
    data = tomllib.loads(ENGINES_FILE.read_text())
    engines = {}
    for key, e in data.get("engines", {}).items():
        engines[key] = Engine(key=key, name=e.get("name", key), script=REPO_ROOT / e["script"],
                              metrics=e.get("metrics", "none"), health=e.get("health", "/health"))
    return engines


def load_profiles(engines: dict[str, Engine]) -> tuple[list[CardProfile], list[str]]:
    """Return (profiles, warnings). Files starting with '_' are templates."""
    profiles, warnings = [], []
    for f in sorted(PROFILES_DIR.glob("*.toml")):
        if f.name.startswith("_"):
            continue
        try:
            data = tomllib.loads(f.read_text())
            card = data["card"]
            presets = []
            for p in data.get("preset", []):
                if p.get("engine") not in engines:
                    warnings.append(f"{f.name}: preset '{p.get('id')}' uses unknown engine '{p.get('engine')}'")
                    continue
                presets.append(Preset(id=p["id"], engine=p["engine"], name=p.get("name", p["id"]),
                                      description=p.get("description", "").strip(),
                                      env={k: str(v) for k, v in p.get("env", {}).items()}))
            profiles.append(CardProfile(
                file=f, name=card["name"], pci_ids=[i.lower() for i in card.get("pci_ids", [])],
                arch=card.get("arch", ""), vram_gib=float(card.get("vram_gib", 0)),
                bandwidth_gbs=float(card.get("bandwidth_gbs", 0)),
                default_preset=card.get("default_preset", presets[0].id if presets else ""),
                presets=presets))
        except Exception as exc:  # a broken profile must not take the UI down
            warnings.append(f"{f.name}: {exc}")
    return profiles, warnings


def is_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def detect_gpus() -> list[tuple[str, str]]:
    """Return [(pci_id like '0xe211', name)] for Intel GPUs, best effort.

    WSL has no PCI tree for the GPU, so ask Windows; on native Linux use lspci.
    """
    found: list[tuple[str, str]] = []
    if is_wsl() and shutil.which("powershell.exe"):
        try:
            out = subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command",
                 "Get-CimInstance Win32_VideoController | ForEach-Object { $_.PNPDeviceID + '|' + $_.Name }"],
                capture_output=True, text=True, timeout=20).stdout
            for line in out.splitlines():
                m = re.search(r"VEN_8086&DEV_([0-9A-F]{4})", line, re.I)
                if m:
                    found.append(("0x" + m.group(1).lower(), line.split("|", 1)[-1].strip()))
        except (OSError, subprocess.TimeoutExpired):
            pass
    if not found and shutil.which("lspci"):
        out = subprocess.run(["lspci", "-nn"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            m = re.search(r"\[8086:([0-9a-f]{4})\]", line)
            if m and re.search(r"VGA|Display|3D", line):
                found.append(("0x" + m.group(1), line.split(":", 2)[-1].strip()))
    return found


def match_profile(profiles: list[CardProfile], gpus: list[tuple[str, str]]) -> CardProfile | None:
    for pci, _ in gpus:
        for prof in profiles:
            if pci in prof.pci_ids:
                return prof
    return None
