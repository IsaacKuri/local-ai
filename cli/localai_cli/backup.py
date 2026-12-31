"""Export and import your settings as one zip, so nothing is lost when you reinstall, uninstall or
move to another machine or OS installation.

What goes in (paths inside the zip):
  config/...             ~/.config/ik-local-ai: config.toml, gpus.toml, settings.json, and
                         models/ profiles/ cards/ (models and presets you added with the setup)
  legacy-custom/<engine>/<card>/_custom.toml   presets from the older in-repo location
  data/activity.log      what was installed, downloaded and deleted
  data/bench/...         benchmark results
  ik-local-ai-export.json   what this is: version, date, machine, file list

Model weights and engine builds are not included (download/install them again; the activity log
and the added model manifests say exactly what you had).

Import first saves the current settings to <data>/backups/, then restores. config.toml
(models folder, engine source folders) and gpus.toml (this machine's GPUs) are machine-specific:
they are restored only with `paths=True` (same machine, or a fresh install with the same layout).
"""
from __future__ import annotations

import contextlib
import json
import platform
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__, activity
from .config import CONFIG_DIR, DATA_DIR, ENGINES_DIR, USER_PROFILES_DIR, write_atomic
from .platforms import HOST

MANIFEST = "ik-local-ai-export.json"
MACHINE_FILES = {"config/config.toml", "config/gpus.toml"}
MAX_FILE = 64 << 20                     # refuse anything bigger inside an import (settings are small)


@dataclass
class ImportResult:
    restored: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    merged_presets: list[str] = field(default_factory=list)
    backup: Path | None = None
    info: dict = field(default_factory=dict)


def _files() -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    if CONFIG_DIR.is_dir():
        for p in sorted(CONFIG_DIR.rglob("*")):
            if p.is_file() and not p.name.endswith((".tmp", ".lock")) and p.name != "provider-keys.json":   # secrets stay
                out.append((p, "config/" + p.relative_to(CONFIG_DIR).as_posix()))
    for p in sorted(ENGINES_DIR.glob("*/gpu-profiles/*/_custom.toml")):
        eng, card = p.parts[-4], p.parts[-2]
        out.append((p, f"legacy-custom/{eng}/{card}/_custom.toml"))
    log = activity.LOG
    if log.is_file():
        out.append((log, "data/activity.log"))
    bench = DATA_DIR / "bench"
    if bench.is_dir():
        for p in sorted(bench.rglob("*")):
            if p.is_file() and p.stat().st_size <= MAX_FILE:
                out.append((p, "data/bench/" + p.relative_to(bench).as_posix()))
    return out


def default_name() -> str:
    return f"ik-local-ai-settings-{time.strftime('%Y%m%d-%H%M%S')}.zip"


def export(dest: Path, source: str = "ui") -> tuple[Path, int]:
    """Write the zip; returns its path and the number of files."""
    dest = Path(dest).expanduser()
    if dest.is_dir():
        dest = dest / default_name()
    dest.parent.mkdir(parents=True, exist_ok=True)
    files = _files()
    info = {"format": 1, "cli_version": __version__, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "machine": platform.node(), "platform": platform.platform(), "files": [a for _, a in files]}
    tmp = dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(MANIFEST, json.dumps(info, indent=1))
        for p, arc in files:
            z.write(p, arc)
    HOST.replace(tmp, dest)
    activity.record("export", dest.name, size=dest.stat().st_size, path=dest, source=source,
                    detail=f"{len(files)} files")
    return dest, len(files)


@contextlib.contextmanager
def _opened(src: Path):
    """The zip, with a damaged one as a ValueError."""
    try:
        with zipfile.ZipFile(Path(src).expanduser()) as z:
            yield z
    except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
        raise ValueError(f"{src} is damaged or not a zip file: {exc}") from None


def inspect(src: Path) -> dict:
    """The export's manifest (raises ValueError when it isn't one of ours)."""
    with _opened(src) as z:
        if MANIFEST not in z.namelist():
            raise ValueError(f"{src} is not an ik-local-ai settings export (no {MANIFEST})")
        info = json.loads(z.read(MANIFEST))
    if info.get("format") != 1:
        raise ValueError(f"unknown export format {info.get('format')}")
    return info


def _safe(name: str) -> bool:
    p = Path(name)
    return p.name != "provider-keys.json" and not p.is_absolute() and ".." not in p.parts and name.split("/")[0] in ("config", "legacy-custom", "data")


def _target(name: str) -> Path | None:
    if name.startswith("config/"):
        return CONFIG_DIR / name.removeprefix("config/")
    if name.startswith("data/bench/"):
        return DATA_DIR / "bench" / name.removeprefix("data/bench/")
    return None


def import_(src: Path, paths: bool = False, source: str = "ui") -> ImportResult:
    """Restore an export. Saves the current settings first; returns what was done."""
    src = Path(src).expanduser()
    res = ImportResult(info=inspect(src))
    res.backup, _ = export(DATA_DIR / "backups" / f"before-import-{time.strftime('%Y%m%d-%H%M%S')}.zip", source=source)
    with _opened(src) as z:
        if bad := z.testzip():            # reads everything first: a damaged export changes nothing
            raise ValueError(f"{src} is damaged: {bad}")
        for zi in z.infolist():
            name = zi.filename
            if zi.is_dir() or name == MANIFEST:
                continue
            if not _safe(name) or zi.file_size > MAX_FILE:
                res.skipped.append(f"{name} (not allowed)")
                continue
            if name in MACHINE_FILES and not paths:
                res.skipped.append(f"{name} (machine-specific; restore with paths)")
                continue
            if name == "data/activity.log":           # merged: both histories, in time order
                cur = activity.LOG.read_text(errors="replace").splitlines() if activity.LOG.exists() else []
                old = z.read(name).decode(errors="replace").splitlines()
                activity.LOG.parent.mkdir(parents=True, exist_ok=True)
                activity.LOG.write_text("\n".join(sorted(set(cur) | set(old))) + "\n")
                res.restored.append(name)
                continue
            if name.startswith("legacy-custom/"):
                _, eng, card, _ = name.split("/", 3)
                res.merged_presets += _merge_presets(z.read(name).decode(), USER_PROFILES_DIR / eng / f"{card}.toml")
                continue
            dest = _target(name)
            if dest is None:
                res.skipped.append(name)
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".tmp")
            raw = z.read(name)
            if name == "config/settings.json":        # a file from elsewhere can't open this computer to the network
                raw = _keep_network(raw)
                res.skipped.append("network access and key settings (kept as they are here)")
            tmp.write_bytes(raw)
            HOST.replace(tmp, dest)
            res.restored.append(name)
    activity.record("import", src.name, path=src, source=source,
                    detail=f"{len(res.restored)} files restored, {len(res.merged_presets)} older presets merged, "
                           f"backup {res.backup.name}")
    return res


def _keep_network(raw: bytes) -> bytes:
    keys = ("lan_enabled", "lan_port", "lan_allow", "require_key_local")
    try:
        new = json.loads(raw)
        new = {k: v for k, v in new.items() if k not in keys}
    except (ValueError, AttributeError):
        new = {}
    try:
        cur = json.loads(HOST.read_text(CONFIG_DIR / "settings.json"))
    except (OSError, ValueError):
        cur = {}
    return json.dumps({**new, **{k: cur[k] for k in keys if k in cur}}, indent=1).encode()


def _merge_presets(text: str, dest: Path) -> list[str]:
    """Older _custom.toml presets go to profiles/<engine>/<card>.toml (ids already there win)."""
    import re
    import tomllib
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return []
    have = set()
    if dest.exists():
        try:
            have = {p.get("id") for p in tomllib.loads(dest.read_text()).get("preset", [])}
        except tomllib.TOMLDecodeError:
            pass
    from .modelsetup import _blocks
    new = [b for b in _blocks(text) if (m := re.search(r'(?m)^id\s*=\s*"([^"]+)"', b)) and m.group(1) not in have]
    if not new:
        return []
    head = dest.read_text().rstrip("\n") + "\n\n" if dest.exists() else "# Your presets (moved from _custom.toml by settings import).\n\n"
    write_atomic(dest, head + "".join(new))
    return [re.search(r'(?m)^id\s*=\s*"([^"]+)"', b).group(1) for b in new]
