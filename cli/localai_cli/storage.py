"""Model storage: where each engine keeps its models and how much they use."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .config import Engine


@dataclass
class StorageItem:
    engine: str
    kind: str            # "model" | "engine"
    path: Path
    size: int | None     # bytes, None = not present
    link_target: Path | None = None
    files: list[tuple[str, int]] = field(default_factory=list)


@dataclass
class StorageReport:
    items: list[StorageItem]
    roots: list[Path]
    disks: dict[str, tuple[int, int, int]]   # mountpoint -> (total, used, free)


def dir_size(p: Path) -> int | None:
    if not p.exists():
        return None
    try:
        out = subprocess.run(["du", "-sbL", str(p)], capture_output=True, text=True, timeout=120).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def big_files(p: Path, min_bytes: int = 1 << 20) -> list[tuple[str, int]]:
    files = []
    if p.is_dir():
        for root, _, names in os.walk(p, followlinks=True):
            for n in names:
                fp = Path(root) / n
                try:
                    sz = fp.stat().st_size
                except OSError:
                    continue
                if sz >= min_bytes:
                    files.append((str(fp.relative_to(p)), sz))
    return sorted(files)


def mount_of(p: Path) -> str:
    p = p.resolve() if p.exists() else p
    while not os.path.ismount(p) and p != p.parent:
        p = p.parent
    return str(p)


def collect(engines: dict[str, Engine], paths_for) -> StorageReport:
    """paths_for(engine) -> dict from the engine script's `paths` command."""
    items: list[StorageItem] = []
    model_dirs: list[Path] = []
    for key, eng in engines.items():
        info = paths_for(eng)
        for d in filter(None, info.get("MODEL_DIRS", "").split(":")):
            p = Path(d)
            model_dirs.append(p)
            items.append(StorageItem(engine=key, kind="model", path=p, size=dir_size(p),
                                     link_target=p.resolve() if p.is_symlink() else None,
                                     files=big_files(p)))
        if info.get("ENGINE_DIR"):
            p = Path(info["ENGINE_DIR"])
            items.append(StorageItem(engine=key, kind="engine", path=p, size=dir_size(p)))
    # Root folder(s): the common parent of the model dirs (normally ~/models)
    roots = sorted({d.parent for d in model_dirs})
    disks = {}
    for p in roots + [i.link_target for i in items if i.link_target]:
        m = mount_of(p)
        if m not in disks:
            u = shutil.disk_usage(m)
            disks[m] = (u.total, u.used, u.free)
    return StorageReport(items=items, roots=roots, disks=disks)


def human(n: float | None) -> str:
    if n is None:
        return "—"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return str(n)
