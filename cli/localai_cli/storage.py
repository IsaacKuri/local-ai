"""Model storage: what every model manifest and engine build occupies."""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from . import models as mdl
from .config import Context
from .models import fmt_size as human  # noqa: F401  (re-exported for the UI)


@dataclass
class StorageItem:
    engine: str
    kind: str                 # "model" | "engine"
    label: str
    path: Path
    size: int | None          # bytes, None = not present
    note: str = ""
    files: list[tuple[str, int]] = field(default_factory=list)
    link_target: Path | None = None


@dataclass
class StorageReport:
    items: list[StorageItem]
    root: Path
    unique_model_bytes: int
    disks: dict[str, tuple[int, int, int]]   # mountpoint -> (total, used, free)


def dir_size(p: Path) -> int | None:
    if not p.exists():
        return None
    try:
        out = subprocess.run(["du", "-sbL", str(p)], capture_output=True, text=True, timeout=120).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def mount_of(p: Path) -> str:
    p = p.resolve() if p.exists() else p
    while not os.path.ismount(p) and p != p.parent:
        p = p.parent
    return str(p)


def collect(ctx: Context) -> StorageReport:
    md = ctx.cfg.models_dir
    items: list[StorageItem] = []
    seen: set[Path] = set()
    unique = 0
    for eng in ctx.engines.values():
        for m in eng.models.values():
            st = mdl.status(m, md)
            files = mdl._local_files(m, md)
            rel = []
            for f in files:
                try:
                    sz = f.stat().st_size
                except OSError:
                    continue
                rel.append((str(f.relative_to(md)) if md in f.parents else str(f), sz))
                rp = f.resolve()
                if rp not in seen:
                    seen.add(rp)
                    unique += sz
            d0 = m.dirs(md)[0]
            items.append(StorageItem(engine=eng.id, kind="model", label=m.name, path=d0,
                                     size=st.size if files else None, note=st.note,
                                     files=sorted(f for f in rel if f[1] >= 1 << 20),
                                     link_target=d0.resolve() if d0.is_symlink() else None))
        if not eng.scaffold:
            src = eng.src_dir(ctx.cfg)
            items.append(StorageItem(engine=eng.id, kind="engine", label=f"{eng.name} source + build",
                                     path=src, size=dir_size(src), note="" if src.exists() else "not installed"))
    disks = {}
    for p in [md] + [i.link_target for i in items if i.link_target]:
        m = mount_of(p if p.exists() else p.parent)
        if m not in disks:
            u = shutil.disk_usage(m)
            disks[m] = (u.total, u.used, u.free)
    return StorageReport(items=items, root=md, unique_model_bytes=unique, disks=disks)
