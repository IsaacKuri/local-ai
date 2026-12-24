"""Model storage: what every model manifest and engine build occupies, plus files in the
models folder that no manifest claims (leftovers, other tools' downloads)."""
from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from . import activity, builds
from . import diskspace
from .diskspace import free_bytes
from . import models as mdl
from .config import Context, Engine, ModelManifest
human = mdl.fmt_size   # re-exported for the UI


@dataclass
class StorageItem:
    engine: str
    kind: str                 # "model" | "engine" | "other" (not claimed by any manifest)
    label: str
    path: Path
    size: int | None          # bytes, None = not present
    note: str = ""
    files: list[tuple[str, int]] = field(default_factory=list)
    link_target: Path | None = None
    present: bool = False     # model: all files there; other/engine: exists
    model: ModelManifest | None = None
    eng: Engine | None = None
    presets: list[str] = field(default_factory=list)   # preset ids that use this model

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.engine}:{self.model.id if self.model else self.path}"


@dataclass
class StorageReport:
    items: list[StorageItem]
    root: Path
    unique_model_bytes: int
    disks: dict[str, tuple[int, int, int]]   # mountpoint -> (total, used, free)
    other_bytes: int = 0
    wsl: diskspace.WslDisk | None = None     # WSL's disk file, when this is WSL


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


def _is_marker(p: Path) -> bool:
    return p.name.startswith(".ik-local-ai-") and p.name.endswith(".json")


def _unclaimed(md: Path, claimed: set[Path]) -> list[tuple[Path, int, list[tuple[str, int]]]]:
    """Files under the models folder that no manifest claims, grouped by the shallowest folder
    that holds no claimed file (or the file itself when it sits next to claimed files)."""
    if not md.is_dir():
        return []
    claimed_dirs = {md}
    for f in claimed:
        claimed_dirs.update(a for a in f.parents if md in a.parents or a == md)
    groups: dict[Path, list[tuple[str, int]]] = {}
    for root, dirs, names in os.walk(md):
        r = Path(root)
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for n in names:
            p = r / n
            if p in claimed or _is_marker(p) or n.startswith("."):
                continue
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            g = next((a for a in [*reversed(p.relative_to(md).parents)][1:] if (md / a) not in claimed_dirs), None)
            top = md / g if g is not None else p
            groups.setdefault(top, []).append((str(p.relative_to(top)) if top != p else p.name, sz))
    return [(top, sum(s for _, s in fs), sorted(fs, key=lambda x: -x[1])) for top, fs in groups.items()]


def collect(ctx: Context) -> StorageReport:
    md = ctx.cfg.models_dir
    items: list[StorageItem] = []
    seen: set[Path] = set()
    claimed: set[Path] = set()
    unique = 0
    # files of downloaded models: a model that isn't downloaded only "owns" the rest
    held = {f.resolve() for e in ctx.engines.values() for m in e.models.values()
            if mdl.status(m, md).present for f in mdl._local_files(m, md)}
    for eng in ctx.engines.values():
        users: dict[str, list[str]] = {}
        for prof in eng.profiles:
            for p in prof.presets:
                if p.model and p.id not in users.setdefault(p.model, []):
                    users[p.model].append(p.id)
        for m in eng.models.values():
            st = mdl.status(m, md)
            files = mdl._local_files(m, md)
            rel = []
            for f in files:
                try:
                    sz = f.stat().st_size
                except OSError:
                    continue
                claimed.add(f)
                with contextlib.suppress(ValueError):      # through a link: the real file is in use too
                    claimed.add(md / f.resolve().relative_to(md.resolve()))
                rel.append((str(f.relative_to(md)) if md in f.parents else str(f), sz))
                rp = f.resolve()
                if rp not in seen:
                    seen.add(rp)
                    unique += sz
            d0 = m.dirs(md)[0]
            own = st.size
            if not st.present:
                own = 0
                for f in files:
                    try:
                        own += f.stat().st_size if f.resolve() not in held else 0
                    except OSError:
                        pass
            items.append(StorageItem(engine=eng.id, kind="model", label=m.name, path=d0,
                                     size=own or None, note=st.note,
                                     files=sorted(f for f in rel if f[1] >= 1 << 20),
                                     link_target=d0.resolve() if d0.is_symlink() else None,
                                     present=st.present, model=m, eng=eng, presets=users.get(m.id, [])))
        if not eng.scaffold:
            src = eng.src_dir(ctx.cfg)
            kept = builds.previous(eng) if eng.isolated else None
            size = dir_size(src)
            if kept and size is not None:
                size += dir_size(kept) or 0
            items.append(StorageItem(engine=eng.id, kind="engine", label=f"{eng.name} source + build",
                                     path=src, size=size,
                                     note="not installed" if not src.exists() else
                                     f"includes the previous build ({kept.name})" if kept else "",
                                     present=src.exists(), eng=eng))
    other = 0
    for top, size, files in _unclaimed(md, claimed):
        other += size
        items.append(StorageItem(engine="—", kind="other", label=top.name, path=top, size=size,
                                 note="not used by any model manifest", present=True,
                                 files=[f for f in files if f[1] >= 1 << 20][:200] or files[:20]))
    disks = {}
    for p in [md] + [i.link_target for i in items if i.link_target]:
        m = mount_of(p if p.exists() else p.parent)
        if m not in disks:
            u = shutil.disk_usage(m)
            disks[m] = (u.total, u.used, free_bytes(Path(m)))
    return StorageReport(items=items, root=md, unique_model_bytes=unique, disks=disks, other_bytes=other,
                         wsl=diskspace.wsl_disk())


def delete_other(ctx: Context, path: Path, source: str = "ui") -> None:
    """Delete a file or folder in the models folder that no manifest claims (logged)."""
    size = dir_size(path) if path.is_dir() else (path.stat().st_size if path.exists() else 0)
    try:
        _delete_other(ctx, path)
    except Exception as exc:
        activity.record("delete", f"{path.name} (unused files)", path=path, result="failed", detail=str(exc), source=source)
        raise
    activity.record("delete", f"{path.name} (unused files)", size=size, path=path, source=source)


def _delete_other(ctx: Context, path: Path) -> None:
    md = ctx.cfg.models_dir.resolve()
    rp = path.resolve() if not path.is_symlink() else path.parent.resolve() / path.name
    if md not in rp.parents:
        raise PermissionError(f"refusing to delete outside the models folder: {rp}")
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
    parent = path.parent                       # tidy folders this left empty, up to the models folder
    while parent.resolve() != md and parent.is_dir() and not any(parent.iterdir()):
        parent.rmdir()
        parent = parent.parent
