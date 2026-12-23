"""Model manifests: status, download, verify and delete.

method = "hf":     files come from Hugging Face repos listed in [[source]];
                   downloads resume (HTTP Range) and are checked by size, and by
                   the LFS sha256 on verify.
method = "helper": the engine helper does it (engine.sh download / models verify),
                   for models that need post-processing (llama.cpp engram swap).
"""
from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import activity
from .diskspace import free_bytes
from .config import Context, Engine, ModelManifest
from .jobs import Job

HF = "https://huggingface.co"
MARKER = ".ik-local-ai-{id}.json"      # written after a successful download/verify


@dataclass
class ModelStatus:
    present: bool              # files are there (complete per marker or per quick check)
    verified: bool             # marker from a successful download/verify
    size: int                  # bytes on disk for this manifest's files
    note: str = ""


def _marker(m: ModelManifest, models_dir: Path) -> Path:
    return m.dirs(models_dir)[0] / MARKER.format(id=m.id)


def _local_files(m: ModelManifest, models_dir: Path) -> list[Path]:
    """Files on disk that belong to this manifest."""
    if m.method == "helper":
        out = []
        for d in m.dirs(models_dir):
            if d.is_dir():
                out += [p for p in d.rglob("*") if p.is_file()]
        return out
    out = []
    for s in m.sources:
        d = models_dir / s.dest
        if d.is_dir():
            for p in d.rglob("*"):
                rel = p.relative_to(d).as_posix()
                if p.is_file() and s.wants(rel):
                    out.append(p)
    return out


def status(m: ModelManifest, models_dir: Path) -> ModelStatus:
    files = _local_files(m, models_dir)
    size = sum(f.stat().st_size for f in files if f.exists())
    expected = m.size_gib * 2**30 if m.method == "hf" else 0
    if expected and size < 0.5 * expected:   # marker or not: these aren't the model's files (wrong branch)
        return ModelStatus(False, False, size, "not downloaded" if not size else
                           f"incomplete: {fmt_size(size)} of ~{m.size_gib:.1f} GiB")
    if _marker(m, models_dir).is_file():
        return ModelStatus(True, True, size, "downloaded and checked")
    if m.method == "helper":   # the first folder holds the model itself; the others may be shared
        d0 = m.dirs(models_dir)[0]
        ok = d0.is_dir() and any(p.is_file() for p in d0.rglob("*"))
        return ModelStatus(ok, False, size, "present (not verified here)" if ok
                           else ("not downloaded" if not size else "only shared files (e.g. the vision projector)"))
    # quick check without network: every literal include exists, "*" dirs are non-empty
    for s in m.sources:
        d = models_dir / s.dest
        for pat in s.include:
            if any(c in pat for c in "*?["):
                if not d.is_dir() or not any(s.wants(p.relative_to(d).as_posix()) for p in d.rglob("*") if p.is_file()):
                    return ModelStatus(False, False, size, "not downloaded" if not size else "incomplete")
            elif not (d / pat).is_file():
                return ModelStatus(False, False, size, "not downloaded" if not size else f"missing {pat}")
    return ModelStatus(True, False, size, "present (verify to confirm)")


def _tree(repo: str, revision: str = "main") -> list[dict]:
    rev = urllib.parse.quote(revision or "main", safe="")
    with urllib.request.urlopen(f"{HF}/api/models/{repo}/tree/{rev}?recursive=1", timeout=60) as r:
        return [f for f in json.load(r) if f.get("type") == "file"]


def _remote_files(m: ModelManifest) -> list[tuple[str, str, str, int, str | None, str]]:
    """[(repo, dest, path, size, sha256, revision)] for every file the manifest wants."""
    out = []
    for s in m.sources:
        for f in _tree(s.repo, s.ref):
            if s.wants(f["path"]):
                out.append((s.repo, s.dest, f["path"], int(f.get("size", 0)), (f.get("lfs") or {}).get("oid"), s.ref))
    return out


def _fetch(job: Job, url: str, dest: Path, size: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = dest.stat().st_size if dest.exists() else 0
    if size and have == size:
        job.done_bytes += size
        return
    if have > size > 0:            # bigger than expected: start over
        dest.unlink()
        have = 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:   # server ignored the range
            have = 0
        job.done_bytes += have
        with open(dest, "ab" if have else "wb") as fh:
            while chunk := r.read(1 << 20):
                if job.cancel.is_set():
                    raise InterruptedError("cancelled")
                fh.write(chunk)
                job.done_bytes += len(chunk)
    if size and dest.stat().st_size != size:
        raise IOError(f"{dest.name}: size {dest.stat().st_size} != expected {size}")


def _sha256(p: Path, job: Job) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        while chunk := fh.read(1 << 24):
            if job.cancel.is_set():
                raise InterruptedError("cancelled")
            h.update(chunk)
            job.done_bytes += len(chunk)
    return h.hexdigest()


def download(ctx: Context, eng: Engine, m: ModelManifest, job: Job) -> str | None:
    md = ctx.cfg.models_dir
    if m.method == "helper":
        rc = job.run_cmd([str(eng.helper), "download"], ctx.env_for(eng, _preset_like(m)), cwd=eng.dir)
        if rc:
            return f"engine helper download exited with {rc}"
        _write_marker(m, md)
        return None
    files = _remote_files(m)
    need = sum(f[3] for f in files)
    if m.size_gib and need < 0.5 * m.size_gib * 2**30:
        where = ", ".join(f"hf.co/{s.repo}@{s.ref}" for s in m.sources)
        return (f"{where} holds {fmt_size(need)} of the ~{m.size_gib:.1f} GiB this model needs: not the model's "
                f"weights (wrong branch?). Nothing downloaded. Repair: Model setup → set it up again, or "
                f"ik-local-ai-cli model check {eng.id} {m.id} --fix")
    free = free_bytes(md)
    have = sum((md / d / p).stat().st_size for _, d, p, _, _, _ in files if (md / d / p).exists())
    if need - have > free:
        return f"not enough disk space: need {(need - have) / 2**30:.1f} GiB more, {free / 2**30:.1f} GiB free on {md}"
    job.total_bytes = need
    for repo, dest, path, size, _, rev in files:
        job.log(f"{repo}/{path}{'@' + rev if rev != 'main' else ''}  ({size / 2**30:.2f} GiB)")
        _fetch(job, f"{HF}/{repo}/resolve/{urllib.parse.quote(rev, safe='')}/{path}", md / dest / path, size)
    if eng.setup_prepare and job.run_cmd([str(eng.helper), "prepare"], ctx.env_for(eng, _preset_like(m)), cwd=eng.dir):
        return f"downloaded, but {eng.name} can't use it yet: preparing the files failed (see the log)"
    _write_marker(m, md)
    job.log(f"Done: {len(files)} files in {', '.join(sorted({str(md / d) for _, d, _, _, _, _ in files}))}")
    return None


def verify(ctx: Context, eng: Engine, m: ModelManifest, job: Job) -> str | None:
    md = ctx.cfg.models_dir
    if m.method == "helper":
        rc = job.run_cmd([str(eng.helper), "models", "verify"], ctx.env_for(eng, _preset_like(m)), cwd=eng.dir)
        if rc:
            return "verification failed (see log)"
        _write_marker(m, md)
        return None
    files = _remote_files(m)
    job.total_bytes = sum(f[3] for f in files)
    bad = 0
    for repo, dest, path, size, sha, _ in files:
        p = md / dest / path
        if not p.exists():
            job.log(f"MISSING        {repo}/{path}"); bad += 1; job.done_bytes += size; continue
        st = "OK" if p.stat().st_size == size else "SIZE-MISMATCH"
        if st == "OK" and sha:
            st = "OK+sha256" if _sha256(p, job) == sha else "SHA-MISMATCH"
        else:
            job.done_bytes += size
        bad += not st.startswith("OK")
        job.log(f"{st:14s} {p.stat().st_size / 2**30:7.2f} GiB  {dest}/{path}")
    if bad:
        _marker(m, md).unlink(missing_ok=True)
        return f"{bad} problem(s)"
    _write_marker(m, md)
    return None


def delete(ctx: Context, eng: Engine, m: ModelManifest, source: str = "ui") -> list[Path]:
    """Delete this manifest's files, keeping files another downloaded manifest still uses.
    Records the result in the activity log (also when it fails part-way)."""
    try:
        removed, freed, kept = _delete(ctx, m)
    except Exception as exc:
        activity.record("delete", m.name, engine=eng.id, path=m.dirs(ctx.cfg.models_dir)[0], result="failed",
                        detail=str(exc), source=source)
        raise
    activity.record("delete", m.name, engine=eng.id, size=freed, path=m.dirs(ctx.cfg.models_dir)[0], source=source,
                    detail=f"{len(removed)} file{'s' if len(removed) != 1 else ''}"
                    + (f", kept {kept} shared with another model" if kept else ""))
    return removed


def own_size(ctx: Context, m: ModelManifest) -> int:
    """Bytes on disk that belong to this model only (not to another model that is present)."""
    shared: set[Path] = set()
    for e in ctx.engines.values():
        for o in e.models.values():
            if o is not m and status(o, ctx.cfg.models_dir).present:
                shared.update(p.resolve() for p in _local_files(o, ctx.cfg.models_dir))
    return sum(p.stat().st_size for p in _local_files(m, ctx.cfg.models_dir)
               if p.exists() and p.resolve() not in shared)


def _delete(ctx: Context, m: ModelManifest) -> tuple[list[Path], int, int]:
    md = ctx.cfg.models_dir.resolve()
    keep: set[Path] = set()
    for other_eng in ctx.engines.values():
        for o in other_eng.models.values():
            if o.id != m.id and status(o, ctx.cfg.models_dir).present:
                keep.update(p.resolve() for p in _local_files(o, ctx.cfg.models_dir))
    removed, freed, kept = [], 0, 0
    for p in _local_files(m, ctx.cfg.models_dir):
        rp = p.resolve()
        if md not in rp.parents:
            raise PermissionError(f"refusing to delete outside the models folder: {rp}")
        if rp not in keep:
            freed += p.stat().st_size
            p.unlink()
            removed.append(p)
        else:
            kept += 1
    _marker(m, ctx.cfg.models_dir).unlink(missing_ok=True)
    for d in m.dirs(ctx.cfg.models_dir):          # remove now-empty folders, deepest first
        if d.is_dir():
            for sub in sorted((x for x in d.rglob("*") if x.is_dir()), key=lambda x: -len(x.parts)):
                if not any(sub.iterdir()):
                    sub.rmdir()
            if not any(d.iterdir()):
                d.rmdir()
    return removed, freed, kept


def _write_marker(m: ModelManifest, md: Path) -> None:
    mk = _marker(m, md)
    mk.parent.mkdir(parents=True, exist_ok=True)
    mk.write_text(json.dumps({"manifest": m.id, "engine": m.engine}) + "\n")


def _preset_like(m: ModelManifest):
    """A minimal preset so Context.env_for applies the model's env."""
    from .config import Preset
    return Preset(id=f"model:{m.id}", engine=m.engine, name=m.name, model=m.id)


def fmt_size(n: float | None) -> str:
    if n is None:
        return "—"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return str(n)
