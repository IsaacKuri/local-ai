"""Source patches an engine declares in engine.toml (`[[patch]]`), for one platform, GPU maker or architecture.

The core only picks them: it detects the platform (WSL2 or native Linux) and the GPU, drops the ones the user
turned off, and passes the rest to the helper in IK_PATCHES. The helper applies them with `apply_patches`
(helper.py; lib/common.sh for shell helpers), which records them in the build folder (`.ik-patches`), so every build knows what it contains.
A selected patch that can't be applied fails the build; it is never skipped silently.

`python -m localai_cli.patches ENGINE` prints IK_PATCHES for a helper that runs without the CLI.
"""
from __future__ import annotations

import sys
from pathlib import Path

from .config import Context, Engine, PatchSpec
from .platforms import HOST

RECORD = ".ik-patches"      # in the build folder: one applied patch id per line


def available(ctx: Context, eng: Engine) -> list[PatchSpec]:
    """The patches meant for this platform and GPU."""
    return [p for p in eng.patches if p.applies(ctx.gpu, HOST.id)]


def _today(eng: Engine, ids: set[str]) -> set[str]:
    """`ids` with the patches that replaced older ones, so builds and choices from before keep counting."""
    return ids | {p.id for p in eng.patches if ids & set(p.replaces)}


def turned_off(eng: Engine) -> set[str]:
    from .idle import Settings
    return _today(eng, set(Settings.load().patches_off.get(eng.id, []))) & {p.id for p in eng.patches}


def set_off(eng: Engine, ids: set[str]) -> None:
    from .idle import Settings
    s = Settings.load()
    s.patches_off = {**s.patches_off, eng.id: sorted(ids)}
    if not ids:
        del s.patches_off[eng.id]
    s.save()


def wanted(ctx: Context, eng: Engine) -> list[PatchSpec]:
    off = turned_off(eng)
    return [p for p in available(ctx, eng) if p.id not in off]


def applied(src: Path) -> set[str]:
    try:
        return set((src / RECORD).read_text().split())
    except OSError:
        return set()


def missing(ctx: Context, eng: Engine) -> list[PatchSpec]:
    """Wanted, but not in the active build."""
    have = _today(eng, applied(eng.src_dir(ctx.cfg)))
    return [p for p in wanted(ctx, eng) if p.id not in have]


def env(ctx: Context, eng: Engine) -> dict[str, str]:
    """One line per patch: its id and its files (absolute, newest first), separated by tabs."""
    return {"IK_PATCHES": "\n".join("\t".join([p.id, *(str(eng.dir / f) for f in p.files)]) for p in wanted(ctx, eng))}


def blocker(ctx: Context, eng: Engine, model_id: str, src=None) -> str | None:
    """Why the active build (or the one in `src`) can't run this model here: it lacks a patch the model needs."""
    m = eng.models.get(model_id)
    if not m or not m.needs_patches:
        return None
    have = _today(eng, applied(src or eng.src_dir(ctx.cfg)))
    gone = [p for p in available(ctx, eng) if p.id in m.needs_patches and p.id not in have]
    if not gone:
        return None
    names = ", ".join(f"'{p.name}'" for p in gone)
    return (f"{m.name} needs the build optimization {names}, and the installed {eng.name} was built without it. "
            f"Rebuild {eng.name} with it on (Engine settings → {eng.name} → Versions, or "
            f"`ik-local-ai-cli engine install {eng.id} --with {gone[0].id}`)")


if __name__ == "__main__":
    _ctx = Context()
    if sys.argv[1] in _ctx.engines:
        print(env(_ctx, _ctx.engines[sys.argv[1]])["IK_PATCHES"])
