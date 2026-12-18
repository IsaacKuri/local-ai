"""Engine model catalogs: the models an engine build itself says it can run.

Engines that only run particular checkpoints (engine.toml `[setup] models = "catalog"`) ship a list
of them, `engines/<id>/catalog.json`, written by the engine helper's `catalog` command from the
build's own model list. After every install or update the CLI runs `catalog` again against the new
build and keeps the result in the data folder, so the list always matches the build you run;
the shipped file is the fallback (no build installed yet, or the command failed). Maintainers
refresh the shipped files with `tools/update-catalogs.sh` before a release.

The format is documented in engines/README.md ("Model catalog").
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import DATA_DIR, Context, Engine


@dataclass
class Catalog:
    engine: str
    models: list[dict] = field(default_factory=list)
    engine_version: str = ""
    generated: str = ""
    generated_on: str = ""
    source: str = ""
    path: Path | None = None
    live: bool = False                    # from the installed build (else the shipped list)


def live_file(eng: Engine) -> Path:
    return DATA_DIR / "engines" / eng.id / "catalog.json"


def shipped_file(eng: Engine) -> Path | None:
    return eng.dir / eng.catalog_file if eng.catalog_file else None


def _parse(eng: Engine, data: dict, path: Path | None, live: bool) -> Catalog:
    return Catalog(engine=eng.id, models=[m for m in data.get("models", []) if isinstance(m, dict) and m.get("id")],
                   engine_version=str(data.get("engine_version", "")), generated=str(data.get("generated", "")),
                   generated_on=str(data.get("generated_on", "")), source=str(data.get("source", "")),
                   path=path, live=live)


def load(eng: Engine) -> Catalog | None:
    """The installed build's catalog, else the shipped one, else None."""
    for path, live in ((live_file(eng), True), (shipped_file(eng), False)):
        if path and path.is_file():
            try:
                return _parse(eng, json.loads(path.read_text()), path, live)
            except (ValueError, OSError):
                continue
    return None


def refresh(ctx: Context, eng: Engine, log=print, timeout: float = 180) -> str | None:
    """Run the helper's `catalog` command against the installed build; keep the result.
    Returns an error, or None. Engines without a catalog return None at once."""
    if eng.setup_models != "catalog":
        return None
    try:
        r = eng.run(["catalog"], ctx.env_for(eng), timeout=timeout)
    except Exception as exc:              # helper missing, timeout
        return f"{eng.name} catalog: {exc}"
    if r.returncode:
        return f"{eng.name} catalog exited with {r.returncode}: {(r.stderr or r.stdout).strip()[-300:]}"
    try:
        data = json.loads(r.stdout)
    except ValueError as exc:
        return f"{eng.name} catalog printed no JSON: {exc}"
    data.setdefault("generated", time.strftime("%Y-%m-%d"))
    out = live_file(eng)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.replace(out)
    log(f"{eng.name}: catalog of {len(data.get('models', []))} models from {data.get('engine_version', '?')} → {out}")
    return None
