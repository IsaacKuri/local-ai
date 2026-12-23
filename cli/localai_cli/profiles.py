"""Model profiles: customize a curated one, edit it as text, copy it, or go back to the curated version.

A profile is a preset (config.Preset). Yours live in ~/.config/ik-local-ai/profiles/<engine>/<card>.toml; one with
the id of a curated profile replaces it (Preset.base is then the curated one, and the UI calls it "customized").
The curated files are never written.
"""
from __future__ import annotations

import dataclasses
import re
import time
import tomllib
from pathlib import Path

from . import activity
from . import modelsetup as ms
from .config import Context, Engine, GpuProfile, Preset, SetupParam, slug

NAME = "@name"                       # the profile's name among the setting fields (not an env var)
MEASURED = ("vram_gib", "decode_tps", "prefill_tps")


class ProfileError(ValueError):
    pass


def _find(ctx: Context, pid: str) -> tuple[Engine, GpuProfile, Preset]:
    found = ctx.find_preset(pid)
    if not found:
        raise ProfileError(f"unknown profile '{pid}'")
    return found


# --------------------------------------------------------------- as fields --
def fields(ctx: Context, eng: Engine, p: Preset) -> tuple[list[SetupParam], dict[str, str]]:
    """The settings to offer and their values now: the name, the engine's settings for this model, then every
    other engine variable the profile (or its curated version) sets."""
    m = eng.models[p.model]
    ps = ms.params(eng, m, ctx.cfg.models_dir)
    known = {x.env for x in ps}
    # settings the model doesn't list as a feature, but the profile uses
    ps += [x for x in eng.setup_params if x.env in p.env and x.env not in known]
    known = {x.env for x in ps}
    extra = [k for k in dict.fromkeys([*p.env, *(p.base.env if p.base else {})]) if k not in known]
    ps = [SetupParam("name", "Name", NAME, "text", help="What the profile is for: Agents, Long context…"), *ps,
          *(SetupParam(k.lower(), k, k, "text", help="An engine variable this profile sets. Empty = the engine's default.")
            for k in extra)]
    return ps, {x.env: p.env.get(x.env, m.env_raw.get(x.env, x.default)) for x in ps} | {NAME: p.variant}


def env_of(ctx: Context, eng: Engine, p: Preset, values: dict[str, str]) -> dict[str, str]:
    """The env for edited field values. A field left at its default isn't written, so it follows the default."""
    shown = fields(ctx, eng, p)[1]
    env = {k: values.get(k, v) for k, v in p.env.items()}
    env.update({k: v for k, v in values.items() if k != NAME and k not in p.env and v != shown.get(k)})
    return {k: str(v) for k, v in env.items() if v != ""}


def changes(p: Preset) -> list[str]:
    """What a customized profile changes: 'MAX_SEQ 131072 → 65536'."""
    b = p.base
    if not b:
        return []
    out = [f"{k} {b.env.get(k, '(default)')} → {p.env.get(k, '(default)')}"
           for k in dict.fromkeys([*b.env, *p.env]) if b.env.get(k) != p.env.get(k)]
    out += [f"model {b.model} → {p.model}"] if b.model != p.model else []
    out += [f"name {b.variant} → {p.variant}"] if b.variant != p.variant else []
    out += ["description"] if b.description != p.description else []
    return out


# ----------------------------------------------------------------- as text --
def text_of(ctx: Context, eng: Engine, p: Preset) -> str:
    """The profile as a [[preset]] block with every setting on its own line and the unused ones as comments."""
    tv = ms._tv
    lines = ["[[preset]]", f"id          = {tv(p.id)}", f"name        = {tv(p.variant)}", f"model       = {tv(p.model)}"]
    if p.description:
        lines.append(f"description = {tv(p.description)}")
    if p.uses:
        lines.append(f"uses        = {tv(p.uses)}")
    lines += [f"{k:<11} = {tv(getattr(p, k))}" for k in MEASURED if getattr(p, k)]
    if p.tuning:
        lines.append(f"tuning      = {tv(p.tuning)}")
    m = eng.models.get(p.model)
    ps = ms.params(eng, m, ctx.cfg.models_dir) if m else []
    label = {x.env: x.label for x in ps}
    row = lambda k, v: f"{ms._tk(k)} = {tv(v)}"
    lines += ["", "[preset.env]"] + [f"{row(k, v):<30}" + (f"  # {label[k]}" if k in label else "") for k, v in p.env.items()]
    for x in ps:
        if x.env not in p.env:
            choice = " | ".join(c or "default" for c in x.choices) if x.choices else f"{x.min}..{x.max}" if x.max else ""
            lines.append(f"# {row(x.env, x.default):<28}  # {x.label}" + (f" ({choice})" if choice else ""))
    return "\n".join(x.rstrip() for x in lines) + "\n"


def _parse(block: str) -> dict:
    try:
        data = tomllib.loads(block)
    except tomllib.TOMLDecodeError as exc:
        raise ProfileError(f"Not valid TOML: {exc}") from None
    if len(data.get("preset") or []) != 1 or set(data) != {"preset"}:
        raise ProfileError("The text must hold exactly one [[preset]] block, and nothing outside it")
    return data["preset"][0]


def _pid(block: str) -> str:
    try:
        return str(_parse(block).get("id", ""))
    except ProfileError:
        return ""


def _own_files(prof: GpuProfile) -> list[Path]:
    return [f for f in (prof.custom_file, prof.legacy_custom_file) if f.is_file()]


def snippet(ctx: Context, pid: str) -> str:
    """What the text editor starts with: your block as you wrote it, else the curated profile."""
    eng, prof, p = _find(ctx, pid)
    for f in _own_files(prof) if p.origin == "custom" else []:
        for b in reversed(ms._blocks(f.read_text())):
            if _pid(b) == pid:
                return b.strip("\n") + "\n"
    return text_of(ctx, eng, p)


def save_text(ctx: Context, pid: str, text: str, source: str = "ui") -> str:
    """Save an edited snippet of profile `pid`; returns the id it was saved under. Another id = a new profile.
    Raises ProfileError, with nothing written, when it can't work."""
    eng, prof, old = _find(ctx, pid)
    at = re.search(r"(?m)^\s*\[\[\s*preset\s*\]\]", text)
    if not at:
        raise ProfileError("The [[preset]] line is missing")
    block = text[at.start():].strip("\n") + "\n"
    d = _parse(block)
    new = d.get("id")
    if not isinstance(new, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", new):
        raise ProfileError("id must be letters, digits, '.', '_' or '-'")
    if new != pid and any(p.id == new for _, _, p in ctx.presets()):
        raise ProfileError(f"The id '{new}' is already used by another profile")
    if d.get("model") not in eng.models:
        raise ProfileError(f"{eng.name} has no model '{d.get('model')}'. It has: {', '.join(eng.models)}")
    env = d.get("env", {})
    if not isinstance(env, dict) or any(isinstance(v, (dict, list)) for v in env.values()):
        raise ProfileError("[preset.env] takes one value per setting: NAME = \"value\"")
    for k in MEASURED:
        if isinstance(d.get(k, 0), bool) or not isinstance(d.get(k, 0), (int, float)):
            raise ProfileError(f"{k} must be a number")
    if not isinstance(d.get("uses", []), list) or not isinstance(d.get("tuning", {}), dict):
        raise ProfileError("uses must be a list and tuning a table")
    if {k: str(v) for k, v in env.items()} != old.env or d["model"] != old.model:
        # the numbers were measured with the old settings, and so was an AI's tuning
        for k in MEASURED:
            if d.get(k) and float(d[k]) == getattr(old, k):
                block = re.sub(rf"(?m)^{k}\s*=.*\n", "", block)
        if d.get("tuning") and "edited" not in d["tuning"]:
            mark = f"tuning      = {ms._tv({**d['tuning'], 'edited': time.strftime('%Y-%m-%d')})}\n"
            block = re.sub(r"(?m)^tuning\s*=.*\n", lambda _: mark, block)
    _write(ctx, eng, prof, new, block)
    activity.record("preset", f"{new} ({'customized' if new == pid else 'copy of ' + pid})", engine=eng.id,
                    path=prof.custom_file, source=source, detail=" ".join(f"{k}={v}" for k, v in env.items()))
    ctx.reload()
    if not ctx.find_preset(new):
        raise ProfileError(f"{new} was saved to {prof.custom_file} but did not load: {'; '.join(ctx.warnings)}")
    return new


def save_fields(ctx: Context, pid: str, env: dict[str, str], name: str = "", source: str = "ui") -> str:
    eng, _, p = _find(ctx, pid)
    return save_text(ctx, pid, text_of(ctx, eng, dataclasses.replace(p, env=env, variant=name.strip() or p.variant)), source)


def copy(ctx: Context, pid: str, name: str, source: str = "ui") -> str:
    """A new profile with the same settings."""
    eng, _, p = _find(ctx, pid)
    taken = {x.id for _, _, x in ctx.presets()}
    base = f"{pid}-{slug(name)}".strip("-")
    new, n = base, 2
    while new in taken:
        new, n = f"{base}-{n}", n + 1
    return save_text(ctx, pid, text_of(ctx, eng, dataclasses.replace(p, id=new, variant=name.strip() or p.variant)), source)


def reset(ctx: Context, pid: str, source: str = "ui") -> bool:
    """Remove your version of a profile. True when a curated one is back, False when the profile is gone."""
    eng, prof, p = _find(ctx, pid)
    if p.origin != "custom":
        raise ProfileError(f"'{pid}' is the curated profile: there is nothing to undo")
    _write(ctx, eng, prof, pid, "")
    activity.record("remove", f"profile {pid}" + (" (back to the curated one)" if p.base else ""), engine=eng.id,
                    path=prof.custom_file, source=source)
    ctx.reload()
    return bool(ctx.find_preset(pid))


def _write(ctx: Context, eng: Engine, prof: GpuProfile, pid: str, block: str) -> None:
    """Replace your block `pid` ("" = remove it), in the older _custom.toml too."""
    todo: dict[Path, str] = {}
    for f in _own_files(prof):
        blocks = ms._blocks(f.read_text())
        kept = [b for b in blocks if _pid(b) != pid]
        if len(kept) != len(blocks):
            todo[f] = "".join(kept).rstrip("\n") + "\n"
    f = prof.custom_file
    if block:
        text = todo.get(f) or (f.read_text() if f.is_file() else
                               f"# Your profiles for {prof.name} ({eng.name}). Kept by updates and saved by the settings export.\n"
                               "# One with the id of a curated profile replaces it; another id adds one.\n")
        todo[f] = text.rstrip("\n") + "\n\n" + block
    for f, text in todo.items():
        try:
            tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise ProfileError(f"{f} has an error elsewhere, fix that first (Open the whole file): {exc}") from None
    for f, text in todo.items():
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(f)
