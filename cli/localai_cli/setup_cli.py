"""Agent- and script-friendly commands for the guided model setup and settings backups.

  ik-local-ai-cli model guide                         the steps, for people and agents
  ik-local-ai-cli model engines                       engines and how each one finds models
  ik-local-ai-cli model list ENGINE                   models it can set up, with their fit here
  ik-local-ai-cli model search QUERY                  GGUF repos on Hugging Face (gguf engines)
  ik-local-ai-cli model files REPO                    a repo's quantizations, options and fit
  ik-local-ai-cli model add ENGINE ID|REPO:QUANT      add a model (manifest) [--option k=v] [--download]
  ik-local-ai-cli model download ENGINE MODEL         download it (resumable, size-checked)
  ik-local-ai-cli model check ENGINE [MODEL] [--fix]  do the sources hold the weights? (repairs branches)
  ik-local-ai-cli model params ENGINE MODEL           its settings, the safe defaults and the memory plan
  ik-local-ai-cli model preset ENGINE MODEL           save a preset for this card [--set k=v] [--name N]
  ik-local-ai-cli model remove ENGINE MODEL           forget a model you added (files stay)
  ik-local-ai-cli model catalog ENGINE [--refresh]    the build's model list (catalog engines)
  ik-local-ai-cli settings export [PATH]              zip of your settings, presets and added models
  ik-local-ai-cli settings import ZIP [--paths]       restore one (backs up the current settings first)
  ik-local-ai-cli settings safeguards                 memory to keep free and reply checks (no option: show)
      [--keep-vram GIB] [--keep-ram GIB] [--enforce on|off] [--unload-after S]
      [--self-test on|off] [--noise on|off] [--first MIN] [--stall MIN]      (GIB: auto, off or a number)
      [--engine ID | --model ENGINE/MODEL] [--clear]   an exception, which wins over the values for all models
  ik-local-ai-cli profile list | show ID              the profiles for this card, or one as text
  ik-local-ai-cli profile set ID --set K=V [--name N] customize one (yours replaces the curated one)
  ik-local-ai-cli profile copy ID NAME | save ID FILE | reset ID
  ik-local-ai-cli settings disk                       WSL: space Windows could get back, and how

Every command takes --json for machine-readable output. Exit code 0 = done, 1 = error, 2 = usage.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict

from . import backup, hf, modelsetup as ms
from . import diskspace, headroom, profiles
from . import safeguards as sg
from .idle import Settings
from . import catalog as cat
from . import models as mdl
from .config import Context, Engine
from .jobs import JobRunner

GUIDE = """Guided model setup — the same steps as the UI (Model setup view). Add --json to any command.

 1. Pick an engine:      ik-local-ai-cli model engines
      mode catalog   = the engine runs particular checkpoints: choose from `model list ENGINE`
      mode gguf      = any GGUF on Hugging Face: `model search QUERY`, then `model files REPO`
      mode manifests = curated models only: `model list ENGINE`
 2. Check the fit:       `model list ENGINE` / `model files REPO` show for each quantization
      ✔ fits on GPU · ◐ partially (CPU offload or a short context) · ✖ doesn't fit, with VRAM, RAM, context.
      Options (n-gram/engram table, vision projector, MTP drafter) are listed with their choices.
 3. Add it:              ik-local-ai-cli model add ENGINE <id>              (catalog / curated)
                         ik-local-ai-cli model add llama-cpp <repo>:<QUANT>  (Hugging Face GGUF)
      add --option <group>=<choice> to change an option, --download to download right away.
      add checks the files on Hugging Face first; `model check ENGINE [--fix]` audits every model.
 4. Download:            ik-local-ai-cli model download ENGINE <model-id>
 5. Settings + preset:   ik-local-ai-cli model params ENGINE <model-id>
                         ik-local-ai-cli model preset ENGINE <model-id> [--set context=65536] [--name Agents]
      The defaults are safe for this machine (the largest context that fits the plan, one request at a
      time, offload only when needed). The preset is saved for the selected card and prints its id.
 6. Run it:              ik-local-ai-cli --headless --preset <preset-id>
      or through the provider: the preset is listed in /v1/models and loads on request.
 7. Tune it (agents):    ik-local-ai-cli tune guide   — measured trials, saved as AI-tuned presets
 8. Keep it:             ik-local-ai-cli settings export ~/ik-local-ai-settings.zip
                         ik-local-ai-cli settings import <zip> [--paths]

Everything you add lives in ~/.config/ik-local-ai (models/, profiles/, cards/) and survives updates.
Full reference: docs/MODEL-SETUP.md"""


def _out(args, data, text: str) -> None:
    print(json.dumps(data, indent=1, default=str) if args.json else text)


def _engine(ctx: Context, eid: str) -> Engine:
    if eid not in ctx.engines:
        raise SystemExit(f"unknown engine '{eid}' (engines: {', '.join(ctx.engines)})")
    return ctx.engines[eid]


def _fit_row(r, base: float = 0) -> dict:
    if r is None:
        return {"fit": "unknown"}
    return {"fit": r.fit, "base_vram_gib": round(base, 2), "vram_at_max_context_gib": round(r.vram_gib, 2),
            "host_gib": round(r.host_gib, 2), "max_context": r.context, "estimated": r.estimated, "note": r.note,
            "offload_layers": r.offload_layers}


def _fit_text(r, base: float = 0) -> str:
    if r is None:
        return "fit unknown (no GPU or no memory data)"
    from .recommend import FIT_ICON, FIT_LABEL
    return (f"{FIT_ICON[r.fit]} {FIT_LABEL[r.fit]}: ~{base:.1f} GiB VRAM before context"
            + (f", {r.host_gib:.1f} GiB host RAM" if r.host_gib else "")
            + (f", up to {r.context // 1024}K context" if r.context else "")
            + ("  (estimate)" if r.estimated else "") + (f"  — {r.note}" if r.note else ""))


def _cand_dict(ctx: Context, eng: Engine, c: ms.Candidate) -> dict:
    return {"id": c.id, "name": c.name, "family": c.family, "quant": c.quant, "origin": c.origin, "badge": c.badge,
            "description": c.description, "size_gib": round(c.size_gib, 2), "capabilities": c.capabilities,
            "features": c.features, "license": c.license,
            "downloaded": bool(c.manifest and mdl.status(c.manifest, ctx.cfg.models_dir).present),
            "sources": [asdict(s) for s in c.sources],
            "options": [{"id": g.id, "label": g.label, "default": g.default().id,
                         "choices": [{"id": ch.id, "label": ch.label} for ch in g.choices]} for g in c.options],
            **_fit_row(ms.evaluate(ctx, eng, c), ms.base_gib(c))}


def _cand_text(ctx: Context, eng: Engine, c: ms.Candidate) -> str:
    st = ""
    if c.manifest:
        s = mdl.status(c.manifest, ctx.cfg.models_dir)
        st = "  [downloaded]" if s.present else ""
    lines = [f"{c.id}   {c.name}  ({c.origin}{', ' + c.badge if c.badge else ''}){st}",
             f"    {_fit_text(ms.evaluate(ctx, eng, c), ms.base_gib(c))}"]
    for g in c.options:
        lines.append(f"    option {g.id}: " + " | ".join(f"{ch.id}{'*' if ch is g.default() else ''} = {ch.label}"
                                                      for ch in g.choices))
    return "\n".join(lines)


def _parse_kv(items: list[str] | None) -> dict[str, str]:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"expected KEY=VALUE, got '{it}'")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _gguf_candidate(ctx: Context, eng: Engine, spec: str, revision: str = "main") -> ms.Candidate:
    repo, _, quant = spec.partition(":")
    r = hf.gguf_repo(repo, revision)
    if not r.quants:
        raise SystemExit(f"{repo}: no GGUF files")
    q = next((x for x in r.quants if x.name.lower() == quant.lower()), None)
    if not q:
        raise SystemExit(f"{repo}: no quantization '{quant}' (have: {', '.join(x.name for x in r.quants)})")
    return ms.from_gguf(ctx, eng, r, q)


def _find(ctx: Context, eng: Engine, spec: str, revision: str = "main") -> ms.Candidate:
    if ":" in spec and "/" in spec:
        if eng.setup_models != "gguf":
            raise SystemExit(f"{eng.name} doesn't take GGUFs from Hugging Face (mode {eng.setup_models})")
        return _gguf_candidate(ctx, eng, spec, revision)
    c = next((x for x in ms.candidates(ctx, eng) if x.id == spec), None)
    if not c:
        raise SystemExit(f"{eng.name}: no model '{spec}' (see: ik-local-ai-cli model list {eng.id})")
    return c


def _download(ctx: Context, eng: Engine, m, as_json: bool) -> int:
    runner = JobRunner()
    runner.source = "cli"
    job = runner.start(eng.id, f"download {m.id}", eng.log_dir / "models.log", lambda j: mdl.download(ctx, eng, m, j))
    if isinstance(job, str):
        print(job, file=sys.stderr)
        return 1
    eng.log_dir.mkdir(parents=True, exist_ok=True)
    last = 0.0
    while job.status == "running":
        time.sleep(1)
        if not as_json and time.time() - last > 5:
            last = time.time()
            p = job.progress
            print(f"  {m.id}: " + (f"{p * 100:5.1f} %  {job.done_bytes / 2**30:.2f} / {job.total_bytes / 2**30:.2f} GiB"
                                   if p is not None else "starting…"), flush=True)
    if as_json:
        print(json.dumps({"model": m.id, "status": job.status, "message": job.message,
                          "bytes": job.done_bytes, "log": str(job.log_file)}))
    else:
        print(f"{m.id}: {job.status}{': ' + job.message if job.message else ''}  (log: {job.log_file})")
    return 0 if job.status == "ok" else 1


def run(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="ik-local-ai-cli", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    top = ap.add_subparsers(dest="group", required=True)
    mp = top.add_parser("model", help="guided model setup").add_subparsers(dest="cmd", required=True)
    sp = top.add_parser("settings", help="export / import settings").add_subparsers(dest="cmd", required=True)

    def cmd(parent, name, help_):
        p = parent.add_parser(name, help=help_)
        p.add_argument("--json", action="store_true", help="machine-readable output")
        return p
    def scope(p) -> None:
        p.add_argument("--engine", default="", metavar="ID", help="only for this engine")
        p.add_argument("--model", default="", metavar="ENGINE/MODEL", help="only for this model")
        p.add_argument("--clear", action="store_true", help="with --engine or --model: remove its exception first")

    def replies(p) -> None:
        p.add_argument("--self-test", choices=["on", "off"], dest="selftest", help="test the model when it may be damaged")
        p.add_argument("--noise", choices=["on", "off"], help="end unreadable or empty replies")
        p.add_argument("--first", metavar="MIN", dest="first_min", help="longest wait for the first text, 0 = off")
        p.add_argument("--stall", metavar="MIN", dest="stall_min", help="longest pause inside a reply, 0 = off")
    p = cmd(sp, "safeguards", "memory to keep free, and when a reply counts as broken (no option: show)")
    p.add_argument("--keep-vram", metavar="GIB", dest="vram_free_gib", help="auto, off or GiB")
    p.add_argument("--keep-ram", metavar="GIB", dest="ram_free_gib", help="auto, off or GiB")
    p.add_argument("--enforce", choices=["on", "off"], help="refuse loads that leave too little, unload when memory runs short")
    p.add_argument("--unload-after", metavar="S", dest="sustain_s", help="seconds memory has to be short")
    replies(p)
    scope(p)
    p.add_argument("--on", action="store_const", const="on", dest="enforce", help="same as --enforce on")
    p.add_argument("--off", action="store_const", const="off", dest="enforce", help="same as --enforce off")
    p.add_argument("--vram-max", type=int, metavar="PCT", help="older form of --keep-vram: the share a model may use")
    p.add_argument("--ram-max", type=int, metavar="PCT", help="older form of --keep-ram")
    p = cmd(sp, "headroom", "older name: the memory part of `settings safeguards`")
    p.add_argument("--vram", metavar="GIB", dest="vram_free_gib", help="auto, off or GiB")
    p.add_argument("--ram", metavar="GIB", dest="ram_free_gib", help="auto, off or GiB")
    scope(p)
    p = cmd(sp, "reply-checks", "older name: the reply part of `settings safeguards`")
    replies(p)
    scope(p)
    cmd(sp, "disk", "WSL's disk file: its size, and how to give unused space back to Windows")
    pp = top.add_parser("profile", help="model profiles (presets)").add_subparsers(dest="cmd", required=True)
    cmd(pp, "list", "the profiles for this card, and what you changed")
    cmd(pp, "show", "a profile as text, ready to edit").add_argument("id")
    p = cmd(pp, "set", "customize a profile")
    p.add_argument("id")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="setting id or env var; empty = the engine's default")
    p.add_argument("--name", default="")
    p = cmd(pp, "copy", "a new profile with the same settings")
    p.add_argument("id")
    p.add_argument("name")
    p = cmd(pp, "save", "save an edited `profile show` text (- = standard input)")
    p.add_argument("id")
    p.add_argument("file")
    cmd(pp, "reset", "drop your version: back to the curated profile, or delete one you made").add_argument("id")
    cmd(mp, "guide", "the steps")
    cmd(mp, "engines", "engines and their setup mode")
    p = cmd(mp, "list", "models an engine can set up")
    p.add_argument("engine")
    p = cmd(mp, "search", "search GGUF repos on Hugging Face")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=15)
    p = cmd(mp, "files", "quantizations in a GGUF repo, with their fit")
    p.add_argument("repo")
    p.add_argument("--engine", default="")
    p.add_argument("--revision", default="main")
    p = cmd(mp, "add", "add a model")
    p.add_argument("engine")
    p.add_argument("model", help="id from `model list`, or REPO:QUANT for a Hugging Face GGUF")
    p.add_argument("--option", action="append", metavar="GROUP=CHOICE")
    p.add_argument("--revision", default="main")
    p.add_argument("--download", action="store_true")
    p = cmd(mp, "check", "check on Hugging Face that models' sources hold their weights")
    p.add_argument("engine")
    p.add_argument("model", nargs="?", default="", help="one model (default: every model the engine lists)")
    p.add_argument("--fix", action="store_true", help="write the branch fixes into models you added")
    p = cmd(mp, "download", "download a model's files")
    p.add_argument("engine")
    p.add_argument("model")
    p = cmd(mp, "params", "settings and safe defaults")
    p.add_argument("engine")
    p.add_argument("model")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="param id or env var")
    p = cmd(mp, "preset", "save a preset for this card")
    p.add_argument("engine")
    p.add_argument("model")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="param id or env var")
    p.add_argument("--name", default="", help="what it is for (Agents, Long context); default: suggested from the settings, unique")
    p.add_argument("--id", default="", help="preset id (default: derived; the same id replaces it)")
    p = cmd(mp, "remove", "forget a model you added, and your presets that run it")
    p.add_argument("engine")
    p.add_argument("model")
    p.add_argument("--files", action="store_true", help="also delete its files (those another model uses stay)")
    p = cmd(mp, "catalog", "the build's model list")
    p.add_argument("engine")
    p.add_argument("--refresh", action="store_true", help="ask the installed build again")
    p = cmd(sp, "export", "write a zip")
    p.add_argument("path", nargs="?", default=".")
    p = cmd(sp, "import", "restore a zip")
    p.add_argument("path")
    p.add_argument("--paths", action="store_true", help="also restore config.toml and gpus.toml (same machine)")
    a = ap.parse_args(argv)
    try:
        return _run(a)
    except SystemExit as exc:
        if isinstance(exc.code, str):
            print(json.dumps({"error": exc.code}) if getattr(a, "json", False) else f"error: {exc.code}", file=sys.stderr)
            return 1
        raise
    except (OSError, ValueError, PermissionError) as exc:
        print(json.dumps({"error": str(exc)}) if getattr(a, "json", False) else f"error: {exc}", file=sys.stderr)
        return 1


def _values(ctx: Context, eng: Engine, m, sets: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    vals, why = ms.safe_values(ctx, eng, m)
    ps = ms.params(eng, m, ctx.cfg.models_dir)
    for k, v in sets.items():
        p = next((x for x in ps if k in (x.id, x.env)), None)
        if not p:
            raise SystemExit(f"'{k}' is not a setting of {m.id} on {eng.name} (have: {', '.join(x.id for x in ps)})")
        if p.kind == "choice" and p.choices and v not in p.choices:
            raise SystemExit(f"{p.id} must be one of {p.choices}")
        if p.kind in ("int", "context", "bool"):
            if not v.isdigit():
                raise SystemExit(f"{p.id} must be a number")
            if p.max and not p.min <= int(v) <= p.max:
                raise SystemExit(f"{p.id} must be {p.min}..{p.max}")
        vals[p.env] = v
    return vals, why


def _safeguards(a) -> int:
    """settings safeguards | headroom | reply-checks: change what was given, then show it."""
    s, ctx = Settings.load(), Context()
    if a.engine and a.model:
        raise SystemExit("use --engine or --model, not both")
    scope = a.model or a.engine
    if a.engine:
        _engine(ctx, a.engine)
    if a.model:
        engine, _, model = a.model.partition("/")
        if model not in _engine(ctx, engine).models:
            raise SystemExit(f"{engine} has no model '{model}' (ik-local-ai-cli --list models)")
    if a.clear and not scope:
        raise SystemExit("--clear needs --engine or --model")
    before = sg.own(s, scope)
    new = {} if a.clear else dict(before)
    for x in sg.SETTINGS:
        text = getattr(a, x.key, None)
        if text is None:
            continue
        if a.cmd == "headroom" and scope and text == "auto":        # there it always meant: as for all engines
            new.pop(x.key, None)
            continue
        try:
            new[x.key] = x.parse(text)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    for key, opt, total in (("vram_free_gib", "vram_max", ctx.vram_gib), ("ram_free_gib", "ram_max", headroom.mem_gib()[1])):
        pct = getattr(a, opt, None)
        if pct is not None:
            if not 50 <= pct <= 100:
                raise SystemExit(f"--{opt.replace('_', '-')} must be 50..100 percent")
            new[key] = round(total * (100 - pct) / 100, 1)
    if not scope:
        new = {k: v for k, v in new.items() if v != sg.DEFAULTS[k]}
    if new != before:
        sg.save(s, scope, new)
        s.save()
    now = sg.effective(s, ctx, scope)
    text = "\n".join(f"  {sg.BY_KEY[k].label:<26}{sg.BY_KEY[k].show(v):<20}{'' if where == 'default' else where}" for k, (v, where) in now.items())
    if not scope:
        text += "".join(f"\n  exception for {x}: {sg.summary(sg.own(s, x))}" for x in sg.exceptions(s))
    _out(a, {"scope": scope or "all", "own": sg.own(s, scope), "effective": {k: {"value": v, "from": w} for k, (v, w) in now.items()},
             "exceptions": {x: sg.own(s, x) for x in sg.exceptions(s)}},
         text + ("\nSaved. An open UI keeps its own values until it is restarted." if new != before else ""))
    return 0


def _profile(a) -> int:
    ctx = Context()
    if a.cmd == "list":
        kind = lambda p: "customized" if p.base else "ai-tuned" if p.ai_tuned else "yours" if p.origin == "custom" else "curated"
        rows = [{"id": p.id, "engine": e.id, "model": p.model, "title": p.name, "kind": kind(p), "changes": profiles.changes(p)}
                for e, _, p in ctx.presets()]
        _out(a, rows, "\n".join(f"{r['id']:<40} {r['kind']:<10} {r['title']}" + "".join(f"\n    {c}" for c in r["changes"]) for r in rows))
        return 0
    if a.cmd == "show":
        text = profiles.snippet(ctx, a.id)
        _out(a, {"id": a.id, "text": text}, text)
        return 0
    if a.cmd == "reset":
        back = profiles.reset(ctx, a.id, source="cli")
        _out(a, {"id": a.id, "curated": back}, f"{a.id}: " + ("back to the curated profile" if back else "deleted"))
        return 0
    if a.cmd == "copy":
        pid = profiles.copy(ctx, a.id, a.name, source="cli")
    elif a.cmd == "save":
        pid = profiles.save_text(ctx, a.id, sys.stdin.read() if a.file == "-" else open(a.file).read(), source="cli")
    else:
        from .tune import TrialError, apply_overrides
        found = ctx.find_preset(a.id)
        if not found:
            raise SystemExit(f"unknown profile '{a.id}' (ik-local-ai-cli profile list)")
        try:
            q, _ = apply_overrides(ctx, found[0], found[2], _parse_kv(a.set))
        except TrialError as exc:
            raise SystemExit(str(exc)) from None
        pid = profiles.save_fields(ctx, a.id, q.env, a.name, source="cli")
    p = ctx.find_preset(pid)[2]
    _out(a, {"id": pid, "title": p.name, "provider_model": p.model_key, "changes": profiles.changes(p)},
         f"Saved {pid}: {p.name}" + "".join(f"\n  {c}" for c in profiles.changes(p)) + "\nIt applies the next time the profile is loaded; "
         "restart an open UI to see it there.")
    return 0


def _run(a) -> int:
    if a.group == "settings" and a.cmd in ("headroom", "reply-checks", "safeguards"):
        return _safeguards(a)
    if a.group == "profile":
        return _profile(a)
    if a.group == "settings" and a.cmd == "disk":
        d = diskspace.wsl_disk()
        if not d:
            _out(a, {"wsl": False}, "Not WSL (or its disk file can't be read from here): nothing to shrink.")
            return 0
        _out(a, {"wsl": True, "distro": d.distro, "file": str(d.file), "file_bytes": d.file_bytes, "used_bytes": d.used_bytes,
                 "reclaimable_bytes": d.slack, "excessive": d.excessive, "drive_free_bytes": d.drive_free,
                 "warnings": diskspace.WARNINGS, "commands": d.commands.splitlines()},
             diskspace.shrink_help(d) if d.slack >= diskspace.SLACK_LOW_GIB * diskspace.GIB else d.summary + ". Nothing to do.")
        return 0
    if a.group == "settings":
        if a.cmd == "export":
            path, n = backup.export(a.path, source="cli")
            _out(a, {"path": str(path), "files": n}, f"Saved {n} files to {path}")
            return 0
        res = backup.import_(a.path, paths=a.paths, source="cli")
        _out(a, {"restored": res.restored, "skipped": res.skipped, "merged_presets": res.merged_presets,
                 "backup": str(res.backup), "from": res.info},
             f"Restored {len(res.restored)} files from {a.path} (made {res.info.get('created')} on "
             f"{res.info.get('machine')}).\nPrevious settings saved to {res.backup}\n"
             + "".join(f"  skipped {s}\n" for s in res.skipped)
             + (f"  merged older presets: {', '.join(res.merged_presets)}\n" if res.merged_presets else ""))
        return 0
    if a.cmd == "guide":
        _out(a, {"guide": GUIDE}, GUIDE)
        return 0
    ctx = Context()
    if a.cmd == "engines":
        rows = [{"id": e.id, "name": e.name, "mode": e.setup_models, "support": e.support_for(ctx.gpu).status,
                 "models": len(e.models), "params": [p.id for p in e.setup_params]} for e in ctx.engines.values()
                if not e.scaffold]
        _out(a, {"gpu": ctx.gpu.label if ctx.gpu else None, "engines": rows},
             f"GPU: {ctx.gpu.label if ctx.gpu else 'none'}\n" +
             "\n".join(f"  {r['id']:<10} {r['mode']:<10} {r['support']:<13} {r['models']} models   "
                       f"settings: {', '.join(r['params'])}" for r in rows))
        return 0
    if a.cmd == "search":
        hits = hf.search(a.query, a.limit)
        _out(a, [asdict(h) for h in hits], "\n".join(f"{h.id:<60} {h.downloads:>10,} downloads  {h.likes:>5} likes  {h.updated}"
                                                     for h in hits) or "nothing found")
        return 0
    if a.cmd == "files":
        eng = _engine(ctx, a.engine or next(e.id for e in ctx.engines.values() if e.setup_models == "gguf"))
        r = hf.gguf_repo(a.repo, a.revision)
        cands = ms.gguf_candidates(ctx, eng, r)
        _out(a, {"repo": r.id, "license": r.license, "base_model": r.base_model,
                 "quants": [_cand_dict(ctx, eng, c) for c in cands]},
             f"{r.id}  (license {r.license or '?'}, base {r.base_model or '?'})\n" +
             "\n".join(f"{a.repo}:{c.quant}\n" + _cand_text(ctx, eng, c) for c in cands))
        return 0
    eng = _engine(ctx, a.engine)
    if a.cmd == "list":
        cs = ms.candidates(ctx, eng)
        _out(a, {"engine": eng.id, "mode": eng.setup_models, "models": [_cand_dict(ctx, eng, c) for c in cs]},
             f"{eng.name} ({eng.setup_models})" + (": search Hugging Face with `model search`" if eng.setup_models == "gguf" else "")
             + "\n" + "\n".join(_cand_text(ctx, eng, c) for c in cs))
        return 0
    if a.cmd == "check":
        cs = [c for c in ms.candidates(ctx, eng) if not a.model or c.id == a.model]
        if a.model and not cs:
            raise SystemExit(f"{eng.name}: no model '{a.model}'")
        rows = []
        for c in cs:
            if c.manifest and c.manifest.method == "helper":
                rows.append({"id": c.id, "ok": None, "note": "downloaded by the engine helper (not checked here)"})
                continue
            c2, chk = ms.check_sources(c, eng=eng)
            if a.fix and chk.ok and c2.repaired and c.manifest and c.manifest.origin == "user":
                ms.add(ctx, eng, c2, source="cli")
                chk.fixes = [f"{x} (written to {c.manifest.file})" for x in chk.fixes]
            srcs_, _, g_, h_, _ = ms.resolve(c)
            if srcs_ and all(s.size_gib for s in srcs_):      # what the listing says it downloads
                g_, h_ = sum(s.size_gib for s in srcs_), 0
            rows.append({"id": c.id, "ok": chk.ok, "remote_gib": round(chk.remote_gib, 2), "expected_gib": round(g_ + h_, 2),
                         "problems": chk.problems, "fixes": chk.fixes, "warnings": chk.warnings})
        _out(a, {"engine": eng.id, "models": rows}, "\n".join(
            f"{'?' if r['ok'] is None else '✔' if r['ok'] else '✖'} {r['id']:<34} " + (r.get("note") or
            f"{r['remote_gib']:.1f} GiB on Hugging Face (listed ~{r['expected_gib']:.1f})" + "".join(f"\n    fix: {x}" for x in r["fixes"])
            + "".join(f"\n    problem: {x}" for x in r["problems"])
            + "".join(f"\n    warning: {x}" for x in r.get("warnings", []))) for r in rows))
        return 0 if all(r["ok"] is not False for r in rows) else 1
    if a.cmd == "catalog":
        if eng.setup_models != "catalog":
            raise SystemExit(f"{eng.name} has no catalog (mode {eng.setup_models})")
        if a.refresh:
            err = cat.refresh(ctx, eng, log=lambda s: None)
            if err:
                raise SystemExit(err)
        c = cat.load(eng)
        _out(a, asdict(c) if c else {}, (f"{len(c.models)} models from {eng.name} {c.engine_version} "
                                         f"({'installed build' if c.live else 'shipped list'}, {c.generated}, "
                                         f"made on {c.generated_on}): " + ", ".join(m["id"] for m in c.models))
             if c else "no catalog")
        return 0
    if a.cmd == "add":
        c = _find(ctx, eng, a.model, a.revision)
        picks = _parse_kv(a.option)
        for g, v in picks.items():
            grp = next((x for x in c.options if x.id == g), None)
            if not grp or v not in [ch.id for ch in grp.choices]:
                raise SystemExit(f"option {g}={v}: options are " + "; ".join(
                    f"{x.id}={'|'.join(ch.id for ch in x.choices)}" for x in c.options))
        c, chk = ms.check_sources(c, picks, eng=eng)
        for f in chk.fixes:
            print(f"note: {f}", file=sys.stderr)
        for w in chk.warnings:
            print(f"warning: may not run here: {w}", file=sys.stderr)
        if not chk.ok:
            raise SystemExit("not added: " + "; ".join(chk.problems))
        m = ms.add(ctx, eng, c, picks, source="cli")
        eng = ctx.engines[eng.id]
        r = ms.evaluate(ctx, eng, c, picks)
        _out(a, {"model": m.id, "manifest": str(m.file), "origin": m.origin, **_fit_row(r, ms.base_gib(c, picks))},
             f"Added {m.id} ({m.file})\n  {_fit_text(r, ms.base_gib(c, picks))}\n"
             f"Next: ik-local-ai-cli model download {eng.id} {m.id}")
        if a.download:
            return _download(ctx, eng, eng.models[m.id], a.json)
        return 0
    m = eng.models.get(a.model)
    if not m and a.cmd == "remove":               # already gone: clear the presets left behind
        gone = ms.remove_presets(eng.id, a.model)
        if not gone:
            raise SystemExit(f"{eng.name}: no model '{a.model}' added and no presets of yours use it")
        _out(a, {"removed": a.model, "presets": gone}, f"Removed your presets for {a.model}: {', '.join(gone)}")
        return 0
    if not m:
        raise SystemExit(f"{eng.name}: no model '{a.model}' added (see: ik-local-ai-cli model list {eng.id})")
    if a.cmd == "download":
        return _download(ctx, eng, m, a.json)
    if a.cmd == "remove":
        gone = ms.remove(ctx, eng, m, source="cli", files=a.files)
        _out(a, {"removed": m.id, "presets": gone, "files_deleted": a.files},
             f"Removed {m.id}" + (f" and its presets ({', '.join(gone)})" if gone else "")
             + ("; its files are deleted" if a.files else f"; its files stay in {ctx.cfg.models_dir} (--files deletes them)"))
        return 0
    vals, why = _values(ctx, eng, m, _parse_kv(getattr(a, "set", None)))
    f = ms.estimate(ctx, eng, m, vals)
    ps = ms.params(eng, m, ctx.cfg.models_dir)
    if a.cmd == "params":
        _out(a, {"model": m.id, "card": ms.card_id(ctx, eng), "suggested_name": ms.suggest_name(ctx, eng, m, vals),
                 "params": [{**asdict(p), "value": vals.get(p.env, "")} for p in ps],
                 "estimate": {"vram_gib": round(f.vram_gib, 2), "plan_gib": round(f.plan_gib, 2),
                              "host_gib": round(f.host_gib, 2), "fits": f.comfortable, "context": f.context,
                              "slots": f.slots}, "why": why,
                 "downloaded": mdl.status(m, ctx.cfg.models_dir).present},
             f"{m.name} on {ctx.gpu.label if ctx.gpu else 'no GPU'} ({eng.name})\n" +
             "\n".join(f"  {p.id:<10} {p.env:<15} = {vals.get(p.env, '') or '(engine default)':<10}  {p.label}"
                       + (f"  [{'|'.join(c or 'default' for c in p.choices)}]" if p.choices else "")
                       + (f"  [{p.min}..{p.max}]" if p.max else "") for p in ps) +
             f"\n  memory: ~{f.vram_gib:.1f} GiB VRAM of {f.plan_gib:.1f} planned"
             + (f", {f.host_gib:.1f} GiB host RAM" if f.host_gib else "")
             + (" ✔" if f.comfortable else " ⚠ over the plan" if f.comfortable is False else "")
             + "".join(f"\n  · {w}" for w in why))
        return 0
    if a.cmd == "preset":
        if f.comfortable is False and not any(k in ("offload", "CPU_MOE") for k in _parse_kv(a.set)):
            print(f"warning: ~{f.vram_gib:.1f} GiB is over the {f.plan_gib:.1f} GiB plan for this GPU", file=sys.stderr)
        pid, path = ms.save_preset(ctx, eng, m, vals, a.name or ms.suggest_name(ctx, eng, m, vals), a.id, source="cli")
        found = ctx.find_preset(pid)
        name = found[2].name if found else pid
        key = found[2].model_key if found else ""
        _out(a, {"preset": pid, "title": name, "provider_model": key, "file": str(path), "env": vals,
                 "downloaded": mdl.status(m, ctx.cfg.models_dir).present},
             f"Saved preset {pid}: {name}\n  file: {path}\n  provider model id: {key}\n"
             f"Run: ik-local-ai-cli --headless --preset {pid}")
        return 0
    return 2
