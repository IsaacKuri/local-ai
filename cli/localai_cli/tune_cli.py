"""`ik-local-ai-cli tune …`: let an AI agent measure and tune presets (guide: docs/AI-TUNING.md).

  ik-local-ai-cli tune guide                          the tuning loop, step by step
  ik-local-ai-cli tune knobs PRESET                   what can be changed for this preset, with limits
  ik-local-ai-cli tune trial PRESET [--set K=V …]     start it on test ports, measure, test, stop
  ik-local-ai-cli tune trials [--engine E] [--preset P] [--model M]   past trials, side by side
  ik-local-ai-cli tune show TRIAL                     one trial in full (JSON)
  ik-local-ai-cli tune save TRIAL --agent NAME        save a trial's settings as an AI-tuned preset
  ik-local-ai-cli tune list                           AI-tuned presets on this machine
  ik-local-ai-cli tune remove PRESET                  delete an AI-tuned preset (only those)

Every command takes --json. Exit codes: 0 done, 1 error (or a trial that did not load), 2 usage.
Trials never change the user's settings; only `save` writes a preset, marked AI-tuned.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from . import modelsetup as ms
from .config import Context
from .tune import DEFAULT_TESTS, TESTS, TrialError, get_trial, remove, run_trial, save, trials

GUIDE = """AI tuning loop — measure first, change one thing at a time, keep what is measurably better.

 0. Rules: test ports only (provider 28741, engine 28742/28743); never stop the user's servers.
    A trial needs the GPU to itself: if `tune trial` says an engine is running, ask the user.
 1. Pick a preset:     ik-local-ai-cli --list presets          (or make one: `model preset …`)
 2. See the knobs:     ik-local-ai-cli tune knobs <preset> --json
 3. Baseline:          ik-local-ai-cli tune trial <preset> --agent "<you>" --json
 4. One change:        ik-local-ai-cli tune trial <preset> --set <knob>=<value> --agent "<you>" --json
      repeat; compare:  ik-local-ai-cli tune trials --preset <preset>
      Better = higher decode/prefill tok/s (or more context/slots) with every test still passing,
      and VRAM below the card's plan. Differences under ~3 % are noise: repeat before believing them.
 5. Save the winner:   ik-local-ai-cli tune save <trial-id> --agent "<you>" --baseline <baseline-id>
                       [--name "<purpose>"] [--notes "<why>"]
      The preset is marked tuning.by = "ai"; its title and provider model id end in "AI-tuned".
 6. Check it serves:   ik-local-ai-cli tune trial <new-preset-id> --agent "<you>"
 7. Report to the user: baseline vs tuned (numbers), what changed and why, the new preset id.
    If something failed: ik-local-ai-cli logs <engine> --errors --json  (docs/ENGINE-LOGS.md)

Full guide: docs/AI-TUNING.md"""


def _out(a, data, text: str) -> None:
    print(json.dumps(data, indent=1, default=str) if a.json else text)


def _kv(items) -> dict[str, str]:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise TrialError(f"expected KEY=VALUE, got '{it}'")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _row(r: dict) -> str:
    ch = " ".join(f"{k}={v}" for k, v in r.get("overrides", {}).items()) or "(as saved)"
    s = r.get("score", {})
    return (f"{r['id']:<46} {r['status']:<11} dec {r.get('decode_tps') or '-':>6}  pre {r.get('prefill_tps') or '-':>7}  "
            f"vram {r.get('vram_gib') or '-':>5}  tests {s.get('passed', 0)}/{s.get('total', 0)}  {ch}")


def run(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="ik-local-ai-cli tune", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def cmd(name, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--json", action="store_true")
        return p
    cmd("guide", "the tuning loop")
    p = cmd("knobs", "settings a preset can change")
    p.add_argument("preset")
    p = cmd("trial", "measure a preset (with changes) on test ports")
    p.add_argument("preset")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="setting id or engine env var; repeat")
    p.add_argument("--tests", default=",".join(DEFAULT_TESTS), help=f"comma list of {', '.join(TESTS)}")
    p.add_argument("--prompt-tokens", type=int, default=4096, help="prompt length for the speed test (default 4096)")
    p.add_argument("--gen-tokens", type=int, default=256, help="tokens generated per speed run (default 256)")
    p.add_argument("--repeat", type=int, default=2, help="speed runs; the median is reported (default 2)")
    p.add_argument("--needle-tokens", type=int, default=0, help="prompt length for the recall test (default: --prompt-tokens)")
    p.add_argument("--agent", default="", help="who runs the trial (recorded)")
    p.add_argument("--note", default="", help="why this trial (recorded)")
    p.add_argument("--ports", default="28741,28742", help="PROVIDER,ENGINE test ports (default 28741,28742)")
    p.add_argument("--load-timeout", type=float, default=900)
    p.add_argument("--request-timeout", type=float, default=900,
                   help="seconds per test request (raise it for deep needles: a 1M-token prefill takes many minutes)")
    p.add_argument("--allow-busy-gpu", action="store_true", help="run although another engine holds the GPU")
    p = cmd("trials", "past trials")
    p.add_argument("--engine", default="")
    p.add_argument("--preset", default="")
    p.add_argument("--model", default="")
    p = cmd("show", "one trial in full")
    p.add_argument("trial")
    p = cmd("save", "save a trial as an AI-tuned preset")
    p.add_argument("trial")
    p.add_argument("--agent", required=True, help="who tuned it, e.g. \"Claude Opus 5 via Hermes\"")
    p.add_argument("--name", default="", help="what it is for (Agents, Long context); default: the base preset's")
    p.add_argument("--id", default="", help="preset id (default: derived, ends in -ai; the same id replaces it)")
    p.add_argument("--notes", default="", help="why these settings (shown in the preset)")
    p.add_argument("--baseline", default="", help="trial id of the untuned baseline (recorded for comparison)")
    p.add_argument("--force", action="store_true", help="save although some tests failed (noted in the preset)")
    cmd("list", "AI-tuned presets")
    p = cmd("remove", "delete an AI-tuned preset")
    p.add_argument("preset")
    a = ap.parse_args(argv[1:] if argv[:1] == ["tune"] else argv)
    try:
        return _run(a)
    except (TrialError, OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}) if a.json else f"error: {exc}", file=sys.stderr)
        return 1


def _run(a) -> int:
    if a.cmd == "guide":
        _out(a, {"guide": GUIDE}, GUIDE)
        return 0
    if a.cmd == "trials":
        rs = trials(a.engine, a.preset, a.model)
        _out(a, rs, "\n".join(_row(r) for r in rs) or "no trials yet")
        return 0
    if a.cmd == "show":
        print(json.dumps(get_trial(a.trial), indent=1))
        return 0
    ctx = Context()
    if a.cmd == "knobs":
        found = ctx.find_preset(a.preset)
        if not found:
            raise TrialError(f"unknown preset '{a.preset}'")
        eng, _, p = found
        m = eng.models.get(p.model)
        ps = ms.params(eng, m, ctx.cfg.models_dir) if m else []
        f = ms.estimate(ctx, eng, m, dict(p.env)) if m else None
        rows = [{**asdict(x), "current": p.env.get(x.env, "")} for x in ps]
        data = {"preset": p.id, "title": p.name, "engine": eng.id, "model": p.model, "env": p.env, "knobs": rows,
                "estimate": {"vram_gib": round(f.vram_gib, 2), "plan_gib": round(f.plan_gib, 2), "fits": f.comfortable}
                if f else None,
                "measured": {"vram_gib": p.vram_gib, "decode_tps": p.decode_tps, "prefill_tps": p.prefill_tps},
                "engine_env_note": "Engine env vars in CAPITALS not listed here can be set too (see "
                                   f"engines/{eng.id}/README.md); they are passed through unchecked.",
                "ai_tuned": p.tuning or None}
        _out(a, data, f"{p.name}  ({eng.name} preset {p.id})\n" + "\n".join(
            f"  {x.id:<12} {x.env:<16} = {p.env.get(x.env, '') or '(default ' + (x.default or 'engine') + ')':<16} "
            f"{x.label}" + (f"  [{'|'.join(c or 'default' for c in x.choices)}]" if x.choices else "")
            + (f"  [{x.min}..{x.max}]" if x.max else "") + (f"\n{'':16}affects: {x.affects}" if x.affects else "")
            for x in ps)
            + (f"\n  estimate: ~{f.vram_gib:.1f} GiB of {f.plan_gib:.1f} planned" if f else "")
            + f"\n  {data['engine_env_note']}")
        return 0
    if a.cmd == "trial":
        try:
            pp, ep = (int(x) for x in a.ports.split(","))
        except ValueError:
            raise TrialError("--ports takes PROVIDER,ENGINE, e.g. 28741,28742") from None
        if 18740 <= pp <= 18760 or 18740 <= ep <= 18760:
            raise TrialError("ports 18740-18760 belong to the user's UI and servers; use test ports (28741,28742)")
        tests = [t.strip() for t in a.tests.split(",") if t.strip()]
        bad = [t for t in tests if t not in TESTS]
        if bad:
            raise TrialError(f"unknown tests {bad} (have {', '.join(TESTS)})")
        say = (lambda s: print(s, file=sys.stderr, flush=True)) if a.json else (lambda s: print(s, flush=True))
        r = run_trial(ctx, a.preset, _kv(a.set), tests, a.prompt_tokens, a.gen_tokens, a.repeat, a.needle_tokens,
                      a.agent, (pp, ep), a.load_timeout, request_timeout=a.request_timeout,
                      allow_busy_gpu=a.allow_busy_gpu, note=a.note, say=say)
        _out(a, r, _row(r) + (f"\n  cause: {r['cause']}" if r.get("cause") else "")
             + (f"\n  load {r['load_s']} s" if r.get("load_s") else "") + f"\n  saved: {r['log'][:-4]}.json")
        return 0 if r["status"] == "ok" else 1
    if a.cmd == "save":
        pid, path, r = save(ctx, a.trial, a.agent, a.name, a.id, a.notes, a.baseline, a.force)
        found = ctx.find_preset(pid)
        p = found[2] if found else None
        _out(a, {"preset": pid, "title": p.name if p else pid, "provider_model": p.model_key if p else "",
                 "file": str(path), "tuning": p.tuning if p else {}, "env": r["env"]},
             f"Saved AI-tuned preset {pid}: {p.name if p else ''}\n  file: {path}\n"
             f"  provider model id: {p.model_key if p else ''}\n  check it: ik-local-ai-cli tune trial {pid}")
        return 0
    if a.cmd == "list":
        rows = [{"id": p.id, "engine": e.id, "title": p.name, "model_key": p.model_key, "tuning": p.tuning,
                 "decode_tps": p.decode_tps, "prefill_tps": p.prefill_tps, "vram_gib": p.vram_gib}
                for e, _, p in ctx.presets() if p.ai_tuned]
        _out(a, rows, "\n".join(f"{r['id']:<40} {r['title']}\n    by {r['tuning'].get('agent')} on {r['tuning'].get('at')}"
                                f" from {r['tuning'].get('base_preset')} ({r['tuning'].get('changes')}); decode "
                                f"{r['decode_tps']} tok/s, prefill {r['prefill_tps']} tok/s, VRAM {r['vram_gib']} GiB"
                                for r in rows) or "no AI-tuned presets")
        return 0
    if a.cmd == "remove":
        path = remove(ctx, a.preset)
        _out(a, {"removed": a.preset, "file": str(path)}, f"Removed AI-tuned preset {a.preset} from {path}")
        return 0
    return 2
