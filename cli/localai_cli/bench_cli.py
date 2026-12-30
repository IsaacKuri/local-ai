"""`ik-local-ai-cli bench`: the official benchmark, memory speed, energy, and the scores of the benchmark page.

  ik-local-ai-cli bench official PROFILE  the same tests for every model, on their own ports (stop running models first)
  ik-local-ai-cli bench results [ID]      your official results; with an ID all of one
  ik-local-ai-cli bench publish ID        the address of the filled-in form on GitHub; --pr writes the file for a pull request
  ik-local-ai-cli bench energy            kWh and tokens per watt of your sessions
  ik-local-ai-cli bench memory            measure (about 10 seconds; stop running models first)
  ik-local-ai-cli bench memory --show     the last result, without measuring
  ik-local-ai-cli bench scores            the leaderboard (run benchmarks on the page: Benchmarks in the UI)

Takes --json. Exit code 0 = done, 1 = error or a model is running, 2 = usage.
"""
from __future__ import annotations

import sys
import time
from dataclasses import asdict

from . import cliutil
from . import entries, membench, official, power
from . import recommend as rec
from .config import DATA_DIR, Context


def run(argv: list[str]) -> int:
    ap = cliutil.parser("bench", __doc__)
    cmds = ap.add_subparsers(dest="cmd", required=True)
    cliutil.cmd(cmds, "scores", "the leaderboard")
    p = cliutil.cmd(cmds, "official", "the official benchmark of a profile", "profile")
    p.add_argument("--force", action="store_true", help="also when the engine is experimental on this GPU")
    p = cliutil.cmd(cmds, "results", "your official results")
    p.add_argument("id", nargs="?", default="")
    p = cliutil.cmd(cmds, "publish", "share an official result; nothing is sent by this command", "id")
    p.add_argument("--pr", action="store_true", help="write it to benchmarks/ in this clone, for a pull request")
    p = cliutil.cmd(cmds, "energy", "energy per session")
    p.add_argument("--last", type=int, default=20, help="how many sessions (default 20)")
    p = cliutil.cmd(cmds, "memory", "VRAM, RAM and disk read speed")
    p.add_argument("--show", action="store_true", help="print the last result instead of measuring")
    return cliutil.guarded(_run, ap.parse_args(argv[1:] if argv[:1] == ["bench"] else argv))


def _run(a) -> int:
    if a.cmd == "energy":
        return _energy(a)
    if a.cmd == "results":
        if a.id:
            r = official.find(a.id)
            return cliutil.out(a, r, f"{r['id']}\n{official.report(r)}")
        rs = official.results()
        return cliutil.out(a, rs, "\n".join(f"{r['id']}\n    {r['decode_tps']:.1f} tok/s · prefill {r['prefill_tps']:,.0f} · {official.tests_text(r)} · "
                                            f"{official.watt_text(r, 'both')} tok/W · {r['profile']['title']}" for r in rs) or "No results yet.")
    if a.cmd == "publish":
        return _publish(a, official.find(a.id))
    ctx = Context()
    if a.cmd == "official":
        say = lambda s: print(s, file=sys.stderr if a.json else sys.stdout, flush=True)
        r = official.run(ctx, a.profile, say, a.force)
        return cliutil.out(a, r, f"\n{official.report(r)}\n\nSaved as {r['id']}\nShare it: ik-local-ai-cli bench publish {r['id']}")
    if a.cmd == "scores":
        return _scores(a, ctx)
    if a.show:
        s = membench.load(ctx.gpu)
        if not s:
            raise ValueError("nothing measured yet for this GPU: run `ik-local-ai-cli bench memory`")
    else:
        if why := membench.busy(ctx):
            raise ValueError(why)
        s = membench.run(ctx, on_stage=lambda n: None if a.json else print(f"measuring {n}…", file=sys.stderr))
    rows = rec.speed_rows(ctx, rec.entries(ctx, rec.system_info(ctx)), s)
    cliutil.out(a, {**asdict(s), "models": [asdict(r) for r in rows]}, "\n".join(rec.speed_lines(s) + [""] + rec.speed_table(rows)))
    return 0


def _publish(a, r: dict) -> int:
    if a.pr:
        path = official.add(r)
        rel = path.relative_to(official.REPO_ROOT)
        card = " + ".join(c["name"] for c in r["cards"])
        return cliutil.out(a, {"file": str(path)}, f"Written: {rel}, and the table in benchmarks/README.md.\n"
                           "Commit both on a branch and open a pull request with these lines in its description:\n\n"
                           f"- **Graphics card:** {card}\n- **Driver version:** {r['cards'][0]['driver']}\n- **System:** {r['system']['platform']}")
    url = official.issue_url(r)
    return cliutil.out(a, {"url": url, "result": r}, f"{official.report(r)}\n\nThis opens the filled-in form. It is sent when you press Submit there:\n\n{url}")


def _energy(a) -> int:
    rows = power.load_sessions()
    total = sum(s["kwh"] for s in rows)
    lines = [f"{'Started':<17}{'Hours':>6}{'kWh':>9}{'Tokens':>12}{'Tok/W':>7}  Model"]
    lines += [f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(s['started'])):<17}{s['seconds'] / 3600:>6.1f}{s['kwh']:>9.4f}{s['tokens']:>12,}"
              f"{s['tokens_per_watt'] or 0:>7.2f}  {s['title']}" for s in rows[:a.last]]
    lines += ["", f"All {len(rows)} sessions: {total:.3f} kWh, {sum(s['tokens'] for s in rows):,} tokens",
              "Tok/W counts the energy while the model worked; kWh also the time it waited."]
    return cliutil.out(a, {"sessions": rows[:a.last], "kwh": total}, "\n".join(lines) if rows else "No sessions yet: they are saved when a model is unloaded.")


def _scores(a, ctx: Context) -> int:
    from .bench.runner import Runner
    rows = Runner(f"http://127.0.0.1:{ctx.cfg.provider_port}/v1", DATA_DIR / "bench").leaderboard(
        models=[{"id": e.id, "aliases": e.aliases} for e in entries.catalog(ctx)])

    def score(s: dict | None) -> str:
        return "-" if not s else f"{s['score']:.1f}" + (f" ({s['done']}/{s['total']})" if s["done"] < s["total"] else "")
    lines = [f"{'Single':>14}{'Agentic':>14}  Model"]
    lines += [f"{score(r['single']):>14}{score(r['agentic']):>14}  {r['model']}{'  · ' + r['settings'] if r['settings'] else ''}" for r in rows]
    cliutil.out(a, {"rows": rows}, "\n".join(lines) if rows else "No results yet.")
    return 0
