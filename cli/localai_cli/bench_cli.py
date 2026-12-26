"""`ik-local-ai-cli bench`: the memory speed of this machine, and the scores of the benchmark page.

  ik-local-ai-cli bench memory            measure (about 10 seconds; stop running models first)
  ik-local-ai-cli bench memory --show     the last result, without measuring
  ik-local-ai-cli bench scores            the leaderboard (run benchmarks on the page: Benchmarks in the UI)

Takes --json. Exit code 0 = done, 1 = error or a model is running, 2 = usage.
"""
from __future__ import annotations

import sys
from dataclasses import asdict

from . import cliutil
from . import entries, membench
from . import recommend as rec
from .config import DATA_DIR, Context


def run(argv: list[str]) -> int:
    ap = cliutil.parser("bench", __doc__)
    cmds = ap.add_subparsers(dest="cmd", required=True)
    cliutil.cmd(cmds, "scores", "the leaderboard")
    p = cliutil.cmd(cmds, "memory", "VRAM, RAM and disk read speed")
    p.add_argument("--show", action="store_true", help="print the last result instead of measuring")
    return cliutil.guarded(_run, ap.parse_args(argv[1:] if argv[:1] == ["bench"] else argv))


def _run(a) -> int:
    ctx = Context()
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
