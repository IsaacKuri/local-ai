"""`ik-local-ai-cli bench memory`: how fast this machine reads VRAM, RAM and the models disk, and what that allows.

  ik-local-ai-cli bench memory            measure (about 10 seconds; stop running models first)
  ik-local-ai-cli bench memory --show     the last result, without measuring

Takes --json. Exit code 0 = done, 1 = error or a model is running, 2 = usage.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict

from . import cliutil
from . import membench
from . import recommend as rec
from .config import Context


def run(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="ik-local-ai-cli bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    p = ap.add_subparsers(dest="cmd", required=True).add_parser("memory", help="VRAM, RAM and disk read speed")
    p.add_argument("--show", action="store_true", help="print the last result instead of measuring")
    p.add_argument("--json", action="store_true")
    return cliutil.guarded(_run, ap.parse_args(argv[1:] if argv[:1] == ["bench"] else argv))


def _run(a) -> int:
    ctx = Context()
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
