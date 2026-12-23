"""What the `ik-local-ai-cli <group> …` commands share: output, errors, arguments, waiting for a job."""
from __future__ import annotations

import json
import sys
import time
from typing import Callable

from .config import Context, Engine
from .jobs import Job, JobRunner


def out(a, data, text: str) -> None:
    print(json.dumps(data, indent=1, default=str) if a.json else text)


def guarded(run: Callable, a) -> int:
    """run(a) with its errors as one line, or as {"error": …} with --json. Exit code 1."""
    try:
        return run(a)
    except SystemExit as exc:
        if not isinstance(exc.code, str):
            raise
        msg = exc.code
    except (OSError, ValueError, RuntimeError) as exc:
        msg = str(exc)
    print(json.dumps({"error": msg}) if getattr(a, "json", False) else f"error: {msg}", file=sys.stderr)
    return 1


def engine(ctx: Context, eid: str) -> Engine:
    have = {e.id: e for e in ctx.engines.values() if not e.scaffold}
    if eid not in have:
        raise ValueError(f"unknown engine '{eid}' (engines: {', '.join(have)})")
    return have[eid]


def kv(items: list[str] | None) -> dict[str, str]:
    """--set KEY=VALUE, repeated."""
    pairs = {}
    for it in items or []:
        k, eq, v = it.partition("=")
        if not eq:
            raise ValueError(f"expected KEY=VALUE, got '{it}'")
        pairs[k.strip()] = v.strip()
    return pairs


def run_job(eng: Engine, title: str, log, fn: Callable, tick: Callable[[Job], str] | None = None, every: float = 5) -> Job:
    """Run a job to its end, printing `tick(job)` every few seconds."""
    runner = JobRunner()
    runner.source = "cli"
    job = runner.start(eng.id, title, log, fn)
    if isinstance(job, str):
        raise ValueError(job)
    last = 0.0
    while job.status == "running":
        time.sleep(1)
        if tick and time.time() - last > every:
            last = time.time()
            print("  " + tick(job), flush=True)
    return job
