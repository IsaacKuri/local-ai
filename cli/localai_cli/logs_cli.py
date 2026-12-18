"""`ik-local-ai-cli logs`: read the persistent engine logs (engines/<id>/logs/engine.log + rotated files).

  ik-local-ai-cli logs                         every engine: log size and its last 5 errors
  ik-local-ai-cli logs <engine>                last 100 lines of that engine's history
  ik-local-ai-cli logs <engine> --errors       only error lines (E)
  ik-local-ai-cli logs <engine> --source server --since "2026-12-17 18:00" -n 500
  ik-local-ai-cli logs <engine> --path         print the log file paths (newest first)
  add --json for machine-readable output
"""
from __future__ import annotations

import argparse
import json
import sys

from . import enginelog
from .config import load_engines


def parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="ik-local-ai-cli logs", description=__doc__.split("\n")[0],
                                 epilog="\n".join(__doc__.splitlines()[2:]),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine", nargs="?", help="engine id (default: a summary of every engine)")
    ap.add_argument("--errors", "-e", action="store_true", help="only error lines")
    ap.add_argument("--source", "-s", help="only this source: server, build, download, verify, uninstall")
    ap.add_argument("--since", help='only entries at or after this time, "YYYY-MM-DD[ HH:MM[:SS]]"')
    ap.add_argument("-n", "--lines", type=int, default=100, help="how many entries (default 100)")
    ap.add_argument("--path", action="store_true", help="print the log file paths and exit")
    ap.add_argument("--json", action="store_true", help="JSON output")
    return ap.parse_args(argv)


def _size(n: int) -> str:
    return f"{n / 2**20:.1f} MiB" if n >= 2**20 else f"{n / 1024:.0f} KiB"


def run(argv: list[str]) -> int:
    args = parse(argv[1:] if argv[:1] == ["logs"] else argv)
    engines = {e.id: e for e in load_engines().values() if not e.scaffold}
    if args.engine and args.engine not in engines:
        print(f"unknown engine '{args.engine}' (known: {', '.join(sorted(engines))})", file=sys.stderr)
        return 1
    cap = f"{enginelog.max_bytes() / 2**20:.0f} MiB x {enginelog.keep_files()} files"

    if not args.engine:                                           # summary of every engine
        rows = []
        for eid, eng in sorted(engines.items()):
            path = eng.log_dir / enginelog.NAME
            fs = enginelog.files(path)
            errs = enginelog.read(path, errors_only=True, limit=5)
            rows.append({"engine": eid, "path": str(path), "files": [str(f) for f in fs],
                         "bytes": sum(f.stat().st_size for f in fs), "errors": [str(e) for e in errs]})
        if args.json:
            print(json.dumps({"cap": cap, "engines": rows}, indent=2))
            return 0
        print(f"Engine logs (each file up to {cap}):")
        for r in rows:
            print(f"\n{r['engine']}: {_size(r['bytes'])} in {len(r['files'])} file(s)  {r['path']}")
            for e in r["errors"] or ["(no errors logged)"]:
                print(f"  {e}")
        return 0

    path = engines[args.engine].log_dir / enginelog.NAME
    if args.path:
        fs = enginelog.files(path) or [path]
        print(json.dumps([str(f) for f in fs]) if args.json else "\n".join(str(f) for f in fs))
        return 0
    entries = enginelog.read(path, errors_only=args.errors, source=args.source, since=args.since, limit=args.lines)
    if args.json:
        print(json.dumps([{"time": e.time, "level": e.level, "source": e.source, "text": e.text,
                           "file": str(e.file)} for e in entries], indent=2))
        return 0
    if not entries:
        print(f"(nothing logged{' matching' if args.errors or args.source or args.since else ''} in {path})")
        return 0
    for e in entries:
        print(e)
    return 0
