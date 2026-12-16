"""ik-local-ai-cli entry point: terminal UI by default, --headless to run a preset."""
from __future__ import annotations

import argparse
import sys

from . import __version__


def parse(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="ik-local-ai-cli",
        description="Run local LLM engines on your GPU: terminal UI, or headless with --headless.",
        epilog="examples:\n"
               "  ik-local-ai-cli                                  open the terminal UI\n"
               "  ik-local-ai-cli --preset xe-single               open the UI with a preset selected\n"
               "  ik-local-ai-cli --headless --preset xe-agents    serve a preset in the foreground\n"
               "  ik-local-ai-cli --headless                       model provider only: loads models on request\n"
               "  ik-local-ai-cli --headless --engine xe-serve --model qwen4-35b-a3b-xebit4.3 --idle 1h\n"
               "  ik-local-ai-cli --list presets                   presets for the selected GPU\n"
               "  ik-local-ai-cli --list provider                  models the provider offers (/v1/models)\n"
               "\nThe UI and --headless also serve the model provider: an OpenAI-compatible\n"
               "endpoint (default http://127.0.0.1:18740/v1) that lists every ready preset as a\n"
               "model and loads the requested one on demand.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headless", action="store_true",
                    help="no UI: serve in the foreground (the provider; plus a preset if given)")
    ap.add_argument("--preset", metavar="ID", help="preset id (default or _custom.toml); see --list presets")
    ap.add_argument("--engine", metavar="ID", help="engine id; picks its default preset for the GPU")
    ap.add_argument("--model", metavar="ID", help="with --engine: a preset that uses this model manifest")
    ap.add_argument("--gpu", metavar="ID", help="GPU id from gpus.toml (default: the selected one)")
    ap.add_argument("--idle", metavar="DUR", help="auto-unload after DUR without requests: off, 15, 30m, 2h, 1h30m")
    ap.add_argument("--force", action="store_true", help="run even if the engine is not supported on the GPU")
    ap.add_argument("--quiet", action="store_true", help="headless: do not mirror the engine log to stdout")
    ap.add_argument("--list", choices=["presets", "engines", "models", "gpus", "provider"], metavar="WHAT",
                    help="print presets | engines | models | gpus | provider and exit")
    ap.add_argument("--version", action="version", version=f"ik-local-ai-cli {__version__}")
    a = ap.parse_args(argv)
    if a.model and not a.engine:
        ap.error("--model needs --engine")
    if a.preset and a.engine:
        ap.error("use --preset or --engine, not both")
    return a


def main(argv: list[str] | None = None) -> int:
    args = parse(sys.argv[1:] if argv is None else argv)
    if args.list:
        from .headless import list_items
        return list_items(args.list)
    if args.headless:
        from .headless import run
        return run(args)
    from .app import main as ui
    ui(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
