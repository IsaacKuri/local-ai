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
               "  ik-local-ai-cli --list recommend                 what to run on this machine, per application\n"
               "  ik-local-ai-cli engine status llama-cpp            an engine: version, deps, presets (engine --help)\n"
               "  ik-local-ai-cli provider key new laptop           an API key for the provider (provider --help)\n"
               "  ik-local-ai-cli tune guide                        let an AI agent measure and tune presets\n"
               "  ik-local-ai-cli logs xe-serve --errors            an engine's error history (logs --help)\n"
               "  ik-local-ai-cli bench memory                      VRAM, RAM and disk speed, and what it allows\n"
               "  ik-local-ai-cli --versions                       releases of this CLI in your channel\n"
               "  ik-local-ai-cli --update                         newest release in your channel (changelog first)\n"
               "  ik-local-ai-cli --rollback [0.1.0-beta.1]        previous version, or a specific one\n"
               "\nguided model setup and settings (each has --help and --json):\n"
               "  ik-local-ai-cli model guide                      the steps (engine, model, fit, preset)\n"
               "  ik-local-ai-cli model search gemma-4-E4B         GGUF repos on Hugging Face\n"
               "  ik-local-ai-cli model add llama-cpp unsloth/gemma-4-E4B-it-GGUF:Q4_K_M --download\n"
               "  ik-local-ai-cli model preset llama-cpp gemma-4-e4b-it-q4_k_m\n"
               "  ik-local-ai-cli profile set xe-single --set context=65536\n"
               "  ik-local-ai-cli settings safeguards --keep-vram 2 --keep-ram off\n"
               "  ik-local-ai-cli settings export ~/ik-local-ai-settings.zip\n"
               "\nThe UI and --headless also serve the model provider: an OpenAI-compatible\n"
               "endpoint (default http://127.0.0.1:18740/v1) that lists every ready preset as a\n"
               "model and loads the requested one on demand.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--headless", action="store_true",
                    help="no UI: serve in the foreground (the provider; plus a preset if given)")
    ap.add_argument("--preset", metavar="ID", help="profile (preset) id; see --list presets")
    ap.add_argument("--engine", metavar="ID", help="engine id; picks its default preset for the GPU")
    ap.add_argument("--model", metavar="ID", help="with --engine: a preset that uses this model manifest")
    ap.add_argument("--gpu", metavar="ID", help="GPU id from gpus.toml (default: the selected one)")
    ap.add_argument("--idle", metavar="DUR", help="auto-unload after DUR without requests: off, 15, 30m, 2h, 1h30m")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="headless with --preset: change a setting for this run only (setting id or env var); "
                         "used by `tune trial`")
    ap.add_argument("--exit-on-crash", action="store_true",
                    help="headless: exit (code 1) when the preset's engine crashes, also while serving the provider")
    ap.add_argument("--force", action="store_true", help="run even if the engine is not supported on the GPU")
    ap.add_argument("--quiet", action="store_true", help="headless: do not mirror the engine log to stdout")
    ap.add_argument("--list", choices=["presets", "engines", "models", "gpus", "provider", "recommend"], metavar="WHAT",
                    help="print presets | engines | models | gpus | provider | recommend and exit")
    ap.add_argument("--version", action="version", version=f"ik-local-ai-cli {__version__}")
    up = ap.add_argument_group("versions of ik-local-ai-cli itself")
    up.add_argument("--versions", action="store_true", help="list releases in the channel and exit")
    up.add_argument("--update", nargs="?", const="", metavar="VERSION",
                    help="switch to the newest release in the channel, or to VERSION (shows the changelog first)")
    up.add_argument("--rollback", nargs="?", const="", metavar="VERSION",
                    help="go back to the previous version, or to VERSION")
    up.add_argument("--channel", choices=["stable", "rc", "beta"],
                    help="release channel to follow (saved): stable, rc (+stable) or beta (everything)")
    up.add_argument("--yes", action="store_true", help="accept the changelog without asking")
    up.add_argument("--force-detach", action="store_true", help="also switch a development clone that is on a branch")
    a = ap.parse_args(argv)
    if a.model and not a.engine:
        ap.error("--model needs --engine")
    if a.preset and a.engine:
        ap.error("use --preset or --engine, not both")
    return a


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "provider":                  # API keys and LAN access (provider_cli.py)
        from .provider_cli import run as provider_run
        return provider_run(argv)
    if argv and argv[0] == "tune":                      # AI tuning trials and AI-tuned presets (tune_cli.py)
        from .tune_cli import run as tune_run
        return tune_run(argv)
    if argv and argv[0] == "engine":                    # engines without the UI (engine_cli.py)
        from .engine_cli import run as engine_run
        return engine_run(argv)
    if argv and argv[0] == "bench":                     # memory speed (bench_cli.py)
        from .bench_cli import run as bench_run
        return bench_run(argv[1:])
    if argv and argv[0] == "logs":                      # persistent engine logs (logs_cli.py)
        from .logs_cli import run as logs_run
        return logs_run(argv)
    if argv and argv[0] in ("model", "profile", "settings"):   # model setup, profiles, settings (setup_cli.py)
        from .setup_cli import run as setup_run
        return setup_run(argv)
    args = parse(argv)
    if args.versions or args.update is not None or args.rollback is not None:
        from .selfupdate import run_cli
        action = "versions" if args.versions else "update" if args.update is not None else "rollback"
        return run_cli(action, args.update or args.rollback or None, args.channel, args.yes, args.force_detach)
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
