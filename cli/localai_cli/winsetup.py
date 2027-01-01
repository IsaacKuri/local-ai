"""Set up ik-local-ai-cli on Windows: what install.ps1 runs once Python is there. install.sh does this on Linux and WSL2.

    python -m localai_cli.winsetup install [--models-dir DIR] [--yes]
    python -m localai_cli.winsetup gpus | status | uninstall [--purge] [--yes]
    python -m localai_cli.winsetup service [install|remove|start|stop|restart|status]
"""
from __future__ import annotations

import argparse
import ctypes
import fnmatch
import json
import os
import shutil
import sys
from pathlib import Path

from . import __version__, winservice
from .config import CLI_DIR, CONFIG_DIR, CONFIG_FILE, GPU_DB_DIR, GPUS_FILE, Gpu, load_gpus, load_user_config, write_atomic
from .platforms import HOST

VENDORS = {"8086": "intel", "10de": "nvidia", "1002": "amd"}
COMMAND = "ik-local-ai-cli"


# ------------------------------------------------------------------- cards --
def _rows(name: str) -> list[list[str]]:
    lines = (GPU_DB_DIR / name).read_text(encoding="utf-8").splitlines()
    return [ln.split("\t") for ln in lines if ln and not ln.startswith("#")]


def resolve(pci: str, name: str, vram_bytes: int) -> tuple[Gpu, bool]:
    """(the card, whether gpu-db knows exactly this one). Otherwise its architecture is guessed from the id's family."""
    ven, _, dev = pci.partition(":")
    vram = (vram_bytes + 2**29) // 2**30
    for v, d, vendor, arch, family, kind, gib, label, profile in _rows("known-gpus.tsv"):
        if (v, d) == (ven, dev):                     # 0 GiB: cards with different memory share this id
            return Gpu("", vendor, label, arch, pci, 0, family, kind, int(gib) or vram, "" if profile == "-" else profile), True
    for v, pattern, arch, family, *kind in _rows("pci-families.tsv"):
        if v == ven and fnmatch.fnmatchcase(dev, pattern):
            return Gpu("", VENDORS[ven], name, arch, pci, 0, family, kind[0] if kind else "discrete", vram), False
    return Gpu("", VENDORS[ven], name, "unknown", pci, 0, "unknown", "discrete", vram), False


def find_cards() -> list[tuple[Gpu, bool]]:
    out: list[tuple[Gpu, bool]] = []
    for pci, name, vram in HOST.graphics_cards():
        if pci.partition(":")[0] not in VENDORS:     # virtual and remote displays
            continue
        g, known = resolve(pci, name, vram)
        g.nth = sum(o.pci == pci for o, _ in out)
        g.name += f" #{g.nth + 1}" if g.nth else ""
        out.append((g, known))
    own = [c for c in out if c[0].kind != "integrated"]          # graphics in the processor only when there is nothing else
    for i, (g, _) in enumerate(own or out):
        g.id = f"gpu{i}"
    return own or out


def save_cards(cards: list[Gpu], selected: str) -> None:
    text = [f"# {GPUS_FILE.name}: which GPU is which. Written by install.ps1; run '{HOST.installer} gpus' to detect again, or edit by hand",
            "# (arch must be one of gpu-db/archs.tsv, so that engines pick the right build and presets).",
            f"selected = {json.dumps(selected)}"]
    for g in cards:
        text += ["", "[[gpu]]"] + [f"{k:<8} = {json.dumps(getattr(g, k), ensure_ascii=False)}" for k in
                                   ("id", "vendor", "pci", "nth", "name", "arch", "family", "kind", "vram_gib", "profile", "detected")]
    write_atomic(GPUS_FILE, "\n".join(text) + "\n")


def gpus() -> None:
    cards = find_cards()
    if not cards:
        print("No Intel, NVIDIA or AMD graphics card found. Engines can't start until one is registered.")
        return
    before = {g.pci + str(g.nth): g for g in load_gpus()[0]}
    chosen = load_gpus()[1]
    keep = next((k for k, g in before.items() if g.id == chosen), "")
    for g, known in cards:
        if not known and (old := before.get(g.pci + str(g.nth))) and old.arch != "unknown":
            g.arch, g.family = old.arch, old.family              # corrected by hand before
        print(f"  {g.name}  [{g.pci}]  {g.vendor}/{g.arch}, {g.kind}, {g.vram_gib:g} GiB" + ("" if known else "  (architecture guessed: check gpus.toml)"))
    best = max((g for g, _ in cards), key=lambda g: (g.pci + str(g.nth) == keep, g.kind != "integrated", g.vram_gib))
    save_cards([g for g, _ in cards], best.id)
    print(f"Saved {GPUS_FILE} (used by default: {best.name})")


# ----------------------------------------------------------------- command --
def add_command() -> None:
    """The folder with the launcher goes on the PATH. A launcher elsewhere would have to name this folder, and a .cmd file
    can't hold every letter a path can."""
    _user_path(add=str(CLI_DIR))
    print(f"Command: {CLI_DIR / COMMAND}.cmd")


def _user_path(add: str = "", drop: str = "") -> None:
    """Change the PATH of this user, and tell running programs, so that new terminals have it."""
    import winreg
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ | winreg.KEY_WRITE) as k:
        try:
            value, kind = winreg.QueryValueEx(k, "Path")
        except FileNotFoundError:
            value, kind = "", winreg.REG_EXPAND_SZ
        parts = [p for p in value.split(";") if p]
        same = lambda a, b: os.path.normcase(a.rstrip("\\")) == os.path.normcase(b.rstrip("\\"))
        new = [p for p in parts if not (drop and same(p, drop))]
        new += [add] if add and not any(same(p, add) for p in parts) else []
        if new == parts:
            return
        winreg.SetValueEx(k, "Path", 0, kind, ";".join(new))
    ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x1A, 0, "Environment", 2, 2000, None)      # WM_SETTINGCHANGE to everyone
    print("Your PATH was changed: open a new terminal to use the command by its name." if add else "Removed the PATH entry.")


# ---------------------------------------------------------------- settings --
def config(models_dir: str, yes: bool) -> None:
    same = lambda d: os.path.normcase(os.path.abspath(os.path.expanduser(d)))
    if CONFIG_FILE.is_file() and (not models_dir or same(models_dir) == same(load_user_config().models_dir)):
        print(f"Kept {CONFIG_FILE} (models in {load_user_config().models_dir})")
        return
    if CONFIG_FILE.is_file():
        raise SystemExit(f"error: {CONFIG_FILE} is there already: change models_dir in it, or in the app")
    where = models_dir or str(Path.home() / "models")
    if not models_dir and not yes and sys.stdin.isatty():
        print("Model files are large (15-40 GB each).")
        where = input(f"Folder for models [{where}]: ").strip() or where
    d = Path(os.path.abspath(os.path.expanduser(where)))
    d.mkdir(parents=True, exist_ok=True)
    write_atomic(CONFIG_FILE, f"# Written by install.ps1 (safe to edit).\nmodels_dir = {json.dumps(str(d), ensure_ascii=False)}\n\n"
                 "# Model provider: one OpenAI-compatible endpoint (http://127.0.0.1:<port>/v1) that lists every ready preset as a\n"
                 "# model and loads the requested one. 0 = off.\n[provider]\nport = 18740\n")
    print(f"Saved {CONFIG_FILE} (models in {d}, {shutil.disk_usage(d).free >> 30} GiB free)")


def status() -> None:
    cards, chosen = load_gpus()
    print(f"ik-local-ai-cli {__version__} in {CLI_DIR.parent}")
    print(f"Settings  {CONFIG_FILE}" + ("" if CONFIG_FILE.is_file() else f" (missing: run {HOST.installer})"))
    print(f"Models    {load_user_config().models_dir}")
    for g in cards:
        print(f"GPU       {'*' if g.id == chosen else ' '} {g.id} {g.label}, {g.vram_gib:g} GiB")
    print(f"Command   {CLI_DIR / COMMAND}.cmd" + ("" if shutil.which(COMMAND) else "; not on the PATH of this terminal"))
    print(f"Service   {winservice.status()}")


def uninstall(purge: bool, yes: bool) -> None:
    print(f"Removes the background service and the {COMMAND} command from your PATH" + (f", and your settings in {CONFIG_DIR}" if purge else "") +
          ".\nKeeps engines (remove them in the app first), models and this folder.")
    if not yes and input("Continue? [y/N] ").strip().lower() != "y":
        raise SystemExit("aborted")
    winservice.command("remove")
    _user_path(drop=str(CLI_DIR))
    if purge:
        shutil.rmtree(CONFIG_DIR, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(prog=HOST.installer)
    ap.add_argument("what", choices=["install", "gpus", "status", "uninstall", "service"])
    ap.add_argument("action", nargs="?", choices=winservice.ACTIONS, default="install")
    ap.add_argument("--models-dir", default="")
    ap.add_argument("--purge", action="store_true")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    if a.what == "service":                  # before prepare(), which would end the service with this process
        return winservice.command(a.action)
    HOST.prepare()
    if a.what == "install":
        gpus()
        config(a.models_dir, a.yes)
        add_command()
        print(f"\nDone. Start it with {COMMAND}, then open Engine settings to install an engine.")
        print(f"To run the provider in the background from sign-in on: {HOST.service.format('install')}")
    elif a.what == "uninstall":
        uninstall(a.purge, a.yes)
    else:
        {"gpus": gpus, "status": status}[a.what]()


if __name__ == "__main__":
    main()
