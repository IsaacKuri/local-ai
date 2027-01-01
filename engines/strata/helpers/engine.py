#!/usr/bin/env python3
"""engines/strata/helpers/engine.py — Strata engine module helper.

Strata (https://github.com/Niko1221/Strata) ships a Terminal (`strata` CLI) that downloads a signed, prebuilt engine for the
card and the models. This helper installs that Terminal pinned to a release, then drives it: models land in <models>/strata,
the server listens on HOST:PORT.

Usage:  ./engine.py <command>
  install [ref]    install the Strata Terminal of release <ref> (tag like v0.2.33, or "latest")
                   and fetch the engine for the selected GPU (skipped when Strata has none)
  version          installed release tag, exit 1 if not installed
  info             ports/paths as KEY=VALUE (used by the CLI)
  check            what Strata sees: `strata doctor` and the engine feed
  plan             what serving the selected model would download and run (changes nothing)
  serve            run the model in the foreground (Ctrl+C / SIGTERM stops it)
  start | stop | restart | status    detached tmux session, for use without the CLI
  download         download the model (STRATA_FAMILY / STRATA_MODEL) into <models>/strata
  models [list]    model folders and sizes;  models verify: sizes + sha256 (`strata scan`)
  uninstall        stop the server, delete the Terminal and logs (models are kept)  (-y skips)

Settings (presets and model manifests set them; all can be overridden from the environment):
  STRATA_FAMILY, STRATA_MODEL    Strata's family and size (e.g. qwen IQ2_XS, inkling-2-mini SQ-20)
  STRATA_MODEL_PATH              use files you already have instead (a folder or one .gguf)
  STRATA_CONTEXT=32768  STRATA_PARALLEL=1  STRATA_KV=int8  STRATA_VISION=off|on|gpu|cpu
  STRATA_ARGS                    extra `strata launch` flags, e.g. "--mtp off --set prefill=65536"
  STRATA_MOCK=1                  serve Strata's scripted mock engine (no GPU, no model): tests
Sources: REFERENCES.MD [ref: strata-docs].
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cli"))
from localai_cli.helper import (HOST, Fail, Helper, confirm, executable, latest_release, log, run, safe_rm, setting,  # noqa: E402
                                size_text, storage_report, warn, words)

RELEASES = "https://github.com/Niko1221/Strata/releases"
FAMILIES = {"nvidia": "cuda", "amd": "hip", "intel": "sycl"}      # what `strata update` and `install` call the makes


class Strata(Helper):
    id = "strata"
    default_port = 18752
    commands = ("install", "version", "info", "check", "plan", "serve", "start", "stop", "restart", "status", "download", "models", "uninstall")

    def __init__(self) -> None:
        super().__init__()
        self.settings = tuple(k for k in os.environ if re.fullmatch("STRATA_[A-Z_]+", k))
        self.dir = Path(setting("STRATA_HOME", self.src()))                        # the Terminal
        self.terminal = self.dir / "terminal/current"
        # Windows: the Python it brings, without strata.cmd around it, which passes on neither every letter nor Ctrl+Break
        self.bin = self.terminal / ("python/python.exe" if HOST.id == "windows" else "bin/strata")
        self.data = Path(setting("STRATA_DATA", self.models_dir / "strata"))       # Strata's data folder: models, packs, draft layers
        # Strata's own folders (engines, state, settings)
        self.shared = [HOST.folders()[1] / "Strata"] if HOST.id == "windows" else \
            [Path(setting(var, Path.home() / default)) / "strata" for var, default in
             (("XDG_DATA_HOME", ".local/share"), ("XDG_STATE_HOME", ".local/state"), ("XDG_CONFIG_HOME", ".config"))]
        self.family = setting("STRATA_FAMILY", "qwen")
        self.model = setting("STRATA_MODEL", "IQ2_XS")                             # size within the family
        self.model_path = setting("STRATA_MODEL_PATH")
        self.context = setting("STRATA_CONTEXT", 32768)
        self.extra_args = setting("STRATA_ARGS")
        self.mock = os.environ.get("STRATA_MOCK") == "1"

    def info(self) -> dict[str, object]:
        return {**self.base_info(), "ENGINE_DIR": self.dir, "BIN": self.bin if executable(self.bin) else "", "MODEL_DIRS": self.data / "models",
                "MODEL": self.model_path or f"{self.family} {self.model}"}

    # -------------------------------------------------------------- Strata --
    def need_terminal(self) -> None:
        if not executable(self.bin):
            raise Fail("Strata is not installed (ik-local-ai-cli -> Engine settings -> Strata -> Install)")

    def strata(self, *args: object, **how) -> int:
        """Run the `strata` command; its exit code."""
        cmd = [self.bin, *args]
        if HOST.id == "windows":
            cmd = [self.bin, self.terminal / "strata.py", *args]
            how["env"] = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")} | {"PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1"}
        elif self.gpu.vendor == "intel" and not self.mock:
            self.intel_driver()
            if HOST.id == "wsl":
                # Strata's ready-made GPU code loses the card under WSL after a few prompts, so the driver compiles it again and
                # keeps the result: only the first start is slower [ref: m-strata-b60-crash]
                self.intel_debug_key("RebuildPrecompiledKernels", "1")
                if not shutil.which("bwrap"):
                    raise Fail("Strata needs bubblewrap to find an Intel card under WSL (Engine settings -> Strata -> Dependencies)")
                cmd = ["bwrap", "--dev-bind", "/", "/", "--bind", self.describe_card(), "/sys/class/drm", *cmd]
        return subprocess.run([str(c) for c in cmd], **how).returncode

    def describe_card(self) -> Path:
        """Strata looks for Intel cards in /sys/class/drm, which doesn't describe them under WSL. A folder that does, for
        only Strata to see [ref: m-strata-b60-wsl]."""
        folder = self.dir / "wsl-card"
        device, driver = folder / "card0/device", "i915" if self.gpu.arch.startswith("acm-") else "xe"
        device.mkdir(parents=True, exist_ok=True)
        (folder / driver).mkdir(exist_ok=True)
        vendor, _, card = self.gpu.pci.partition(":")
        (device / "vendor").write_text(f"0x{vendor}\n")
        (device / "device").write_text(f"0x{card}\n")
        HOST.point(device / "driver", Path("../..") / driver)
        return folder

    def engine_family(self) -> list[str]:
        return ["--backend", FAMILIES[self.gpu.vendor]] if self.gpu.vendor in FAMILIES else []

    def platform_check(self) -> None:
        """Known dead ends, said before anything is downloaded."""
        if not self.mock and HOST.id == "wsl" and self.gpu.vendor == "amd":
            raise Fail("Strata's AMD (HIP) engines hang under WSL (no /dev/kfd). Run Strata on native Linux, or use llama.cpp here.")

    def launch_args(self) -> list[str]:
        a = ["--model-path", self.model_path] if self.model_path else ["--family", self.family, "--model", self.model]
        a += ["--context", self.context, "--parallel", setting("STRATA_PARALLEL", 1), "--data-dir", str(self.data), "--port", str(self.port),
              "--access", "local", "--no-tui", "--yes", "--restart"]
        for name, flag in (("STRATA_KV", "--kv"), ("STRATA_VISION", "--vision")):          # empty = Strata's choice
            a += [flag, setting(name)] if setting(name) else []
        # Strata picks the card's engine itself (NVIDIA first, then AMD, then Intel); name the make of the
        # selected GPU so a PC with cards of two makes uses the one selected here.
        a += ["--backend", self.gpu.vendor] if self.gpu.vendor in FAMILIES else []
        # Keep VRAM free, as you set it in Safeguards. Not on Intel: Strata withholds the option on some
        # of its Intel setups, and a refused option would stop the launch.
        if (reserve := setting("IK_VRAM_RESERVE_MB")) and self.gpu.vendor != "intel" and "vram-reserve-mib" not in self.extra_args:
            a += ["--set", f"vram-reserve-mib={reserve}"]
        return a + words(self.extra_args)

    # ------------------------------------------------------------ commands --
    def cmd_install(self, ref: str = "latest") -> None:
        if ref == "latest":                    # record the real tag so version/rollback name it
            ref = latest_release(RELEASES)
        feed = f"{RELEASES}/download/{ref}"
        log(f"Installing the Strata Terminal {ref} into {self.dir}")
        # Strata keeps engines, state and settings in its own XDG folders. Remember which ones this
        # install creates, so uninstall removes exactly those and leaves a separate Strata app's alone.
        created = [str(d) for d in self.shared if not d.exists()]
        name, shell = ("install.ps1", ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]) if HOST.id == "windows" \
            else ("install.sh", ["sh"])
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / name
            run("curl", "-fsSL", "--connect-timeout", "15", "--retry", "2", "-o", script, f"{feed}/{name}",
                fail=f"download failed: {feed}/{name}")
            # The installer checks the archive's sha256 against the release manifest and the feed signature.
            run(*shell, script, fail="the Strata installer failed",
                env={**os.environ, "STRATA_FEED": feed, "STRATA_DATA_DIR": str(self.dir), "STRATA_BIN_DIR": str(self.dir / "bin"),
                     "STRATA_NO_PATH": "1"})
        (self.dir / ".ik-release").write_text(ref + "\n")
        if not (record := self.dir / ".ik-created").is_file():
            record.write_text("\n".join(created) + "\n")
        if self.mock:
            return
        log(f"Fetching the Strata engine for {self.gpu.vendor or 'this'} GPU (signed, test-started by Strata)")
        if self.strata("update", "--yes", "--want-engine", "--no-control", "--feed", feed, *self.engine_family()):
            warn("Strata found no engine for this GPU/platform yet ('./engine.py check' says why).")
            warn("The Terminal is installed; the engine is fetched again on the first start.")

    def cmd_version(self) -> None:
        release = self.dir / ".ik-release"
        if not executable(self.bin) or not release.is_file():
            print("not installed", file=sys.stderr)
            raise SystemExit(1)
        print(release.read_text().strip())

    def cmd_check(self) -> None:
        self.need_terminal()
        log("strata doctor")
        self.strata("doctor")
        log("Engine feed for this PC")
        self.strata("update", "--check")
        if HOST.id == "wsl" and self.gpu.vendor == "amd":
            warn("Strata's AMD engines don't run under WSL (see engine.toml notes).")

    def cmd_plan(self) -> None:
        self.need_terminal()
        raise SystemExit(self.strata("launch", "--plan", *self.launch_args()))

    def cmd_serve(self, *more: str) -> None:
        """`strata launch --no-tui` starts the server in the background and returns, so this stays in the foreground while it
        answers, and stops it on SIGTERM / Ctrl+C."""
        self.need_terminal()
        if self.mock:
            log(f"Strata mock engine (scripted answers, no GPU) on {self.host}:{self.port}")
            os.chdir(self.terminal)
            HOST.become([str(self.bin) if HOST.id == "windows" else "python/bin/python3", "-m", "serve.server", "--engine", "mock", "--host", self.host, "--port", str(self.port), *more])
        self.platform_check()
        self.pin_card()
        args = self.launch_args()
        chosen = "".join(f"  {k}={os.environ[k]}" for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES") if os.environ.get(k))
        log(f"strata launch {' '.join(args)}{chosen}")

        class Stop(Exception):
            pass
        asked = watching = False

        def on_signal(signum, frame) -> None:
            nonlocal asked
            first, asked = not asked, True
            if watching and first:             # a launch or a stop that is running ends first
                raise Stop
        for sig in {signal.SIGINT, *HOST.exit_signals}:
            if signal.getsignal(sig) != signal.SIG_IGN:
                signal.signal(sig, on_signal)
        try:
            rc = self.strata("launch", *args, *more)
            if rc and not asked:
                raise Fail("strata launch failed (details above; './engine.py check' for the engine)")
            if not asked:
                log(f"Serving on http://{self.host}:{self.port} (Strata keeps running until this process is stopped)")
            fails, watching = 0, True
            while not asked:
                fails = 0 if self.healthy() else fails + 1
                if fails >= 5:
                    break
                time.sleep(2)
        except Stop:
            pass
        watching = False
        self.strata("launch", "--stop")        # it runs apart from this process and would keep its memory
        if not asked:
            raise Fail(f"the Strata server on port {self.port} stopped answering")

    def cmd_stop(self) -> None:
        # not when the UI owns the server: Helper then refuses
        if executable(self.bin) and (os.environ.get("FORCE") == "1" or not self.ui_pids()):
            try:
                self.strata("launch", "--stop", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Fail:
                pass                           # no bubblewrap: nothing of it can run either
        super().cmd_stop()

    def cmd_status(self) -> None:
        super().cmd_status()
        if executable(self.bin):
            self.strata("launch", "--status", stderr=subprocess.DEVNULL)

    # ---------------------------------------------------- models / removal --
    def cmd_download(self) -> None:
        self.need_terminal()
        self.platform_check()
        if self.model_path:
            log(f"Using your files at {self.model_path}: nothing to download")
            return
        self.data.mkdir(parents=True, exist_ok=True)
        log(f"Downloading {self.family} {self.model} into {self.data} (resumable; Strata checks every file)")
        raise SystemExit(self.strata("install", "--family", self.family, "--model", self.model, "--context", self.context,
                                     "--data-dir", self.data, "--yes", "--no-start", *self.engine_family()))

    def cmd_models(self, sub: str = "list") -> None:
        if sub == "verify":
            self.need_terminal()
            files = self.model_path or setting("STRATA_MODEL_DIR")
            if not files or not os.path.exists(files):
                raise Fail("nothing to verify (STRATA_MODEL_DIR not set or not downloaded)")
            raise SystemExit(self.strata("scan", files, "--verify", "sha"))
        if sub != "list":
            raise Fail("usage: engine.py models [list|verify]")
        log(f"Strata models in {self.data}/models")
        storage_report(self.data / "models")
        for d in sorted((self.data / "models").glob("[!.]*")):
            print(f"  {size_text(HOST.dir_size(d)):>8}  {d}")

    def cmd_uninstall(self) -> None:
        record = self.dir / ".ik-created"
        created = record.read_text().splitlines() if record.is_file() else []
        there = [d for d in self.shared if d.exists()]
        ours, kept = [d for d in there if str(d) in created], [d for d in there if str(d) not in created]
        print("This removes the Strata Terminal:")
        print(f"  - stops the server ({self.where})")
        print(f"  - deletes {self.dir} and the logs in {self.log_dir}")
        for d in ours:
            print(f"  - deletes {d} (created by this install: Strata's engines and state)")
        print(f"Models stay in {self.data} (delete them in Models & storage).")
        for d in kept:
            print(f"Kept: {d} (it existed before this install, e.g. the Strata app's)")
        confirm("Continue?")
        self.stop_or_fail()
        safe_rm(self.dir, self.log_dir, *ours)
        log("Strata uninstalled.")


if __name__ == "__main__":
    Strata.main()
