#!/usr/bin/env python3
"""engines/vllm/helpers/engine.py — vLLM engine module helper.

vLLM (https://github.com/vllm-project/vllm) is a Python engine for safetensors models. Every build is a Python environment of
its own in ENGINE_SRC: Python, PyTorch and vLLM's released wheels for the make of the selected GPU. Nothing is compiled and
nothing outside the folder is touched.

Usage:  ./engine.py <command>
  install [ref]    install release <ref> (tag like v0.36.0, or "latest")
  version          installed release tag, exit 1 if not installed
  info             ports/paths as KEY=VALUE (used by the CLI)
  check            the GPUs this build sees
  serve            run the server in the foreground
  args             print the vLLM command line serve would run
  start | stop | restart | status    detached tmux session, for use without the CLI
  uninstall        stop the server, delete the environment and logs (models are kept)  (-y skips)

Settings (presets and model manifests set them; all can be overridden from the environment):
  MODEL_DIR                      model folder (config.json + safetensors)
  CTX=32768  PARALLEL=1          context per request, requests served at once
  GPU_UTIL=0.9                   most of the card vLLM may take; what the model leaves over holds the context
  KV_TYPE                        KV cache format (--kv-cache-dtype); empty = the model's own
  BATCH_TOKENS                   most prompt tokens read in one step; smaller = less memory, slower prompts
  MTP=0                          draft tokens per step of the model's own draft layer, 0 = off
  TOOL_PARSER, REASONING_PARSER  how vLLM reads the model's tool calls and thinking (model manifests)
  VISION=1                       0 = text only, frees the memory of the image part
  EXTRA_ARGS                     extra `vllm serve` flags
Sources: REFERENCES.MD [ref: vllm-docs], [ref: m-vllm-b60-wsl].
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cli"))
from localai_cli.helper import (HOST, Fail, Helper, apply_patches, confirm, executable, http_get, latest_release, log, read,  # noqa: E402
                                run, safe_rm, setting, words)

PYTHON_VERSION = "3.14"                # the only one vLLM publishes Intel and AMD wheels for
UV_VERSION = "0.14.0"                  # installs Python and the packages
WHEELS = "https://wheels.vllm.ai"
OUTSIDE_SHARE_GIB = 1

FIND_XPU = """
import sys, torch
for i in range(torch.xpu.device_count()):
    if torch.xpu.get_device_properties(i).device_id == int(sys.argv[1], 16):
        print(i)
"""
SHOW_GPUS = """
import torch
gpu = torch.xpu if hasattr(torch, "xpu") and torch.xpu.is_available() else torch.cuda
print("PyTorch", torch.__version__)
for i in range(gpu.device_count()):
    p = gpu.get_device_properties(i)
    print(f"[{i}] {p.name}, {p.total_memory / 2**30:.1f} GiB")
if not gpu.device_count():
    raise SystemExit("error: PyTorch sees no GPU")
"""
SHOW_VERSIONS = 'import importlib.metadata as m; print("Installed: vLLM", m.version("vllm"), "with PyTorch", m.version("torch"))'


class Vllm(Helper):
    id = "vllm"
    default_port = 18762
    commands = ("install", "version", "info", "check", "serve", "args", "start", "stop", "restart", "status", "uninstall")
    settings = ("MODEL_DIR", "CTX", "PARALLEL", "GPU_UTIL", "KV_TYPE", "BATCH_TOKENS", "MTP", "TOOL_PARSER", "REASONING_PARSER", "VISION",
                "EXTRA_ARGS", "VLLM_DIR")

    def __init__(self) -> None:
        super().__init__()
        self.dir = Path(setting("VLLM_DIR", self.src()))
        self.python = self.dir / "venv/bin/python"
        self.bin = self.dir / "venv/bin/vllm"
        self.model_dir = setting("MODEL_DIR")
        self.model = os.path.basename(self.model_dir.rstrip("/"))

    def info(self) -> dict[str, object]:
        return {**self.base_info(), "ENGINE_DIR": self.dir, "BIN": self.bin if executable(self.bin) else "", "MODEL_DIRS": self.model_dir,
                "MODEL": self.model}

    def need_vllm(self) -> None:
        if not executable(self.bin):
            raise Fail("vLLM is not installed (ik-local-ai-cli -> Engine settings -> vLLM -> Install)")

    def runtime_env(self) -> None:
        """What every vLLM process here needs: the right card, the driver, and nothing sent out or downloaded behind your back."""
        env = os.environ
        env.update(VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", HF_HUB_OFFLINE="1", VLLM_CACHE_ROOT=str(self.dir / "cache"))
        if self.gpu.vendor != "intel":
            return self.pin_card()
        self.intel_driver()
        # PyTorch's ready-made GPU code gives wrong results under WSL, so the driver compiles it again. It keeps the
        # result in ~/.cache/neo_compiler_cache: only the first start is slower [ref: m-vllm-b60-wsl]
        if HOST.id == "wsl":
            self.intel_debug_key("RebuildPrecompiledKernels", "1")
        # Level Zero index of the selected card (a PC can have an integrated GPU next to it)
        if self.device_id and not setting("ZE_AFFINITY_MASK"):
            if index := self.nth(read(self.python, "-c", FIND_XPU, self.device_id).split()):
                env["ZE_AFFINITY_MASK"] = index

    # ------------------------------------------------------------ commands --
    def wheels(self, version: str) -> list[str]:
        """Where the packages come from: how vLLM's guide installs each make [ref: vllm-docs]."""
        if self.gpu.vendor == "nvidia":
            return ["--torch-backend=auto"]
        if self.gpu.vendor == "intel":
            return ["--extra-index-url", f"{WHEELS}/{version}/xpu", "--extra-index-url", "https://download.pytorch.org/whl/xpu",
                    "--index-strategy", "unsafe-best-match"]
        if self.gpu.vendor == "amd":
            try:
                found = re.findall(r"rocm(\d+)", http_get(f"{WHEELS}/rocm/{version}/").decode(errors="replace"))
            except OSError:
                found = []
            if not found:
                raise Fail(f"vLLM {version} has no build for AMD cards")
            return ["--extra-index-url", f"{WHEELS}/rocm/{version}/rocm{max(found, key=int)}"]
        raise Fail("no supported GPU is selected")

    def cmd_install(self, ref: str = "latest") -> None:
        if ref == "latest":
            ref = latest_release("https://github.com/vllm-project/vllm/releases")
        version = ref.removeprefix("v")
        if not re.fullmatch(r"\d+\.\d+\.\d+[.a-z0-9]*", version):
            raise Fail(f"vLLM installs from releases (a tag like v0.36.0), not '{ref}'")
        wheels = self.wheels(version)
        self.dir.mkdir(parents=True, exist_ok=True)
        cache, uv = self.dir / ".uv-cache", self.dir / "uv/bin/uv"
        env = {**os.environ, "UV_CACHE_DIR": str(cache), "UV_PYTHON_INSTALL_DIR": str(self.dir / "python"), "UV_NO_CONFIG": "1"}
        if not executable(uv):
            run(sys.executable, "-m", "venv", self.dir / "uv", fail="could not make a Python environment (dependency: python-venv)")
            run(self.dir / "uv/bin/python", "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--no-cache-dir",
                f"uv=={UV_VERSION}", fail="could not install uv")
        log(f"Python {PYTHON_VERSION}")
        run(uv, "python", "install", "--no-bin", PYTHON_VERSION, env=env, fail=f"could not download Python {PYTHON_VERSION}")
        run(uv, "venv", "--quiet", "--clear", "--managed-python", "--python", PYTHON_VERSION, self.dir / "venv", env=env,
            fail="could not make the Python environment")
        log(f"vLLM {version} for {self.gpu.vendor} GPUs, with PyTorch (several GB)")
        run(uv, "pip", "install", "--python", self.python, f"vllm=={version}", *wheels, env=env, fail=f"could not install vLLM {version}")
        shutil.rmtree(cache, ignore_errors=True)

        # The patches apply to the installed Python files, which git has to know first
        site = Path(read(self.python, "-c", 'import sysconfig; print(sysconfig.get_path("purelib"))'))
        shutil.rmtree(site / ".git", ignore_errors=True)
        run("git", "init", "--quiet", site)
        run("git", "-C", site, "-c", "core.excludesFile=", "add", "--force", "--", "vllm/*.py")
        apply_patches(site, self.id)
        (site / ".ik-patches").replace(self.dir / ".ik-patches")
        shutil.rmtree(site / ".git")

        run(self.python, "-c", SHOW_VERSIONS)
        (self.dir / ".ik-release").write_text(ref + "\n")

    def cmd_version(self) -> None:
        release = self.dir / ".ik-release"
        if not executable(self.bin) or not release.is_file():
            print("not installed", file=sys.stderr)
            raise SystemExit(1)
        print(release.read_text().strip())

    def cmd_check(self) -> None:
        self.need_vllm()
        self.runtime_env()
        run(self.python, "-c", SHOW_GPUS)

    def gpu_share(self) -> float:
        """GPU_UTIL, lowered to what is free on the card now (IK_VRAM_ROOM_MB, from the CLI) and to what Safeguards keeps free.
        vLLM takes this share whatever other programs hold, and OUTSIDE_SHARE_GIB more for the work itself. Under WSL2 the
        part that doesn't fit would silently go to RAM [ref: m-wsl-vram-limit]."""
        share, total = float(setting("GPU_UTIL", 0.9)), self.gpu.vram_gib
        reserve, room = (float(setting(k, 0)) / 1024 for k in ("IK_VRAM_RESERVE_MB", "IK_VRAM_ROOM_MB"))
        if total > 0:
            share = min(share, 1 - reserve / total if reserve > 0 else share, (room - OUTSIDE_SHARE_GIB) / total if room > 0 else share)
        return max(share, 0.05)

    def server_args(self) -> list[str]:
        a = ["serve", self.model_dir, "--host", self.host, "--port", str(self.port), "--served-model-name", self.model,
             "--max-model-len", setting("CTX", 32768), "--max-num-seqs", setting("PARALLEL", 1),
             "--gpu-memory-utilization", f"{self.gpu_share():.3f}"]
        for name, flags in (("KV_TYPE", ["--kv-cache-dtype"]), ("BATCH_TOKENS", ["--max-num-batched-tokens"]),
                            ("TOOL_PARSER", ["--enable-auto-tool-choice", "--tool-call-parser"]), ("REASONING_PARSER", ["--reasoning-parser"])):
            a += [*flags, setting(name)] if setting(name) else []
        a += ["--language-model-only"] if setting("VISION", 1) == "0" else []
        if (mtp := setting("MTP", 0)) != "0":
            a += ["--speculative-config", f'{{"method":"mtp","num_speculative_tokens":{mtp},"index_share_for_mtp_iteration":true}}']
        return a + words(setting("EXTRA_ARGS"))

    def cmd_args(self) -> None:
        print(self.bin, *self.server_args())

    def cmd_serve(self, *more: str) -> None:
        self.need_vllm()
        if not os.path.isfile(f"{self.model_dir}/config.json"):
            raise Fail(f"model missing: {self.model_dir or 'MODEL_DIR is not set'} (download it from the CLI: Models & storage)")
        self.runtime_env()
        argv = [str(self.bin), *self.server_args()]
        log(" ".join(argv))
        HOST.become([*argv, *more])

    def cmd_uninstall(self) -> None:
        print("This removes vLLM:")
        print(f"  - stops the server (tmux '{self.session}' / port {self.port})")
        print(f"  - deletes its Python environment {self.dir} and the logs in {self.log_dir}")
        print(f"Models stay in {self.models_dir} (delete them in Models & storage).")
        confirm("Continue?")
        self.stop_or_fail()
        safe_rm(self.dir, self.log_dir)
        log("vLLM uninstalled.")


if __name__ == "__main__":
    Vllm.main()
