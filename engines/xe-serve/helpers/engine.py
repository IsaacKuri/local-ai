#!/usr/bin/env python3
"""engines/xe-serve/helpers/engine.py — xe-serve engine module helper.

xe-serve: an Intel Arc Battlemage (Xe2) engine written directly on Level Zero, with prebuilt kernels. No oneAPI, SYCL,
Python or PyTorch needed.

Normally driven by ik-local-ai-cli (which passes ENGINE_SRC, MODELS_DIR, GPU_VENDOR/GPU_ARCH/GPU_PCI, the preset and the
model env). Also usable on its own. Card-specific values come from presets, never from this file.

Usage:  ./engine.py <command>
  install [ref]    clone/fetch xe-serve, check out <ref> (release tag, branch or
                   commit; default: main) and build it (no sudo)
  activate         point ~/.local/bin/xe-serve at this build
  version          installed version (git describe), exit 1 if not installed
  info             ports/paths as KEY=VALUE (used by the CLI)
  check            list the Level Zero devices xe-serve sees
  serve            run the server in the foreground
  args             print the xe-serve command line serve would run
  start            run the server in a detached tmux session
  stop             stop the server (tmux session or this engine on $PORT)
  restart          stop + start
  status           is it running, pid, health
  bench            quick end-to-end speed test through the running server
  catalog          the models this build lists for the selected card, as JSON (guided model setup)
  repo <id> [rev]  what it can run from a Hugging Face repository, as JSON (guided model setup)
  prepare          convert what needs converting after a download (a LoRA, DeepSeek's Engram hash data,
                   16-bit weights to EXL3)
  models [list]    model files, sizes, free disk space
  uninstall        stop the server and delete the xe-serve checkout/build,
                   ~/.local/bin link, cache and logs (models are kept)  (asks; -y skips)

Every setting (see __init__ below) can be overridden from the environment, e.g.
  MAX_SEQ=65536 MTP_K=2 ./engine.py start
  MODEL_DIR=<models>/Inkling-2-Mini DSPARK=5 MAX_SEQ=65536 ./engine.py start

The model family comes from MODEL_DIR/config.json (model_type). Qwen4 gets the n-gram (PLE) table, MTP, prefill slicing and
multi-slot batching; the other families xe-serve runs (Gemma-4, Inkling-2, ...) are served one request at a time with their
own drafter (SUFFIX_DRAFT, DSPARK, DFLASH).

Sources are in REFERENCES.MD: xe-serve, xe-serve-benchmarks, xe-serve-cli, xebit-qwen4, qwen4-ple, and our measurements
m-gemma4 and m-inkling2-*.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cli"))
from localai_cli.helper import (DATA_DIR, HOST, Fail, Helper, apply_patches, confirm, executable, git_checkout, git_describe,  # noqa: E402
                                http_get, latest_release, list_files, log, ok, prebuilt, read, run, safe_rm, setting, show_memory,
                                storage_report, warn, words)

HERE = Path(__file__).resolve().parent
LINK = Path.home() / ".local/bin/xe-serve"

# exllamav3's calibration texts for exl3.py
TEXTS_URL = "https://raw.githubusercontent.com/turboderp-org/exllamav3/4a6d9e2255f475bad2dee41a3e07c7e6783f3733/exllamav3/conversion/standard_cal_data"
TEXTS = {
    "c4.utf8": "2daf1ef16e02dbd337f86296acd4c3f2eb703800ad21fd1f48b40280c699cd41",
    "code.utf8": "12a80d96af7e16b3ecbf2e6899a9c70aee2f4e0003b581979fe6876944e2d891",
    "multilingual.utf8": "68182e06506ead0d2676673fdee4bbe6564ccb06cee3b8373b7e4824297ea91e",
    "technical.utf8": "7cac2a0ddd7bc4db19e52e3b12ced3812514059f1f11bfc427b7849e0077a2ee",
    "tiny.utf8": "51449c33b579f8b12e776dcbfa58ef47bab69f6ab7f44e972b7d98c4cfcac7fd",
    "wiki.utf8": "d53fe0aeadf3355eb5d32b48bf8691575244c31caccae88ed46be8e1b40209c7",
}


class XeServe(Helper):
    id = "xe-serve"
    default_port = 18742               # uncommon: below ephemeral ranges, outside Hyper-V exclusions
    commands = ("install", "activate", "version", "info", "check", "serve", "args", "start", "stop", "restart", "status", "bench",
                "models", "uninstall", "catalog", "repo", "prepare")
    settings = ("MODEL_DIR", "PLE_DIR", "PLE_FILE", "MAX_SEQ", "MAX_CONCURRENT", "MTP_K", "PREFILL_SLICE", "KV_QUANT", "KV_DTYPE",
                "SUFFIX_DRAFT", "DSPARK", "DFLASH", "DFLASH_K", "MOE_HOST_GB", "VRAM_RESERVE_MB", "ENGRAM_DIR", "HOT_PROFILE", "LORA",
                "LORA_DIR", "LORA_SCALE", "VISION", "REASONING", "MAX_ALLOC_MB", "EXTRA_ARGS", "WDDM_CHUNK_MB", "XS_DIR", "XS_BIN", "DEVICE")

    def __init__(self) -> None:
        super().__init__()
        self.dir = Path(setting("XS_DIR", self.src()))                 # checkout + build
        self.bin = Path(setting("XS_BIN", self.dir / ("bin/xe-serve.exe" if HOST.id == "windows" else "build/xe-serve")))
        self.device = setting("DEVICE")    # device index; empty = the one whose PCI id matches GPU_PCI (multi-GPU / iGPU safe)

        self.model_dir = Path(setting("MODEL_DIR", self.models_dir / "Qwen4-35B-A3B-XeBit4.3"))
        self.ple_dir = Path(setting("PLE_DIR", self.models_dir / "Qwen4-35B-A3B-PLE"))
        # INT8 table (19.4 GiB, full precision) needs >= 32 GiB host RAM.
        # ngram_lm4_row128.bin (9.5 GiB) is the half-RAM option.
        self.ple_file = setting("PLE_FILE", "ngram_int8_row128.bin")
        self.max_seq = setting("MAX_SEQ", 131072)                      # presets set it per card
        # Qwen4 only (the defaults apply to Qwen4; other families reject or ignore them):
        self.max_concurrent = setting("MAX_CONCURRENT")    # Qwen4 default 4: agent + subagents share the card; 1 = single stream
        self.mtp_k = setting("MTP_K")                      # Qwen4 default 3: native MTP draft depth
        self.prefill_slice = setting("PREFILL_SLICE")      # Qwen4 default 2: interleave decode between prefill slices
        self.kv_quant = setting("KV_QUANT")                # empty = engine default; int8 / k8v4 for longer context (Qwen4)
        # Other families:
        self.kv_dtype = setting("KV_DTYPE")                # Gemma-4 KV layout: bf16 | bf16-shared | int8-shared
        self.suffix_draft = setting("SUFFIX_DRAFT")        # exact n-gram suffix drafting depth (Gemma-4: 4, upstream recipe)
        self.dspark = setting("DSPARK")                    # Inkling-2 built-in DSpark drafter depth (upstream recipe: 5)
        self.dflash = setting("DFLASH")                    # DFlash drafter directory (dense Gemma-4 12B)
        self.dflash_k = setting("DFLASH_K")
        # Models larger than VRAM (DeepSeek-V4.1): experts in RAM, the rest and the Engram table on NVMe
        self.moe_host_gb = setting("MOE_HOST_GB")          # GiB of host RAM for experts; lowered to fit the RAM limit (Headroom)
        self.engram_dir = setting("ENGRAM_DIR")            # folder with the official checkpoint's Engram shards
        # Least VRAM a preset leaves free; a larger Headroom wins. xe-serve doesn't see what other programs use, and under
        # WSL Windows then moves its memory to RAM: 6x slower [ref: m-xe-b60-nano]
        self.vram_reserve_mb = setting("VRAM_RESERVE_MB")
        self.hot_profile = setting("HOT_PROFILE")          # file that remembers the most used experts, for a warm restart
        self.lora = setting("LORA")                        # Qwen4: a LoRA as published (GGUF adapter or PEFT folder) ...
        self.lora_dir = setting("LORA_DIR")                # ... and the folder for the form xe-serve loads (lora.py)
        self.lora_scale = setting("LORA_SCALE", 1)         # its strength; 0 = the original model
        self.convert_from = setting("CONVERT_FROM")        # 16-bit original that MODEL_DIR is made from (exl3.py) ...
        self.convert_bits = setting("CONVERT_BITS", 4)     # ... at this many bits per weight
        self.convert_lora = setting("CONVERT_LORA")        # a GGUF LoRA added first, as strongly as in the 8-bit GGUF at this address:
        self.convert_strength_from = setting("CONVERT_STRENGTH_FROM")
        self.convert_tools = Path(setting("CONVERT_TOOLS", DATA_DIR / "engines/xe-serve/convert"))    # PyTorch and the calibration texts
        self.vision = setting("VISION", 1)                 # 0 = --no-vision (frees the vision tower's VRAM); 1 = engine default (on when the checkpoint has one)
        self.reasoning = setting("REASONING", "on")        # off = --no-think (no reasoning unless a request asks); on = engine default
        self.extra_args = words(setting("EXTRA_ARGS"))     # anything else, passed through verbatim

        # Largest single GPU buffer, in MiB. Under WSL the driver reports 1024 MiB, and
        # xe-serve refuses a bigger tensor before trying (Gemma-4 26B's embedding table is
        # 1.38 GiB). The compute runtime's OverrideMaxMemAllocSizeMb debug key raises it;
        # keep it below 4096 (the stateful-addressing limit). Default under WSL: 3584, since every model's
        # KV/weight buffers outgrow 1 GiB at long contexts (Qwen3.8-27B at 100K: one 2.37 GiB buffer).
        # Empty = driver default; native Linux reports the real limit.
        wsl = HOST.id == "wsl"
        self.intel_debug_key("OverrideMaxMemAllocSizeMb", os.environ.get("MAX_ALLOC_MB", "3584" if wsl else ""))
        # WSL2: Windows can refuse the driver's address reservations (dmesg: dxgkio_reserve_gpu_va -75), seen on a PC with an
        # Arc Pro B60 and an integrated GPU. EXL3 models then lost the device after a few words. Intel's workaround, a debug
        # key, reserves in bigger pieces [ref: neo-1032]. Empty = driver default.
        self.intel_debug_key("ForceWddmHugeChunkSizeMB", os.environ.get("WDDM_CHUNK_MB", "4096" if wsl else ""))
        if HOST.id != "windows":
            self.intel_driver()

    # ------------------------------------------------------------- helpers --
    def is_qwen4(self) -> bool:
        """By model_type in config.json (qwen4_moe, gemma4, inkling2_loop, ...). Also when the model isn't downloaded yet:
        the default MODEL_DIR is Qwen4."""
        try:
            kind = json.loads((self.model_dir / "config.json").read_text()).get("model_type", "")
        except (OSError, ValueError):
            kind = ""
        return not kind or kind.startswith("qwen4")

    def find_bin(self) -> Path:
        for b in (self.bin, self.dir / "build/xe-serve", self.dir / "xe-serve"):
            if executable(b):
                return b
        raise Fail(f"xe-serve binary not found in {self.dir}; install the engine first (engine.py install)")

    def device_index(self) -> str:
        """DEVICE, or the --list-devices index whose pci= matches GPU_PCI ("[0] ... | pci=0xe211 | ...")."""
        if self.device or not self.device_id:
            return self.device
        rows = read(self.find_bin(), "--list-devices")
        return self.nth(re.findall(rf"(?im)^ *\[(\d+)\].*pci=0x{self.device_id}\b", rows))

    def info(self) -> dict[str, object]:
        dirs = [self.model_dir, *([self.ple_dir] if self.is_qwen4() else [])]
        return {**self.base_info(), "ENGINE_DIR": self.dir, "BIN": self.bin if executable(self.bin) else "",
                "MODEL_DIRS": os.pathsep.join(map(str, dirs)), "MODEL": self.model_dir.name}

    # ------------------------------------------------------------ commands --
    def cmd_install(self, ref: str = "") -> None:
        if HOST.id == "windows":
            return self.install_windows(ref)
        ref = ref or setting("XS_REF", "main")
        if not shutil.which("cmake") or not shutil.which("g++"):
            raise Fail("needs cmake + g++ + Level Zero (dependencies: build-tools, intel-gpu-runtime)")
        if (self.gpu.vendor, self.gpu.arch) not in (("intel", "bmg-g21"), ("intel", "bmg-g31"), ("", "")):
            warn(f"selected GPU is {self.gpu.vendor}/{self.gpu.arch}: xe-serve kernels are for Battlemage (bmg-g21/g31) only")
        git_checkout("https://github.com/SergiioB/xe-serve.git", self.dir, ref)
        apply_patches(self.dir, self.id)
        log(f"xe-serve at {git_describe(self.dir)} ({read('git', '-C', self.dir, 'log', '-1', '--format=%h %cs %s')})")
        # Upstream installer: downloads the SHA-256-verified Xe2 kernel pack, builds,
        # and symlinks ~/.local/bin/xe-serve. Installs into $HOME only, no sudo.
        run("./install.sh", "--install-bin", cwd=self.dir)
        log(f"Installed: {self.find_bin()}")

    def install_windows(self, ref: str) -> None:
        """xe-serve's own Windows package: the program with its kernels. There is one from v0.20.1 on."""
        releases = "https://github.com/SergiioB/xe-serve/releases"
        ref = latest_release(releases) if ref in ("", "main", "latest") else ref
        url = f"{releases}/download/{ref}/xe-serve-{ref}-windows-x86_64.zip"
        try:
            digest = http_get(f"{url}.sha256").decode().split()[0]
        except (OSError, LookupError, ValueError) as exc:
            raise Fail(f"xe-serve {ref} has no Windows package ({exc}); v0.20.1 is the first release with one") from None
        prebuilt(url, self.dir, sha256=digest)
        (self.dir / ".ik-release").write_text(ref + "\n")
        log(f"Installed: {self.find_bin()}")

    def cmd_activate(self) -> None:
        """~/.local/bin/xe-serve follows the active build (the CLI calls this after switching)."""
        if HOST.id == "windows":
            return
        if LINK.exists() and not LINK.is_symlink():
            warn(f"{LINK} is not a link; left alone")
            return
        target = self.find_bin()
        LINK.parent.mkdir(parents=True, exist_ok=True)
        HOST.point(LINK, target)

    def version(self) -> str:
        if executable(self.bin) and (release := self.dir / ".ik-release").is_file():
            return release.read_text().strip()
        if not (self.dir / ".git").is_dir() or not executable(self.bin):
            return ""
        # Ask the binary which commit it was built from: the checkout moves before the build, so after a
        # failed build HEAD is a version that was never built.
        commit = re.search(r"\(commit ([0-9a-f]{7,})", read(self.bin, "--version"))
        return git_describe(self.dir, commit[1] if commit else "HEAD") or git_describe(self.dir)

    def cmd_version(self) -> None:
        if not (v := self.version()):
            print("not installed", file=sys.stderr)
            raise SystemExit(1)
        print(v)

    def cmd_check(self) -> None:
        run(self.find_bin(), "--list-devices")
        show_memory()

    def cmd_catalog(self) -> None:
        """The build's own model list: `xe-serve launcher` on a free loopback port, its recipe catalog (GET /api/state)
        converted by catalog.py. Only the selected card is visible to it, or it plans tensor parallelism across every Level
        Zero device (an iGPU too)."""
        binary = self.find_bin()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with tempfile.TemporaryDirectory() as tmp:
            state, out = Path(tmp) / "state.json", Path(tmp) / "log"
            with open(out, "w") as fh:
                p = subprocess.Popen([str(binary), "launcher", "--host", "127.0.0.1", "--port", str(port), "--serve-port", str(port + 1),
                                      "--models-dir", str(self.models_dir)], stdout=fh, stderr=subprocess.STDOUT,
                                     env={**os.environ, "ZE_AFFINITY_MASK": self.device_index() or "0"})
            for _ in range(60):
                try:
                    state.write_bytes(http_get(f"http://127.0.0.1:{port}/api/state"))
                    break
                except OSError:
                    if p.poll() is not None:
                        break
                    time.sleep(0.5)
            p.terminate()
            p.wait()
            if not state.exists():
                if HOST.id == "windows":               # it closes its connections in a way that ends the program [ref: m-windows-b60]
                    raise Fail("this version of xe-serve can't list its models on Windows (its launcher crashes); the list that comes with "
                               "this app stays in use")
                sys.stderr.write(out.read_text(errors="replace"))
                raise Fail("xe-serve launcher gave no catalog")
            run(sys.executable, HERE / "catalog.py", state, self.models_dir, self.version() or "unknown")

    def server_args(self) -> list[str]:
        a = ["serve", "--model", str(self.model_dir), "--max-seq", self.max_seq, "--host", self.host, "--port", str(self.port)]
        if self.is_qwen4():
            a += ["--ngram-table", f"{self.ple_dir}/{self.ple_file}", "--max-concurrent", self.max_concurrent or "4",
                  "--mtp-k", self.mtp_k or "3", "--prefill-layer-slice", self.prefill_slice or "2"]
        else:
            a += ["--max-concurrent", self.max_concurrent] if self.max_concurrent else []
            a += ["--mtp-k", self.mtp_k] if self.mtp_k else []
            a += ["--prefill-layer-slice", self.prefill_slice] if self.prefill_slice not in ("", "0") else []
        a += ["--kv-quant", self.kv_quant] if self.kv_quant else []
        a += ["--kv-dtype", self.kv_dtype] if self.kv_dtype else []
        a += ["--suffix-draft", self.suffix_draft] if self.suffix_draft not in ("", "0") else []
        a += ["--dspark", self.dspark] if self.dspark else []              # 0 too: DeepSeek-V4.1 drafts by default
        a += ["--dflash", self.dflash] if self.dflash else []
        a += ["--dflash-k", self.dflash_k] if self.dflash_k else []
        if gb := self.moe_host_gb:
            if limit := setting("IK_RAM_LIMIT_MB"):
                room = max(4, int(limit) // 1024 - 8)      # the engine's own memory: 6.6 GiB measured with DeepSeek-V4.1
                gb = str(room) if float(gb) > room else gb
            a += ["--moe-host-gb", gb]
        a += ["--engram-dir", self.engram_dir] if self.engram_dir else []
        a += ["--lora", self.lora_dir, "--lora-scale", self.lora_scale] if self.lora_dir else []
        a += ["--moe-hot-profile", self.hot_file()] if self.hot_profile else []
        a += ["--no-vision"] if self.vision == "0" and "--no-vision" not in self.extra_args else []
        a += ["--no-think"] if self.reasoning == "off" else []
        # Keep VRAM free, as you set it in Safeguards; without one xe-serve keeps its own 1024 MiB
        reserve = [int(x) for x in (setting("IK_VRAM_RESERVE_MB"), self.vram_reserve_mb) if x]
        if reserve and "--vram-reserve-mb" not in self.extra_args:
            a += ["--vram-reserve-mb", str(min(16384, max(128, *reserve)))]                # xe-serve accepts 128..16384
        a += self.extra_args
        device = self.device_index()
        return a + (["--device", device] if device else [])

    def hot_file(self) -> str:
        """Its size depends on drafting; xe-serve refuses to start on the wrong one."""
        return f"{self.hot_profile.removesuffix('.xeh1')}-nodraft.xeh1" if self.dspark == "0" else self.hot_profile

    def cmd_args(self) -> None:
        print(self.find_bin(), *self.server_args())

    def cmd_serve(self, *more: str) -> None:
        if not (self.model_dir / "config.json").is_file():
            raise Fail(f"model missing: {self.model_dir} (download it from the CLI: Models & storage)")
        if self.is_qwen4() and not (self.ple_dir / self.ple_file).is_file():
            raise Fail(f"PLE table missing: {self.ple_dir}/{self.ple_file} (download the model from the CLI)")
        self.cmd_prepare()
        if self.hot_profile:
            Path(self.hot_profile).parent.mkdir(parents=True, exist_ok=True)
        argv = [str(self.find_bin()), *self.server_args()]
        log(" ".join(argv))
        HOST.become([*argv, *more])

    def cmd_repo(self, repo: str = "", revision: str = "main") -> None:
        if not repo:
            raise Fail("usage: engine.py repo <owner/name> [revision]")
        run(sys.executable, HERE / "repo.py", repo, revision, self.dir)

    # ----------------------------------------------- after a model's download --
    def cmd_prepare(self) -> None:
        # conversion.json is written last. Without the original there is nothing to do here: serve says what is missing.
        if self.convert_from and not (self.model_dir / "conversion.json").is_file() and (Path(self.convert_from) / "config.json").is_file():
            self.convert_model()
        if self.engram_dir and not (self.model_dir / "engram_meta.safetensors").is_file():
            log("Preparing the Engram hash data (once)")
            self.make_engram_meta()
        if self.lora_dir:
            published = Path(self.lora) / "adapter_model.safetensors" if Path(self.lora).is_dir() else Path(self.lora)
            made = Path(self.lora_dir) / "adapter_model.safetensors"
            # missing, or older than the LoRA: a newer version was downloaded
            if not made.is_file() or (published.exists() and published.stat().st_mtime_ns > made.stat().st_mtime_ns):
                log("Converting the LoRA for xe-serve (once)")
                if subprocess.run([sys.executable, HERE / "lora.py", self.lora, self.lora_dir]).returncode:
                    raise Fail("could not convert the LoRA")

    def make_engram_meta(self) -> None:
        """MODEL_DIR/engram_meta.safetensors: the hash constants xe-serve needs to look up the Engram table
        (docs/DEEPSEEK-V41-FLASH-CHECKPOINT-SCHEMA.md in xe-serve). Runs once per model, in a temporary Python environment
        (about 40 MB, downloaded)."""
        with tempfile.TemporaryDirectory() as tmp:
            python = Path(tmp) / "venv" / HOST.venv_bin / f"python{HOST.exe}"
            for cmd in ([sys.executable, "-m", "venv", f"{tmp}/venv"],
                        [python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--only-binary", ":all:",
                         "numpy>=2,<3", "tokenizers>=0.21,<1"],
                        [python, HERE / "engram_meta.py", self.model_dir, self.engram_dir]):
                if subprocess.run(cmd).returncode:
                    raise Fail("could not prepare the Engram hash data")

    def install_convert_tools(self) -> None:
        """exl3.py's own Python environment and the calibration texts, made on the first conversion."""
        want, have, texts = HERE / "exl3-requirements.txt", self.convert_tools / "installed.txt", self.convert_tools / "texts"
        texts.mkdir(parents=True, exist_ok=True)
        if not have.is_file() or have.read_bytes() != want.read_bytes():
            print("status installing the conversion tools (PyTorch, about 7 GiB, once)")
            free = shutil.disk_usage(self.convert_tools).free >> 30
            if free < 12:
                raise Fail(f"the conversion tools need about 12 GiB while they install; {free} GiB free in {self.convert_tools}")
            venv = self.convert_tools / "venv"
            shutil.rmtree(venv, ignore_errors=True)
            if subprocess.run([sys.executable, "-m", "venv", venv]).returncode:
                raise Fail("could not make a Python environment (package python3-venv)")
            if subprocess.run([venv / HOST.venv_bin / f"python{HOST.exe}", "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--no-cache-dir",
                               "-r", want]).returncode:
                raise Fail("could not install the conversion tools")
            shutil.copyfile(want, have)
        for name, digest in TEXTS.items():
            f = texts / name
            good = lambda: f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest() == digest
            if good():
                continue
            if not ok("curl", "-fsSL", "--retry", "5", "-o", f, f"{TEXTS_URL}/{name}"):
                raise Fail(f"could not download the calibration text {name}")
            if not good():
                raise Fail(f"the calibration text {name} isn't the expected file")

    def convert_model(self) -> None:
        self.install_convert_tools()
        cmd = [self.convert_tools / "venv" / HOST.venv_bin / f"python{HOST.exe}", HERE / "exl3.py", self.convert_from, self.model_dir,
               "--texts", self.convert_tools / "texts", "--bits", self.convert_bits]
        cmd += ["--lora", self.convert_lora] if self.convert_lora else []
        cmd += ["--strength-from", self.convert_strength_from] if self.convert_strength_from else []
        env = {**os.environ, "GPU_PCI": self.gpu.pci, "GPU_NTH": str(self.gpu.nth), "PYTHONWARNINGS": "ignore", "PYOPENCL_NO_CACHE": "1"}
        if subprocess.run(cmd, env=env).returncode:
            raise Fail("the conversion to EXL3 failed")

    # --------------------------------------------------------------- bench --
    def cmd_bench(self) -> None:
        """End-to-end through the HTTP server: a short coding prompt (decode speed) and a ~4K-token prompt (prefill
        speed / time to first token)."""
        def ask(prompt: str, max_tokens: int) -> tuple[int, int, float, float]:
            body = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "stream": True,
                               "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}).encode()
            req = urllib.request.Request(f"http://{self.host}:{self.port}/v1/chat/completions", body, {"Content-Type": "application/json"})
            t0, first, usage = time.time(), None, {}
            with urllib.request.urlopen(req, timeout=600) as r:
                for raw in r:
                    line = raw.decode().strip()
                    if not line.startswith("data:") or line.endswith("[DONE]"):
                        continue
                    d = json.loads(line[5:])
                    usage = d.get("usage") or usage
                    if first is None and d.get("choices") and (d["choices"][0].get("delta") or {}).get("content"):
                        first = time.time()
            t1 = time.time()
            written = usage.get("completion_tokens", 0)
            return usage.get("prompt_tokens", 0), written, (first or t1) - t0, written / max(t1 - (first or t0), 1e-9)
        code = "Write a Python function that parses an nginx access log line into a dict, with a docstring and 3 unit tests."
        long = ("Summarize the following log in 5 bullet points.\n" +
                "\n".join(f'10.0.{i%256}.{i%97} - - [12/Dec/2026:10:{i%60:02d}:00] "GET /api/v1/items/{i} HTTP/1.1" 200 {i*7%5000}' for i in range(220)))
        ask(code, 32)  # warm-up
        for name, prompt, n in (("code", code, 600), ("code", code, 600), ("4K-prompt", long, 200)):
            p, c, ttft, tps = ask(prompt, n)
            print(f"{name:10s} prompt {p:5d} tok  TTFT {ttft:6.2f}s (~{p/max(ttft,1e-9):7.0f} tok/s prefill)  gen {c:4d} tok @ {tps:6.1f} tok/s")

    # --------------------------------------------------- storage / removal --
    def cmd_models(self, sub: str = "list") -> None:
        if sub != "list":
            raise Fail("usage: engine.py models [list]  (download/verify/delete: ik-local-ai-cli -> Models & storage)")
        log(f"Models for xe-serve (PLE table: {self.ple_file})")
        storage_report(self.model_dir, self.ple_dir)
        for d in (self.model_dir, self.ple_dir):
            list_files(d, "*", at_least=1 << 20, shown_in=f"{d.name}/")

    def cmd_uninstall(self) -> None:
        print("This removes the xe-serve engine build:")
        print(f"  - stops the server ({self.where})")
        print(f"  - deletes the xe-serve checkout + build: {self.dir}")
        print(f"  - deletes {LINK} (if it points into {self.dir}), ~/.cache/xe-serve, ~/.local/share/xe-serve")
        if self.convert_tools.is_dir():
            print(f"  - deletes the EXL3 conversion tools: {self.convert_tools}")
        print(f"  - deletes logs: {self.log_dir}")
        print(f"Models stay in {self.models_dir} (delete them from the CLI: Models & storage).")
        print("System packages stay; they may be shared with other engines.")
        confirm("Continue?")
        self.stop_or_fail()
        if LINK.is_symlink() and self.dir in LINK.resolve().parents:
            LINK.unlink()
            log(f"Removed {LINK}")
        safe_rm(self.dir, self.convert_tools, Path.home() / ".cache/xe-serve", Path.home() / ".local/share/xe-serve", self.log_dir)
        log("xe-serve uninstalled.")


if __name__ == "__main__":
    XeServe.main()
