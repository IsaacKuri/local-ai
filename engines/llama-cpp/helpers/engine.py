#!/usr/bin/env python3
"""engines/llama-cpp/helpers/engine.py — llama.cpp engine module helper.

Installs llama.cpp for the selected GPU's vendor/arch and runs llama-server:
  intel  -> SYCL backend, built from source (oneAPI)
  nvidia -> CUDA backend: llama.cpp's prebuilt Ubuntu release (CUDA 12.8 or 13.x runtime
            bundled, no toolkit needed); INSTALL_METHOD=source builds for the arch (sm_89 -> 89)
  amd    -> HIP backend, built from source against the installed ROCm (llama.cpp's releases have
            no ROCm build for Linux after b13468)
  BACKEND=vulkan|cpu overrides the choice (vulkan: any vendor; cpu: tests without a GPU)

Normally driven by ik-local-ai-cli (which passes ENGINE_SRC, MODELS_DIR, GPU_VENDOR/GPU_ARCH/GPU_PCI/GPU_NAME, the preset and
the model env). Also usable on its own. Card-specific values come from presets, never from this file.

Usage:  ./engine.py <command>
  install [ref]    prebuilt: download release <ref> (tag like b13401; default: latest);
                   source: clone/fetch, check out <ref> (tag, branch or commit) and build
  version          installed version (git describe), exit 1 if not installed
  info             ports/paths as KEY=VALUE (used by the CLI)
  check            show what the GPU stack sees
  args             print the llama-server command line a preset would run (starts nothing)
  serve            run llama-server in the foreground
  start            run llama-server in a detached tmux session
  stop             stop the server (tmux session or this engine on $PORT)
  restart          stop + start
  status           is it running, pid, health
  bench            llama-bench: prompt processing + decode at several depths
  env              print the runtime environment that serve/bench use
  download         Qwen4 helper models: download the GGUF quant + engram table (resumable)
  models [list]    model files, sizes, free disk space
  models verify    check downloaded files against Hugging Face (size / sha256)
  uninstall        stop the server, delete the llama.cpp checkout/build and
                   logs (models are kept)                    (asks; -y skips)

Every setting (see __init__ below) can be overridden from the environment, e.g.
  CTX=131072 ./engine.py serve

Sources for the tuning choices are in REFERENCES.MD: unsloth-qwen4, unsloth-qwen4-gguf, llama-cpp-sycl, llama-cpp-build,
b70-qwen4, llama-cpp-34375, mtp-multi-gpu, compute-runtime-1078.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cli"))
from localai_cli.helper import (HOST, Fail, Helper, confirm, executable, git_checkout, git_describe, http_get, list_files,  # noqa: E402
                                log, prebuilt, read, run, safe_rm, setting, show_memory, storage_report, warn, words)

HERE = Path(__file__).resolve().parent
RELEASES = "https://github.com/ggml-org/llama.cpp/releases"
BACKENDS = {"intel": "sycl", "nvidia": "cuda", "amd": "hip"}


def sha256(f: Path) -> str:
    with open(f, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


class LlamaCpp(Helper):
    id = "llama-cpp"
    default_port = 8080
    commands = ("install", "version", "info", "check", "args", "download", "serve", "start", "stop", "restart", "status", "bench",
                "env", "models", "uninstall")
    settings = ("CTX", "PARALLEL", "BATCH", "UBATCH", "KV_TYPE", "CPU_MOE", "MTP", "MTP_DEPTH", "MTP_FILE", "REASONING", "SAMPLING",
                "SPARSE_FA", "QUANT", "ENGRAM", "VISION", "MMPROJ", "MMPROJ_FILE", "MODEL_FILE", "EXTRA_ARGS", "MMPROJ_OFFLOAD", "THREADS",
                "MODEL_DIR", "LLAMA_DIR", "BUILD_DIR", "BACKEND", "INSTALL_METHOD")

    def __init__(self) -> None:
        super().__init__()
        self.gpu.vendor = self.gpu.vendor or "intel"
        self.backend = setting("BACKEND", BACKENDS.get(self.gpu.vendor, "vulkan"))
        # prebuilt = llama.cpp's own release archives; source = clone + cmake. SYCL is built here
        # (AOT kernels for the card), HIP because there is no prebuilt one any more [ref: llama-cpp-releases].
        # Windows has prebuilt ones for all of them.
        self.method = setting("INSTALL_METHOD", "source" if self.backend in ("sycl", "hip") and HOST.id != "windows" else "prebuilt")
        self.dir = Path(setting("LLAMA_DIR", self.src()))                          # checkout / downloads
        self.build = Path(setting("BUILD_DIR", self.dir / f"build-{self.backend}"))
        self.server = self.build / f"bin/llama-server{HOST.exe}"

        # Models: MODEL_FILE (a GGUF, the first shard of a split one) + MMPROJ_FILE (vision) come from
        # the model manifest. Without MODEL_FILE the Qwen4-35B-A3B helper model below is used (engram
        # table re-stamped as shard 2, Qwen sampling, MTP head).
        self.qwen4_helper = not setting("MODEL_FILE")
        self.hf_repo = setting("HF_REPO", "unsloth/Qwen4-35B-A3B-GGUF")
        self.model_dir = Path(setting("MODEL_DIR", self.models_dir / "Qwen4-35B-A3B-GGUF"))
        self.quant = setting("QUANT", "UD-IQ4_XS")             # manifests/presets set it per model and card
        # Engram (20.5B-value n-gram table) lives in system RAM. Q8_0 is ~6% lower KLD
        # than the IQ4_NL table bundled with the quant; costs ~22 GB RAM instead of 11.5.
        self.engram = setting("ENGRAM", "Q8_0")
        self.mmproj_name = setting("MMPROJ", "mmproj-F16.gguf")     # F16: BF16 has no fast path on every backend
        if self.qwen4_helper:
            self.model_file = self.model_dir / self.quant / self.shard(1)
            self.mmproj: Path | None = self.model_dir / "mmproj" / self.mmproj_name           # own folder, deleted with the model
        else:
            self.model_file = Path(setting("MODEL_FILE"))
            self.mmproj = Path(setting("MMPROJ_FILE")) if setting("MMPROJ_FILE") else None
        self.mtp_file = setting("MTP_FILE")                    # a separate MTP drafter GGUF (mtp-*.gguf); empty = the model's own MTP head

        self.ctx = int(setting("CTX", 65536))                  # per-slot context; presets set it per card
        self.parallel = int(setting("PARALLEL", 1))            # 1 agent = whole cache in one slot; 2 for subagents
        self.batch = setting("BATCH", 4096)
        self.ubatch = setting("UBATCH", 2048)                  # larger = faster prefill, more VRAM
        self.kv_type = setting("KV_TYPE", "q8_0")              # halves KV vs f16, perplexity unchanged in tests
        self.cpu_moe = int(setting("CPU_MOE", 0))              # MoE layers whose experts stay in host RAM (partial fit; slower)
        self.mtp = setting("MTP", int(self.qwen4_helper))      # built-in multi-token-prediction draft head (Qwen4)
        self.mtp_depth = setting("MTP_DEPTH", 2)               # depth 2 = Unsloth default; 3+ was slower
        self.reasoning = setting("REASONING", "on")            # on = thinking (coding/agents); off = quick replies
        self.sampling = setting("SAMPLING", "qwen" if self.qwen4_helper else "model")          # model = the GGUF's own defaults
        self.threads = setting("THREADS", min(8, HOST.cores()))        # flat from 8-32 threads in tests
        # Vision: the multimodal projector (Qwen4 ViT, ~0.9 GB) lets the server accept
        # images. Used when the file exists; VISION=0 turns it off (frees its VRAM).
        self.vision = setting("VISION", 1) != "0"
        self.mmproj_offload = setting("MMPROJ_OFFLOAD", 1)     # 0 = keep the projector on the CPU (slower image encode)
        self.extra_args = words(setting("EXTRA_ARGS"))         # more llama-server flags from a manifest or preset

    def shard(self, n: int) -> str:
        return f"Qwen4-35B-A3B-{self.quant}-0000{n}-of-00002.gguf"

    @property
    def vision_on(self) -> bool:
        return self.vision and self.mmproj is not None and self.mmproj.is_file()

    def info(self) -> dict[str, object]:
        return {**self.base_info(), "ENGINE_DIR": self.dir, "BIN": self.server if executable(self.server) else "", "BACKEND": self.backend,
                "INSTALL_METHOD": self.method, "MODEL_DIRS": self.model_dir if self.qwen4_helper else self.model_file.parent,
                "MODEL": f"Qwen4-35B-A3B {self.quant}" if self.qwen4_helper else self.model_file.name}

    # ------------------------------------------------------- the GPU stack --
    def load_oneapi(self) -> None:
        """Take over the environment of the installed oneAPI (oneapi.sh picks its versions)."""
        r = subprocess.run(["bash", "-c", '. "$0" && ik_oneapi_load && exec env -0', str(HERE / "oneapi.sh")], stdout=subprocess.PIPE)
        if r.returncode:
            raise Fail("oneAPI not installed (dependency 'oneapi': ik-local-ai-cli -> Engine settings -> llama-cpp)")
        env = dict(e.split("=", 1) for e in r.stdout.decode(errors="surrogateescape").split("\0") if "=" in e)
        os.environ.update({k: v for k, v in env.items() if k not in ("_", "SHLVL", "PWD", "OLDPWD")})
        self.intel_driver()

    def level_zero_index(self) -> str:
        """Level Zero index of the selected card (multi-GPU / iGPU safe). WSL names
        devices by PCI id ("Intel(R) Graphics [0xe211]"), Linux by model name."""
        if HOST.id == "windows":                 # no sycl-ls there: llama.cpp itself lists the cards, by name
            env = {**os.environ, "ONEAPI_DEVICE_SELECTOR": "level_zero:gpu"}
            r = subprocess.run([str(self.server), "--list-devices"], env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            words_of = lambda text: set(re.findall(r"[a-z0-9]+", re.sub(r"\((r|tm)\)", "", text.lower()))) - {"intel", "graphics"}
            found = [m[1] for m in re.finditer(r"(?m)^\s*SYCL(\d+): (.*?)(?: \(\d+ MiB.*)?$", r.stdout) if words_of(self.gpu.name) == words_of(m[2])]
            if not found:
                warn(f"selected GPU ({self.gpu.pci or '?'} {self.gpu.name}) not found by llama-server --list-devices; using device 0")
            return self.nth(found) or "0"
        rows = [r for r in read("sycl-ls", "--ignore-device-selectors").splitlines() if "level_zero:gpu" in r]
        for pattern in (rf"\[0x{self.device_id}\]" if self.device_id else "", re.sub(r"\\[()]", ".", re.escape(self.gpu.name))):
            found = [m[1] for r in rows if pattern and re.search(pattern, r, re.I) and (m := re.search(r"\[level_zero:(\d+)\]", r))]
            if found:
                return self.nth(found)
        warn(f"selected GPU ({self.gpu.pci or '?'} {self.gpu.name}) not found by sycl-ls; using device 0")
        return "0"

    def runtime_env(self) -> None:
        """Set what llama.cpp's programs need to run on the selected card."""
        env = os.environ
        if self.backend == "cuda":
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            if index := self.cuda_index():
                env["CUDA_VISIBLE_DEVICES"] = setting("CUDA_VISIBLE_DEVICES", index)
            elif self.gpu.pci:
                warn(f"selected GPU ({self.gpu.pci}) not found by nvidia-smi; using CUDA's default device")
        elif self.backend == "hip" and (index := self.hip_index()):
            env["HIP_VISIBLE_DEVICES"] = setting("HIP_VISIBLE_DEVICES", index)
        elif self.backend == "vulkan" and (index := self.vulkan_index()):
            env["GGML_VK_VISIBLE_DEVICES"] = setting("GGML_VK_VISIBLE_DEVICES", index)
        elif self.backend == "sycl":
            if HOST.id != "windows":             # the Windows build brings what it needs
                self.load_oneapi()
            env["ONEAPI_DEVICE_SELECTOR"] = setting("ONEAPI_DEVICE_SELECTOR") or f"level_zero:{self.level_zero_index()}"
            env["SYCL_CACHE_PERSISTENT"] = "0"       # =1 crashes on some Intel GPUs [ref: intel-llvm-21972]
            env["ZES_ENABLE_SYSMAN"] = "1"           # lets llama.cpp query free VRAM
            env["GGML_SYCL_MMID_SCHED"] = "3"        # MoE experts down the grouped XMX path: biggest prefill gain
            env["GGML_SYCL_SPARSE_FA"] = setting("SPARSE_FA", 1)     # big decode gain past ~32K context
            # GGML_SYCL_FA_ONEDNN defaults to 1 (oneDNN flash attention on XMX). Do NOT
            # pass "-fa on" on the command line: it overrides that path (-20% prefill).

    def cmd_env(self) -> None:
        self.runtime_env()
        for k in sorted(os.environ):
            if k.startswith(("SYCL_", "ZES_", "GGML_", "CUDA_", "HIP_")) or k == "ONEAPI_DEVICE_SELECTOR":
                print(f"{k}={os.environ[k]}")

    def cmd_check(self) -> None:
        card = f"Selected GPU {self.gpu.pci or '?'} ->"
        if self.backend == "cuda":
            print(read("nvidia-smi") or "nvidia-smi not found (WSL: /usr/lib/wsl/lib; Linux: the NVIDIA driver)")
            log(f"{card} CUDA index {self.cuda_index()}")
        elif self.backend == "hip":
            print("\n".join(re.findall(r"(?m)^.*(?:Marketing|gfx).*$", read("rocminfo"))[:10]) or "rocminfo not found")
            log(f"{card} HIP index {self.hip_index()}")
        elif self.backend == "vulkan":
            rows = re.findall(r"(?m)^.*(?:GPU[0-9]|deviceName|deviceID|driverName).*$", read("vulkaninfo", "--summary"))
            print("\n".join(rows) or "vulkaninfo not found (vulkan-tools)")
            log(f"{card} Vulkan index {self.vulkan_index()}")
        elif self.backend == "cpu":
            log("CPU backend: no GPU")
        else:
            self.runtime_env()
            if HOST.id != "windows":
                log("sycl-ls")
                print(read("sycl-ls", "--ignore-device-selectors"))
            log(f"{card} Level Zero index {self.level_zero_index()}")
            if executable(tool := self.build / "bin/llama-ls-sycl-device"):
                log(f"llama-ls-sycl-device (ONEAPI_DEVICE_SELECTOR={os.environ['ONEAPI_DEVICE_SELECTOR']})")
                subprocess.run([tool])
        show_memory()

    # ------------------------------------------------------------- install --
    def prebuilt_assets(self, tag: str) -> list[str]:
        """Archive names in llama.cpp's releases. CUDA: the 13.x build needs a driver with CUDA 13 (R580+), older drivers
        get the 12.8 build; the cudart-* archive carries the runtime."""
        if self.backend == "cuda":
            v = re.search(r"CUDA Version: *(\d+)", read("nvidia-smi", failed_too=True))
            old = "12.4" if HOST.id == "windows" else "12.8"
            series = setting("CUDA_SERIES", "13.5" if v and int(v[1]) >= 13 else old)
            if HOST.id == "windows":
                return [f"llama-{tag}-bin-win-cuda-{series}-x64.zip", f"cudart-llama-bin-win-cuda-{series}-x64.zip"]
            return [f"{p}llama-{tag}-bin-ubuntu-cuda-{series}-x64.tar.gz" for p in ("", "cudart-")]
        if HOST.id == "windows":
            kind = {"hip": f"rocm-{setting('ROCM_SERIES', '10.0')}", "vulkan": "vulkan", "cpu": "cpu", "sycl": "sycl"}[self.backend]
            return [f"llama-{tag}-bin-win-{kind}-x64.zip"]
        kind = {"hip": f"rocm-{setting('ROCM_SERIES', '10.0')}-", "vulkan": "vulkan-", "cpu": "",
                "sycl": "sycl-" if int((re.match(r"b(\d+)", tag) or (0, 0))[1]) >= 13833 else "sycl-fp16-"}[self.backend]       # renamed in b13833
        return [f"llama-{tag}-bin-ubuntu-{kind}x64.tar.gz"]

    def newest_build(self) -> str:
        """Tag of the newest build that has the archives for this card. Not GitHub's "latest": that is a vX.Y.Z release,
        which has no Linux archives. A build can lack some too, while they are uploaded or when one failed.
        Through the feed, not the API, which refuses after some requests."""
        try:
            for tag in re.findall(r"/releases/tag/(b\d+)\"", http_get(f"{RELEASES}.atom").decode(errors="replace")):
                try:
                    for name in self.prebuilt_assets(tag):
                        urllib.request.urlopen(urllib.request.Request(f"{RELEASES}/download/{tag}/{name}", method="HEAD"), timeout=30).close()
                    return tag
                except urllib.error.HTTPError as exc:
                    if exc.code != 404:
                        raise
                    log(f"{tag} has no {name}; trying the build before it")
        except OSError as exc:
            raise Fail(f"could not ask {RELEASES} for the newest build: {exc}") from None
        raise Fail(f"none of the newest llama.cpp builds has a prebuilt {self.backend} archive; install a tag like b13401")

    def install_prebuilt(self, tag: str) -> None:
        if tag in ("master", "latest"):
            tag = self.newest_build()
        new = self.build / "bin.new"
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir(parents=True)
        try:       # sizes and checksums; not there when GitHub's API can't be reached (rate limit)
            release = json.loads(http_get(f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}"))
            listed = {a["name"]: a for a in release.get("assets", [])}
        except (OSError, ValueError, KeyError):
            listed = {}
        for name in self.prebuilt_assets(tag):
            a = listed.get(name, {})
            prebuilt(f"{RELEASES}/download/{tag}/{name}", new, a.get("size", 0), (a.get("digest") or "").removeprefix("sha256:"),
                     missing=f"no {name} in llama.cpp release {tag} (prebuilt {self.backend}); try another release or INSTALL_METHOD=source")
        if not executable(new / self.server.name):
            raise Fail(f"llama-server missing from the {tag} archive")
        shutil.rmtree(self.build / "bin", ignore_errors=True)
        HOST.replace(new, self.build / "bin")
        (self.build / ".ik-release").write_text(tag + "\n")
        log(f"llama.cpp {tag} ({self.backend}, prebuilt) in {self.build}/bin")
        r = subprocess.run([self.server, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        print("\n".join(r.stdout.splitlines()[:3]))

    @staticmethod
    def hip_clang() -> str:
        return f"{read('hipconfig', '-l')}/clang"

    def cmake_options(self) -> tuple[list[str], list[str]]:
        """(options, targets) of a source build."""
        arch, opts = self.gpu.arch, ["-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF"]
        targets = ["llama-server", "llama-bench", "llama-cli"]
        if self.backend == "sycl":
            opts += ["-DGGML_SYCL=ON", "-DGGML_SYCL_F16=ON", "-DCMAKE_C_COMPILER=icx", "-DCMAKE_CXX_COMPILER=icpx",
                     # 64-bit SYCL indices: without this >~128K context overflows and crashes
                     "-DCMAKE_CXX_FLAGS=-fsycl-id-queries-range=size_t"]
            targets.append("llama-ls-sycl-device")
            # AOT-compile kernels for the GPU's arch (e.g. bmg-g21) when ocloc is installed; otherwise JIT. SYCL_ARCH="" forces JIT.
            if (aot := os.environ.get("SYCL_ARCH", "auto")) == "auto":
                aot = arch
            aot = aot if aot.startswith(("bmg-", "acm-")) else ""          # AOT only for known dGPU archs
            # Without ocloc the AOT step "succeeds" but ships no usable GPU kernels and
            # every model segfaults on its first op. Fall back to JIT instead.
            if aot and not shutil.which("ocloc"):
                warn(f"ocloc not found: building JIT kernels instead of AOT for {aot} (slower first load)")
                aot = ""
            # AOT needs shared libs: ggml-sycl carries its spir64_gen link options as PRIVATE, so in a
            # static build the programs link with the default spir64 target and drop every kernel
            # (llama-server then segfaults on load). In libggml-sycl.so the AOT device link happens.
            opts += [f"-DGGML_SYCL_DEVICE_ARCH={aot}", "-DBUILD_SHARED_LIBS=ON"] if aot else []
        elif self.backend == "cuda":
            opts += [f"-DCMAKE_CUDA_ARCHITECTURES={arch[3:]}"] if arch.startswith("sm_") else []
            opts += ["-DGGML_CUDA=ON"]
        elif self.backend == "hip":
            # ROCm's clang for the GPU code only: hipcc as the C++ compiler is llama.cpp's old way, and it looks for a card each time
            opts += ["-DGGML_HIP=ON", f"-DCMAKE_HIP_COMPILER={self.hip_clang()}"]
            opts += [f"-DGPU_TARGETS={arch}"] if arch.startswith("gfx") else []
        elif self.backend == "vulkan":
            opts += ["-DGGML_VULKAN=ON"]
        return opts, targets

    def cmd_install(self, ref: str = "") -> None:
        ref = ref or setting("LLAMA_REF", "master")
        self.build.mkdir(parents=True, exist_ok=True)
        if self.method == "prebuilt":
            return self.install_prebuilt(ref)
        # .ik-built = version of the binaries in BUILD_DIR. The checkout moves before the build, so after a
        # failed build `git describe` would name a version that was never built.
        built, release = self.build / ".ik-built", self.build / ".ik-release"
        if release.is_file():
            release.replace(built)
        elif not built.is_file() and executable(self.server) and (self.dir / ".git").is_dir():
            built.write_text(git_describe(self.dir) + "\n")
        if self.backend == "sycl":
            self.load_oneapi()
            if not shutil.which("icpx"):
                raise Fail("no oneAPI compiler (icpx) found, only its runtime. Install it: Engine settings -> llama-cpp -> Dependencies, "
                           "or: sudo apt install intel-oneapi-compiler-dpcpp-cpp")
        if self.backend == "hip":
            if not shutil.which("hipconfig"):
                raise Fail("ROCm is not installed. Install it: Engine settings -> llama-cpp -> Dependencies -> AMD ROCm")
            os.environ["HIP_PATH"] = setting("HIP_PATH", read("hipconfig", "-R"))
        compiler = read({"sycl": "icpx", "hip": self.hip_clang()}.get(self.backend, "c++"), "--version").partition("\n")[0]
        if self.backend == "sycl":
            log(f"Compiler: {compiler}")
        git_checkout("https://github.com/ggml-org/llama.cpp", self.dir, ref)
        log(f"llama.cpp at {git_describe(self.dir)} ({read('git', '-C', self.dir, 'log', '-1', '--format=%h %cs %s')})")
        opts, targets = self.cmake_options()
        log(f"Building {self.backend} backend for {self.gpu.vendor or '?'}/{self.gpu.arch or '?'} into {self.build}")
        # Reconfigure from scratch so switching AOT <-> JIT never reuses stale cache
        (self.build / "CMakeCache.txt").unlink(missing_ok=True)
        # A new compiler (apt upgrade) doesn't make old object files stale for make: drop them, so one
        # binary never mixes two compilers. The installed programs stay until they are linked again.
        last = self.build / ".ik-compiler"
        if not last.is_file() or last.read_text().strip() != compiler:
            for o in self.build.rglob("*.o"):
                o.unlink()
            shutil.rmtree(self.build / "CMakeFiles", ignore_errors=True)
            last.write_text(compiler + "\n")
        run("cmake", "-S", self.dir, "-B", self.build, *opts)
        run("cmake", "--build", self.build, "--config", "Release", f"-j{HOST.cores()}", "--target", *targets)
        if self.backend == "sycl":                 # a SYCL build without GPU kernels "succeeds" and then segfaults
            lib = self.build / "bin/libggml-sycl.so"
            lib = lib if lib.exists() else self.server
            sizes = [int(r.split()[2], 16) for r in read("objdump", "-h", lib).splitlines() if "OFFLOAD_BUNDLE__sycl" in r]
            if sizes and max(sizes) < 1 << 20:
                raise Fail(f'the SYCL build has no GPU kernels ({max(sizes)} bytes in {lib.name}); rebuild with SYCL_ARCH="" (JIT)')
        built.write_text(git_describe(self.dir) + "\n")
        log(f"Built: {self.build}/bin")

    def version(self) -> str:
        if not executable(self.server):
            return ""
        for f in (self.build / ".ik-release", self.build / ".ik-built"):
            if f.is_file():
                return f.read_text().strip()
        return git_describe(self.dir) if (self.dir / ".git").is_dir() else ""

    def cmd_version(self) -> None:
        if not (v := self.version()):
            print("not installed", file=sys.stderr)
            raise SystemExit(1)
        print(v)

    # --------------------------------------------------------------- serve --
    def server_args(self) -> list[str]:
        kv = self.kv_type
        a = ["-m", str(self.model_file)]
        # Qwen4: the engram table stays in system RAM, read lazily from the mmap'd file.
        a += ["--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU"] if self.qwen4_helper else []
        a += ["-ngl", "99", "-c", str(self.ctx * self.parallel), "--parallel", str(self.parallel), "-ctk", kv, "-ctv", kv,
              "-b", self.batch, "-ub", self.ubatch, "-t", self.threads, "--no-context-shift", "--jinja",
              "--metrics",                         # Prometheus /metrics (CLI GUI graphs)
              "--host", self.host, "--port", str(self.port)]
        a += ["--no-kv-unified"] if self.parallel > 1 else []
        a += ["--n-cpu-moe", str(self.cpu_moe)] if self.cpu_moe > 0 else []
        if self.vision_on:
            a += ["--mmproj", str(self.mmproj)]
            a += ["--no-mmproj-offload"] if self.mmproj_offload == "0" else []
        if self.mtp == "1":
            a += ["--spec-type", "draft-mtp", "--spec-draft-n-max", self.mtp_depth, "--cache-type-k-draft", kv, "--cache-type-v-draft", kv]
            a += ["--model-draft", self.mtp_file, "-ngld", "99"] if self.mtp_file else []
        a += ["--reasoning", "off"] if self.reasoning == "off" else []
        # Qwen's recommended sampling (Unsloth guide), per reasoning mode; other models keep the
        # GGUF's own defaults (SAMPLING=model)
        if self.sampling == "qwen":
            a += (["--temp", "0.7", "--top-p", "0.8", "--top-k", "20", "--min-p", "0", "--presence-penalty", "1.5"] if self.reasoning == "off"
                  else ["--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0"])
        # The prompt cache in host RAM (8 GiB by default) takes at most a quarter of the RAM limit
        quarter = int(setting("IK_RAM_LIMIT_MB", 0)) // 4
        if 0 < quarter < 8192 and not {"--cache-ram", "-cram"} & set(self.extra_args):
            a += ["--cache-ram", str(quarter)]
        return a + self.extra_args

    def cmd_args(self) -> None:
        print(self.server, *self.server_args())

    def cmd_serve(self, *more: str) -> None:
        if not self.model_file.is_file():
            raise Fail(f"model missing: {self.model_file} (download it from the CLI: Models & storage)")
        if not executable(self.server):
            raise Fail(f"llama-server not installed in {self.build}; install the engine first")
        self.runtime_env()
        # a system upgrade can remove libraries this build was linked with (a new oneAPI major release)
        if self.backend == "sycl" and (gone := sorted(set(re.findall(r"(?m)^\s*(\S+).*not found", read("ldd", self.server, failed_too=True))))):
            raise Fail(f"llama.cpp was built with libraries that are gone after a system upgrade: {' '.join(gone)} - rebuild it: "
                       f"Engine settings -> llama-cpp -> Versions -> {self.version()}")
        args = self.server_args()
        chosen = "".join(f"{k}={os.environ[k]} " for k in ("ONEAPI_DEVICE_SELECTOR", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
                                                           "GGML_VK_VISIBLE_DEVICES") if os.environ.get(k))
        log(f"backend={self.backend} {chosen} CTX={self.ctx}  PARALLEL={self.parallel}  MTP={self.mtp}  vision={'on' if self.vision_on else 'off'}")
        # Vulkan with no device falls back to the CPU without a word: say so (WSL needs Mesa's dozen driver)
        if self.backend == "vulkan" and "vulkan" not in read(self.server, "--list-devices").lower():
            warn("Vulkan sees no GPU: the model runs on the CPU (install mesa-vulkan-drivers; check with vulkaninfo --summary)")
        if self.vision and self.mmproj and not self.mmproj.is_file():
            warn(f"no vision projector ({self.mmproj}): images are rejected. Download the model again to add it.")
        os.environ["LLAMA_ARG_CORS_ORIGINS"] = setting("LLAMA_ARG_CORS_ORIGINS", "localhost")   # default "*" lets every website use it
        log(f"llama-server {' '.join(args)}")
        HOST.become([str(self.server), *args, *more])

    def cmd_bench(self, *more: str) -> None:
        if not self.model_file.is_file():
            raise Fail("model missing; run: engine.py download")
        self.runtime_env()
        depths = setting("DEPTHS", "0,16384,32768")
        log(f"llama-bench pp2048 + tg128 at depths {depths} (KV {self.kv_type}, ub {self.ubatch})")
        run(self.build / f"bin/llama-bench{HOST.exe}", "-m", self.model_file, "-ngl", "99", *(["-ot", "per_layer_token_embd=CPU"] if self.qwen4_helper else []),
            "-ctk", self.kv_type, "-ctv", self.kv_type, "-b", self.batch, "-ub", self.ubatch, "-t", self.threads,
            "-p", "2048", "-n", "128", "-d", depths, "-r", setting("REPS", 3), *more)

    # ---------------------------------------------------------- the models --
    def fetch(self, path: str, dest: Path) -> None:
        """Download a file of the model's repository (resumable)."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        log(f"Downloading {path}")
        run("curl", "-L", "--fail", "--retry", "5", "--retry-delay", "5", "-C", "-", "-o", dest, f"https://huggingface.co/{self.hf_repo}/resolve/main/{path}")

    def cmd_download(self) -> None:
        if not self.qwen4_helper:
            raise Fail("this model is downloaded by the CLI from Hugging Face (Models & storage)")
        self.fetch(f"{self.quant}/{self.shard(1)}", self.model_file)
        table = self.model_dir / self.quant / self.shard(2)
        done = table.with_name(f"{table.name}.engram-{self.engram}")
        if done.is_file():
            log(f"Engram {self.engram} already installed as shard 2")
        else:
            # Instead of the bundled IQ4_NL table, install the $ENGRAM table in the
            # shard-2 slot (byte-identical except split numbering, per Unsloth's
            # engram README). Every tool then loads it — no --ple flag needed.
            src, tool = (self.model_dir / "engram" / n for n in (f"Qwen4-35B-A3B-engram-{self.engram}.gguf_file", "set_split.py"))
            for f in (src, tool):
                self.fetch(f"engram/{f.name}", f)
            run(sys.executable, tool, src, 2, 2)
            src.replace(table)
            done.touch()
        if not self.mmproj.is_file():
            self.fetch(self.mmproj_name, self.mmproj)          # vision projector
        log(f"Model ready: {self.model_file}")
        run("du", "-sh", self.model_dir / self.quant)

    def verify(self) -> None:
        """Shard 1 must match Hugging Face byte for byte (size + sha256). Shard 2 is the engram table re-stamped by
        set_split.py (3 header ints changed), so it is checked by size against the engram file it came from."""
        def tree(path: str) -> dict[str, dict]:
            return {f["path"]: f for f in json.loads(http_get(f"https://huggingface.co/api/models/{self.hf_repo}/tree/main/{path}", 60))}

        def report(state: str, f: Path, name: str) -> None:
            print(f"{state:14s} {f.stat().st_size / 2**30:6.2f} GiB  {name}")
        quant, engram, top, bad = tree(self.quant), tree("engram"), tree(""), 0
        one, two = (f"{self.quant}/{self.shard(n)}" for n in (1, 2))
        for rel, ref, hashed in ((one, quant[one], True), (two, engram[f"engram/Qwen4-35B-A3B-engram-{self.engram}.gguf_file"], False)):
            f = self.model_dir / rel
            if not f.exists():
                print(f"MISSING        {rel}")
                bad += 1
                continue
            state = "OK" if f.stat().st_size == ref["size"] else "SIZE-MISMATCH"
            if state == "OK" and hashed:
                state = "OK+sha256" if sha256(f) == ref["lfs"]["oid"] else "SHA-MISMATCH"
            bad += not state.startswith("OK")
            report(state, f, rel)
        if self.mmproj_name in top and self.mmproj.exists():
            state = "OK" if self.mmproj.stat().st_size == top[self.mmproj_name]["size"] else "SIZE-MISMATCH"
            bad += state != "OK"
            report(state, self.mmproj, f"{self.mmproj_name} (vision)")
        else:
            print(f"absent         {self.mmproj_name} (vision: images are rejected without it)")
        print("ALL GOOD" if not bad else f"{bad} PROBLEM(S)")
        if bad:
            raise SystemExit(1)

    def cmd_models(self, sub: str = "list") -> None:
        if sub == "verify":
            return self.verify()
        if sub != "list":
            raise Fail("usage: engine.py models [list|verify]  (download/delete: ik-local-ai-cli -> Models & storage)")
        log(f"Models for llama-cpp (active quant: {self.quant}, engram: {self.engram})")
        storage_report(self.model_dir)
        list_files(self.model_dir, "**/*.gguf", "**/*.gguf_file")

    def cmd_uninstall(self) -> None:
        print("This removes the llama.cpp engine build:")
        print(f"  - stops the server (tmux '{self.session}' / port {self.port})")
        print(f"  - deletes the llama.cpp checkout + builds: {self.dir}")
        print(f"  - deletes logs: {self.log_dir}")
        print(f"Models stay in {self.models_dir} (delete them from the CLI: Models & storage).")
        print("System packages (oneAPI, GPU runtime) stay; remove them from the CLI's dependency list.")
        confirm("Continue?")
        self.stop_or_fail()
        safe_rm(self.dir, self.build, self.log_dir)
        log("llama.cpp uninstalled.")


if __name__ == "__main__":
    LlamaCpp.main()
