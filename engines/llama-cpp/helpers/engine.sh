#!/usr/bin/env bash
# engines/llama-cpp/helpers/engine.sh — llama.cpp engine module helper.
# Installs llama.cpp for the selected GPU's vendor/arch and runs llama-server:
#   intel  -> SYCL backend, built from source (oneAPI)
#   nvidia -> CUDA backend: llama.cpp's prebuilt Ubuntu release (CUDA 12.8 or 13.x runtime
#             bundled, no toolkit needed); INSTALL_METHOD=source builds for the arch (sm_89 -> 89)
#   amd    -> HIP backend: the prebuilt ROCm release on native Linux; built from source against
#             the installed ROCm under WSL (AMD's WSL ROCm is older than the prebuilt one)
#   BACKEND=vulkan|cpu overrides the choice (vulkan: any vendor; cpu: tests without a GPU)
#
# Normally driven by ik-local-ai-cli (which passes ENGINE_SRC, MODELS_DIR,
# GPU_VENDOR/GPU_ARCH/GPU_PCI/GPU_NAME, the preset and the model env). Also usable
# on its own. Card-specific values come from presets, never from this file.
#
# Usage:  ./engine.sh <command>
#   install [ref]    prebuilt: download release <ref> (tag like b13401; default: latest);
#                    source: clone/fetch, check out <ref> (tag, branch or commit) and build
#   version          installed version (git describe), exit 1 if not installed
#   info             ports/paths as KEY=VALUE (used by the CLI)
#   check            show what the GPU stack sees
#   args             print the llama-server command line a preset would run (starts nothing)
#   serve            run llama-server in the foreground
#   start            run llama-server in a detached tmux session
#   stop             stop the server (tmux session or anything on $PORT)
#   restart          stop + start
#   status           is it running, pid, health
#   bench            llama-bench: prompt processing + decode at several depths
#   env              print the runtime environment that serve/bench use
#   download         Qwen4 helper models: download the GGUF quant + engram table (resumable)
#   models [list]    model files, sizes, free disk space
#   models verify    check downloaded files against Hugging Face (size / sha256)
#   uninstall        stop the server, delete the llama.cpp checkout/build and
#                    logs (models are kept)                    (asks; -y skips)
#
# Every setting below can be overridden from the environment, e.g.
#   CTX=131072 ./engine.sh serve
#
# Sources for the tuning choices are in REFERENCES.MD: unsloth-qwen4,
# unsloth-qwen4-gguf, llama-cpp-sycl, llama-cpp-build, b70-qwen4,
# llama-cpp-34375, mtp-multi-gpu, compute-runtime-1078.
set -euo pipefail

# ---------------------------------------------------------------- settings --
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$MODULE_DIR/../.." && pwd)"
# shellcheck source=../../../lib/common.sh
source "$REPO_ROOT/lib/common.sh"
SESSION="${SESSION:-ik-llama-cpp}"   # tmux session used by start/stop
LOG_DIR="${LOG_DIR:-$MODULE_DIR/logs}"

GPU_VENDOR="${GPU_VENDOR:-$(ik_gpu vendor)}"; GPU_VENDOR="${GPU_VENDOR:-intel}"
GPU_ARCH="${GPU_ARCH:-$(ik_gpu arch)}"
GPU_PCI="${GPU_PCI:-$(ik_gpu pci)}"     # vendor:device of the selected card
GPU_NAME="${GPU_NAME:-$(ik_gpu name)}"
if [[ -z "${BACKEND:-}" ]]; then
  case "$GPU_VENDOR" in
    intel)  BACKEND=sycl ;;
    nvidia) BACKEND=cuda ;;
    amd)    BACKEND=hip ;;
    *)      BACKEND=vulkan ;;
  esac
fi
# prebuilt = llama.cpp's own Ubuntu release archives; source = clone + cmake. SYCL is built here
# (AOT kernels for the card); HIP under WSL is built against the ROCm that AMD ships for WSL.
if [[ -z "${INSTALL_METHOD:-}" ]]; then
  case "$BACKEND" in
    sycl) INSTALL_METHOD=source ;;
    hip)  if is_wsl; then INSTALL_METHOD=source; else INSTALL_METHOD=prebuilt; fi ;;
    *)    INSTALL_METHOD=prebuilt ;;
  esac
fi

LLAMA_DIR="${LLAMA_DIR:-$(ik_engine_src llama-cpp "$IK_DATA_DIR/engines/llama-cpp/src")}"  # checkout / downloads
BUILD_DIR="${BUILD_DIR:-$LLAMA_DIR/build-$BACKEND}"
LLAMA_RELEASES="https://github.com/ggml-org/llama.cpp/releases"

# Intel: AOT-compile kernels for the GPU's arch (e.g. bmg-g21) when ocloc is
# installed; otherwise JIT. SYCL_ARCH="" forces JIT.
SYCL_ARCH="${SYCL_ARCH-auto}"

# Models: MODEL_FILE (a GGUF, the first shard of a split one) + MMPROJ_FILE (vision) come from
# the model manifest. Without MODEL_FILE the Qwen4-35B-A3B helper model below is used (engram
# table re-stamped as shard 2, Qwen sampling, MTP head).
MODEL_FILE="${MODEL_FILE:-}"
MMPROJ_FILE="${MMPROJ_FILE:-}"
MTP_FILE="${MTP_FILE:-}"             # a separate MTP drafter GGUF (mtp-*.gguf); empty = the model's own MTP head
EXTRA_ARGS="${EXTRA_ARGS:-}"         # more llama-server flags from a manifest or preset

HF_REPO="${HF_REPO:-unsloth/Qwen4-35B-A3B-GGUF}"
MODEL_DIR="${MODEL_DIR:-$(ik_models_dir)/Qwen4-35B-A3B-GGUF}"   # keep on ext4, NOT /mnt/c
# Default quant; manifests/presets set QUANT per model and card.
QUANT="${QUANT:-UD-IQ4_XS}"
# Engram (20.5B-value n-gram table) lives in system RAM. Q8_0 is ~6% lower KLD
# than the IQ4_NL table bundled with the quant; costs ~22 GB RAM instead of 11.5.
ENGRAM="${ENGRAM:-Q8_0}"

HOST="${HOST:-127.0.0.1}"            # never expose an unauthenticated API on 0.0.0.0
PORT="${PORT:-8080}"
CTX="${CTX:-65536}"                  # per-slot context; presets set it per card
PARALLEL="${PARALLEL:-1}"            # 1 agent = whole cache in one slot; 2 for subagents
BATCH="${BATCH:-4096}"
UBATCH="${UBATCH:-2048}"             # larger = faster prefill, more VRAM
KV_TYPE="${KV_TYPE:-q8_0}"           # halves KV vs f16, perplexity unchanged in tests
CPU_MOE="${CPU_MOE:-0}"              # MoE layers whose experts stay in host RAM (partial fit; slower)
MTP="${MTP:-$([[ -z "$MODEL_FILE" ]] && echo 1 || echo 0)}"   # built-in multi-token-prediction draft head (Qwen4)
MTP_DEPTH="${MTP_DEPTH:-2}"          # depth 2 = Unsloth default; 3+ was slower
REASONING="${REASONING:-on}"         # on = thinking (coding/agents); off = quick replies
SAMPLING="${SAMPLING:-$([[ -z "$MODEL_FILE" ]] && echo qwen || echo model)}"   # model = the GGUF's own defaults
SPARSE_FA="${SPARSE_FA:-1}"          # big decode gain past ~32K context
THREADS="${THREADS:-$(( $(nproc) < 8 ? $(nproc) : 8 ))}"   # flat from 8-32 threads in tests
# Vision: the multimodal projector (Qwen4 ViT, ~0.9 GB) lets the server accept
# images. Used when the file exists; VISION=0 turns it off (frees its VRAM).
VISION="${VISION:-1}"
MMPROJ="${MMPROJ:-mmproj-F16.gguf}"  # F16: BF16 has no fast path on every backend
MMPROJ_OFFLOAD="${MMPROJ_OFFLOAD:-1}"  # 0 = keep the projector on the CPU (slower image encode)

# ----------------------------------------------------------------- helpers --
qwen4_helper_model() { [[ -z "$MODEL_FILE" ]]; }
model_file() {
  if qwen4_helper_model; then echo "$MODEL_DIR/$QUANT/Qwen4-35B-A3B-$QUANT-00001-of-00002.gguf"; else echo "$MODEL_FILE"; fi
}
mmproj_file() {   # Qwen4: own folder, deleted with the model
  if qwen4_helper_model; then echo "$MODEL_DIR/mmproj/$MMPROJ"; else echo "$MMPROJ_FILE"; fi
}
vision_on() { [[ "$VISION" != 0 && -n "$(mmproj_file)" && -f "$(mmproj_file)" ]]; }

load_oneapi() {
  [[ -f "$IK_ONEAPI_DIR/setvars.sh" ]] || die "oneAPI not installed (dependency 'oneapi': ik-local-ai-cli -> Engines -> llama-cpp)"
  # Use the newest versions that can build, for builds and runs alike; MKL of the compiler's release
  # when there is one. `latest` may point at a runtime-only version. ONEAPI_VER=2026.2 forces one.
  local cfg cc mkl dnn sv=(--force)
  cc="$(ik_oneapi_pick compiler "${ONEAPI_VER:-}")"; mkl="$(ik_oneapi_pick mkl "$cc")"; dnn="$(ik_oneapi_pick dnnl)"
  cfg="$(mktemp --suffix=.txt)"
  { [[ -z "$cc" ]] || echo "compiler=$cc"; [[ -z "$mkl" ]] || echo "mkl=$mkl"; [[ -z "$dnn" ]] || echo "dnnl=$dnn"; } > "$cfg"
  [[ ! -s "$cfg" ]] || sv+=("--config=$cfg")
  # setvars.sh is not -u safe
  set +u; source "$IK_ONEAPI_DIR/setvars.sh" "${sv[@]}" >/dev/null; set -u
  rm -f "$cfg"
  # Ubuntu's intel-opencl-icd pulls in libze-intel-gpu-legacy1 (Alchemist /
  # Gen12 driver). Under WSL the Level Zero loader loads it too and sycl-ls /
  # llama.cpp segfault. Load only the current driver.
  export ZE_ENABLE_ALT_DRIVERS="${ZE_ENABLE_ALT_DRIVERS:-libze_intel_gpu.so.1}"
}

# Level Zero index of the selected card (multi-GPU / iGPU safe). WSL names
# devices by PCI id ("Intel(R) Graphics [0xe211]"), Linux by model name.
detect_device() {
  local devs idx="" pat
  devs="$(sycl-ls --ignore-device-selectors 2>/dev/null | grep 'level_zero:gpu' || true)"
  for pat in "${GPU_PCI:+\[0x${GPU_PCI#*:}\]}" "${GPU_NAME:+${GPU_NAME//[()]/.}}"; do
    [[ -n "$pat" ]] || continue
    idx="$(grep -iE -- "$pat" <<<"$devs" | sed -n 's/.*\[level_zero:\([0-9]\+\)\].*/\1/p' | head -1)"
    [[ -n "$idx" ]] && break
  done
  [[ -n "$idx" ]] || warn "selected GPU (${GPU_PCI:-?} ${GPU_NAME:-}) not found by sycl-ls; using device 0"
  echo "${idx:-0}"
}

runtime_env() {
  local idx
  case "$BACKEND" in
    cuda)
      export CUDA_DEVICE_ORDER=PCI_BUS_ID
      idx="$(ik_cuda_index)"
      [[ -n "$idx" ]] && export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$idx}"
      [[ -z "$idx" && -n "$GPU_PCI" ]] && warn "selected GPU ($GPU_PCI) not found by nvidia-smi; using CUDA's default device"
      return 0 ;;
    hip)
      idx="$(ik_hip_index)"
      [[ -n "$idx" ]] && export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-$idx}"
      return 0 ;;
    vulkan)
      idx="$(ik_vk_index)"
      [[ -n "$idx" ]] && export GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-$idx}"
      return 0 ;;
    sycl) ;;
    *) return 0 ;;
  esac
  load_oneapi
  export ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-level_zero:$(detect_device)}"
  export SYCL_CACHE_PERSISTENT=0       # =1 crashes on some Intel GPUs [ref: intel-llvm-21972]
  export ZES_ENABLE_SYSMAN=1           # lets llama.cpp query free VRAM
  export GGML_SYCL_MMID_SCHED=3        # MoE experts down the grouped XMX path: biggest prefill gain
  export GGML_SYCL_SPARSE_FA="$SPARSE_FA"
  # GGML_SYCL_FA_ONEDNN defaults to 1 (oneDNN flash attention on XMX). Do NOT
  # pass "-fa on" on the command line: it overrides that path (-20% prefill).
}

common_model_args() {
  # Qwen4: the engram table stays in system RAM, read lazily from the mmap'd file.
  qwen4_helper_model && echo --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
  true
}

# ---------------------------------------------------------------- commands --
cmd_check() {
  case "$BACKEND" in
    cuda) nvidia-smi || warn "nvidia-smi not found (WSL: /usr/lib/wsl/lib; Linux: the NVIDIA driver)"
          log "Selected GPU ${GPU_PCI:-?} -> CUDA index $(ik_cuda_index)"; free -g; return ;;
    hip)  rocminfo 2>/dev/null | grep -E "Marketing|gfx" | head || warn "rocminfo not found"
          log "Selected GPU ${GPU_PCI:-?} -> HIP index $(ik_hip_index)"; free -g; return ;;
    vulkan) vulkaninfo --summary 2>/dev/null | grep -E "GPU[0-9]|deviceName|deviceID|driverName" || warn "vulkaninfo not found (vulkan-tools)"
          log "Selected GPU ${GPU_PCI:-?} -> Vulkan index $(ik_vk_index)"; free -g; return ;;
    cpu)  log "CPU backend: no GPU"; free -g; return ;;
  esac
  load_oneapi
  log "sycl-ls"
  sycl-ls || true
  log "Selected GPU ${GPU_PCI:-?} -> Level Zero index $(detect_device)"
  if [[ -x "$BUILD_DIR/bin/llama-ls-sycl-device" ]]; then
    runtime_env
    log "llama-ls-sycl-device (ONEAPI_DEVICE_SELECTOR=$ONEAPI_DEVICE_SELECTOR)"
    "$BUILD_DIR/bin/llama-ls-sycl-device" || true
  fi
  log "RAM visible to WSL"; free -g
}

# Prebuilt Ubuntu archives from llama.cpp's releases. CUDA: the 13.x build needs a driver with
# CUDA 13 (R580+), older drivers get the 12.8 build; the cudart-* archive carries the runtime.
cuda_series() {
  local v
  v="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9]*\).*/\1/p' | head -1)"
  [[ "${v:-0}" -ge 13 ]] && echo 13.5 || echo 12.8
}

prebuilt_assets() {  # prebuilt_assets <tag> -> archive names, one per line
  local t="$1"
  case "$BACKEND" in
    cuda)   local s; s="${CUDA_SERIES:-$(cuda_series)}"
            echo "llama-$t-bin-ubuntu-cuda-$s-x64.tar.gz"; echo "cudart-llama-$t-bin-ubuntu-cuda-$s-x64.tar.gz" ;;
    hip)    echo "llama-$t-bin-ubuntu-rocm-${ROCM_SERIES:-10.0}-x64.tar.gz" ;;
    vulkan) echo "llama-$t-bin-ubuntu-vulkan-x64.tar.gz" ;;
    cpu)    echo "llama-$t-bin-ubuntu-x64.tar.gz" ;;
    sycl)   echo "llama-$t-bin-ubuntu-sycl-fp16-x64.tar.gz" ;;
  esac
}

# release_asset_info <tag> <name> -> "<size> <sha256>" from the GitHub API (sha256 empty when the
# release predates GitHub's asset digests). Nothing when the API can't be reached (rate limit).
release_asset_info() {
  curl -fsSL --connect-timeout 15 "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$1" 2>/dev/null \
    | python3 -c '
import json, sys
for a in json.load(sys.stdin).get("assets", []):
    if a.get("name") == sys.argv[1]:
        print(a.get("size", 0), (a.get("digest") or "").removeprefix("sha256:"))
' "$2" 2>/dev/null || true
}

install_prebuilt() {
  local ref="$1" a new="$BUILD_DIR/bin.new" dl="$LLAMA_DIR/downloads" info size sha have
  if [[ "$ref" == master || "$ref" == latest ]]; then   # newest bNNNNN build (the redirect, no API)
    ref="$(curl -fsSIL -o /dev/null -w '%{url_effective}' "$LLAMA_RELEASES/latest" | sed 's#.*/tag/##')"
    [[ "$ref" == b[0-9]* ]] || die "could not tell the latest llama.cpp build (got '$ref'); install a tag like b13401"
  fi
  mkdir -p "$dl"
  rm -rf "$new"; mkdir -p "$new"
  while read -r a; do
    info="$(release_asset_info "$ref" "$a")"; size="${info%% *}"; sha="${info#* }"
    [[ "$info" == *" "* ]] || { size=""; sha=""; }
    log "Downloading $a${size:+ ($((size / 1048576)) MiB)}"
    # -C -: resume a partial download left by an interrupted install
    curl -fL --retry 3 --retry-delay 3 -C - -o "$dl/$a" "$LLAMA_RELEASES/download/$ref/$a" \
      || die "no $a in llama.cpp release $ref (prebuilt $BACKEND); try another release or INSTALL_METHOD=source"
    have="$(stat -c %s "$dl/$a")"
    if [[ -n "$size" && "$have" != "$size" ]]; then
      rm -f "$dl/$a"; die "$a: $have bytes, the release lists $size; run install again"
    fi
    if [[ -n "$sha" ]]; then
      [[ "$(sha256sum "$dl/$a" | cut -d' ' -f1)" == "$sha" ]] || { rm -f "$dl/$a"; die "$a: sha256 mismatch; run install again"; }
      log "  sha256 ok"
    else
      warn "  $a: GitHub gave no checksum (API unreachable or an old release); only the archive was checked"
    fi
    tar -xzf "$dl/$a" -C "$new" --strip-components=1 || { rm -f "$dl/$a"; die "$a is not a valid archive"; }
    rm -f "$dl/$a"
  done < <(prebuilt_assets "$ref")
  rmdir "$dl" 2>/dev/null || true
  [[ -x "$new/llama-server" ]] || die "llama-server missing from the $ref archive"
  rm -rf "${BUILD_DIR:?}/bin"; mv "$new" "$BUILD_DIR/bin"
  echo "$ref" > "$BUILD_DIR/.ik-release"
  log "llama.cpp $ref ($BACKEND, prebuilt) in $BUILD_DIR/bin"
  "$BUILD_DIR/bin/llama-server" --version 2>&1 | head -3 || true
}

cmd_install() {
  local ref="${1:-${LLAMA_REF:-master}}"
  mkdir -p "$BUILD_DIR"
  if [[ "$INSTALL_METHOD" == prebuilt ]]; then install_prebuilt "$ref"; return; fi
  # .ik-built = version of the binaries in BUILD_DIR. The checkout moves before the build, so after a
  # failed build `git describe` would name a version that was never built.
  if [[ -f "$BUILD_DIR/.ik-release" ]]; then
    mv -f "$BUILD_DIR/.ik-release" "$BUILD_DIR/.ik-built"
  elif [[ ! -f "$BUILD_DIR/.ik-built" && -x "$BUILD_DIR/bin/llama-server" && -d "$LLAMA_DIR/.git" ]]; then
    git -C "$LLAMA_DIR" describe --tags --always > "$BUILD_DIR/.ik-built"
  fi
  if [[ "$BACKEND" == sycl ]]; then
    load_oneapi
    command -v icpx >/dev/null || die "no oneAPI compiler (icpx) found, only its runtime. Install it: Engines -> llama-cpp -> Dependencies, or: sudo apt install intel-oneapi-compiler-dpcpp-cpp"
    log "Compiler: $(icpx --version 2>/dev/null | head -n 1)"
  fi
  if [[ ! -d "$LLAMA_DIR/.git" ]]; then
    log "Cloning llama.cpp into $LLAMA_DIR"
    mkdir -p "$(dirname "$LLAMA_DIR")"
    # blobless partial clone: full history for checkouts, a fraction of the download
    git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
  fi
  git -C "$LLAMA_DIR" fetch --quiet --tags --force origin
  if git -C "$LLAMA_DIR" show-ref --verify --quiet "refs/remotes/origin/$ref"; then
    git -C "$LLAMA_DIR" checkout --quiet -B "$ref" "origin/$ref"
  else
    git -C "$LLAMA_DIR" -c advice.detachedHead=false checkout --quiet "$ref"
  fi
  log "llama.cpp at $(git -C "$LLAMA_DIR" describe --tags --always) ($(git -C "$LLAMA_DIR" log -1 --format='%h %cs %s'))"

  local args=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF) targets=(llama-server llama-bench llama-cli)
  case "$BACKEND" in
    sycl)
      args+=(-DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx
             # 64-bit SYCL indices: without this >~128K context overflows and crashes
             -DCMAKE_CXX_FLAGS="-fsycl-id-queries-range=size_t")
      targets+=(llama-ls-sycl-device)
      local arch="$SYCL_ARCH"
      [[ "$arch" == auto ]] && arch="$GPU_ARCH"
      case "$arch" in bmg-*|acm-*) ;; *) arch="" ;; esac      # AOT only for known dGPU archs
      # Without ocloc the AOT step "succeeds" but ships no usable GPU kernels and
      # every model segfaults on its first op. Fall back to JIT instead.
      if [[ -n "$arch" ]] && ! command -v ocloc >/dev/null; then
        warn "ocloc not found: building JIT kernels instead of AOT for $arch (slower first load)"; arch=""
      fi
      if [[ -n "$arch" ]]; then
        # AOT needs shared libs: ggml-sycl carries its spir64_gen link options as PRIVATE, so in a
        # static build the programs link with the default spir64 target and drop every kernel
        # (llama-server then segfaults on load). In libggml-sycl.so the AOT device link happens.
        args+=(-DGGML_SYCL_DEVICE_ARCH="$arch" -DBUILD_SHARED_LIBS=ON)
      fi ;;
    cuda)
      [[ "$GPU_ARCH" == sm_* ]] && args+=(-DCMAKE_CUDA_ARCHITECTURES="${GPU_ARCH#sm_}")
      args+=(-DGGML_CUDA=ON) ;;
    hip)
      args+=(-DGGML_HIP=ON -DCMAKE_C_COMPILER=hipcc -DCMAKE_CXX_COMPILER=hipcc)
      [[ "$GPU_ARCH" == gfx* ]] && args+=(-DGPU_TARGETS="$GPU_ARCH" -DAMDGPU_TARGETS="$GPU_ARCH") ;;
    vulkan) args+=(-DGGML_VULKAN=ON) ;;
    cpu) ;;
  esac
  log "Building $BACKEND backend for ${GPU_VENDOR:-?}/${GPU_ARCH:-?} into $BUILD_DIR"
  # Reconfigure from scratch so switching AOT <-> JIT never reuses stale cache
  rm -f "$BUILD_DIR/CMakeCache.txt"
  # A new compiler (apt upgrade) doesn't make old object files stale for make: drop them, so one
  # binary never mixes two compilers. The installed programs stay until they are linked again.
  local cc_id=""
  case "$BACKEND" in sycl) cc_id="$(icpx --version 2>/dev/null)" ;; hip) cc_id="$(hipcc --version 2>/dev/null)" ;; *) cc_id="$(c++ --version 2>/dev/null)" ;; esac
  cc_id="$(head -n 1 <<<"$cc_id")"
  if [[ "$(cat "$BUILD_DIR/.ik-compiler" 2>/dev/null)" != "$cc_id" ]]; then
    find "$BUILD_DIR" -name '*.o' -type f -delete
    rm -rf "${BUILD_DIR:?}/CMakeFiles"
    echo "$cc_id" > "$BUILD_DIR/.ik-compiler"
  fi
  cmake -S "$LLAMA_DIR" -B "$BUILD_DIR" "${args[@]}"
  cmake --build "$BUILD_DIR" --config Release -j"$(nproc)" --target "${targets[@]}"
  if [[ "$BACKEND" == sycl ]]; then          # a SYCL build without GPU kernels "succeeds" and then segfaults
    local lib="$BUILD_DIR/bin/libggml-sycl.so" kern
    [[ -e "$lib" ]] || lib="$BUILD_DIR/bin/llama-server"
    kern="$(objdump -h "$lib" 2>/dev/null | awk '/OFFLOAD_BUNDLE__sycl/ {print $3}' | while read -r h; do echo $((16#$h)); done | sort -n | tail -1)"
    [[ -z "$kern" || "$kern" -ge 1048576 ]] || die "the SYCL build has no GPU kernels (${kern} bytes in $(basename "$lib")); rebuild with SYCL_ARCH=\"\" (JIT)"
  fi
  git -C "$LLAMA_DIR" describe --tags --always > "$BUILD_DIR/.ik-built"
  log "Built: $BUILD_DIR/bin"
}
cmd_build() { cmd_install "$@"; }   # old name

cmd_version() {
  [[ -x "$BUILD_DIR/bin/llama-server" ]] || { echo "not installed" >&2; return 1; }
  if [[ -f "$BUILD_DIR/.ik-release" ]]; then cat "$BUILD_DIR/.ik-release"; return; fi
  if [[ -f "$BUILD_DIR/.ik-built" ]]; then cat "$BUILD_DIR/.ik-built"; return; fi
  [[ -d "$LLAMA_DIR/.git" ]] || { echo "not installed" >&2; return 1; }
  git -C "$LLAMA_DIR" describe --tags --always
}

fetch() {  # fetch <repo-path> <dest>   (resumable)
  local url="https://huggingface.co/$HF_REPO/resolve/main/$1" dest="$2"
  mkdir -p "$(dirname "$dest")"
  log "Downloading $1"
  curl -L --fail --retry 5 --retry-delay 5 -C - -o "$dest" "$url"
}

cmd_download() {
  qwen4_helper_model || die "this model is downloaded by the CLI from Hugging Face (Engines -> llama.cpp -> Models)"
  local main_shard table
  main_shard="$(model_file)"
  table="$MODEL_DIR/$QUANT/Qwen4-35B-A3B-$QUANT-00002-of-00002.gguf"

  fetch "$QUANT/$(basename "$main_shard")" "$main_shard"

  if [[ -f "$table.engram-$ENGRAM" ]]; then
    log "Engram $ENGRAM already installed as shard 2"
  else
    # Instead of the bundled IQ4_NL table, install the $ENGRAM table in the
    # shard-2 slot (byte-identical except split numbering, per Unsloth's
    # engram README). Every tool then loads it — no --ple flag needed.
    local src="$MODEL_DIR/engram/Qwen4-35B-A3B-engram-$ENGRAM.gguf_file"
    fetch "engram/Qwen4-35B-A3B-engram-$ENGRAM.gguf_file" "$src"
    fetch "engram/set_split.py" "$MODEL_DIR/engram/set_split.py"
    python3 "$MODEL_DIR/engram/set_split.py" "$src" 2 2
    mv -f "$src" "$table"
    touch "$table.engram-$ENGRAM"
  fi
  [[ -f "$(mmproj_file)" ]] || fetch "$MMPROJ" "$(mmproj_file)"   # vision projector
  log "Model ready: $main_shard"
  du -sh "$MODEL_DIR/$QUANT"
}

server_args() {
  local -a common
  read -r -a common <<<"$(common_model_args)"
  local -a a=(
    -m "$(model_file)" "${common[@]}"
    -ngl 99 -c "$((CTX * PARALLEL))" --parallel "$PARALLEL"
    -ctk "$KV_TYPE" -ctv "$KV_TYPE"
    -b "$BATCH" -ub "$UBATCH" -t "$THREADS"
    --no-context-shift --jinja
    --metrics                      # Prometheus /metrics (CLI GUI graphs)
    --host "$HOST" --port "$PORT"
  )
  [[ "$PARALLEL" -gt 1 ]] && a+=(--no-kv-unified)
  [[ "$CPU_MOE" -gt 0 ]] && a+=(--n-cpu-moe "$CPU_MOE")
  if vision_on; then
    a+=(--mmproj "$(mmproj_file)")
    [[ "$MMPROJ_OFFLOAD" == 0 ]] && a+=(--no-mmproj-offload)
  fi
  if [[ "$MTP" == 1 ]]; then
    a+=(--spec-type draft-mtp --spec-draft-n-max "$MTP_DEPTH"
        --cache-type-k-draft "$KV_TYPE" --cache-type-v-draft "$KV_TYPE")
    [[ -n "$MTP_FILE" ]] && a+=(--model-draft "$MTP_FILE" -ngld 99)
  fi
  # Qwen's recommended sampling (Unsloth guide), per reasoning mode; other models keep the
  # GGUF's own defaults (SAMPLING=model)
  [[ "$REASONING" == off ]] && a+=(--reasoning off)
  if [[ "$SAMPLING" == qwen ]]; then
    if [[ "$REASONING" == off ]]; then a+=(--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5)
    else a+=(--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0); fi
  fi
  # shellcheck disable=SC2206  # EXTRA_ARGS is a flag list on purpose
  [[ -n "$EXTRA_ARGS" ]] && a+=($EXTRA_ARGS)
  printf '%s\n' "${a[@]}"
}

cmd_args() { mapfile -t args < <(server_args); echo "$BUILD_DIR/bin/llama-server ${args[*]}"; }

cmd_serve() {
  [[ -f "$(model_file)" ]] || die "model missing: $(model_file) (download it from the CLI: Engines -> llama-cpp -> Models)"
  [[ -x "$BUILD_DIR/bin/llama-server" ]] || die "llama-server not installed in $BUILD_DIR; install the engine first"
  runtime_env
  # a system upgrade can remove libraries this build was linked with (a new oneAPI major release)
  if [[ "$BACKEND" == sycl ]]; then
    local gone
    gone="$(ldd "$BUILD_DIR/bin/llama-server" 2>/dev/null | awk '/not found/ {print $1}' | sort -u | tr '\n' ' ' || true)"
    [[ -z "$gone" ]] || die "llama.cpp was built with libraries that are gone after a system upgrade: ${gone}- rebuild it: Engines -> llama-cpp -> Versions -> $(cmd_version)"
  fi
  mapfile -t args < <(server_args)
  log "backend=$BACKEND ${ONEAPI_DEVICE_SELECTOR:+ONEAPI_DEVICE_SELECTOR=$ONEAPI_DEVICE_SELECTOR}${CUDA_VISIBLE_DEVICES:+CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES}${HIP_VISIBLE_DEVICES:+HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES}${GGML_VK_VISIBLE_DEVICES:+GGML_VK_VISIBLE_DEVICES=$GGML_VK_VISIBLE_DEVICES}  CTX=$CTX  PARALLEL=$PARALLEL  MTP=$MTP  vision=$(vision_on && echo on || echo off)"
  # Vulkan with no device falls back to the CPU without a word: say so (WSL needs Mesa's dozen driver)
  if [[ "$BACKEND" == vulkan ]] && ! grep -qi vulkan <<<"$("$BUILD_DIR/bin/llama-server" --list-devices 2>/dev/null)"; then
    warn "Vulkan sees no GPU: the model runs on the CPU (install mesa-vulkan-drivers; check with vulkaninfo --summary)"
  fi
  [[ "$VISION" != 0 && -n "$(mmproj_file)" && ! -f "$(mmproj_file)" ]] && warn "no vision projector ($(mmproj_file)): images are rejected. Download the model again to add it."
  log "llama-server ${args[*]}"
  exec "$BUILD_DIR/bin/llama-server" "${args[@]}" "$@"
}

cmd_start() {
  [[ -n "$(gui_pids)" ]] && { gui_owned_note "$(gui_pids)"; exit 1; }
  server_running && die "already running on port $PORT (./engine.sh status / stop)"
  local vars; vars="$(env | grep -E '^(CTX|PARALLEL|BATCH|UBATCH|KV_TYPE|CPU_MOE|MTP|MTP_DEPTH|MTP_FILE|REASONING|SAMPLING|SPARSE_FA|QUANT|ENGRAM|VISION|MMPROJ|MMPROJ_FILE|MODEL_FILE|EXTRA_ARGS|MMPROJ_OFFLOAD|PORT|HOST|THREADS|MODEL_DIR|LLAMA_DIR|BUILD_DIR|BACKEND|INSTALL_METHOD|MODELS_DIR|GPU_VENDOR|GPU_ARCH|GPU_PCI|GPU_NAME)=' | sed 's/^/export /; s/$/;/' | tr '\n' ' ' || true)"
  mkdir -p "$LOG_DIR"
  tmux new-session -d -s "$SESSION" \
    "$vars IK_ENGINE_LOGGED=1 \"$SCRIPT_DIR/engine.sh\" serve 2>&1 | tee \"$LOG_DIR/server.log\" | $(ik_engine_log_cmd server)"
  log "Started in tmux session '$SESSION' -> http://$HOST:$PORT  (log: $LOG_DIR/server.log)"
}

cmd_stop()    { stop_server; }
cmd_status()  { status_server; }
cmd_restart() { stop_server; sleep 1; cmd_start; }

cmd_bench() {
  [[ -f "$(model_file)" ]] || die "model missing; run: $0 download"
  runtime_env
  local depths="${DEPTHS:-0,16384,32768}" ot=()
  qwen4_helper_model && ot=(-ot per_layer_token_embd=CPU)
  log "llama-bench pp2048 + tg128 at depths $depths (KV $KV_TYPE, ub $UBATCH)"
  "$BUILD_DIR/bin/llama-bench" -m "$(model_file)" -ngl 99 \
    "${ot[@]}" -ctk "$KV_TYPE" -ctv "$KV_TYPE" \
    -b "$BATCH" -ub "$UBATCH" -t "$THREADS" \
    -p 2048 -n 128 -d "$depths" -r "${REPS:-3}" "$@"
}

cmd_info() {
  printf '%s\n' "PORT=$PORT" "HOST=$HOST" "SESSION=$SESSION" "ENGINE_DIR=$LLAMA_DIR" \
    "BIN=$([[ -x "$BUILD_DIR/bin/llama-server" ]] && echo "$BUILD_DIR/bin/llama-server")" "BACKEND=$BACKEND" \
    "INSTALL_METHOD=$INSTALL_METHOD" "MODEL_DIRS=$(qwen4_helper_model && echo "$MODEL_DIR" || dirname "$MODEL_FILE")" \
    "LOG_FILE=$LOG_DIR/server.log" "MODEL=$(qwen4_helper_model && echo "Qwen4-35B-A3B $QUANT" || basename "$MODEL_FILE")"
}
cmd_paths() { cmd_info; }   # old name

cmd_env() { runtime_env; env | grep -E '^(ONEAPI_DEVICE_SELECTOR|SYCL_|ZES_|GGML_|CUDA_|HIP_)' | sort; }

# ------------------------------------------------------- storage / removal --
cmd_models() {
  local sub="${1:-list}"; shift || true
  case "$sub" in
    list)
      log "Models for llama-cpp (active quant: $QUANT, engram: $ENGRAM)"
      storage_report "$MODEL_DIR"
      if [[ -d "$MODEL_DIR" ]]; then
        find -L "$MODEL_DIR" -type f \( -name '*.gguf' -o -name '*.gguf_file' \) -printf '%s %P\n' \
          | sort -k2 | numfmt --field=1 --to=iec --padding=10 | sed 's/^/  /'
      fi ;;
    verify)
      # Shard 1 must match Hugging Face byte for byte (size + sha256). Shard 2
      # is the engram table re-stamped by set_split.py (3 header ints changed),
      # so it is checked by size against the engram file it came from.
      MMPROJ="$MMPROJ" python3 - "$HF_REPO" "$MODEL_DIR" "$QUANT" "$ENGRAM" <<'PY'
import hashlib, json, os, sys, urllib.request
repo, d, quant, engram = sys.argv[1:]
def tree(path):
    return {f["path"]: f for f in json.load(urllib.request.urlopen(
        f"https://huggingface.co/api/models/{repo}/tree/main/{path}"))}
q, e, top = tree(quant), tree("engram"), tree("")
s1 = f"{quant}/Qwen4-35B-A3B-{quant}-00001-of-00002.gguf"
s2 = f"{quant}/Qwen4-35B-A3B-{quant}-00002-of-00002.gguf"
bad = 0
for rel, ref, use_sha in ((s1, q[s1], True), (s2, e[f"engram/Qwen4-35B-A3B-engram-{engram}.gguf_file"], False)):
    p = os.path.join(d, rel)
    if not os.path.exists(p): print(f"MISSING        {rel}"); bad += 1; continue
    st = "OK" if os.path.getsize(p) == ref["size"] else "SIZE-MISMATCH"
    if st == "OK" and use_sha:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for c in iter(lambda: fh.read(1 << 24), b""): h.update(c)
        st = "OK+sha256" if h.hexdigest() == ref["lfs"]["oid"] else "SHA-MISMATCH"
    bad += not st.startswith("OK")
    print(f"{st:14s} {os.path.getsize(p)/2**30:6.2f} GiB  {rel}")
mm = os.environ.get("MMPROJ", "mmproj-F16.gguf"); p = os.path.join(d, "mmproj", mm)
if mm in top and os.path.exists(p):
    st = "OK" if os.path.getsize(p) == top[mm]["size"] else "SIZE-MISMATCH"; bad += st != "OK"
    print(f"{st:14s} {os.path.getsize(p)/2**30:6.2f} GiB  {mm} (vision)")
else:
    print(f"absent         {mm} (vision: images are rejected without it)")
print("ALL GOOD" if not bad else f"{bad} PROBLEM(S)"); sys.exit(1 if bad else 0)
PY
      ;;
    *) die "usage: $0 models [list|verify]  (download/delete: ik-local-ai-cli -> Engines)" ;;
  esac
}

cmd_uninstall() {
  echo "This removes the llama.cpp engine build:"
  echo "  - stops the server (tmux '$SESSION' / port $PORT)"
  echo "  - deletes the llama.cpp checkout + builds: $LLAMA_DIR"
  echo "  - deletes logs: $LOG_DIR"
  echo "Models stay in $(ik_models_dir) (delete them from the CLI: Engines -> llama-cpp -> Models)."
  echo "System packages (oneAPI, GPU runtime) stay; remove them from the CLI's dependency list."
  confirm "Continue?" || die "aborted"
  stop_server || true
  safe_rm "$LLAMA_DIR"
  [[ "$BUILD_DIR" != "$LLAMA_DIR"/* ]] && safe_rm "$BUILD_DIR"
  safe_rm "$LOG_DIR"
  log "llama.cpp uninstalled."
}

# -y / --yes anywhere on the command line answers every confirmation
_args=()
for a in "$@"; do
  # shellcheck disable=SC2034  # YES is read by confirm() in lib/common.sh
  case "$a" in -y|--yes) YES=1 ;; *) _args+=("$a") ;; esac
done
set -- "${_args[@]}"
case "${1:-}" in
  install|build|version|info|check|args|download|serve|start|stop|restart|status|bench|env|paths|models|uninstall)
     c="$1"; shift
     case "$c" in
       install)   ik_log_on_exit install llama-cpp "${1:-latest}" ;;
       uninstall) ik_log_on_exit uninstall llama-cpp "$LLAMA_DIR" ;;
       download)          ik_log_on_exit download llama-cpp "${MODEL_FILE:-Qwen4-35B-A3B $QUANT}" ;;
     esac
     "cmd_$c" "$@" ;;
  *) sed -n '2,42p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
