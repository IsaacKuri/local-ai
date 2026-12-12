#!/usr/bin/env bash
# qwen4/llama-cpp/local-ai.sh — run Qwen4-35B-A3B on an Intel Arc Pro B60 (24 GB) with
# llama.cpp's SYCL backend inside WSL2 (Ubuntu 26.04).
#
# Usage:  ./local-ai.sh <command>
#   deps       install GPU runtime + oneAPI + build tools        (needs sudo)
#   check      show what the GPU stack sees (sycl-ls, llama-ls-sycl-device)
#   build      clone/update llama.cpp and build the SYCL binaries
#   download   download the GGUF quant + Q8_0 engram table (~40 GB, resumable)
#   serve      run llama-server in the foreground
#   start      run llama-server in a detached tmux session "local-ai"
#   stop       stop that tmux session
#   bench      llama-bench: prompt processing + decode at several depths
#   env        print the runtime environment that serve/bench use
#
# Every setting below can be overridden from the environment, e.g.
#   CTX=131072 ./local-ai.sh serve
#   QUANT=UD-Q3_K_XL ./local-ai.sh download
#
# Sources for the tuning choices (Dec 2026):
#   Unsloth Qwen4 guide ........ https://unsloth.ai/docs/models/qwen4
#   Engram table README ........ https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/engram/README.md
#   llama.cpp SYCL docs ........ https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md
#   B70 SYCL recipe ............ https://github.com/kairo-local/b70-qwen4
#   SYCL vs Vulkan prefill ..... https://github.com/ggml-org/llama.cpp/issues/34375
#   Dual-B60 MTP results ....... https://gist.github.com/jaredgibb/a4dffd517297c05236a90db4c9a911b0
#   SYCL_CACHE_PERSISTENT crash  https://github.com/intel/compute-runtime/issues/1078
set -euo pipefail

# ---------------------------------------------------------------- settings --
# Directory of this script (qwen4/llama-cpp); logs/ is created next to it.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="${SESSION:-qwen4-llama-cpp}"   # tmux session used by start/stop

LLAMA_DIR="${LLAMA_DIR:-$HOME/src/llama.cpp}"        # llama.cpp checkout (outside this repo)
LLAMA_REF="${LLAMA_REF:-master}"                     # branch / tag / commit to build
BUILD_DIR="${BUILD_DIR:-$LLAMA_DIR/build-sycl}"

# AOT-compile kernels for the B60's chip (Battlemage G21). The B70 is bmg-g31.
# Set SYCL_ARCH="" to fall back to JIT compilation if the compiler rejects it.
SYCL_ARCH="${SYCL_ARCH-bmg-g21}"

# oneAPI pinned to one release so SYCL / MKL / oneDNN versions never mix
# (mixing runtimes broke oneDNN flash attention / caused hangs in reports).
# The 2026.2 toolkit itself ships oneDNN 2026.1, so that pairing is Intel's own.
ONEAPI_VER="${ONEAPI_VER:-2026.2}"
ONEDNN_VER="${ONEDNN_VER:-2026.1}"

HF_REPO="${HF_REPO:-unsloth/Qwen4-35B-A3B-GGUF}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-GGUF}"   # keep on ext4, NOT /mnt/c
# UD-IQ4_XS: Unsloth's pick for 24 GB cards (~21 GB on the GPU).
# UD-Q3_K_XL: ~3 GB less VRAM, for 128K+ context.
QUANT="${QUANT:-UD-IQ4_XS}"
# Engram (20.5B-value n-gram table) lives in system RAM. Q8_0 is ~6% lower KLD
# than the IQ4_NL table bundled with the quant; costs ~22 GB RAM instead of 11.5.
ENGRAM="${ENGRAM:-Q8_0}"

HOST="${HOST:-127.0.0.1}"            # never expose an unauthenticated API on 0.0.0.0
PORT="${PORT:-8080}"
CTX="${CTX:-65536}"                  # per-slot context; raise if VRAM allows
PARALLEL="${PARALLEL:-1}"            # 1 agent = whole cache in one slot; 2 for subagents
BATCH="${BATCH:-4096}"
UBATCH="${UBATCH:-2048}"             # 4096 was best for prefill on B70; try if VRAM allows
KV_TYPE="${KV_TYPE:-q8_0}"           # halves KV vs f16, perplexity unchanged in tests
MTP="${MTP:-1}"                      # built-in multi-token-prediction draft head
MTP_DEPTH="${MTP_DEPTH:-2}"          # depth 2 = Unsloth default; 3+ was slower
REASONING="${REASONING:-on}"         # on = thinking (coding/agents); off = quick replies
SPARSE_FA="${SPARSE_FA:-1}"          # big decode gain past ~32K context
THREADS="${THREADS:-8}"              # flat from 8-32 threads in tests

# ----------------------------------------------------------------- helpers --
log()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

model_file() { echo "$MODEL_DIR/$QUANT/Qwen4-35B-A3B-$QUANT-00001-of-00002.gguf"; }

load_oneapi() {
  [[ -f /opt/intel/oneapi/setvars.sh ]] || die "oneAPI not installed; run: $0 deps"
  # setvars.sh is not -u safe
  set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null; set -u
  # Ubuntu's intel-opencl-icd pulls in libze-intel-gpu-legacy1 (Alchemist /
  # Gen12 driver). Under WSL the Level Zero loader loads it too and sycl-ls /
  # llama.cpp segfault. Load only the current driver (handles Xe2 B60 + Xe-LPG iGPU).
  export ZE_ENABLE_ALT_DRIVERS="${ZE_ENABLE_ALT_DRIVERS:-libze_intel_gpu.so.1}"
}

# Pick the Level Zero index of the Arc B60. The Core Ultra iGPU also
# enumerates (as 0x7d67), and in WSL the B60 shows up only by PCI id
# ("Intel(R) Graphics [0xe211]"); Battlemage ids are 0xe2xx.
detect_device() {
  local idx
  idx="$(sycl-ls --ignore-device-selectors 2>/dev/null | grep 'level_zero:gpu' \
          | grep -iE 'B60|B70|\[0xe2[0-9a-f]{2}\]' \
          | sed -n 's/.*\[level_zero:\([0-9]\+\)\].*/\1/p' | head -1 || true)"
  echo "${idx:-0}"
}

runtime_env() {
  load_oneapi
  export ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-level_zero:$(detect_device)}"
  export SYCL_CACHE_PERSISTENT=0       # =1 crashes on Battlemage (intel/llvm#21972)
  export ZES_ENABLE_SYSMAN=1           # lets llama.cpp query free VRAM
  export GGML_SYCL_MMID_SCHED=3        # MoE experts down the grouped XMX path: biggest prefill gain
  export GGML_SYCL_SPARSE_FA="$SPARSE_FA"
  # GGML_SYCL_FA_ONEDNN defaults to 1 (oneDNN flash attention on XMX). Do NOT
  # pass "-fa on" on the command line: it overrides that path (-20% prefill).
}

common_model_args() {
  # Engram table stays in system RAM, read lazily from the mmap'd file.
  echo --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
}

# ---------------------------------------------------------------- commands --
cmd_deps() {
  [[ $EUID -ne 0 ]] || die "run as your normal user (no sudo); the script calls sudo itself"
  log "Installing build tools + Intel GPU compute runtime (Ubuntu repos)"
  sudo apt-get update
  sudo apt-get install -y build-essential cmake git curl tmux libssl-dev python3-venv \
       clinfo ocl-icd-libopencl1 intel-opencl-icd libze1 libze-intel-gpu1 libze-dev \
       intel-ocloc   # offline compiler: required for AOT kernels (SYCL_ARCH)

  log "Adding Intel oneAPI apt repository"
  if [[ ! -f /usr/share/keyrings/oneapi-archive-keyring.gpg ]]; then
    curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
      | gpg --dearmor | sudo tee /usr/share/keyrings/oneapi-archive-keyring.gpg >/dev/null
  fi
  echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
    | sudo tee /etc/apt/sources.list.d/oneAPI.list >/dev/null
  sudo apt-get update

  # Only the parts llama.cpp's SYCL backend needs (compiler, oneMKL, oneDNN,
  # oneDPL, TBB) instead of the ~20 GB full toolkit — same versions it pins.
  log "Installing oneAPI $ONEAPI_VER components"
  sudo apt-get install -y \
    "intel-oneapi-compiler-dpcpp-cpp-$ONEAPI_VER" \
    "intel-oneapi-mkl-devel-$ONEAPI_VER" \
    "intel-oneapi-dnnl-devel-$ONEDNN_VER" \
    intel-oneapi-libdpstd-devel intel-oneapi-tbb-devel

  log "Adding $USER to render + video groups (GPU device access)"
  sudo usermod -aG render,video "$USER"
  log "Done. Open a NEW WSL shell (group change), then run: $0 check"
}

cmd_check() {
  load_oneapi
  log "sycl-ls"
  sycl-ls || true
  log "B60 Level Zero index: $(detect_device)"
  if [[ -x "$BUILD_DIR/bin/llama-ls-sycl-device" ]]; then
    runtime_env
    log "llama-ls-sycl-device (ONEAPI_DEVICE_SELECTOR=$ONEAPI_DEVICE_SELECTOR)"
    "$BUILD_DIR/bin/llama-ls-sycl-device" || true
  fi
  log "RAM visible to WSL"; free -g
}

cmd_build() {
  load_oneapi
  if [[ ! -d "$LLAMA_DIR/.git" ]]; then
    log "Cloning llama.cpp into $LLAMA_DIR"
    # blobless partial clone: full history for checkouts, a fraction of the download
    git clone --filter=blob:none https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
  fi
  git -C "$LLAMA_DIR" fetch --quiet origin
  git -C "$LLAMA_DIR" checkout --quiet "$LLAMA_REF"
  git -C "$LLAMA_DIR" pull --quiet --ff-only 2>/dev/null || true
  log "llama.cpp at $(git -C "$LLAMA_DIR" log -1 --format='%h %cs %s')"

  local args=(
    -DGGML_SYCL=ON -DGGML_SYCL_F16=ON
    -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF
    # 64-bit SYCL indices: without this >~128K context overflows and crashes
    -DCMAKE_CXX_FLAGS="-fsycl-id-queries-range=size_t"
  )
  [[ -n "$SYCL_ARCH" ]] && args+=(-DGGML_SYCL_DEVICE_ARCH="$SYCL_ARCH")

  # Without ocloc the AOT step "succeeds" but ships no usable GPU kernels and
  # every model segfaults on its first op. Fall back to JIT instead.
  if [[ -n "$SYCL_ARCH" ]] && ! command -v ocloc >/dev/null; then
    die "SYCL_ARCH=$SYCL_ARCH needs ocloc: sudo apt install intel-ocloc  (or build JIT: SYCL_ARCH= $0 build)"
  fi
  # Reconfigure from scratch so switching AOT <-> JIT never reuses stale cache
  rm -f "$BUILD_DIR/CMakeCache.txt"

  cmake -S "$LLAMA_DIR" -B "$BUILD_DIR" "${args[@]}"
  cmake --build "$BUILD_DIR" --config Release -j"$(nproc)" \
        --target llama-server llama-bench llama-cli llama-ls-sycl-device
  log "Built: $BUILD_DIR/bin"
}

fetch() {  # fetch <repo-path> <dest>   (resumable)
  local url="https://huggingface.co/$HF_REPO/resolve/main/$1" dest="$2"
  mkdir -p "$(dirname "$dest")"
  log "Downloading $1"
  curl -L --fail --retry 5 --retry-delay 5 -C - -o "$dest" "$url"
}

cmd_download() {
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
  log "Model ready: $main_shard"
  du -sh "$MODEL_DIR/$QUANT"
}

server_args() {
  local -a a=(
    -m "$(model_file)" $(common_model_args)
    -ngl 99 -c "$((CTX * PARALLEL))" --parallel "$PARALLEL"
    -ctk "$KV_TYPE" -ctv "$KV_TYPE"
    -b "$BATCH" -ub "$UBATCH" -t "$THREADS"
    --no-context-shift --jinja
    --host "$HOST" --port "$PORT"
  )
  [[ "$PARALLEL" -gt 1 ]] && a+=(--no-kv-unified)
  if [[ "$MTP" == 1 ]]; then
    a+=(--spec-type draft-mtp --spec-draft-n-max "$MTP_DEPTH"
        --cache-type-k-draft "$KV_TYPE" --cache-type-v-draft "$KV_TYPE")
  fi
  # Qwen's recommended sampling (Unsloth guide), per reasoning mode
  if [[ "$REASONING" == off ]]; then
    a+=(--reasoning off --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5)
  else
    a+=(--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0)
  fi
  printf '%s\n' "${a[@]}"
}

cmd_serve() {
  [[ -f "$(model_file)" ]] || die "model missing; run: $0 download"
  runtime_env
  mapfile -t args < <(server_args)
  log "ONEAPI_DEVICE_SELECTOR=$ONEAPI_DEVICE_SELECTOR  CTX=$CTX  PARALLEL=$PARALLEL  MTP=$MTP"
  log "llama-server ${args[*]}"
  exec "$BUILD_DIR/bin/llama-server" "${args[@]}" "$@"
}

cmd_start() {
  tmux has-session -t "$SESSION" 2>/dev/null && die "already running (tmux attach -t $SESSION)"
  local vars; vars="$(env | grep -E '^(CTX|PARALLEL|BATCH|UBATCH|KV_TYPE|MTP|MTP_DEPTH|REASONING|SPARSE_FA|QUANT|PORT|HOST|THREADS|MODEL_DIR|LLAMA_DIR|BUILD_DIR)=' | sed 's/^/export /; s/$/;/' | tr '\n' ' ' || true)"
  mkdir -p "$SCRIPT_DIR/logs"
  tmux new-session -d -s "$SESSION" \
    "$vars \"$SCRIPT_DIR/local-ai.sh\" serve 2>&1 | tee \"$SCRIPT_DIR/logs/server.log\""
  log "Started in tmux session '$SESSION' -> http://$HOST:$PORT  (log: $SCRIPT_DIR/logs/server.log)"
}

cmd_stop() { tmux kill-session -t "$SESSION" && log "Stopped"; }

cmd_bench() {
  [[ -f "$(model_file)" ]] || die "model missing; run: $0 download"
  runtime_env
  local depths="${DEPTHS:-0,16384,32768}"
  log "llama-bench pp2048 + tg128 at depths $depths (KV $KV_TYPE, ub $UBATCH)"
  "$BUILD_DIR/bin/llama-bench" -m "$(model_file)" -ngl 99 \
    -ot per_layer_token_embd=CPU -ctk "$KV_TYPE" -ctv "$KV_TYPE" \
    -b "$BATCH" -ub "$UBATCH" -t "$THREADS" \
    -p 2048 -n 128 -d "$depths" -r "${REPS:-3}" "$@"
}

cmd_env() { runtime_env; env | grep -E '^(ONEAPI_DEVICE_SELECTOR|SYCL_|ZES_|GGML_SYCL)' | sort; }

case "${1:-}" in
  deps|check|build|download|serve|start|stop|bench|env) c="$1"; shift; "cmd_$c" "$@" ;;
  *) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
