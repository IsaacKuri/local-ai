#!/usr/bin/env bash
# qwen4/llama-cpp/llama-cpp-server.sh — run Qwen4-35B-A3B on an Intel Arc Pro B60 (24 GB) with
# llama.cpp's SYCL backend inside WSL2 (Ubuntu 26.04).
#
# System dependencies first (sudo):  ../../install-deps.sh all
#
# Usage:  ./llama-cpp-server.sh <command>
#   check            show what the GPU stack sees (sycl-ls, llama-ls-sycl-device)
#   build            clone/update llama.cpp and build the SYCL binaries
#   download         download the GGUF quant + Q8_0 engram table (~40 GB, resumable)
#   serve            run llama-server in the foreground
#   start            run llama-server in a detached tmux session
#   stop             stop the server (tmux session or anything on $PORT)
#   restart          stop + start
#   status           is it running, pid, health
#   bench            llama-bench: prompt processing + decode at several depths
#   env              print the runtime environment that serve/bench use
#   paths            print ports/paths as KEY=VALUE (used by the CLI GUI)
#   models [list]    model files, sizes, free disk space
#   models verify    check downloaded files against Hugging Face (size / sha256)
#   models move DIR  move the models to DIR (e.g. another disk), leave a symlink
#   models rm        delete the downloaded models                     (asks first)
#   uninstall        stop the server, delete the llama.cpp checkout/build and
#                    logs; add --models to delete the models too  (asks; -y skips)
#
# Every setting below can be overridden from the environment, e.g.
#   CTX=131072 ./llama-cpp-server.sh serve
#   QUANT=UD-Q3_K_XL ./llama-cpp-server.sh download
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
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
# shellcheck source=../../lib/common.sh
source "$REPO_ROOT/lib/common.sh"

LLAMA_DIR="${LLAMA_DIR:-$HOME/src/llama.cpp}"        # llama.cpp checkout (outside this repo)
LLAMA_REF="${LLAMA_REF:-master}"                     # branch / tag / commit to build
BUILD_DIR="${BUILD_DIR:-$LLAMA_DIR/build-sycl}"

# AOT-compile kernels for the B60's chip (Battlemage G21). The B70 is bmg-g31.
# Set SYCL_ARCH="" to fall back to JIT compilation if the compiler rejects it.
SYCL_ARCH="${SYCL_ARCH-bmg-g21}"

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
model_file() { echo "$MODEL_DIR/$QUANT/Qwen4-35B-A3B-$QUANT-00001-of-00002.gguf"; }

load_oneapi() {
  [[ -f /opt/intel/oneapi/setvars.sh ]] || die "oneAPI not installed; run: $REPO_ROOT/install-deps.sh oneapi"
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
    die "SYCL_ARCH=$SYCL_ARCH needs ocloc: $REPO_ROOT/install-deps.sh base  (or build JIT: SYCL_ARCH= $0 build)"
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
    --metrics                      # Prometheus /metrics (CLI GUI graphs)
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
  [[ -n "$(gui_pids)" ]] && { gui_owned_note "$(gui_pids)"; exit 1; }
  server_running && die "already running on port $PORT (./llama-cpp-server.sh status / stop)"
  local vars; vars="$(env | grep -E '^(CTX|PARALLEL|BATCH|UBATCH|KV_TYPE|MTP|MTP_DEPTH|REASONING|SPARSE_FA|QUANT|PORT|HOST|THREADS|MODEL_DIR|LLAMA_DIR|BUILD_DIR)=' | sed 's/^/export /; s/$/;/' | tr '\n' ' ' || true)"
  mkdir -p "$SCRIPT_DIR/logs"
  tmux new-session -d -s "$SESSION" \
    "$vars \"$SCRIPT_DIR/llama-cpp-server.sh\" serve 2>&1 | tee \"$SCRIPT_DIR/logs/server.log\""
  log "Started in tmux session '$SESSION' -> http://$HOST:$PORT  (log: $SCRIPT_DIR/logs/server.log)"
}

cmd_stop()    { stop_server; }
cmd_status()  { status_server; }
cmd_restart() { stop_server; sleep 1; cmd_start; }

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

cmd_paths() {
  printf '%s\n' "PORT=$PORT" "HOST=$HOST" "SESSION=$SESSION" "ENGINE_DIR=$LLAMA_DIR" \
    "MODEL_DIRS=$MODEL_DIR" "LOG_FILE=$SCRIPT_DIR/logs/server.log" "MODEL=Qwen4-35B-A3B $QUANT"
}

cmd_env() { runtime_env; env | grep -E '^(ONEAPI_DEVICE_SELECTOR|SYCL_|ZES_|GGML_SYCL)' | sort; }

# ------------------------------------------------------- storage / removal --
cmd_models() {
  local sub="${1:-list}"; shift || true
  case "$sub" in
    list)
      log "Models for qwen4/llama-cpp (active quant: $QUANT, engram: $ENGRAM)"
      storage_report "$MODEL_DIR"
      if [[ -d "$MODEL_DIR" ]]; then
        find -L "$MODEL_DIR" -type f \( -name '*.gguf' -o -name '*.gguf_file' \) -printf '%s %P\n' \
          | sort -k2 | numfmt --field=1 --to=iec --padding=10 | sed 's/^/  /'
      fi ;;
    verify)
      # Shard 1 must match Hugging Face byte for byte (size + sha256). Shard 2
      # is the engram table re-stamped by set_split.py (3 header ints changed),
      # so it is checked by size against the engram file it came from.
      python3 - "$HF_REPO" "$MODEL_DIR" "$QUANT" "$ENGRAM" <<'PY'
import hashlib, json, os, sys, urllib.request
repo, d, quant, engram = sys.argv[1:]
def tree(path):
    return {f["path"]: f for f in json.load(urllib.request.urlopen(
        f"https://huggingface.co/api/models/{repo}/tree/main/{path}"))}
q, e = tree(quant), tree("engram")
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
print("ALL GOOD" if not bad else f"{bad} PROBLEM(S)"); sys.exit(1 if bad else 0)
PY
      ;;
    move) server_running && die "stop the server first"; move_dirs "${1:-}" "$MODEL_DIR" ;;
    rm|remove|delete)
      server_running && die "stop the server first"
      [[ -e "$MODEL_DIR" ]] || { log "Nothing to delete ($MODEL_DIR not present)"; return; }
      storage_report "$MODEL_DIR"
      if confirm "Delete $MODEL_DIR?"; then rm_model_dir "$MODEL_DIR"; else log "Kept"; fi ;;
    *) die "usage: $0 models [list|verify|move <dir>|rm]" ;;
  esac
}

cmd_uninstall() {
  local with_models=0 a
  for a in "$@"; do [[ "$a" == --models ]] && with_models=1; done
  echo "This removes the qwen4/llama-cpp engine:"
  echo "  - stops the server (tmux '$SESSION' / port $PORT)"
  echo "  - deletes the llama.cpp checkout + build: $LLAMA_DIR $( [[ "$BUILD_DIR" != "$LLAMA_DIR"/* ]] && echo "$BUILD_DIR")"
  echo "  - deletes logs: $SCRIPT_DIR/logs"
  if (( with_models )); then echo "  - deletes models: $MODEL_DIR"
  else echo "  - keeps models: $MODEL_DIR  (add --models to delete, or: $0 models rm)"; fi
  echo "System packages stay; remove them with: $REPO_ROOT/install-deps.sh remove-oneapi"
  confirm "Continue?" || die "aborted"
  stop_server
  safe_rm "$LLAMA_DIR"
  [[ "$BUILD_DIR" != "$LLAMA_DIR"/* ]] && safe_rm "$BUILD_DIR"
  safe_rm "$SCRIPT_DIR/logs"
  (( with_models )) && rm_model_dir "$MODEL_DIR"
  log "qwen4/llama-cpp uninstalled. Reinstall with: $0 build && $0 download"
}

# -y / --yes anywhere on the command line answers every confirmation
_args=(); for a in "$@"; do case "$a" in -y|--yes) YES=1 ;; *) _args+=("$a") ;; esac; done
set -- "${_args[@]}"
case "${1:-}" in
  check|build|download|serve|start|stop|restart|status|bench|env|paths|models|uninstall)
     c="$1"; shift; "cmd_$c" "$@" ;;
  deps) die "moved to the repo root: $REPO_ROOT/install-deps.sh all" ;;
  *) sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
