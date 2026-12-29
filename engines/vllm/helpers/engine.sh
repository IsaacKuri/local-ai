#!/usr/bin/env bash
# engines/vllm/helpers/engine.sh — vLLM engine module helper.
# vLLM (https://github.com/vllm-project/vllm) is a Python engine for safetensors models. Every build is a Python
# environment of its own in ENGINE_SRC: Python, PyTorch and vLLM's released wheels for the make of the selected GPU.
# Nothing is compiled and nothing outside the folder is touched.
#
# Usage:  ./engine.sh <command>
#   install [ref]    install release <ref> (tag like v0.36.0, or "latest")
#   version          installed release tag, exit 1 if not installed
#   info             ports/paths as KEY=VALUE (used by the CLI)
#   check            the GPUs this build sees
#   serve            run the server in the foreground
#   args             print the vLLM command line serve would run
#   start | stop | restart | status    detached tmux session, for use without the CLI
#   uninstall        stop the server, delete the environment and logs (models are kept)  (-y skips)
#
# Settings (presets and model manifests set them; all can be overridden from the environment):
#   MODEL_DIR                      model folder (config.json + safetensors)
#   CTX=32768  PARALLEL=1          context per request, requests served at once
#   GPU_UTIL=0.9                   most of the card vLLM may take; what the model leaves over holds the context
#   KV_TYPE                        KV cache format (--kv-cache-dtype); empty = the model's own
#   BATCH_TOKENS                   most prompt tokens read in one step; smaller = less memory, slower prompts
#   MTP=0                          draft tokens per step of the model's own draft layer, 0 = off
#   TOOL_PARSER, REASONING_PARSER  how vLLM reads the model's tool calls and thinking (model manifests)
#   VISION=1                       0 = text only, frees the memory of the image part
#   EXTRA_ARGS                     extra `vllm serve` flags
# Sources: REFERENCES.MD [ref: vllm-docs], [ref: m-vllm-b60-wsl].
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$MODULE_DIR/../.." && pwd)"
# shellcheck source=../../../lib/common.sh
source "$REPO_ROOT/lib/common.sh"
SESSION="${SESSION:-ik-vllm}"
HOST="${HOST:-127.0.0.1}"                 # never expose an unauthenticated API on 0.0.0.0
PORT="${PORT:-18762}"                     # the CLI passes the preset's port
LOG_DIR="${LOG_DIR:-$MODULE_DIR/logs}"
GPU_VENDOR="${GPU_VENDOR:-$(ik_gpu vendor)}"
GPU_PCI="${GPU_PCI:-$(ik_gpu pci)}"       # vendor:device of the selected GPU: pins the device
GPU_VRAM_GIB="${GPU_VRAM_GIB:-$(ik_gpu vram_gib)}"

VLLM_DIR="${VLLM_DIR:-$(ik_engine_src vllm "$IK_DATA_DIR/engines/vllm/src")}"
VENV="$VLLM_DIR/venv"
VLLM_BIN="$VENV/bin/vllm"
PYTHON_VERSION=3.14                       # the only one vLLM publishes Intel and AMD wheels for
UV_VERSION=0.14.0                         # installs Python and the packages
WHEELS=https://wheels.vllm.ai

MODEL_DIR="${MODEL_DIR:-}"
CTX="${CTX:-32768}"
PARALLEL="${PARALLEL:-1}"
GPU_UTIL="${GPU_UTIL:-0.9}"
OUTSIDE_SHARE_GIB=1
KV_TYPE="${KV_TYPE:-}"
BATCH_TOKENS="${BATCH_TOKENS:-}"
MTP="${MTP:-0}"
TOOL_PARSER="${TOOL_PARSER:-}"
REASONING_PARSER="${REASONING_PARSER:-}"
VISION="${VISION:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

need_vllm() { [[ -x "$VLLM_BIN" ]] || die "vLLM is not installed (ik-local-ai-cli -> Engine settings -> vLLM -> Install)"; }
site_dir() { "$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))'; }

# What every vLLM process here needs: the right card, the driver, and nothing sent out or downloaded behind your back.
runtime_env() {
  local idx
  export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT="$VLLM_DIR/cache"
  case "$GPU_VENDOR" in
    nvidia) export CUDA_DEVICE_ORDER=PCI_BUS_ID; idx="$(ik_cuda_index)"
            [[ -n "$idx" ]] && export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$idx}" ;;
    amd)    idx="$(ik_hip_index)"; [[ -n "$idx" ]] && export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-$idx}" ;;
    intel)  ik_intel_driver
            # PyTorch's ready-made GPU code gives wrong results under WSL, so the driver compiles it again. It keeps the
            # result in ~/.cache/neo_compiler_cache: only the first start is slower [ref: m-vllm-b60-wsl]
            if is_wsl; then ik_intel_debug_key RebuildPrecompiledKernels 1; fi
            if [[ -z "${ZE_AFFINITY_MASK:-}" ]]; then
              idx="$(xpu_index)"; [[ -n "$idx" ]] && export ZE_AFFINITY_MASK="$idx"
            fi ;;
  esac
  return 0
}
# Level Zero index of the selected Intel card (a PC can have an integrated GPU next to it)
xpu_index() {
  [[ -n "$GPU_PCI" ]] || return 0
  "$VENV/bin/python" - "${GPU_PCI#*:}" 2>/dev/null <<'PY' | ik_nth || true
import sys
import torch
for i in range(torch.xpu.device_count()):
    if torch.xpu.get_device_properties(i).device_id == int(sys.argv[1], 16):
        print(i)
PY
}

# ---------------------------------------------------------------- commands --
cmd_install() {
  local ref="${1:-latest}" version variant
  if [[ "$ref" == latest ]]; then
    ref="$(curl -fsSIL -o /dev/null -w '%{url_effective}' https://github.com/vllm-project/vllm/releases/latest | sed 's#.*/tag/##')"
  fi
  version="${ref#v}"
  [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.a-z0-9]*)$ ]] || die "vLLM installs from releases (a tag like v0.36.0), not '$ref'"
  # how vLLM's guide installs each make [ref: vllm-docs]
  local -a from
  case "$GPU_VENDOR" in
    nvidia) from=(--torch-backend=auto) ;;
    intel)  from=(--extra-index-url "$WHEELS/$version/xpu" --extra-index-url https://download.pytorch.org/whl/xpu
                  --index-strategy unsafe-best-match) ;;
    amd)    variant="$(curl -fsSL "$WHEELS/rocm/$version/" | grep -oE 'rocm[0-9]+' | sort -Vu | tail -1 || true)"
            [[ -n "$variant" ]] || die "vLLM $version has no build for AMD cards"
            from=(--extra-index-url "$WHEELS/rocm/$version/$variant") ;;
    *)      die "no supported GPU is selected" ;;
  esac

  mkdir -p "$VLLM_DIR"
  export UV_CACHE_DIR="$VLLM_DIR/.uv-cache" UV_PYTHON_INSTALL_DIR="$VLLM_DIR/python" UV_NO_CONFIG=1
  local uv="$VLLM_DIR/uv/bin/uv"
  if [[ ! -x "$uv" ]]; then
    python3 -m venv "$VLLM_DIR/uv" || die "could not make a Python environment (dependency: python-venv)"
    "$VLLM_DIR/uv/bin/python" -m pip install --quiet --disable-pip-version-check --no-cache-dir "uv==$UV_VERSION" \
      || die "could not install uv"
  fi
  log "Python $PYTHON_VERSION"
  "$uv" python install --no-bin "$PYTHON_VERSION" || die "could not download Python $PYTHON_VERSION"
  "$uv" venv --quiet --clear --managed-python --python "$PYTHON_VERSION" "$VENV" || die "could not make the Python environment"
  log "vLLM $version for ${GPU_VENDOR} GPUs, with PyTorch (several GB)"
  "$uv" pip install --python "$VENV/bin/python" "vllm==$version" "${from[@]}" || die "could not install vLLM $version"
  rm -rf "$UV_CACHE_DIR"

  # The patches apply to the installed Python files, which git has to know first
  local site; site="$(site_dir)"
  rm -rf "$site/.git"
  git init --quiet "$site"
  git -C "$site" -c core.excludesFile= add --force -- vllm/'*.py'
  ik_apply_patches "$site" vllm
  mv "$site/.ik-patches" "$VLLM_DIR/.ik-patches"
  rm -rf "$site/.git"

  "$VENV/bin/python" -c 'import importlib.metadata as m; print("Installed: vLLM", m.version("vllm"), "with PyTorch", m.version("torch"))'
  echo "$ref" > "$VLLM_DIR/.ik-release"
}

cmd_version() {
  [[ -x "$VLLM_BIN" && -f "$VLLM_DIR/.ik-release" ]] || { echo "not installed" >&2; return 1; }
  cat "$VLLM_DIR/.ik-release"
}

cmd_info() {
  printf '%s\n' "PORT=$PORT" "HOST=$HOST" "SESSION=$SESSION" "ENGINE_DIR=$VLLM_DIR" \
    "BIN=$([[ -x "$VLLM_BIN" ]] && echo "$VLLM_BIN")" "MODEL_DIRS=$MODEL_DIR" \
    "LOG_FILE=$LOG_DIR/server.log" "MODEL=$(basename "$MODEL_DIR")"
}

cmd_check() {
  need_vllm; runtime_env
  "$VENV/bin/python" - <<'PY'
import torch
gpu = torch.xpu if hasattr(torch, "xpu") and torch.xpu.is_available() else torch.cuda
print("PyTorch", torch.__version__)
for i in range(gpu.device_count()):
    p = gpu.get_device_properties(i)
    print(f"[{i}] {p.name}, {p.total_memory / 2**30:.1f} GiB")
if not gpu.device_count():
    raise SystemExit("error: PyTorch sees no GPU")
PY
}

# GPU_UTIL, lowered to what is free on the card now (IK_VRAM_ROOM_MB, from the CLI) and to what Safeguards keeps free.
# vLLM takes this share whatever other programs hold, and OUTSIDE_SHARE_GIB more for the work itself. Under WSL2 the
# part that doesn't fit would silently go to RAM [ref: m-wsl-vram-limit].
gpu_share() {
  awk -v u="$GPU_UTIL" -v mb="${IK_VRAM_RESERVE_MB:-0}" -v room="${IK_VRAM_ROOM_MB:-0}" -v total="${GPU_VRAM_GIB:-0}" -v extra="$OUTSIDE_SHARE_GIB" 'BEGIN {
    if (mb > 0 && total > 0 && 1 - mb / 1024 / total < u) u = 1 - mb / 1024 / total
    if (room > 0 && total > 0 && (room / 1024 - extra) / total < u) u = (room / 1024 - extra) / total
    printf "%.3f\n", u < 0.05 ? 0.05 : u }'
}

server_args() {
  local -a a=(serve "$MODEL_DIR" --host "$HOST" --port "$PORT" --served-model-name "$(basename "$MODEL_DIR")"
              --max-model-len "$CTX" --max-num-seqs "$PARALLEL" --gpu-memory-utilization "$(gpu_share)")
  [[ -n "$KV_TYPE" ]] && a+=(--kv-cache-dtype "$KV_TYPE")
  [[ -n "$BATCH_TOKENS" ]] && a+=(--max-num-batched-tokens "$BATCH_TOKENS")
  [[ -n "$TOOL_PARSER" ]] && a+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")
  [[ -n "$REASONING_PARSER" ]] && a+=(--reasoning-parser "$REASONING_PARSER")
  [[ "$VISION" == 0 ]] && a+=(--language-model-only)
  [[ "$MTP" != 0 ]] && a+=(--speculative-config
    "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP,\"index_share_for_mtp_iteration\":true}")
  # shellcheck disable=SC2206  # EXTRA_ARGS is a flag list on purpose
  [[ -n "$EXTRA_ARGS" ]] && a+=($EXTRA_ARGS)
  printf '%s\n' "${a[@]}"
}

cmd_serve() {
  need_vllm
  [[ -f "$MODEL_DIR/config.json" ]] || die "model missing: ${MODEL_DIR:-MODEL_DIR is not set} (download it from the CLI: Models & storage)"
  runtime_env
  mapfile -t args < <(server_args)
  log "$VLLM_BIN ${args[*]}"
  exec "$VLLM_BIN" "${args[@]}" "$@"
}
cmd_args() { echo "$VLLM_BIN $(server_args | tr '\n' ' ')"; }

cmd_start()   { ik_start 'MODEL_DIR|CTX|PARALLEL|GPU_UTIL|KV_TYPE|BATCH_TOKENS|MTP|TOOL_PARSER|REASONING_PARSER|VISION|EXTRA_ARGS|VLLM_DIR'; }
cmd_stop()    { stop_server; }
cmd_status()  { status_server; }
cmd_restart() { stop_server; sleep 1; cmd_start; }

cmd_uninstall() {
  echo "This removes vLLM:"
  echo "  - stops the server (tmux '$SESSION' / port $PORT)"
  echo "  - deletes its Python environment $VLLM_DIR and the logs in $LOG_DIR"
  echo "Models stay in $(ik_models_dir) (delete them in Models & storage)."
  confirm "Continue?" || die "aborted"
  stop_server || die "nothing was removed: the server is still running"
  safe_rm "$VLLM_DIR" "$LOG_DIR"
  log "vLLM uninstalled."
}

ik_main vllm "install version info check serve args start stop restart status uninstall" "$VLLM_DIR" "$MODEL_DIR" "$@"
