#!/usr/bin/env bash
# engines/strata/helpers/engine.sh — Strata engine module helper.
# Strata (https://github.com/Niko1221/Strata) ships a Terminal (`strata` CLI) that downloads a
# signed, prebuilt engine for the card and the models. This helper installs that Terminal pinned
# to a release, then drives it: models land in <models>/strata, the server listens on HOST:PORT.
#
# Usage:  ./engine.sh <command>
#   install [ref]    install the Strata Terminal of release <ref> (tag like v0.2.33, or "latest")
#                    and fetch the engine for the selected GPU (skipped when Strata has none)
#   version          installed release tag, exit 1 if not installed
#   info             ports/paths as KEY=VALUE (used by the CLI)
#   check            what Strata sees: `strata doctor` and the engine feed
#   plan             what serving the selected model would download and run (changes nothing)
#   serve            run the model in the foreground (Ctrl+C / SIGTERM stops it)
#   start | stop | restart | status    detached tmux session, for use without the CLI
#   download         download the model (STRATA_FAMILY / STRATA_MODEL) into <models>/strata
#   models [list]    model folders and sizes;  models verify: sizes + sha256 (`strata scan`)
#   uninstall        stop the server, delete the Terminal and logs (models are kept)  (-y skips)
#
# Settings (presets and model manifests set them; all can be overridden from the environment):
#   STRATA_FAMILY, STRATA_MODEL    Strata's family and size (e.g. qwen IQ2_XS, inkling-2-mini SQ-20)
#   STRATA_MODEL_PATH              use files you already have instead (a folder or one .gguf)
#   STRATA_CONTEXT=32768  STRATA_PARALLEL=1  STRATA_KV=int8  STRATA_VISION=off|on|gpu|cpu
#   STRATA_ARGS                    extra `strata launch` flags, e.g. "--mtp off --set prefill=65536"
#   STRATA_MOCK=1                  serve Strata's scripted mock engine (no GPU, no model): tests
# Sources: REFERENCES.MD [ref: strata-docs].
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$MODULE_DIR/../.." && pwd)"
# shellcheck source=../../../lib/common.sh
source "$REPO_ROOT/lib/common.sh"
SESSION="${SESSION:-ik-strata}"           # tmux session for start/stop without the CLI
HOST="${HOST:-127.0.0.1}"                 # never expose an unauthenticated API on 0.0.0.0
PORT="${PORT:-18752}"                     # the CLI passes the preset's port
LOG_DIR="${LOG_DIR:-$MODULE_DIR/logs}"    # server.log of start (git-ignored)
GPU_VENDOR="${GPU_VENDOR:-$(ik_gpu vendor)}"   # make of the selected GPU: picks Strata's engine family
GPU_PCI="${GPU_PCI:-$(ik_gpu pci)}"            # vendor:device of the selected GPU: pins the device

STRATA_HOME="${STRATA_HOME:-$(ik_engine_src strata "$IK_DATA_DIR/engines/strata/src")}"   # the Terminal
STRATA_BIN="$STRATA_HOME/terminal/current/bin/strata"
STRATA_DATA="${STRATA_DATA:-$(ik_models_dir)/strata}"     # Strata's data folder: models, packs, draft layers
RELEASES="https://github.com/Niko1221/Strata/releases"
STRATA_SHARED=("${XDG_DATA_HOME:-$HOME/.local/share}/strata" "${XDG_STATE_HOME:-$HOME/.local/state}/strata"
               "${XDG_CONFIG_HOME:-$HOME/.config}/strata")   # Strata's own folders (engines, state, settings)

STRATA_FAMILY="${STRATA_FAMILY:-qwen}"         # Strata's model family (manifest [env])
STRATA_MODEL="${STRATA_MODEL:-IQ2_XS}"         # size within the family (manifest [env])
STRATA_MODEL_PATH="${STRATA_MODEL_PATH:-}"     # files you already have instead of a download
STRATA_CONTEXT="${STRATA_CONTEXT:-32768}"      # context window in tokens (presets set it per card)
STRATA_PARALLEL="${STRATA_PARALLEL:-1}"        # requests served at once
STRATA_KV="${STRATA_KV:-}"                     # KV cache format; empty = Strata's default (int8)
STRATA_VISION="${STRATA_VISION:-}"             # off|on|gpu|cpu; empty = Strata's choice
STRATA_ARGS="${STRATA_ARGS:-}"                 # extra `strata launch` flags
STRATA_MOCK="${STRATA_MOCK:-0}"                # 1 = Strata's scripted mock engine (tests, no GPU)

feed_for() { [[ "$1" == latest ]] && echo "$RELEASES/latest/download" || echo "$RELEASES/download/$1"; }
need_terminal() { [[ -x "$STRATA_BIN" ]] || die "Strata is not installed (ik-local-ai-cli -> Engines -> Strata -> Install)"; }
strata() { "$STRATA_BIN" "$@"; }

# Strata picks the card's engine itself (NVIDIA first, then AMD, then Intel); name the make of the
# selected GPU so a PC with cards of two makes uses the one selected here.
backend_args() {   # `strata launch` names the make
  case "$GPU_VENDOR" in
    nvidia) echo --backend nvidia ;;
    amd)    echo --backend amd ;;
    intel)  echo --backend intel ;;
  esac
}
# Pin the selected card when the PC has several of one make (the engine inherits this env).
device_env() {
  local idx
  case "$GPU_VENDOR" in
    nvidia) export CUDA_DEVICE_ORDER=PCI_BUS_ID; idx="$(ik_cuda_index)"
            [[ -n "$idx" ]] && export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$idx}" ;;
    amd)    idx="$(ik_hip_index)"; [[ -n "$idx" ]] && export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-$idx}" ;;
  esac
  return 0
}

engine_family() {  # `strata update` / `install` name the engine family
  case "$GPU_VENDOR" in nvidia) echo cuda ;; amd) echo hip ;; intel) echo sycl ;; esac
}

# Known dead ends, said before anything is downloaded.
platform_check() {
  [[ "$STRATA_MOCK" == 1 ]] && return 0
  if is_wsl && [[ "$GPU_VENDOR" == amd ]]; then
    die "Strata's AMD (HIP) engines hang under WSL (no /dev/kfd). Run Strata on native Linux, or use llama.cpp here."
  fi
  # Tested on an Arc Pro B60 (Strata 0.2.33, engine 0.1.83 sycl): install, download and the model
  # pack work under WSL, but the engine segfaults right after Level Zero's zesInit, before loading.
  if is_wsl && [[ "$GPU_VENDOR" == intel && "${STRATA_FORCE:-0}" != 1 ]]; then
    die "Strata's Intel engine crashes at start under WSL (tested 0.1.83 on an Arc Pro B60). Use native Linux (STRATA_FORCE=1 tries anyway)."
  fi
  return 0
}

model_args() {
  if [[ -n "$STRATA_MODEL_PATH" ]]; then
    echo --model-path "$STRATA_MODEL_PATH"
  else
    echo --family "$STRATA_FAMILY" --model "$STRATA_MODEL"
  fi
}

launch_args() {
  local -a a
  read -r -a a <<<"$(model_args)"
  a+=(--context "$STRATA_CONTEXT" --parallel "$STRATA_PARALLEL" --data-dir "$STRATA_DATA"
      --port "$PORT" --access local --no-tui --yes --restart)
  [[ -n "$STRATA_KV" ]] && a+=(--kv "$STRATA_KV")
  [[ -n "$STRATA_VISION" ]] && a+=(--vision "$STRATA_VISION")
  local b; b="$(backend_args)"; [[ -n "$b" ]] && read -r -a bb <<<"$b" && a+=("${bb[@]}")
  # Headroom you set (Server settings -> Headroom). Not on Intel: Strata withholds the option on some
  # of its Intel setups, and a refused option would stop the launch.
  [[ -n "${IK_VRAM_RESERVE_MB:-}" && "$GPU_VENDOR" != intel && "$STRATA_ARGS" != *vram-reserve-mib* ]] \
    && a+=(--set "vram-reserve-mib=$IK_VRAM_RESERVE_MB")
  # shellcheck disable=SC2206  # STRATA_ARGS is a flag list on purpose
  [[ -n "$STRATA_ARGS" ]] && a+=($STRATA_ARGS)
  printf '%s\n' "${a[@]}"
}

# ---------------------------------------------------------------- commands --
cmd_install() {
  local ref="${1:-latest}" feed tmp
  feed="$(feed_for "$ref")"
  if [[ "$ref" == latest ]]; then   # record the real tag so version/rollback name it
    ref="$(curl -fsSIL -o /dev/null -w '%{url_effective}' "$RELEASES/latest" | sed 's#.*/tag/##')"
    feed="$(feed_for "$ref")"
  fi
  log "Installing the Strata Terminal $ref into $STRATA_HOME"
  # Strata keeps engines, state and settings in its own XDG folders. Remember which ones this
  # install creates, so uninstall removes exactly those and leaves a separate Strata app's alone.
  local d created=()
  for d in "${STRATA_SHARED[@]}"; do [[ -e "$d" ]] || created+=("$d"); done
  tmp="$(mktemp -d)"
  curl -fsSL --connect-timeout 15 --retry 2 -o "$tmp/install.sh" "$feed/install.sh" || { rm -rf "$tmp"; die "download failed: $feed/install.sh"; }
  # The installer checks the archive's sha256 against the release manifest and the feed signature.
  STRATA_FEED="$feed" STRATA_DATA_DIR="$STRATA_HOME" STRATA_BIN_DIR="$STRATA_HOME/bin" sh "$tmp/install.sh" || { rm -rf "$tmp"; die "the Strata installer failed"; }
  rm -rf "$tmp"
  echo "$ref" > "$STRATA_HOME/.ik-release"
  [[ -f "$STRATA_HOME/.ik-created" ]] || printf '%s\n' "${created[@]}" > "$STRATA_HOME/.ik-created"
  [[ "$STRATA_MOCK" == 1 ]] && return 0
  log "Fetching the Strata engine for ${GPU_VENDOR:-this} GPU (signed, test-started by Strata)"
  local -a b=(); [[ -n "$(engine_family)" ]] && b=(--backend "$(engine_family)")
  if ! strata update --yes --want-engine --no-control --feed "$feed" "${b[@]}"; then
    warn "Strata found no engine for this GPU/platform yet ('./engine.sh check' says why)."
    warn "The Terminal is installed; the engine is fetched again on the first start."
  fi
}

cmd_version() {
  [[ -x "$STRATA_BIN" && -f "$STRATA_HOME/.ik-release" ]] || { echo "not installed" >&2; return 1; }
  cat "$STRATA_HOME/.ik-release"
}

cmd_info() {
  printf '%s\n' "PORT=$PORT" "HOST=$HOST" "SESSION=$SESSION" "ENGINE_DIR=$STRATA_HOME" \
    "BIN=$([[ -x "$STRATA_BIN" ]] && echo "$STRATA_BIN")" "MODEL_DIRS=$STRATA_DATA/models" \
    "LOG_FILE=$LOG_DIR/server.log" "MODEL=${STRATA_MODEL_PATH:-$STRATA_FAMILY $STRATA_MODEL}"
}

cmd_check() {
  need_terminal
  log "strata doctor"; strata doctor || true
  log "Engine feed for this PC"; strata update --check || true
  is_wsl && [[ "$GPU_VENDOR" != nvidia ]] && warn "Under WSL Strata only runs on NVIDIA cards (see engine.toml notes)."
  true
}

cmd_plan() { need_terminal; mapfile -t a < <(launch_args); strata launch --plan "${a[@]}"; }

# Foreground serve. `strata launch --no-tui` starts the server in the background and returns, so
# this stays in the foreground while it answers and stops it on SIGTERM / Ctrl+C.
cmd_serve() {
  need_terminal
  if [[ "$STRATA_MOCK" == 1 ]]; then
    log "Strata mock engine (scripted answers, no GPU) on $HOST:$PORT"
    cd "$STRATA_HOME/terminal/current"
    exec python/bin/python3 -m serve.server --engine mock --host "$HOST" --port "$PORT" "$@"
  fi
  platform_check
  device_env
  mapfile -t a < <(launch_args)
  log "strata launch ${a[*]}${CUDA_VISIBLE_DEVICES:+  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES}${HIP_VISIBLE_DEVICES:+  HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES}"
  stopping=0
  trap 'stopping=1; strata launch --stop || true; exit 0' TERM INT HUP
  strata launch "${a[@]}" "$@" || die "strata launch failed (details above; './engine.sh check' for the engine)"
  log "Serving on http://$HOST:$PORT (Strata keeps running until this process is stopped)"
  local fails=0
  while (( ! stopping )); do
    if curl -sf -m 5 "http://$HOST:$PORT/health" >/dev/null; then fails=0; else fails=$((fails + 1)); fi
    (( fails >= 5 )) && die "the Strata server on port $PORT stopped answering"
    sleep 2 & wait $! || true
  done
}

cmd_start() {
  [[ -n "$(gui_pids)" ]] && { gui_owned_note "$(gui_pids)"; exit 1; }
  server_running && die "already running on port $PORT (./engine.sh status / stop)"
  local vars; vars="$(env | grep -E '^(STRATA_[A-Z_]+|PORT|HOST|MODELS_DIR|GPU_VENDOR|GPU_ARCH|GPU_PCI)=' | sed 's/^/export /; s/$/;/' | tr '\n' ' ' || true)"
  mkdir -p "$LOG_DIR"
  tmux new-session -d -s "$SESSION" "$vars IK_ENGINE_LOGGED=1 \"$SCRIPT_DIR/engine.sh\" serve 2>&1 | tee \"$LOG_DIR/server.log\" | $(ik_engine_log_cmd server)"
  log "Started in tmux session '$SESSION' -> http://$HOST:$PORT  (log: $LOG_DIR/server.log)"
}

cmd_stop() {
  [[ -x "$STRATA_BIN" ]] && { strata launch --stop >/dev/null 2>&1 || true; }
  stop_server
}
cmd_status()  { status_server; [[ -x "$STRATA_BIN" ]] && strata launch --status 2>/dev/null || true; }
cmd_restart() { cmd_stop; sleep 1; cmd_start; }

cmd_download() {
  need_terminal; platform_check
  [[ -n "$STRATA_MODEL_PATH" ]] && { log "Using your files at $STRATA_MODEL_PATH: nothing to download"; return 0; }
  mkdir -p "$STRATA_DATA"
  log "Downloading $STRATA_FAMILY $STRATA_MODEL into $STRATA_DATA (resumable; Strata checks every file)"
  local -a b=(); [[ -n "$(engine_family)" ]] && b=(--backend "$(engine_family)")
  strata install --family "$STRATA_FAMILY" --model "$STRATA_MODEL" --context "$STRATA_CONTEXT" \
    --data-dir "$STRATA_DATA" --yes --no-start "${b[@]}"
}

cmd_models() {
  local sub="${1:-list}"
  case "$sub" in
    list) log "Strata models in $STRATA_DATA/models"; storage_report "$STRATA_DATA/models"
          [[ -d "$STRATA_DATA/models" ]] && du -shL "$STRATA_DATA"/models/* 2>/dev/null | sed 's/^/  /' || true ;;
    verify)
      need_terminal
      local d="${STRATA_MODEL_PATH:-${STRATA_MODEL_DIR:-}}"
      [[ -n "$d" && -e "$d" ]] || die "nothing to verify (STRATA_MODEL_DIR not set or not downloaded)"
      strata scan "$d" --verify sha ;;
    *) die "usage: $0 models [list|verify]" ;;
  esac
}

cmd_uninstall() {
  local -a ours=() kept=() d
  if [[ -f "$STRATA_HOME/.ik-created" ]]; then mapfile -t ours < <(grep -v '^$' "$STRATA_HOME/.ik-created"); fi
  for d in "${STRATA_SHARED[@]}"; do
    [[ -e "$d" ]] || continue
    [[ " ${ours[*]} " == *" $d "* ]] || kept+=("$d")
  done
  echo "This removes the Strata Terminal:"
  echo "  - stops the server (tmux '$SESSION' / port $PORT)"
  echo "  - deletes $STRATA_HOME and the logs in $LOG_DIR"
  for d in "${ours[@]}"; do [[ -e "$d" ]] && echo "  - deletes $d (created by this install: Strata's engines and state)"; done
  echo "Models stay in $STRATA_DATA (delete them in Models & storage)."
  for d in "${kept[@]}"; do echo "Kept: $d (it existed before this install, e.g. the Strata app's)"; done
  confirm "Continue?" || die "aborted"
  cmd_stop || true
  safe_rm "$STRATA_HOME" "$LOG_DIR"
  for d in "${ours[@]}"; do [[ -e "$d" ]] && safe_rm "$d"; done
  log "Strata uninstalled."
}

_args=()
for a in "$@"; do
  # shellcheck disable=SC2034  # YES is read by confirm() in lib/common.sh
  case "$a" in -y|--yes) YES=1 ;; *) _args+=("$a") ;; esac
done
set -- "${_args[@]}"
case "${1:-}" in
  install|version|info|check|plan|serve|start|stop|restart|status|download|models|uninstall)
     c="$1"; shift
     case "$c" in
       install)   ik_log_on_exit install strata "${1:-latest}" ;;
       uninstall) ik_log_on_exit uninstall strata "$STRATA_HOME" ;;
       download)          ik_log_on_exit download strata "${STRATA_MODEL_PATH:-$STRATA_FAMILY $STRATA_MODEL}" ;;
     esac
     "cmd_$c" "$@" ;;
  *) sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
