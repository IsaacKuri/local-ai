#!/usr/bin/env bash
# qwen4/xe-serve/xe-serve.sh — run Qwen4-35B-A3B on an Intel Arc Pro B60 (24 GB)
# with xe-serve: a dedicated Intel Arc Battlemage engine written directly on
# Level Zero, with prebuilt Xe2 kernels. No oneAPI, SYCL, Python or PyTorch needed.
#
# System dependencies first (sudo):  ../../install-deps.sh base
#
# Usage:  ./xe-serve.sh <command>
#   install          clone/update xe-serve into ~/src/xe-serve and build it (no sudo)
#   download         download the XeBit4.3 checkpoint + INT8 PLE table (~36 GB, resumable)
#   check            list the Level Zero devices xe-serve sees
#   serve            run the server in the foreground
#   start            run the server in a detached tmux session
#   stop             stop the server (tmux session or anything on $PORT)
#   restart          stop + start
#   status           is it running, pid, health
#   bench            quick end-to-end speed test through the running server
#   paths            print ports/paths as KEY=VALUE (used by the CLI GUI)
#   models [list]    model files, sizes, free disk space
#   models verify    check every file against Hugging Face (size + sha256)
#   models move DIR  move the models to DIR (e.g. another disk), leave a symlink
#   models rm        delete the downloaded models                     (asks first)
#   uninstall        stop the server, delete the xe-serve checkout/build, the
#                    ~/.local/bin link, cache and logs; add --models to delete
#                    the models too                               (asks; -y skips)
#
# Every setting below can be overridden from the environment, e.g.
#   MAX_SEQ=65536 MTP_K=2 ./xe-serve.sh start
#
# Sources (Dec 2026):
#   xe-serve README (1x B60 recipe) .. https://github.com/SergiioB/xe-serve
#   B60 measurements ................. https://github.com/SergiioB/xe-serve/blob/main/docs/BENCHMARKS.md
#   CLI flags ........................ https://github.com/SergiioB/xe-serve/blob/main/docs/CLI-REFERENCE.md
#   Checkpoint (XeBit4.3, 10-24 GB) .. https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit4.3
#   PLE n-gram table + 1207 MTP ...... https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE
set -euo pipefail

# ---------------------------------------------------------------- settings --
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="${SESSION:-qwen4-xe-serve}"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
# shellcheck source=../../lib/common.sh
source "$REPO_ROOT/lib/common.sh"

XS_DIR="${XS_DIR:-$HOME/src/xe-serve}"            # engine checkout (outside this repo)
XS_REF="${XS_REF:-main}"
XS_BIN="${XS_BIN:-$XS_DIR/build/xe-serve}"        # resolved after install, see find_bin

# XeBit4.3 is the upstream pick for 10-24 GB cards (16.2 GiB); XeBit4.9 (18.7 GiB)
# is meant for 24-32 GB cards and leaves little KV room on a B60.
TIER="${TIER:-XeBit4.3}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-$TIER}"   # keep on ext4, NOT /mnt/c
PLE_DIR="${PLE_DIR:-$HOME/models/Qwen4-35B-A3B-PLE}"
# INT8 table (19.4 GiB, full precision) needs >= 32 GiB host RAM; WSL has 50 GB.
# ngram_lm4_row128.bin (9.5 GiB) is the half-RAM option.
PLE_FILE="${PLE_FILE:-ngram_int8_row128.bin}"

HOST="${HOST:-127.0.0.1}"          # never expose an unauthenticated API on 0.0.0.0
PORT="${PORT:-18742}"              # uncommon: below ephemeral ranges, outside Hyper-V exclusions
MAX_SEQ="${MAX_SEQ:-131072}"       # upstream B60 recipe
MAX_CONCURRENT="${MAX_CONCURRENT:-4}"   # agent + subagents share the card; 1 = single stream
MTP_K="${MTP_K:-3}"                # native MTP draft depth (upstream B60 recipe)
PREFILL_SLICE="${PREFILL_SLICE:-2}"     # interleave decode between prefill slices (smooth concurrency)
KV_QUANT="${KV_QUANT:-}"           # empty = engine default; int8 / k8v4 for longer context
EXTRA_ARGS="${EXTRA_ARGS:-}"       # anything else, passed through verbatim

# ----------------------------------------------------------------- helpers --
# WSL: Ubuntu's intel-opencl-icd also installs the legacy (Alchemist) Level
# Zero driver, which crashes the loader under WSL. Load only the current driver.
export ZE_ENABLE_ALT_DRIVERS="${ZE_ENABLE_ALT_DRIVERS:-libze_intel_gpu.so.1}"

find_bin() {
  for b in "$XS_BIN" "$HOME/.local/bin/xe-serve" "$XS_DIR/build/xe-serve" "$XS_DIR/xe-serve"; do
    [[ -x "$b" ]] && { echo "$b"; return; }
  done
  die "xe-serve binary not found; run: $0 install"
}

# ---------------------------------------------------------------- commands --
cmd_install() {
  command -v cmake >/dev/null && command -v g++ >/dev/null \
    || die "needs cmake + g++ + Level Zero: $REPO_ROOT/install-deps.sh base"
  if [[ ! -d "$XS_DIR/.git" ]]; then
    log "Cloning xe-serve into $XS_DIR"
    git clone --filter=blob:none https://github.com/SergiioB/xe-serve.git "$XS_DIR"
  fi
  git -C "$XS_DIR" fetch --quiet origin
  git -C "$XS_DIR" checkout --quiet "$XS_REF"
  git -C "$XS_DIR" pull --quiet --ff-only 2>/dev/null || true
  log "xe-serve at $(git -C "$XS_DIR" log -1 --format='%h %cs %s')"
  # Upstream installer: downloads the SHA-256-verified Xe2 kernel pack, builds,
  # and symlinks ~/.local/bin/xe-serve. Installs into $HOME only, no sudo.
  (cd "$XS_DIR" && ./install.sh --install-bin)
  log "Installed: $(find_bin)"
}

fetch() {  # fetch <hf-repo> <file> <dest-dir>   (resumable)
  local url="https://huggingface.co/$1/resolve/main/$2" dest="$3/$2"
  mkdir -p "$(dirname "$dest")"
  log "Downloading $1/$2"
  curl -L --fail --retry 5 --retry-delay 5 -C - -o "$dest" "$url"
}

cmd_download() {
  local repo="SergiioB/Qwen4-35B-A3B-$TIER" f
  # Every file in the checkpoint repo (weights, tokenizer, config, vision tower)
  for f in $(curl -fsSL "https://huggingface.co/api/models/$repo/tree/main?recursive=1" \
             | python3 -c 'import sys,json; [print(x["path"]) for x in json.load(sys.stdin) if x["type"]=="file" and not x["path"].startswith(".")]'); do
    fetch "$repo" "$f" "$MODEL_DIR"
  done
  fetch "SergiioB/Qwen4-35B-A3B-PLE" "$PLE_FILE" "$PLE_DIR"
  du -sh "$MODEL_DIR" "$PLE_DIR"
}

cmd_check() { "$(find_bin)" --list-devices; free -g; }

server_args() {
  local -a a=(
    serve --model "$MODEL_DIR"
    --ngram-table "$PLE_DIR/$PLE_FILE"
    --max-seq "$MAX_SEQ" --max-concurrent "$MAX_CONCURRENT"
    --mtp-k "$MTP_K" --prefill-layer-slice "$PREFILL_SLICE"
    --host "$HOST" --port "$PORT"
  )
  [[ -n "$KV_QUANT" ]] && a+=(--kv-quant "$KV_QUANT")
  # shellcheck disable=SC2206
  [[ -n "$EXTRA_ARGS" ]] && a+=($EXTRA_ARGS)
  printf '%s\n' "${a[@]}"
}

cmd_serve() {
  [[ -f "$MODEL_DIR/config.json" ]] || die "model missing; run: $0 download"
  [[ -f "$PLE_DIR/$PLE_FILE" ]]     || die "PLE table missing; run: $0 download"
  local bin; bin="$(find_bin)"
  mapfile -t args < <(server_args)
  log "$bin ${args[*]}"
  exec "$bin" "${args[@]}" "$@"
}

cmd_start() {
  [[ -n "$(gui_pids)" ]] && { gui_owned_note "$(gui_pids)"; exit 1; }
  server_running && die "already running on port $PORT (./xe-serve.sh status / stop)"
  local vars; vars="$(env | grep -E '^(TIER|MODEL_DIR|PLE_DIR|PLE_FILE|HOST|PORT|MAX_SEQ|MAX_CONCURRENT|MTP_K|PREFILL_SLICE|KV_QUANT|EXTRA_ARGS|XS_DIR|XS_BIN)=' \
                      | sed "s/'/'\\\\''/g; s/^\([^=]*\)=\(.*\)$/export \1='\2';/" | tr '\n' ' ' || true)"
  mkdir -p "$SCRIPT_DIR/logs"
  tmux new-session -d -s "$SESSION" \
    "$vars \"$SCRIPT_DIR/xe-serve.sh\" serve 2>&1 | tee \"$SCRIPT_DIR/logs/server.log\""
  log "Started in tmux session '$SESSION' -> http://$HOST:$PORT/v1  (log: $SCRIPT_DIR/logs/server.log)"
}

cmd_stop()    { stop_server; }
cmd_status()  { status_server; }
cmd_restart() { stop_server; sleep 1; cmd_start; }

cmd_bench() {
  # End-to-end through the HTTP server: a short coding prompt (decode speed)
  # and a ~4K-token prompt (prefill speed / time to first token).
  python3 - "$HOST" "$PORT" <<'PY'
import json, sys, time, urllib.request
host, port = sys.argv[1], sys.argv[2]
url = f"http://{host}:{port}/v1/chat/completions"
def run(prompt, max_tokens):
    body = json.dumps({"messages":[{"role":"user","content":prompt}], "max_tokens":max_tokens,
                       "stream":True, "stream_options":{"include_usage":True},
                       "chat_template_kwargs":{"enable_thinking":False}}).encode()
    req = urllib.request.Request(url, body, {"Content-Type":"application/json"})
    t0 = time.time(); first = None; usage = {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"): continue
            d = json.loads(line[5:])
            if d.get("usage"): usage = d["usage"]
            if first is None and d.get("choices") and (d["choices"][0].get("delta") or {}).get("content"):
                first = time.time()
    t1 = time.time()
    p, c = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
    ttft = (first or t1) - t0
    return p, c, ttft, c / max(t1 - (first or t0), 1e-9)
code = "Write a Python function that parses an nginx access log line into a dict, with a docstring and 3 unit tests."
long = ("Summarize the following log in 5 bullet points.\n" +
        "\n".join(f'10.0.{i%256}.{i%97} - - [12/Dec/2026:10:{i%60:02d}:00] "GET /api/v1/items/{i} HTTP/1.1" 200 {i*7%5000}' for i in range(220)))
run(code, 32)  # warm-up
for name, prompt, n in [("code", code, 600), ("code", code, 600), ("4K-prompt", long, 200)]:
    p, c, ttft, tps = run(prompt, n)
    print(f"{name:10s} prompt {p:5d} tok  TTFT {ttft:6.2f}s (~{p/max(ttft,1e-9):7.0f} tok/s prefill)  gen {c:4d} tok @ {tps:6.1f} tok/s")
PY
}

cmd_paths() {
  printf '%s\n' "PORT=$PORT" "HOST=$HOST" "SESSION=$SESSION" "ENGINE_DIR=$XS_DIR" \
    "MODEL_DIRS=$MODEL_DIR:$PLE_DIR" "LOG_FILE=$SCRIPT_DIR/logs/server.log" "MODEL=Qwen4-35B-A3B $TIER"
}

# ------------------------------------------------------- storage / removal --
cmd_models() {
  local sub="${1:-list}"; shift || true
  case "$sub" in
    list)
      log "Models for qwen4/xe-serve (tier: $TIER, PLE table: $PLE_FILE)"
      storage_report "$MODEL_DIR" "$PLE_DIR"
      local d
      for d in "$MODEL_DIR" "$PLE_DIR"; do
        [[ -d "$d" ]] || continue
        find -L "$d" -maxdepth 1 -type f -size +1M -printf "%s $(basename "$d")/%P\n" \
          | sort -k2 | numfmt --field=1 --to=iec --padding=10 | sed 's/^/  /'
      done ;;
    verify)
      TIER="$TIER" MODEL_DIR="$MODEL_DIR" PLE_DIR="$PLE_DIR" PLE_FILE="$PLE_FILE" \
        python3 "$SCRIPT_DIR/verify-download.py" --sha ;;
    move) server_running && die "stop the server first"; move_dirs "${1:-}" "$MODEL_DIR" "$PLE_DIR" ;;
    rm|remove|delete)
      server_running && die "stop the server first"
      local present=()
      for d in "$MODEL_DIR" "$PLE_DIR"; do [[ -e "$d" ]] && present+=("$d"); done
      (( ${#present[@]} )) || { log "Nothing to delete"; return; }
      storage_report "${present[@]}"
      if confirm "Delete ${present[*]}?"; then
        for d in "${present[@]}"; do rm_model_dir "$d"; done
      else log "Kept"; fi ;;
    *) die "usage: $0 models [list|verify|move <dir>|rm]" ;;
  esac
}

cmd_uninstall() {
  local with_models=0 a
  for a in "$@"; do [[ "$a" == --models ]] && with_models=1; done
  local link="$HOME/.local/bin/xe-serve"
  echo "This removes the qwen4/xe-serve engine:"
  echo "  - stops the server (tmux '$SESSION' / port $PORT)"
  echo "  - deletes the xe-serve checkout + build: $XS_DIR"
  echo "  - deletes $link (if it points into $XS_DIR), ~/.cache/xe-serve, ~/.local/share/xe-serve"
  echo "  - deletes logs: $SCRIPT_DIR/logs"
  if (( with_models )); then echo "  - deletes models: $MODEL_DIR $PLE_DIR"
  else echo "  - keeps models: $MODEL_DIR $PLE_DIR  (add --models, or: $0 models rm)"; fi
  echo "System packages stay; shared with other engines (see $REPO_ROOT/install-deps.sh)."
  echo "Also remove the Hermes provider if you added one: hermes config unset providers.qwen4-xe-server"
  confirm "Continue?" || die "aborted"
  stop_server
  if [[ -L "$link" && "$(readlink -f "$link")" == "$XS_DIR"/* ]]; then rm -f "$link" && log "Removed $link"; fi
  safe_rm "$XS_DIR" "$HOME/.cache/xe-serve" "$HOME/.local/share/xe-serve" "$SCRIPT_DIR/logs"
  if (( with_models )); then rm_model_dir "$MODEL_DIR"; rm_model_dir "$PLE_DIR"; fi
  log "qwen4/xe-serve uninstalled. Reinstall with: $0 install && $0 download"
}

# -y / --yes anywhere on the command line answers every confirmation
_args=(); for a in "$@"; do case "$a" in -y|--yes) YES=1 ;; *) _args+=("$a") ;; esac; done
set -- "${_args[@]}"
case "${1:-}" in
  install|download|check|serve|start|stop|restart|status|bench|paths|models|uninstall)
     c="$1"; shift; "cmd_$c" "$@" ;;
  *) sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
