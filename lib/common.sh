# lib/common.sh — helpers shared by install.sh and the engine modules
# (engines/*/helpers/*.sh). Sourced, not executed. The server helpers below
# expect SESSION, HOST and PORT to be set by the caller.

IK_CONFIG_DIR="${IK_CONFIG_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/ik-local-ai}"
IK_DATA_DIR="${IK_DATA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/ik-local-ai}"
IK_CONFIG_FILE="$IK_CONFIG_DIR/config.toml"
IK_GPUS_FILE="$IK_CONFIG_DIR/gpus.toml"

log()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mWARN:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

# ik_conf <key> [default]  read a top-level `key = "value"` from config.toml
# ik_conf <key> <default> <section>  same, inside [section]
ik_conf() {
  local key="$1" def="${2:-}" sec="${3:-}" val=""
  if [[ -f "$IK_CONFIG_FILE" ]]; then
    val="$(awk -v k="$key" -v s="$sec" '
      /^\[/ { cur = $0; gsub(/^\[|\]$/, "", cur); next }
      cur == s && $0 ~ "^"k"[ \t]*=" { sub(/^[^=]*=[ \t]*/, ""); gsub(/^"|"[ \t]*(#.*)?$/, ""); print; exit }
    ' "$IK_CONFIG_FILE")"
  fi
  echo "${val:-$def}"
}

# Directory where models live (chosen in install.sh). Never /mnt/c (9P is slow).
ik_models_dir() { echo "${MODELS_DIR:-$(ik_conf models_dir "$HOME/models")}"; }

# ik_engine_src <engine-id> <default>  where the engine's source/build lives
ik_engine_src() { echo "${ENGINE_SRC:-$(ik_conf src "$2" "engines.$1")}"; }

is_wsl() { grep -qi microsoft /proc/version 2>/dev/null; }

# ik_gpu <field>  field (vendor, arch, pci, name, ...) of the selected GPU in
# gpus.toml. The CLI exports GPU_VENDOR/GPU_ARCH/GPU_PCI; this is the fallback
# when an engine helper runs on its own.
ik_gpu() {
  [[ -f "$IK_GPUS_FILE" ]] || return 0
  awk -v f="$1" '
    /^selected[ \t]*=/ { sub(/^[^=]*=[ \t]*/, ""); gsub(/"/, ""); sel = $0; next }
    /^\[\[gpu\]\]/ { if (match_sel && val != "") { print val; exit } id = ""; val = ""; match_sel = 0; next }
    /^id[ \t]*=/ { v = $0; sub(/^[^=]*=[ \t]*/, "", v); gsub(/"/, "", v); match_sel = (v == sel) }
    $0 ~ "^"f"[ \t]*=" { v = $0; sub(/^[^=]*=[ \t]*/, "", v); gsub(/"/, "", v); val = v }
    END { if (match_sel && val != "") print val }
  ' "$IK_GPUS_FILE"
}

# confirm "question"  -> 0 if yes. YES=1 (or -y/--yes on the command line) skips the prompt.
confirm() {
  [[ "${YES:-0}" == 1 ]] && return 0
  [[ -t 0 ]] || die "refusing to delete without a terminal; re-run with -y"
  local a; read -r -p "$1 [y/N] " a; [[ "$a" =~ ^[Yy]$ ]]
}

# safe_rm <path>...  rm -rf, but only for paths inside $HOME at least two levels
# deep (never $HOME itself, never a typo'd empty variable or /).
safe_rm() {
  local p real
  for p in "$@"; do
    [[ -n "$p" ]] || die "safe_rm: empty path"
    [[ -e "$p" || -L "$p" ]] || continue
    real="$(realpath -ms "$p")"
    case "$real" in
      "$HOME"/?*/?*) ;;
      *) die "safe_rm: refusing to delete '$real' (outside \$HOME/<dir>/<name>)" ;;
    esac
    rm -rf -- "$p" && log "Removed $p"
  done
}

# rm_model_dir <dir>  delete a model directory. If it was relocated with
# 'models move' (symlink), delete the real directory and the link.
rm_model_dir() {
  local d="$1" t
  if [[ -L "$d" ]]; then
    t="$(readlink -f "$d")"
    [[ -n "$t" && "$t" != / && "$t" != "$HOME" && "$(basename "$t")" == "$(basename "$d")" ]] \
      || die "refusing to follow $d -> $t"
    rm -rf -- "$t" && log "Removed $t"
    rm -f -- "$d"
  else
    safe_rm "$d"
  fi
}

# PIDs of processes owned by this user listening on $PORT (empty if none;
# never fails, so it is safe under set -e / pipefail)
port_pids() {
  { ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u; } || true
}

server_running() { tmux has-session -t "$SESSION" 2>/dev/null || [[ -n "$(port_pids)" ]]; }

# PIDs on $PORT that belong to the local-ai terminal UI (its wake-on-request
# proxy holds the public port while the engine runs on PORT+1, or while the
# model is unloaded). The scripts must not kill those: the UI owns that server.
gui_pids() {
  local p
  for p in $(port_pids); do
    tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q 'localai_cli' && echo "$p"
  done
  true
}

gui_owned_note() {
  warn "Port $PORT is held by the local-ai terminal UI (pid $(echo $1)), which manages this server."
  warn "Stop it from the UI (Server & presets -> Stop) or quit the UI. FORCE=1 overrides (kills the UI)."
}

# Stop the server: the tmux session from 'start', plus anything still holding
# $PORT (e.g. a foreground 'serve' in another terminal). SIGTERM, then SIGKILL.
stop_server() {
  local stopped=0 pids i gui
  gui="$(gui_pids)"
  if [[ -n "$gui" && "${FORCE:-0}" != 1 ]]; then
    gui_owned_note "$gui"
    return 1
  fi
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    tmux send-keys -t "$SESSION" C-c 2>/dev/null || true
    for i in $(seq 1 20); do [[ -z "$(port_pids)" ]] && break; sleep 0.5; done
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    stopped=1
  fi
  pids="$(port_pids)"
  if [[ -n "$pids" ]]; then
    kill $pids 2>/dev/null || true
    for i in $(seq 1 20); do [[ -z "$(port_pids)" ]] && break; sleep 0.5; done
    pids="$(port_pids)"; [[ -n "$pids" ]] && kill -9 $pids 2>/dev/null || true
    stopped=1
  fi
  if (( stopped )); then log "Server stopped (port $PORT is free)"; else log "Server was not running"; fi
}

status_server() {
  local pids gui; pids="$(port_pids)"; gui="$(gui_pids)"
  [[ -n "$gui" ]] && log "Managed by the local-ai terminal UI (pid $(echo $gui)); engine on port $((PORT + 1))"
  if tmux has-session -t "$SESSION" 2>/dev/null; then log "tmux session '$SESSION': running"
  else log "tmux session '$SESSION': not running"; fi
  if [[ -n "$pids" ]]; then
    log "Listening on $HOST:$PORT (pid $(echo $pids))"
    ps -o pid,etime,rss,cmd -p $(echo $pids | tr ' ' ',') | sed 's/^/  /' | cut -c1-160
    curl -sf -m 5 "http://$HOST:$PORT/health" >/dev/null && log "Health: ok" || warn "health check failed (still loading?)"
  else
    log "Nothing listening on port $PORT"
  fi
}

# du + free space for a list of directories
storage_report() {
  local d
  for d in "$@"; do
    if [[ -e "$d" ]]; then
      printf '  %8s  %s%s\n' "$(du -shL "$d" 2>/dev/null | cut -f1)" "$d" "$([[ -L "$d" ]] && echo " -> $(readlink "$d")")"
    else
      printf '  %8s  %s\n' "-" "$d (not downloaded)"
    fi
  done
  log "Free space: $(df -h --output=avail "$HOME" | tail -1 | tr -d ' ') on $(df --output=target "$HOME" | tail -1)"
}

# move_dirs <dest-root> <dir>...  move model dirs to another disk and leave a
# symlink behind, so the default paths keep working.
move_dirs() {
  local dest="$1" d target; shift
  [[ -n "$dest" ]] || die "usage: models move <destination-directory>"
  case "$dest" in /mnt/[a-z]|/mnt/[a-z]/*) warn "$dest is a Windows drive (9P): model loading will be much slower";; esac
  mkdir -p "$dest"
  for d in "$@"; do
    [[ -e "$d" ]] || { warn "skip $d (not downloaded)"; continue; }
    [[ -L "$d" ]] && { warn "skip $d (already moved -> $(readlink "$d"))"; continue; }
    target="$dest/$(basename "$d")"
    [[ -e "$target" ]] && die "$target already exists"
    log "Moving $d -> $target"
    mv "$d" "$target" && ln -s "$target" "$d"
  done
}
