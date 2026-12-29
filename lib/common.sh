# shellcheck shell=bash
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
      /^\[/ { cur = $0; sub(/^\[/, "", cur); sub(/\][ \t]*(#.*)?$/, "", cur); next }
      cur == s && $0 ~ "^"k"[ \t]*=" {
        sub(/^[^=]*=[ \t]*/, "")
        if (/^"/) { sub(/^"/, ""); sub(/"[ \t]*(#.*)?$/, "") } else sub(/[ \t]*(#.*)?$/, "")
        print; exit
      }
    ' "$IK_CONFIG_FILE")"
  fi
  echo "${val:-$def}"
}

# ik_conf_set <key> <TOML value> [section]  change one key of config.toml and leave the rest as it is
ik_conf_set() {
  local file tmp
  file="$(readlink -f "$IK_CONFIG_FILE")"
  tmp="$(mktemp "$(dirname "$file")/.config.XXXXXX")"
  K="$1" V="$2" S="${3:-}" awk '
    function put() { print ENVIRON["K"] " = " ENVIRON["V"]; done = 1 }
    BEGIN { s = ENVIRON["S"]; cur = "" }
    /^\[/ {
      if (cur == s && !done) put()
      cur = $0; sub(/^\[/, "", cur); sub(/\][ \t]*(#.*)?$/, "", cur)
    }
    cur == s && !done && $0 ~ "^" ENVIRON["K"] "[ \t]*=" { put(); next }
    { print }
    END { if (!done) { if (cur != s) print "\n[" s "]"; put() } }
  ' "$file" > "$tmp"
  chmod --reference="$file" "$tmp"
  mv -f "$tmp" "$file"
}

# Directory where models live (chosen in install.sh). Never /mnt/c (9P is slow).
ik_models_dir() { echo "${MODELS_DIR:-$(ik_conf models_dir "$HOME/models")}"; }

# ik_engine_src <engine-id> <default>  where the engine's source/build lives: what the CLI passes, else
# the active side-by-side build (`current`, see cli/localai_cli/builds.py), else config.toml
ik_engine_src() {
  local cur="$IK_DATA_DIR/engines/$1/current"
  if [[ -n "${ENGINE_SRC:-}" ]]; then echo "$ENGINE_SRC"
  elif [[ -d "$cur" ]]; then readlink -f "$cur"
  else ik_conf src "$2" "engines.$1"; fi
}

# ik_git_checkout <url> <dir> <ref>  clone (blobless) or fetch, then check out a tag, branch or commit.
# ENGINE_SEED = an older checkout whose history is copied instead of downloaded.
ik_git_checkout() {
  local url="$1" dir="$2" ref="$3"
  if [[ ! -d "$dir/.git" ]]; then
    mkdir -p "$dir"
    if [[ -n "${ENGINE_SEED:-}" && -d "$ENGINE_SEED/.git" ]]; then
      log "Copying the git history of $ENGINE_SEED"
      cp -R "$ENGINE_SEED/.git" "$dir/.git"
    else
      log "Cloning $url into $dir"
      git init --quiet "$dir"              # not `git clone`: the folder may already hold a build folder
      git -C "$dir" remote add origin "$url"
      git -C "$dir" config remote.origin.promisor true
      git -C "$dir" config remote.origin.partialclonefilter blob:none
    fi
  fi
  git -C "$dir" fetch --quiet --tags --force origin
  if git -C "$dir" show-ref --verify --quiet "refs/remotes/origin/$ref"; then
    git -C "$dir" checkout --quiet --force -B "$ref" "origin/$ref"        # branch: track it
  else
    git -C "$dir" -c advice.detachedHead=false checkout --quiet --force "$ref"   # tag / commit
  fi
  # a new or copied checkout has no files yet; an existing one keeps your local changes
  [[ -z "$(git -C "$dir" ls-files --deleted | head -n 1)" ]] || git -C "$dir" checkout --quiet --force -- .
}

# ik_apply_patches <checkout> <engine-id>  apply the engine's [[patch]] entries for this platform and GPU
# (cli/localai_cli/patches.py picks them) and record their ids in .ik-patches. Fails when one doesn't fit.
ik_apply_patches() {
  local dir="$1" line id f ok
  local -a files
  if [[ -z "${IK_PATCHES+x}" ]]; then       # run by hand, without the CLI
    IK_PATCHES="$(PYTHONPATH="$(dirname "${BASH_SOURCE[0]}")/../cli" python3 -m localai_cli.patches "$2")" \
      || die "could not read the patches of $2"
  fi
  : > "$dir/.ik-patches"
  while IFS= read -r line; do
    [[ -n "$line" ]] || continue
    IFS=$'\t' read -r -a files <<<"$line"
    id="${files[0]}"; files=("${files[@]:1}"); ok=""
    for f in "${files[@]}"; do
      if git -C "$dir" apply --index "$f" 2>/dev/null; then ok="Applied"; break; fi
    done
    # the lines around the change moved: merge it like a commit
    if [[ -z "$ok" ]]; then
      if git -C "$dir" apply --3way "${files[0]}" >/dev/null 2>&1; then ok="Merged"
      else git -C "$dir" reset --quiet --hard; : > "$dir/.ik-patches"; fi
    fi
    [[ -n "$ok" ]] || die "the optimization '$id' doesn't fit this version yet: choose another version, or build with it off (--without $id)"
    echo "$id" >> "$dir/.ik-patches"
    log "$ok optimization $id"
  done <<<"$IK_PATCHES"
}

not_root() { [[ $EUID -ne 0 ]] || die "run as your normal user (no sudo); the script calls sudo itself"; }
# One broken third-party source fails the whole update; what is needed can often be installed all the same.
apt_update() { sudo apt-get update || warn "apt-get update failed (a broken source?): trying with the package lists already here"; }

# the packages that aren't installed, one per line
pkgs_missing() {
  local p
  for p in "$@"; do
    [[ "$(dpkg-query -W -f='${Status}' "$p" 2>/dev/null)" == *"install ok installed"* ]] || echo "$p"
  done
}

# shellcheck source=wsl.sh
source "$(dirname "${BASH_SOURCE[0]}")/wsl.sh"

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

# PIDs of processes owned by this user listening on $PORT (empty if none;
# never fails, so it is safe under set -e / pipefail)
port_pids() {
  { ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u; } || true
}

# Those of port_pids that run from this engine's folders. The port may as well belong to another program of
# the user, which must never be stopped.
engine_pids() {
  local p d id; local -a dirs
  id="$(basename "$(dirname "$SCRIPT_DIR")")"
  dirs=("$SCRIPT_DIR/" "$IK_DATA_DIR/engines/$id/")
  while IFS= read -r d; do
    [[ -n "$d" ]] && dirs+=("$d" "$(readlink -f "$d")")
  done < <(cmd_info 2>/dev/null | sed -nE 's/^(ENGINE_DIR|BIN)=//p')
  for p in $(port_pids); do
    # no `grep -q`: it ends early, and under pipefail the writer's SIGPIPE would count as "not ours"
    [[ -z "$({ readlink "/proc/$p/exe"; tr '\0' '\n' < "/proc/$p/cmdline"; } 2>/dev/null \
      | grep -F -f <(printf '%s\n' "${dirs[@]}" | grep .))" ]] || echo "$p"
  done
  true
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
  warn "Stop it from the UI (Model profiles -> Stop) or quit the UI. FORCE=1 overrides (kills the UI)."
}

# Stop the server: the tmux session from 'start', plus this engine's server if one still holds
# $PORT (e.g. a foreground 'serve' in another terminal). SIGTERM, then SIGKILL.
stop_server() {
  local stopped=0 pids gui
  gui="$(gui_pids)"
  if [[ -n "$gui" && "${FORCE:-0}" != 1 ]]; then
    gui_owned_note "$gui"
    return 1
  fi
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    tmux send-keys -t "$SESSION" C-c 2>/dev/null || true
    for _ in $(seq 1 20); do [[ -z "$(engine_pids)" ]] && break; sleep 0.5; done
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    stopped=1
  fi
  pids="$(engine_pids) $gui"
  if [[ -n "${pids// /}" ]]; then
    kill $pids 2>/dev/null || true
    for _ in $(seq 1 20); do [[ -z "$(engine_pids)$(gui_pids)" ]] && break; sleep 0.5; done
    pids="$(engine_pids) $(gui_pids)"; [[ -n "${pids// /}" ]] && kill -9 $pids 2>/dev/null || true
    stopped=1
  fi
  if (( stopped )); then log "Server stopped"; else log "Server was not running"; fi
  pids="$(port_pids)"
  [[ -z "$pids" ]] || warn "Port $PORT is used by another program (pid $(echo $pids)), which was left alone."
}

# ik_start <names>  run `engine.sh serve` in a detached tmux session. names: the settings to hand over, as an
# extended regular expression (A|B|C_[A-Z]+).
ik_start() {
  local vars="" v
  [[ -z "$(gui_pids)" ]] || { gui_owned_note "$(gui_pids)"; exit 1; }
  server_running && die "already running on port $PORT (./engine.sh status / stop)"
  while IFS= read -r v; do
    vars+="export ${v%%=*}=$(printf '%q' "${v#*=}"); "       # %q: values may hold spaces and quotes
  done < <(env | grep -E "^($1|PORT|HOST|MODELS_DIR|GPU_VENDOR|GPU_ARCH|GPU_PCI|GPU_NTH|GPU_NAME)=")
  mkdir -p "$LOG_DIR"
  tmux new-session -d -s "$SESSION" \
    "$vars IK_ENGINE_LOGGED=1 \"$SCRIPT_DIR/engine.sh\" serve 2>&1 | tee \"$LOG_DIR/server.log\" | $(ik_engine_log_cmd server)"
  log "Started in tmux session '$SESSION' -> http://$HOST:$PORT  (log: $LOG_DIR/server.log)"
}

# ik_main <engine-id> <commands> <engine folder> <model> "$@"  run cmd_<command>, or print the script's header as
# help. -y / --yes anywhere answers every confirmation. The folder and the model name the uninstall and the
# download in the activity log.
ik_main() {
  local id="$1" commands="$2" folder="$3" model="$4" a c; shift 4
  local -a args=()
  for a in "$@"; do case "$a" in -y|--yes) YES=1 ;; *) args+=("$a") ;; esac; done
  set -- "${args[@]}"
  c="${1:-}"
  if [[ -z "$c" || " $commands " != *" $c "* ]]; then
    awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "$0"
    exit 1
  fi
  shift
  case "$c" in
    install)   ik_log_on_exit install "$id" "${1:-latest}" ;;
    uninstall) ik_log_on_exit uninstall "$id" "$folder" ;;
    download)  ik_log_on_exit download "$id" "$model" ;;
  esac
  "cmd_$c" "$@"
}

status_server() {
  local pids gui; pids="$(port_pids)"; gui="$(gui_pids)"
  [[ -n "$gui" ]] && log "Managed by the local-ai terminal UI (pid $(echo $gui)); engine on port $((PORT + 1))"
  if tmux has-session -t "$SESSION" 2>/dev/null; then log "tmux session '$SESSION': running"
  else log "tmux session '$SESSION': not running"; fi
  if [[ -n "$pids" ]]; then
    log "Listening on $HOST:$PORT (pid $(echo "$pids" | tr '\n' ' '))"
    ps -o pid,etime,rss,cmd -p "$(echo "$pids" | tr -s ' \n' ',' | sed 's/,$//')" | sed 's/^/  /' | cut -c1-160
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

# Runtime device index of the selected card (GPU_PCI = vendor:device), for engines that pick
# devices by index. Each prints nothing when it can't tell, so the runtime's default is used.
# Cards of the same model share GPU_PCI; GPU_NTH (0, 1, ...) says which of them is meant.
#
# ik_nth  the line of stdin for GPU_NTH, or the first one when there are fewer
ik_nth() {
  awk -v n="${GPU_NTH:-$(ik_gpu nth)}" 'NR == 1 || NR == n + 1 { l = $0 } END { if (NR) print l }'
}

# CUDA: the selected card's index: nvidia-smi lists cards in PCI bus order, the same order as
# CUDA with CUDA_DEVICE_ORDER=PCI_BUS_ID. pci.device_id is 0x<device><vendor>.
ik_cuda_index() {
  local pci="${GPU_PCI:-}" dev i d
  dev="${pci#*:}"
  [[ -n "$dev" && "$pci" == *:* ]] || return 0
  command -v nvidia-smi >/dev/null || return 0
  while IFS=', ' read -r i d; do
    if [[ "${d,,}" == "0x${dev,,}"* ]]; then echo "$i"; fi
  done < <(nvidia-smi --query-gpu=index,pci.device_id --format=csv,noheader 2>/dev/null) | ik_nth
  true
}

# HIP index: ROCm numbers the GPU nodes of the KFD topology in node order (CPU nodes have
# gpu_id 0). device_id there is decimal. Native Linux only (WSL has no KFD topology).
ik_hip_index() {
  local pci="${GPU_PCI:-}" dev n i=0 want
  dev="${pci#*:}"
  [[ -n "$dev" && -d /sys/class/kfd/kfd/topology/nodes ]] || return 0
  want=$((16#$dev))
  for n in $(find /sys/class/kfd/kfd/topology/nodes -mindepth 1 -maxdepth 1 -printf "%f\n" | sort -n); do
    [[ "$(cat "/sys/class/kfd/kfd/topology/nodes/$n/gpu_id" 2>/dev/null || echo 0)" != 0 ]] || continue
    if awk -v w="$want" '$1 == "device_id" && $2 == w { f = 1 } END { exit !f }' \
         "/sys/class/kfd/kfd/topology/nodes/$n/properties" 2>/dev/null; then echo "$i"; fi
    i=$((i + 1))
  done | ik_nth
  true
}

# Vulkan index from vulkaninfo's device list (deviceID = 0x<device>).
ik_vk_index() {
  local pci="${GPU_PCI:-}" dev
  dev="${pci#*:}"
  [[ -n "$dev" ]] && command -v vulkaninfo >/dev/null || return 0
  vulkaninfo --summary 2>/dev/null | awk -v d="0x${dev,,}" '
    /^GPU[0-9]+:/ { g = substr($1, 4); sub(":", "", g) }
    tolower($0) ~ "deviceid *= *" d { print g }' | ik_nth
  true
}

# Activity log shared with the CLI (cli/localai_cli/activity.py): one line per install, update,
# uninstall or download, so later it is clear what changed on disk and when. When the CLI runs a
# helper it logs the job itself (IK_ACTIVITY_BY_CLI=1), so the helper stays quiet.
IK_ACTIVITY_LOG="${IK_ACTIVITY_LOG:-$IK_DATA_DIR/activity.log}"   # same file as the CLI's

# ik_activity <result> <action> <engine> <what>
ik_activity() {
  [[ -n "${IK_ACTIVITY_BY_CLI:-}" ]] && return 0
  mkdir -p "$(dirname "$IK_ACTIVITY_LOG")" 2>/dev/null || return 0
  printf '%s  %-8s  %-9s  %-10s  %-10s  %s\n' "$(date '+%F %T')" helper "$1" "$2" "$3" "$4" \
    >> "$IK_ACTIVITY_LOG" 2>/dev/null || true
}

# ik_log_on_exit <action> <engine> <what>: record the command's result when the script exits,
# including failures that end it through die().
ik_log_on_exit() {
  _IK_ACT=("$@")
  trap _ik_log_exit EXIT
  ik_engine_log_self "$1"
}

# Persistent engine log (cli/localai_cli/enginelog.py): engines/<id>/logs/engine.log, each file
# capped at IK_ENGINE_LOG_MAX_MB (100) and rotated over IK_ENGINE_LOG_FILES (3) files.
# ik_engine_log_cmd prints the command that tees stdin into it (for a tmux pipeline).
ik_engine_log_cmd() {   # <source>
  local py="$REPO_ROOT/cli/localai_cli/enginelog.py"
  if command -v python3 >/dev/null && [[ -f "$py" && -n "${LOG_DIR:-}" ]]; then
    printf 'python3 %q tee %q %q' "$py" "$LOG_DIR/engine.log" "$1"
  else
    printf 'cat'
  fi
}
# When run by hand (not by the CLI, which logs its jobs itself), copy this command's output there too.
ik_engine_log_self() {  # <source>
  [[ -n "${IK_ACTIVITY_BY_CLI:-}" || -n "${IK_ENGINE_LOGGED:-}" ]] && return 0
  [[ -n "${LOG_DIR:-}" ]] && mkdir -p "$LOG_DIR" 2>/dev/null || return 0
  export IK_ENGINE_LOGGED=1
  exec > >(eval "$(ik_engine_log_cmd "$1")") 2>&1
}
_ik_log_exit() {
  local rc=$?
  [[ -n "${IK_ENGINE_LOGGED:-}" ]] && echo "=== ${_IK_ACT[0]} exited with code $rc"
  ik_activity "$([[ $rc == 0 ]] && echo ok || echo "failed($rc)")" "${_IK_ACT[@]}"
}
