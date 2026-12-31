# shellcheck shell=bash
# lib/common.sh — helpers shared by install.sh and the engines' deps.sh. Sourced, not executed.
# What the engine helpers share is in cli/localai_cli/helper.py.

IK_CONFIG_DIR="${IK_CONFIG_DIR:-${XDG_CONFIG_HOME:-$HOME/.config}/ik-local-ai}"
IK_CONFIG_FILE="$IK_CONFIG_DIR/config.toml"
# shellcheck disable=SC2034  # install.sh and lib/gpu.sh use it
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
