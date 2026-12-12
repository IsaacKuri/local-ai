#!/usr/bin/env bash
# install-deps.sh — system dependencies for every engine in this repo
# (Intel Arc Pro B60 on WSL2 / Ubuntu 26.04). Run as your normal user, NOT
# with sudo: the script calls sudo itself and adds *you* to the GPU groups.
#
# Usage:  ./install-deps.sh <command>
#   base             GPU runtime (Level Zero / OpenCL), ocloc, build tools,
#                    render/video groups. Enough for qwen4/xe-serve.
#   oneapi           Intel oneAPI compiler + MKL + oneDNN (pinned release).
#                    Needed only by qwen4/llama-cpp (SYCL backend).
#   cli              Python venv for the terminal UI (cli/.venv, no sudo) and
#                    a ~/.local/bin/local-ai launcher link
#   all              base + oneapi + cli
#   status           show what is installed
#   remove-oneapi    uninstall the oneAPI packages, apt repo and key
#   remove-gpu       uninstall the Intel GPU runtime packages (breaks every engine)
#   remove-cli       delete cli/.venv and the launcher link
#
# Generic tools (git, curl, tmux, cmake, build-essential, python3) are never
# removed: other software on the system may rely on them.
set -euo pipefail

ONEAPI_VER="${ONEAPI_VER:-2026.2}"   # one release so SYCL/MKL/oneDNN never mix
ONEDNN_VER="${ONEDNN_VER:-2026.1}"   # the oneDNN that Intel's 2026.2 toolkit ships

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLI_DIR="$REPO_ROOT/cli"
CLI_VENV="$CLI_DIR/.venv"
CLI_LINK="$HOME/.local/bin/local-ai"

ONEAPI_LIST=/etc/apt/sources.list.d/oneAPI.list
ONEAPI_KEY=/usr/share/keyrings/oneapi-archive-keyring.gpg

TOOLS_PKGS=(build-essential cmake git curl tmux libssl-dev python3-venv clinfo)
GPU_PKGS=(ocl-icd-libopencl1 intel-opencl-icd libze1 libze-intel-gpu1 libze-dev
          intel-ocloc)   # ocloc: offline kernel compiler, required for AOT builds
ONEAPI_PKGS=("intel-oneapi-compiler-dpcpp-cpp-$ONEAPI_VER" "intel-oneapi-mkl-devel-$ONEAPI_VER"
             "intel-oneapi-dnnl-devel-$ONEDNN_VER" intel-oneapi-libdpstd-devel intel-oneapi-tbb-devel)

log()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mWARN:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }
confirm() { [[ "${YES:-0}" == 1 ]] && return 0; read -r -p "$1 [y/N] " a; [[ "$a" =~ ^[Yy]$ ]]; }
not_root() { [[ $EUID -ne 0 ]] || die "run as your normal user (no sudo); the script calls sudo itself"; }

cmd_base() {
  not_root
  log "Installing build tools + Intel GPU compute runtime (Ubuntu archive)"
  sudo apt-get update
  sudo apt-get install -y "${TOOLS_PKGS[@]}" "${GPU_PKGS[@]}"
  log "Adding $USER to render + video groups (GPU device access)"
  sudo usermod -aG render,video "$USER"
  log "Done. Group changes apply to NEW shells (or after 'wsl --shutdown')."
}

cmd_oneapi() {
  not_root
  log "Adding Intel oneAPI apt repository"
  if [[ ! -f "$ONEAPI_KEY" ]]; then
    curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
      | gpg --dearmor | sudo tee "$ONEAPI_KEY" >/dev/null
  fi
  echo "deb [signed-by=$ONEAPI_KEY] https://apt.repos.intel.com/oneapi all main" \
    | sudo tee "$ONEAPI_LIST" >/dev/null
  sudo apt-get update
  # Only what llama.cpp's SYCL backend needs, not the ~20 GB full toolkit
  log "Installing oneAPI $ONEAPI_VER components"
  sudo apt-get install -y "${ONEAPI_PKGS[@]}"
}

cmd_cli() {
  not_root
  command -v python3 >/dev/null || die "python3 missing: ./install-deps.sh base"
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' \
    || die "Python >= 3.11 required (tomllib); found $(python3 -V)"
  python3 -c 'import ensurepip' 2>/dev/null || die "python3-venv missing: ./install-deps.sh base"
  log "Creating $CLI_VENV"
  python3 -m venv "$CLI_VENV"
  "$CLI_VENV/bin/pip" install --quiet --upgrade pip
  log "Installing $(tr '\n' ' ' < "$CLI_DIR/requirements.txt")"
  "$CLI_VENV/bin/pip" install --quiet -r "$CLI_DIR/requirements.txt"
  chmod +x "$CLI_DIR/local-ai-cli.sh"
  mkdir -p "$(dirname "$CLI_LINK")"
  ln -sfn "$CLI_DIR/local-ai-cli.sh" "$CLI_LINK"
  log "CLI ready: run 'local-ai' (link in ~/.local/bin) or $CLI_DIR/local-ai-cli.sh"
  case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) warn "~/.local/bin is not in PATH; open a new login shell or add it";; esac
}

cmd_all() { cmd_base; cmd_oneapi; cmd_cli; }

pkg_state() { dpkg-query -W -f='${Status} ${Version}' "$1" 2>/dev/null | sed 's/install ok installed/installed/' || echo "not installed"; }

cmd_status() {
  log "Build tools";   for p in "${TOOLS_PKGS[@]}";  do printf '  %-40s %s\n' "$p" "$(pkg_state "$p")"; done
  log "GPU runtime";   for p in "${GPU_PKGS[@]}";    do printf '  %-40s %s\n' "$p" "$(pkg_state "$p")"; done
  log "oneAPI";        for p in "${ONEAPI_PKGS[@]}"; do printf '  %-40s %s\n' "$p" "$(pkg_state "$p")"; done
  log "GPU groups for $USER: $(id -nG | tr ' ' '\n' | grep -xE 'render|video' | tr '\n' ' ')"
  log "GPU device nodes"; ls -l /dev/dxg /dev/dri/renderD* 2>&1 | sed 's/^/  /'
  log "CLI (terminal UI)"
  if [[ -x "$CLI_VENV/bin/python" ]]; then
    printf '  %-40s %s\n' "venv $CLI_VENV" "$("$CLI_VENV/bin/python" -V)"
    "$CLI_VENV/bin/python" -c 'import importlib.metadata as m
for p in ("textual", "textual-plotext", "plotext"):
    try: print(f"  {p:<40} installed {m.version(p)}")
    except m.PackageNotFoundError: print(f"  {p:<40} not installed")'
  else
    printf '  %-40s %s\n' "venv $CLI_VENV" "not installed (./install-deps.sh cli)"
  fi
  printf '  %-40s %s\n' "$CLI_LINK" "$([[ -L "$CLI_LINK" ]] && echo "-> $(readlink "$CLI_LINK")" || echo "not linked")"
}

cmd_remove_oneapi() {
  not_root
  confirm "Remove oneAPI packages ($(printf '%s ' "${ONEAPI_PKGS[@]}"))?" || die "aborted"
  # Remove every intel-oneapi-* package that is installed (the pinned ones
  # pull in versioned runtime/common packages too).
  mapfile -t pk < <(dpkg-query -W -f='${Package} ${Status}\n' 'intel-oneapi-*' 2>/dev/null \
                     | awk '/install ok installed/{print $1}')
  if (( ${#pk[@]} )); then sudo apt-get purge -y "${pk[@]}"; sudo apt-get autoremove -y; fi
  sudo rm -f "$ONEAPI_LIST" "$ONEAPI_KEY"
  sudo apt-get update
  log "oneAPI removed. qwen4/llama-cpp will need './install-deps.sh oneapi' again."
}

cmd_remove_gpu() {
  not_root
  echo "This removes the Intel GPU runtime: no engine in this repo will see the GPU afterwards."
  confirm "Remove ${GPU_PKGS[*]} (+ legacy driver packages)?" || die "aborted"
  mapfile -t pk < <(dpkg-query -W -f='${Package} ${Status}\n' "${GPU_PKGS[@]}" \
                     'intel-opencl-icd-legacy*' 'libze-intel-gpu-legacy*' 2>/dev/null \
                     | awk '/install ok installed/{print $1}')
  if (( ${#pk[@]} )); then sudo apt-get purge -y "${pk[@]}"; sudo apt-get autoremove -y; fi
  log "GPU runtime removed (render/video group membership left as-is)."
}

cmd_remove_cli() {
  confirm "Delete $CLI_VENV and $CLI_LINK?" || die "aborted"
  [[ -d "$CLI_VENV" ]] && rm -rf -- "$CLI_VENV" && log "Removed $CLI_VENV"
  if [[ -L "$CLI_LINK" && "$(readlink -f "$CLI_LINK")" == "$CLI_DIR"/* ]]; then rm -f "$CLI_LINK" && log "Removed $CLI_LINK"; fi
  log "CLI environment removed (the code in cli/ stays)."
}

for a in "$@"; do [[ "$a" == -y || "$a" == --yes ]] && YES=1; done
case "${1:-}" in
  base|oneapi|cli|all|status) c="$1"; shift; "cmd_$c" ;;
  remove-oneapi) cmd_remove_oneapi ;;
  remove-gpu)    cmd_remove_gpu ;;
  remove-cli)    cmd_remove_cli ;;
  *) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
