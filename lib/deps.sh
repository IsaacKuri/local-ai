# shellcheck shell=bash
# lib/deps.sh — system dependencies more than one engine needs (an engine's own ones are in its helpers/deps.sh).
# Sourced by engines/*/helpers/deps.sh, which map the ids in their deps.toml
# to these functions:   dep_<id>_check | dep_<id>_install | dep_<id>_remove
# (id with '-' replaced by '_'). check prints one status line and returns 0
# when installed. install/remove call sudo themselves: run as your normal user.

BUILD_PKGS=(build-essential cmake git curl libssl-dev)
INTEL_GPU_PKGS=(ocl-icd-libopencl1 intel-opencl-icd libze1 libze-intel-gpu1 libze-dev clinfo)

pkg_ver() { dpkg-query -W -f='${Version}' "$1" 2>/dev/null || true; }
apt_install() { not_root; apt_update; sudo apt-get install -y "$@"; }
apt_purge_installed() {
  local -a pk
  mapfile -t pk < <(dpkg-query -W -f='${Package} ${Status}\n' "$@" 2>/dev/null | awk '/install ok installed/{print $1}')
  (( ${#pk[@]} )) || { log "nothing to remove"; return 0; }
  not_root; sudo apt-get purge -y "${pk[@]}" && sudo apt-get autoremove -y
}
_pkgs_check() {  # _pkgs_check "label" pkgs...
  local label="$1"; shift; local miss; miss="$(pkgs_missing "$@" | tr '\n' ' ')"
  if [[ -z "$miss" ]]; then echo "installed ($label)"; return 0; fi
  echo "missing: $miss"; return 1
}

# ---------------------------------------------------------------- build tools --
dep_build_tools_check()   { _pkgs_check "cmake $(pkg_ver cmake)" "${BUILD_PKGS[@]}"; }
dep_build_tools_install() { apt_install "${BUILD_PKGS[@]}"; }
dep_build_tools_remove()  { log "Generic build tools are left installed (other software may need them)."; }

# -------------------------------------------------- Intel GPU compute runtime --
dep_intel_gpu_runtime_check() {
  _pkgs_check "level-zero $(pkg_ver libze-intel-gpu1)" "${INTEL_GPU_PKGS[@]}" || return 1
  id -nG | tr ' ' '\n' | grep -qx render || { echo "packages ok, but $USER is not in the 'render' group"; return 1; }
}
dep_intel_gpu_runtime_install() {
  apt_install "${INTEL_GPU_PKGS[@]}"
  log "Adding $USER to render + video groups (GPU device access)"
  sudo usermod -aG render,video "$USER"
  warn "Group changes apply to NEW shells (on WSL: 'wsl --shutdown' from Windows, then reopen)."
}
dep_intel_gpu_runtime_remove() {
  warn "Removing the Intel GPU runtime: no Intel engine will see the GPU afterwards."
  apt_purge_installed "${INTEL_GPU_PKGS[@]}" 'intel-opencl-icd-legacy*' 'libze-intel-gpu-legacy*'
}

# ----------------------------------------------------------- NVIDIA driver --
# Check only: on WSL the driver is the Windows one (nvidia-smi in /usr/lib/wsl/lib); a Linux driver
# must never be installed inside WSL. Native Linux: Ubuntu's `ubuntu-drivers` picks the package.
_nvidia_smi() { command -v nvidia-smi 2>/dev/null || { [[ -x /usr/lib/wsl/lib/nvidia-smi ]] && echo /usr/lib/wsl/lib/nvidia-smi; }; }
dep_nvidia_driver_check() {
  local smi v; smi="$(_nvidia_smi || true)"
  [[ -n "$smi" ]] || { echo "missing: nvidia-smi (no NVIDIA driver visible)"; return 1; }
  v="$("$smi" 2>/dev/null | sed -n 's/.*Driver Version: *\([0-9.]*\).*CUDA Version: *\([0-9.]*\).*/driver \1, CUDA \2/p' | head -1 || true)"
  [[ -n "$v" ]] || { echo "nvidia-smi found but no GPU answered"; return 1; }
  echo "installed ($v)"
}
dep_nvidia_driver_install() {
  if is_wsl; then
    warn "Under WSL the NVIDIA driver comes from Windows: install or update it there (nvidia.com/drivers),"
    warn "then run 'wsl --shutdown' from Windows. Never install a Linux NVIDIA driver inside WSL."
    return 1
  fi
  not_root; apt_update
  { sudo apt-get install -y ubuntu-drivers-common && sudo ubuntu-drivers install; } || die "the driver was not installed"
  warn "Reboot to load the driver."
}
dep_nvidia_driver_remove() { warn "Remove the NVIDIA driver with your distribution's tools (not done here)."; }

# --------------------------------------------------------- AMD kernel driver --
dep_amdgpu_kfd_check() {
  [[ -e /dev/kfd ]] || { echo "missing: /dev/kfd (amdgpu compute; WSL has none)"; return 1; }
  id -nG | tr ' ' '\n' | grep -qx render || { echo "/dev/kfd ok, but $USER is not in the 'render' group"; return 1; }
  echo "installed (/dev/kfd, render group)"
}
dep_amdgpu_kfd_install() {
  is_wsl && { warn "WSL has no /dev/kfd: AMD compute under WSL needs AMD's ROCm for WSL (dependency 'rocm')."; return 1; }
  not_root; log "Adding $USER to render + video groups"; sudo usermod -aG render,video "$USER"
  warn "Group changes apply to new logins."
}
dep_amdgpu_kfd_remove() { log "Nothing to remove (part of the kernel)."; }

# deps_main "$@"  — dispatcher for engines/*/helpers/deps.sh:
#   deps.sh check <id> | install <id> | remove <id>
deps_main() {
  local action="${1:-}" id="${2:-}" fn
  [[ -n "$action" && -n "$id" ]] || die "usage: deps.sh check|install|remove <dep-id>"
  fn="dep_${id//-/_}_${action}"
  declare -F "$fn" >/dev/null || die "unknown dependency or action: $id $action"
  "$fn"
}
