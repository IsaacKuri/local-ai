# shellcheck shell=bash
# lib/deps.sh — system dependencies shared by engine modules.
# Sourced by engines/*/helpers/deps.sh, which map the ids in their deps.toml
# to these functions:   dep_<id>_check | dep_<id>_install | dep_<id>_remove
# (id with '-' replaced by '_'). check prints one status line and returns 0
# when installed. install/remove call sudo themselves: run as your normal user.
#
# Packages are not pinned to a release: `apt upgrade` has to move everything a build needs together.
# Pinning only some of them (compiler-2026.2 next to an unversioned TBB) let apt bring a newer oneAPI
# runtime without its compiler, and builds stopped finding icx/icpx.

ONEAPI_VER="${ONEAPI_VER:-}"   # e.g. 2026.2: pin compiler + MKL to one release (default: follow apt)
ONEDNN_VER="${ONEDNN_VER:-}"   # same for oneDNN, which has its own numbering
ONEAPI_LIST=/etc/apt/sources.list.d/oneAPI.list
ONEAPI_KEY=/usr/share/keyrings/oneapi-archive-keyring.gpg

BUILD_PKGS=(build-essential cmake git curl libssl-dev)
INTEL_GPU_PKGS=(ocl-icd-libopencl1 intel-opencl-icd libze1 libze-intel-gpu1 libze-dev clinfo)
OCLOC_PKGS=(intel-ocloc)   # offline kernel compiler: ahead-of-time GPU kernels for SYCL builds
ONEAPI_PKGS=("intel-oneapi-compiler-dpcpp-cpp${ONEAPI_VER:+-$ONEAPI_VER}" "intel-oneapi-mkl-devel${ONEAPI_VER:+-$ONEAPI_VER}"
             "intel-oneapi-dnnl-devel${ONEDNN_VER:+-$ONEDNN_VER}" intel-oneapi-libdpstd-devel intel-oneapi-tbb-devel)
CUDA_PKGS=(nvidia-cuda-toolkit)

not_root() { [[ $EUID -ne 0 ]] || die "run as your normal user (no sudo); the script calls sudo itself"; }
pkg_ver() { dpkg-query -W -f='${Version}' "$1" 2>/dev/null || true; }
pkgs_missing() { local p; for p in "$@"; do dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q "install ok installed" || echo "$p"; done; }
apt_install() { not_root; sudo apt-get update && sudo apt-get install -y "$@"; }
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

# ------------------------------------------------- Intel ocloc (AOT kernels) --
dep_intel_ocloc_check()   { _pkgs_check "ocloc $(pkg_ver intel-ocloc)" "${OCLOC_PKGS[@]}"; }
dep_intel_ocloc_install() { apt_install "${OCLOC_PKGS[@]}"; }
dep_intel_ocloc_remove()  { apt_purge_installed "${OCLOC_PKGS[@]}"; }

# -------------------------------------------------------------- Intel oneAPI --
dep_oneapi_check() {
  local cc mkl dnn miss="" note=""
  cc="$(ik_oneapi_pick compiler "$ONEAPI_VER")"; mkl="$(ik_oneapi_pick mkl "$cc")"; dnn="$(ik_oneapi_pick dnnl "$ONEDNN_VER")"
  [[ -f "$IK_ONEAPI_DIR/setvars.sh" ]] || miss+=" setvars.sh"
  [[ -n "$cc" ]] || miss+=" compiler(icx/icpx)"
  [[ -n "$mkl" ]] || miss+=" MKL"
  [[ -n "$dnn" ]] || miss+=" oneDNN"
  [[ -z "$miss" ]] || { echo "missing:$miss"; return 1; }
  # usable, but installed by version: apt upgrades won't move the compiler
  if [[ -n "$(pkgs_missing "${ONEAPI_PKGS[@]}")" ]]; then note="; doesn't follow apt upgrades: Reinstall to fix"; fi
  echo "installed (oneAPI $cc, MKL $mkl, oneDNN $dnn$note)"
}
dep_oneapi_install() {
  not_root
  log "Adding Intel oneAPI apt repository"
  if [[ ! -f "$ONEAPI_KEY" ]]; then
    curl -fsSL https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
      | gpg --dearmor | sudo tee "$ONEAPI_KEY" >/dev/null
  fi
  echo "deb [signed-by=$ONEAPI_KEY] https://apt.repos.intel.com/oneapi all main" | sudo tee "$ONEAPI_LIST" >/dev/null
  # Only what llama.cpp's SYCL backend needs, not the ~20 GB full toolkit
  apt_install "${ONEAPI_PKGS[@]}"
  local old
  old="$(apt-mark showmanual 2>/dev/null | grep -E '^intel-oneapi-(compiler-dpcpp-cpp|mkl-devel|dnnl-devel)-[0-9]' | tr '\n' ' ' || true)"
  if [[ -z "$ONEAPI_VER$ONEDNN_VER" && -n "$old" ]]; then
    log "Packages from the earlier, version-pinned install stay. To free their space: sudo apt-mark auto $old&& sudo apt autoremove"
  fi
}
dep_oneapi_remove() {
  apt_purge_installed 'intel-oneapi-*'
  not_root; sudo rm -f "$ONEAPI_LIST" "$ONEAPI_KEY"; sudo apt-get update
}

# ------------------------------------------------------------ NVIDIA CUDA --
# On WSL the driver comes from Windows; only the toolkit (nvcc) is installed here. Only needed to
# build llama.cpp from source (INSTALL_METHOD=source); the prebuilt release bundles the runtime.
dep_cuda_toolkit_check() {
  command -v nvcc >/dev/null && { echo "installed ($(nvcc --version | grep -o 'release [0-9.]*'))"; return 0; }
  echo "missing: nvcc (CUDA toolkit)"; return 1
}
dep_cuda_toolkit_install() { apt_install "${CUDA_PKGS[@]}"; }
dep_cuda_toolkit_remove()  { apt_purge_installed "${CUDA_PKGS[@]}"; }

# ----------------------------------------------------------- NVIDIA driver --
# Check only: on WSL the driver is the Windows one (nvidia-smi in /usr/lib/wsl/lib); a Linux driver
# must never be installed inside WSL. Native Linux: Ubuntu's `ubuntu-drivers` picks the package.
_nvidia_smi() { command -v nvidia-smi 2>/dev/null || { [[ -x /usr/lib/wsl/lib/nvidia-smi ]] && echo /usr/lib/wsl/lib/nvidia-smi; }; }
dep_nvidia_driver_check() {
  local smi v; smi="$(_nvidia_smi)"
  [[ -n "$smi" ]] || { echo "missing: nvidia-smi (no NVIDIA driver visible)"; return 1; }
  v="$("$smi" 2>/dev/null | sed -n 's/.*Driver Version: *\([0-9.]*\).*CUDA Version: *\([0-9.]*\).*/driver \1, CUDA \2/p' | head -1)"
  [[ -n "$v" ]] || { echo "nvidia-smi found but no GPU answered"; return 1; }
  echo "installed ($v)"
}
dep_nvidia_driver_install() {
  if is_wsl; then
    warn "Under WSL the NVIDIA driver comes from Windows: install or update it there (nvidia.com/drivers),"
    warn "then run 'wsl --shutdown' from Windows. Never install a Linux NVIDIA driver inside WSL."
    return 1
  fi
  not_root; sudo apt-get update && sudo apt-get install -y ubuntu-drivers-common && sudo ubuntu-drivers install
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

# ---------------------------------------------------------- Vulkan runtime --
VULKAN_PKGS=(libvulkan1 mesa-vulkan-drivers vulkan-tools)
dep_vulkan_check()   { _pkgs_check "vulkan $(pkg_ver libvulkan1)" "${VULKAN_PKGS[@]}"; }
dep_vulkan_install() { apt_install "${VULKAN_PKGS[@]}"; }
dep_vulkan_remove()  { apt_purge_installed vulkan-tools; }

# --------------------------------------------------------------- AMD ROCm --
dep_rocm_check() {
  command -v hipcc >/dev/null && { echo "installed (hipcc $(hipcc --version 2>/dev/null | grep -o 'HIP version: [0-9.]*'))"; return 0; }
  echo "missing: hipcc (ROCm)"; return 1
}
dep_rocm_install() {
  warn "ROCm needs AMD's own installer (amdgpu-install); it is not automated yet."
  if is_wsl; then
    echo "WSL: install AMD Adrenalin for WSL on Windows, then AMD's ROCm-for-WSL packages in Ubuntu"
    echo "(RDNA3/RDNA4 only): https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/install-radeon.html"
  else
    echo "Linux: https://rocm.docs.amd.com/projects/install-on-linux/en/latest/ (amdgpu-install --usecase=rocm)."
    echo "Engines that ship a prebuilt ROCm build bundle its runtime; only source builds need this."
  fi
  return 1
}
dep_rocm_remove() { warn "Remove ROCm with: sudo amdgpu-install --uninstall"; }

# deps_main "$@"  — dispatcher for engines/*/helpers/deps.sh:
#   deps.sh check <id> | install <id> | remove <id>
deps_main() {
  local action="${1:-}" id="${2:-}" fn
  [[ -n "$action" && -n "$id" ]] || die "usage: deps.sh check|install|remove <dep-id>"
  fn="dep_${id//-/_}_${action}"
  declare -F "$fn" >/dev/null || die "unknown dependency or action: $id $action"
  "$fn"
}
