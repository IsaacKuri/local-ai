#!/usr/bin/env bash
# engines/llama-cpp/helpers/deps.sh — check|install|remove <dep-id> (ids: ../deps.toml).
# What only llama.cpp's builds need is here; what other engines need too is in lib/deps.sh.
#
# Packages are not pinned to a release: `apt upgrade` has to move everything a build needs together.
# Pinning only some of them (compiler-2026.2 next to an unversioned TBB) let apt bring a newer oneAPI
# runtime without its compiler, and builds stopped finding icx/icpx.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
source "$REPO_ROOT/lib/common.sh"
source "$REPO_ROOT/lib/deps.sh"
source "$SCRIPT_DIR/oneapi.sh"

ONEAPI_VER="${ONEAPI_VER:-}"   # e.g. 2026.2: pin compiler + MKL to one release (default: follow apt)
ONEDNN_VER="${ONEDNN_VER:-}"   # same for oneDNN, which has its own numbering
ONEAPI_LIST=/etc/apt/sources.list.d/oneAPI.list
ONEAPI_KEY=/usr/share/keyrings/oneapi-archive-keyring.gpg
OCLOC_PKGS=(intel-ocloc)   # offline kernel compiler: ahead-of-time GPU kernels for SYCL builds
ONEAPI_PKGS=("intel-oneapi-compiler-dpcpp-cpp${ONEAPI_VER:+-$ONEAPI_VER}" "intel-oneapi-mkl-devel${ONEAPI_VER:+-$ONEAPI_VER}"
             "intel-oneapi-dnnl-devel${ONEDNN_VER:+-$ONEDNN_VER}" intel-oneapi-libdpstd-devel intel-oneapi-tbb-devel)
CUDA_PKGS=(nvidia-cuda-toolkit)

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
# Only needed to build llama.cpp from source (INSTALL_METHOD=source); the prebuilt release bundles the runtime.
# Never on WSL: Ubuntu's package depends on libnvidia-compute, a Linux driver that replaces the one Windows
# provides [ref: nvidia-wsl-cuda]. NVIDIA's own cuda-toolkit package has no driver in it.
dep_cuda_toolkit_check() {
  command -v nvcc >/dev/null && { echo "installed ($(nvcc --version | grep -o 'release [0-9.]*'))"; return 0; }
  echo "missing: nvcc (CUDA toolkit)"; return 1
}
dep_cuda_toolkit_install() {
  if is_wsl; then
    warn "Not installed: under WSL Ubuntu's CUDA package would replace the Windows NVIDIA driver with a Linux one."
    warn "The normal llama.cpp install doesn't need it. To build from source, install NVIDIA's own 'cuda-toolkit':"
    warn "https://docs.nvidia.com/cuda/wsl-user-guide/"
    return 1
  fi
  apt_install "${CUDA_PKGS[@]}"
}
dep_cuda_toolkit_remove()  { apt_purge_installed "${CUDA_PKGS[@]}"; }

# ---------------------------------------------------------- Vulkan runtime --
VULKAN_PKGS=(libvulkan1 mesa-vulkan-drivers vulkan-tools)
dep_vulkan_check()   { _pkgs_check "vulkan $(pkg_ver libvulkan1)" "${VULKAN_PKGS[@]}"; }
dep_vulkan_install() { apt_install "${VULKAN_PKGS[@]}"; }
dep_vulkan_remove()  { apt_purge_installed vulkan-tools; }

# --------------------------------------------------------------- AMD ROCm --
ROCM_MIN=7.2.1    # older compilers fail on llama.cpp's flash attention for RDNA3 [ref: llama-cpp-34167]
ROCM_PKGS=(hipcc libamdhip64-dev libhipblas-dev librocblas-dev rocminfo)      # Ubuntu's; only what the build needs
dep_rocm_check() {
  # not `hipcc --version`: that waits for a card first
  local v old=""
  command -v hipconfig >/dev/null || { echo "missing: hipconfig (ROCm)"; return 1; }
  v="$(hipconfig --version 2>/dev/null | grep -o '^[0-9.]*' || true)"
  if dpkg --compare-versions "$v" lt "${ROCM_MIN%.*}"; then old="; new llama.cpp versions may need ROCm $ROCM_MIN or newer"; fi
  echo "installed (HIP $v$old)"
}
dep_rocm_install() {
  local v
  if ! is_wsl; then
    apt_update; v="$(apt-cache policy hipcc | sed -n 's/^ *Candidate: *//p')"
    if [[ "$v" == [0-9]* ]] && dpkg --compare-versions "$v" ge "$ROCM_MIN"; then apt_install "${ROCM_PKGS[@]}"; return; fi
  fi
  warn "This needs AMD's own installer (amdgpu-install); it is not automated yet."
  if is_wsl; then
    echo "WSL: install AMD Adrenalin for WSL on Windows, then AMD's ROCm-for-WSL packages in Ubuntu"
    echo "AMD's WSL installation guide: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html" # [ref: rocm-wsl-install]
  else
    echo "This Linux release has no ROCm $ROCM_MIN or newer in its packages (Ubuntu 26.10 does)."
    echo "AMD's guide: https://rocm.docs.amd.com/projects/install-on-linux/en/latest/ (amdgpu-install --usecase=rocm)" # [ref: rocm-install]
  fi
  return 1
}
dep_rocm_remove() {
  if [[ -e /opt/rocm ]]; then warn "Remove AMD's own ROCm with: sudo amdgpu-install --uninstall"; else apt_purge_installed "${ROCM_PKGS[@]}"; fi
}

deps_main "$@"
