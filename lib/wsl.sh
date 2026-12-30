# shellcheck shell=bash
# lib/wsl.sh — what is different under WSL2, for install.sh and the shell helpers. Sourced by lib/common.sh. The Python side
# has the same in cli/localai_cli/platforms/wsl.py and helper.py.
#
# Workarounds that several engines share live here; the values of one engine stay in its helper. Changes to an engine's
# source are patches, one file per problem (engines/README.md, Patches). Why each one exists: docs/WSL2.md.

is_wsl() { grep -qi microsoft /proc/version 2>/dev/null; }

# Path of Windows' powershell.exe, or nothing. appendWindowsPath=false (wsl.conf) hides Windows tools from PATH.
ik_powershell() {
  command -v powershell.exe 2>/dev/null && return
  local p=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
  [[ -x "$p" ]] && echo "$p"
}

# Load only Intel's current Level Zero driver. Ubuntu's package also installs the one for older cards, which crashes
# every Level Zero program under WSL2.
ik_intel_driver() { export ZE_ENABLE_ALT_DRIVERS="${ZE_ENABLE_ALT_DRIVERS:-libze_intel_gpu.so.1}"; }

# ik_intel_debug_key <key> <value>  set a debug key of Intel's driver; one that is already set stays, and an empty
# value sets nothing. Intel can change or drop these keys: test them again after a driver update.
ik_intel_debug_key() {
  [[ -n "$2" ]] || return 0
  export NEOReadDebugKeys=1
  [[ -n "${!1:-}" ]] || export "$1=$2"
}
