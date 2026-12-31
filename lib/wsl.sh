# shellcheck shell=bash
# lib/wsl.sh — is this WSL2, and where is Windows' PowerShell. Sourced by lib/common.sh. What engines need under WSL2 is in
# cli/localai_cli/helper.py and their helpers; the reasons are in docs/WSL2.md.

is_wsl() { grep -qi microsoft /proc/version 2>/dev/null; }

# Path of Windows' powershell.exe, or nothing. appendWindowsPath=false (wsl.conf) hides Windows tools from PATH.
ik_powershell() {
  command -v powershell.exe 2>/dev/null && return
  local p=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
  [[ -x "$p" ]] && echo "$p"
}
