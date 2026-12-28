#!/usr/bin/env bash
# engines/vllm/helpers/deps.sh — check|install|remove <dep-id> (ids: ../deps.toml).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
source "$REPO_ROOT/lib/common.sh"
source "$REPO_ROOT/lib/deps.sh"

# git applies the patches; g++ compiles small helpers while a model starts
VENV_PKGS=(python3-venv git curl g++)
dep_python_venv_check()   { _pkgs_check "python3-venv $(pkg_ver python3-venv)" "${VENV_PKGS[@]}"; }
dep_python_venv_install() { apt_install "${VENV_PKGS[@]}"; }
dep_python_venv_remove()  { log "Python and the build tools are left installed (other software may need them)."; }

deps_main "$@"
