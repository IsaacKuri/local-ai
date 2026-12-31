#!/usr/bin/env bash
# engines/strata/helpers/deps.sh — check|install|remove <dep-id> (ids: ../deps.toml)
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "$REPO_ROOT/lib/common.sh"
source "$REPO_ROOT/lib/deps.sh"

# Shows Strata the card under WSL (engine.py, describe_card)
dep_bubblewrap_check()   { _pkgs_check "bubblewrap $(pkg_ver bubblewrap)" bubblewrap; }
dep_bubblewrap_install() { apt_install bubblewrap; }
dep_bubblewrap_remove()  { log "bubblewrap is left installed: engine builds are sandboxed with it."; }

deps_main "$@"
