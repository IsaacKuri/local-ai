#!/usr/bin/env bash
# engines/llama-cpp/helpers/deps.sh — check|install|remove <dep-id> (ids: ../deps.toml)
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "$REPO_ROOT/lib/common.sh"
source "$REPO_ROOT/lib/deps.sh"
deps_main "$@"
