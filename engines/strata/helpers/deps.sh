#!/usr/bin/env bash
# engines/strata/helpers/deps.sh — no dependencies declared yet (scaffold).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
source "$REPO_ROOT/lib/common.sh"
source "$REPO_ROOT/lib/deps.sh"
deps_main "$@"
