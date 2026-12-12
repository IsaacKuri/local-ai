#!/usr/bin/env bash
# cli/local-ai-cli.sh — launch the local-ai terminal UI.
# Install its Python environment first:  ../install-deps.sh cli
set -euo pipefail
CLI_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
PY="$CLI_DIR/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "The CLI environment is not installed. Run: $(dirname "$CLI_DIR")/install-deps.sh cli" >&2
  exit 1
fi
cd "$CLI_DIR"
exec "$PY" -m localai_cli "$@"
