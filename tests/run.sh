#!/usr/bin/env bash
# tests/run.sh — every check that needs no GPU and no installed engine; the same ones CI runs.
#   ./tests/run.sh [pytest arguments]        needs ./install.sh dev once (or PYTHON=<python with the packages>)
# Tests with real engines and models: tests/gpu/run.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-$PWD/.venv-dev/bin/python}"
"$PYTHON" -c 'import pytest, pyflakes, textual' 2>/dev/null || { echo "test packages missing: run ./install.sh dev" >&2; exit 1; }

mapfile -t scripts < <(git ls-files --cached --others --exclude-standard '*.sh')
for f in "${scripts[@]}"; do bash -n "$f"; done
if command -v shellcheck >/dev/null; then shellcheck -S warning -x "${scripts[@]}"; echo "shellcheck: ${#scripts[@]} scripts ok"
else echo "shellcheck: not installed, skipped (CI runs it)"; fi
# one command per line: a failure inside an && list would not stop the script
"$PYTHON" -m pyflakes cli/localai_cli tests tools
echo "pyflakes: ok"
exec "$PYTHON" -m pytest -q -p no:cacheprovider tests --ignore tests/gpu "$@"
