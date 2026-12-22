#!/usr/bin/env bash
# tools/deps-routine.sh — prepare dependency updates without touching this clone.
# Updates a temporary copy of the last commit, installs the new lock files into a fresh venv, runs
# ./tests/run.sh and saves the change as a patch for the owner to review. Commits and pushes nothing.
#   tools/deps-routine.sh [--days N]       N = minimum age of a release in days (default 7; 0 for security fixes)
# Last line: RESULT up-to-date | ready <patch> | tests-failed <patch>
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${IK_DEPS_OUT:-${XDG_DATA_HOME:-$HOME/.local/share}/ik-local-ai/dependency-updates}"
[[ -z "$(ss -ltnH | grep -E ':2874[0-9] ' || true)" ]] || { echo "test ports 28740-28749 are busy" >&2; exit 1; }
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT

git clone --quiet --no-hardlinks "$repo" "$work/repo"
cd "$work/repo"
py="python$(cat .python-version)"; command -v "$py" >/dev/null || py=python3
"$py" -m venv "$work/venv"
"$work/venv/bin/pip" install --quiet --upgrade pip
export PYTHON="$work/venv/bin/python"
echo "== before"; "$PYTHON" tools/deps.py check
echo "== update"; "$PYTHON" tools/deps.py update "$@"
if git diff --quiet; then echo "RESULT up-to-date"; exit 0; fi

mkdir -p "$out"
patch="$out/deps-$(date +%Y%m%d-%H%M%S).patch"
git diff > "$patch"
echo "== changed"; git diff --stat; git diff -U0 | grep -E '^[-+]([a-z0-9-]+==| +(- )?uses:| +rev:)' | sed 's/ \\$//' || true
echo "== tests"
"$work/venv/bin/pip" install --quiet --require-hashes --only-binary :all: -r tests/requirements.lock
if ./tests/run.sh -rs > "$work/tests.log" 2>&1; then
  tail -4 "$work/tests.log"; echo "RESULT ready $patch"
else
  tail -40 "$work/tests.log"; echo "RESULT tests-failed $patch"
fi
