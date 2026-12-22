#!/usr/bin/env bash
# engram-meta.sh MODEL_DIR ENGRAM_DIR — write MODEL_DIR/engram_meta.safetensors, the hash constants xe-serve needs to
# look up the Engram table (docs/DEEPSEEK-V41-FLASH-CHECKPOINT-SCHEMA.md in xe-serve). Runs once per model, in a
# temporary Python environment (about 40 MB, downloaded).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
python3 -m venv "$tmp/venv"
"$tmp/venv/bin/pip" install --quiet --disable-pip-version-check --only-binary :all: "numpy>=2,<3" "tokenizers>=0.21,<1"
"$tmp/venv/bin/python" "$here/engram_meta.py" "$1" "$2"
