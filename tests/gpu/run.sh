#!/usr/bin/env bash
# tests/gpu/run.sh — UI walk-throughs with your real engines, models and GPU (made for the Arc Pro B60
# presets). Uses a copy of your config, its own data folder and test ports; loads one model at a time.
#   ./tests/gpu/run.sh [ui|setup]      default: both. `setup` searches Hugging Face (needs the network).
#   ./tests/gpu/run.sh convert         xe-serve's EXL3 converter; needs its tools, which the first conversion installs
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[[ -z "$(ss -ltnH | grep -E ':2874[0-9] ')" ]] || { echo "test ports 28740-28749 are busy" >&2; exit 1; }
if [[ ${1:-} == convert ]]; then
  py="${XDG_DATA_HOME:-$HOME/.local/share}/ik-local-ai/engines/xe-serve/convert/venv/bin/python"
  [[ -x "$py" ]] || { echo "the conversion tools aren't installed" >&2; exit 1; }
  ZE_ENABLE_ALT_DRIVERS="${ZE_ENABLE_ALT_DRIVERS:-libze_intel_gpu.so.1}" PYTHONWARNINGS=ignore exec "$py" tests/gpu/convert.py
fi
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
export IK_PROVIDER_PORT=28741 PORT=28742 IK_CONFIG_DIR="$work/config" PYTHONPATH="$PWD/cli"
for t in ${1:-ui setup}; do
  rm -rf "$work/config"
  cp -R "${XDG_CONFIG_HOME:-$HOME/.config}/ik-local-ai" "$work/config"
  rm -f "$work/config/provider-keys.json"
  # local access only, and the default safeguards: your own limits may refuse the models loaded here
  python3 - "$work/config/settings.json" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
s = json.loads(p.read_text()) if p.exists() else {}
p.write_text(json.dumps({**s, "lan_enabled": False, "require_key_local": False, "guards": {}}))
PY
  if [[ $t == setup ]]; then          # starts without your own models and presets
    rm -rf "$work/config/models" "$work/config/profiles"
    mkdir -p "$work/data"
    # the installed builds are reached through their real folders
    data="${XDG_DATA_HOME:-$HOME/.local/share}/ik-local-ai/engines"
    if [[ -d "$data" ]]; then
      mkdir -p "$work/data/engines"
      for e in "$data"/*/; do
        mkdir -p "$work/data/engines/$(basename "$e")"
        [[ -e "$e/current" ]] && ln -s "$(readlink -f "$e/current")" "$work/data/engines/$(basename "$e")/current"
      done
    fi
    export IK_DATA_DIR="$work/data"
  fi
  echo "== $t"; cli/.venv/bin/python "tests/gpu/$t.py"
done
