#!/usr/bin/env bash
# tools/update-catalogs.sh — refresh the model catalogs shipped with the repo (maintainers).
#
# Engines that only run particular checkpoints declare `[setup] models = "catalog"` in their
# engine.toml; their helper's `catalog` command prints the installed build's own model list
# (format: engines/README.md "Model catalog"). This writes it to engines/<id>/<catalog file> so
# the list ships alongside the build it came from. Run it with the build you release against
# installed (tools/release.py prepare reminds you); the CLI also refreshes a private copy after
# every engine install or update, so users always get the list of the build they run.
#
# Usage: tools/update-catalogs.sh [engine-id ...]     (default: every catalog engine)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
status=0
for toml in engines/*/engine.toml; do
  dir="$(dirname "$toml")"; id="$(basename "$dir")"
  [[ $# -gt 0 && ! " $* " =~ \ $id\  ]] && continue
  mode="$(sed -n '/^\[setup\]/,/^\[/{s/^models *= *"\([a-z]*\)".*/\1/p}' "$toml" | head -1)"
  [[ "$mode" == catalog ]] || continue
  file="$(sed -n '/^\[setup\]/,/^\[/{s/^catalog *= *"\([^"]*\)".*/\1/p}' "$toml" | head -1)"
  file="${file:-catalog.json}"
  tmp="$(mktemp)"
  if "$dir/$(sed -n 's/^helper *= *"\([^"]*\)".*/\1/p' "$toml")" catalog > "$tmp" && python3 -m json.tool "$tmp" >/dev/null; then
    mv "$tmp" "$dir/$file"
    n="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(len(d["models"]), d.get("engine_version",""))' "$dir/$file")"
    echo "$id: $file updated (${n% *} models, build ${n#* })"
  else
    rm -f "$tmp"
    echo "$id: catalog failed (is the engine installed? ./install.sh or the CLI's Engine settings)" >&2
    status=1
  fi
done
exit "$status"
