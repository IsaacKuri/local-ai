#!/usr/bin/env bash
# Test engine. The ref decides what an install does: v1, v2 (fine) · broken-build · hang-build ·
# broken-load (builds, stops while loading) · noise (builds, answers with unreadable text) ·
# forgets-patches (ignores IK_PATCHES) · snoop (tries to leave the sandbox and reports what it saw).
set -euo pipefail
DIR="${ENGINE_SRC:?}"
PORT="${PORT:-28742}"
case "${1:-}" in
  install)
    ref="$2"; mkdir -p "$DIR/bin"
    echo "building $ref in $DIR (seed ${ENGINE_SEED:-none})"
    echo half > "$DIR/bin/partial"
    case "$ref" in
      broken-build) echo "error: the compiler said no" >&2; exit 2 ;;
      hang-build) sleep 300 ;;
      snoop)
        touch "$HOME/escaped" 2>/dev/null || true
        touch "$OUTSIDE/escaped" 2>/dev/null && echo "SNOOP wrote outside" || echo "SNOOP outside is read-only"
        cat "$IK_CONFIG_DIR/provider-keys.json" 2>/dev/null && echo "SNOOP read keys" || echo "SNOOP keys hidden"
        echo "SNOOP token=${MY_API_TOKEN:-none}"
        [[ -S "/run/user/$(id -u)/bus" ]] && echo "SNOOP bus visible" || echo "SNOOP bus hidden" ;;
    esac
    [[ "$ref" == forgets-patches ]] || cut -f1 <<<"${IK_PATCHES:-}" > "$DIR/.ik-patches"
    echo "$ref" > "$DIR/version" ;;
  version) [[ -f "$DIR/version" ]] || exit 1; cat "$DIR/version" ;;
  activate) echo "$DIR" > "$IK_DATA_DIR/activated" ;;
  info) printf '%s\n' "PORT=$PORT" "HOST=127.0.0.1" "LOG_FILE=$LOG_DIR/server.log" ;;
  serve)
    case "$(cat "$DIR/version")" in
      broken-load) echo "error: cannot load kernels" >&2; exit 3 ;;
      noise) export FAKE_MODE=noise ;;
    esac
    exec python3 "$(dirname "$0")/server.py" "$PORT" ;;
  uninstall) rm -rf "$DIR" ;;
  *) exit 1 ;;
esac
