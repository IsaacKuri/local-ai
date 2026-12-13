#!/usr/bin/env bash
# engines/strata/helpers/engine.sh — SCAFFOLD for the Strata engine module.
# Implements the read-only part of the contract (info, version) so the CLI can
# list it; install/serve exit with code 3 ("not implemented") until it is
# integrated. See engines/README.md for what a full module implements.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$MODULE_DIR/../.." && pwd)"
source "$REPO_ROOT/lib/common.sh"
SESSION="${SESSION:-ik-strata}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18752}"
STRATA_DIR="${STRATA_DIR:-$(ik_engine_src strata "$IK_DATA_DIR/engines/strata/src")}"
LOG_DIR="${LOG_DIR:-$MODULE_DIR/logs}"

not_yet() { warn "Strata is a scaffold module: '$1' is not implemented yet."; exit 3; }

case "${1:-}" in
  info)    printf '%s\n' "PORT=$PORT" "HOST=$HOST" "SESSION=$SESSION" "ENGINE_DIR=$STRATA_DIR" "BIN=" \
                    "MODEL_DIRS=" "LOG_FILE=$LOG_DIR/server.log" "MODEL=" ;;
  version) echo "not installed" >&2; exit 1 ;;
  status)  log "Strata: scaffold module, nothing installed" ;;
  stop)    log "Strata: nothing to stop" ;;
  install|serve|start|check|download|uninstall) not_yet "$1" ;;
  *) sed -n '2,5p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
