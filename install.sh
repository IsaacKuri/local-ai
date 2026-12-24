#!/usr/bin/env bash
# install.sh — interactive installer for ik-local-ai-cli (the core CLI only).
# Pure bash. Engines, their system dependencies and models are installed later
# from the CLI itself (Engine settings), per GPU.
#
# Usage:  ./install.sh [command] [-y]
#   (none)       walk through every step: GPUs, models folder, system packages,
#                Python environment, the `ik-local-ai-cli` command, git hooks
#   gpus         detect GPUs again and rewrite ~/.config/ik-local-ai/gpus.toml
#   status       show what is installed and configured
#   dev          for contributors: git hooks (gitleaks secret scan) and the test packages (.venv-dev; ./tests/run.sh)
#   service      [install|remove|status] background model provider (systemd user
#                service running `ik-local-ai-cli --headless`), optional
#   versions     list releases of the CLI (channel: stable, rc or beta)
#   update [V]   switch to the newest release in the channel, or to version V
#   rollback [V] go back to the previous version, or to version V
#   uninstall    remove the CLI environment, the command link and the PATH line
#                (config and engines stay; add --purge to delete the config too)
#   -y, --yes    accept every default (non-interactive)
#
# Run as your normal user, NOT with sudo: it calls sudo itself, only for apt.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
source "$REPO_ROOT/lib/common.sh"
source "$REPO_ROOT/lib/tui.sh"
source "$REPO_ROOT/lib/gpu.sh"

CLI_DIR="$REPO_ROOT/cli"
CLI_VENV="$CLI_DIR/.venv"
CMD_NAME="ik-local-ai-cli"
CMD_LINK="$HOME/.local/bin/$CMD_NAME"
OLD_LINK="$HOME/.local/bin/local-ai"
DEV_VENV="$REPO_ROOT/.venv-dev"
CORE_PKGS=(python3 python3-venv git curl tmux iproute2 ca-certificates)
RC_BEGIN="# >>> ik-local-ai-cli >>>"
RC_END="# <<< ik-local-ai-cli <<<"
SERVICE_NAME="ik-local-ai"
SERVICE_FILE="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$SERVICE_NAME.service"

platform() { if is_wsl; then echo wsl; else echo linux; fi; }

# ------------------------------------------------------------------ steps --
step_preflight() {
  step "1/8  System"
  not_root
  local distro; distro="$(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME")"
  log "Platform: $(platform) · ${distro:-unknown distro} · $(uname -m)"
  command -v apt-get >/dev/null || die "only apt-based distributions (Ubuntu/Debian) are supported for now"
  [[ "$(uname -m)" == x86_64 ]] || warn "engines are only tested on x86_64"
  if is_wsl; then
    local mem; mem="$(awk '/MemTotal/ {printf "%.0f", $2/1048576}' /proc/meminfo)"
    log "RAM visible to WSL: ${mem} GiB (see wsl-settings.MD to raise it)"
  fi
}

step_gpus() {
  step "2/8  GPUs"
  local -a det=() labels=() defaults=()
  local line v d n s i
  log "Detecting GPUs…"
  mapfile -t det < <(gpu_detect)
  if (( ${#det[@]} == 0 )); then
    warn "No Intel/NVIDIA/AMD GPU detected."
    ask_yes "Add a GPU by hand?" n || { warn "No GPU registered; engines will refuse to start until you run './install.sh gpus'."; return 0; }
    _gpu_manual; return 0
  fi
  for line in "${det[@]}"; do
    IFS=$'\t' read -r v d n s <<<"$line"
    gpu_resolve "$v" "$d" "$n"
    labels+=("$n  [$v:$d]  → $G_VENDOR $G_ARCH ($G_KIND)$([[ $G_KNOWN == 1 ]] || echo ', arch guessed')")
    [[ "$G_KIND" == integrated ]] && defaults+=(0) || defaults+=(1)
  done
  menu_multi "Which GPUs should ik-local-ai-cli use?" "${defaults[*]}" "${labels[@]}"
  (( ${#MENU_RESULTS[@]} )) || die "select at least one GPU (Space toggles)"
  REG_ID=(); REG_VENDOR=(); REG_PCI=(); REG_NAME=(); REG_ARCH=(); REG_FAMILY=(); REG_KIND=(); REG_VRAM=(); REG_PROFILE=(); REG_DETECTED=()
  local k=0
  for i in "${MENU_RESULTS[@]}"; do
    IFS=$'\t' read -r v d n s <<<"${det[i]}"
    gpu_resolve "$v" "$d" "$n"
    _confirm_arch "$n" "$G_VENDOR" "$G_ARCH" "$G_KNOWN"
    if [[ "$G_ARCH" != "$PICKED_ARCH" ]]; then
      G_ARCH="$PICKED_ARCH"
      G_FAMILY="$(awk -F'\t' -v ve="$G_VENDOR" -v a="$G_ARCH" '!/^#/ && $1==ve && $2==a {print $3; exit}' "$GPU_DB_DIR/archs.tsv")"
    fi
    REG_ID+=("gpu$k"); REG_VENDOR+=("$G_VENDOR"); REG_PCI+=("$v:$d"); REG_NAME+=("$G_LABEL")
    REG_ARCH+=("$G_ARCH"); REG_FAMILY+=("${G_FAMILY:-unknown}"); REG_KIND+=("$G_KIND"); REG_VRAM+=("${G_VRAM:-0}")
    REG_PROFILE+=("$G_PROFILE"); REG_DETECTED+=(true)
    k=$((k + 1))
  done
  local sel=0
  if (( ${#REG_ID[@]} > 1 )); then
    local -a names=(); for i in "${!REG_ID[@]}"; do names+=("${REG_NAME[i]} (${REG_ARCH[i]})"); done
    menu_select "Which GPU should engines run on by default?" 0 "${names[@]}"; sel="$MENU_RESULT"
  fi
  gpu_write_registry "${REG_ID[sel]}"
  log "Saved $IK_GPUS_FILE (default: ${REG_NAME[sel]}, ${REG_VENDOR[sel]}/${REG_ARCH[sel]})"
}

# _confirm_arch <name> <vendor> <guessed-arch> <known 0/1>  -> PICKED_ARCH
_confirm_arch() {
  local name="$1" vendor="$2" guess="$3" known="$4" i cur=0
  local -a archs=() items=()
  mapfile -t archs < <(gpu_archs "$vendor" | cut -f1)
  PICKED_ARCH="$guess"
  [[ "$known" == 1 ]] && return 0          # exact PCI id match: no question
  for i in "${!archs[@]}"; do
    items+=("$(gpu_archs "$vendor" | sed -n "$((i + 1))p" | tr '\t' ' ')")
    [[ "${archs[i]}" == "$guess" ]] && cur=$i
  done
  items+=("unknown / other"); archs+=("unknown")
  [[ "$guess" == unknown ]] && cur=$(( ${#archs[@]} - 1 ))
  menu_select "Architecture of '$name' (not in gpu-db/known-gpus.tsv; check the model name)" "$cur" "${items[@]}"
  PICKED_ARCH="${archs[MENU_RESULT]}"
}

_gpu_manual() {
  local -a vendors=(intel nvidia amd)
  menu_select "GPU vendor" 0 "Intel" "NVIDIA" "AMD"
  local vendor="${vendors[MENU_RESULT]}"
  ask_text "GPU name" "My $vendor GPU"; local name="$MENU_TEXT"
  _confirm_arch "$name" "$vendor" unknown 0
  ask_text "VRAM in GiB" "16"; local vram="$MENU_TEXT"
  REG_ID=(gpu0); REG_VENDOR=("$vendor"); REG_PCI=(""); REG_NAME=("$name"); REG_ARCH=("$PICKED_ARCH")
  REG_FAMILY=("$(awk -F'\t' -v ve="$vendor" -v a="$PICKED_ARCH" '!/^#/ && $1==ve && $2==a {print $3; exit}' "$GPU_DB_DIR/archs.tsv")")
  REG_KIND=(discrete); REG_VRAM=("$vram"); REG_PROFILE=(""); REG_DETECTED=(false)
  gpu_write_registry gpu0
  log "Saved $IK_GPUS_FILE"
}

step_models_dir() {
  step "3/8  Models folder"
  echo "Model weights are large (25-40 GB each). Keep them on the Linux filesystem:"
  echo "a Windows drive (/mnt/c) loads many times slower through WSL's 9P bridge."
  ask_text "Folder for models" "$(ik_conf models_dir "$HOME/models")"
  MODELS_DIR_SEL="${MENU_TEXT/#\~/$HOME}"
  case "$MODELS_DIR_SEL" in /mnt/[a-z]|/mnt/[a-z]/*) warn "$MODELS_DIR_SEL is a Windows drive: expect slow model loading" ;; esac
  mkdir -p "$MODELS_DIR_SEL"
  log "Models folder: $MODELS_DIR_SEL ($(df -h --output=avail "$MODELS_DIR_SEL" | tail -1 | tr -d ' ') free)"
}

step_migrate() {
  # Adopt engine builds from an older layout (engine.toml [source] legacy_src), so nothing is rebuilt.
  ENGINE_SRC_LINES=()
  local id path old toml
  for toml in "$REPO_ROOT"/engines/*/engine.toml; do
    id="$(basename "$(dirname "$toml")")"
    old="$(ik_conf src "" "engines.$id")"
    [[ -n "$old" ]] && { ENGINE_SRC_LINES+=("$id=$old"); continue; }
    path="$(sed -nE 's/^legacy_src *= *"([^"]*)".*/\1/p' "$toml" | head -1)"
    path="${path/#\~/$HOME}"
    if [[ -n "$path" && -d "$path/.git" ]]; then
      if ask_yes "Found an existing $id build in $path. Use it (no rebuild)?" y; then
        ENGINE_SRC_LINES+=("$id=$path")
      fi
    fi
  done
  local old_settings="${XDG_CONFIG_HOME:-$HOME/.config}/local-ai/settings.json"
  if [[ -f "$old_settings" && ! -f "$IK_CONFIG_DIR/settings.json" ]]; then
    mkdir -p "$IK_CONFIG_DIR"; cp "$old_settings" "$IK_CONFIG_DIR/settings.json"
    log "Moved UI settings from $old_settings"
  fi
}

write_config() {
  local tmp line
  mkdir -p "$IK_CONFIG_DIR"
  if [[ -s "$IK_CONFIG_FILE" ]]; then          # yours: only what was answered differently changes
    [[ "$(ik_conf models_dir)" == "$MODELS_DIR_SEL" ]] || ik_conf_set models_dir "$(_toml_str "$MODELS_DIR_SEL")"
    for line in "${ENGINE_SRC_LINES[@]}"; do
      [[ "$(ik_conf src "" "engines.${line%%=*}")" == "${line#*=}" ]] \
        || ik_conf_set src "$(_toml_str "${line#*=}")" "engines.${line%%=*}"
    done
    log "Checked $IK_CONFIG_FILE"
    return 0
  fi
  tmp="$(mktemp "$IK_CONFIG_DIR/.config.XXXXXX")"
  {
    echo "# ~/.config/ik-local-ai/config.toml — written by install.sh (safe to edit)."
    echo "models_dir = $(_toml_str "$MODELS_DIR_SEL")"
    echo
    echo "# Model provider: one OpenAI-compatible endpoint (http://127.0.0.1:<port>/v1) that"
    echo "# lists every ready preset as a model and loads the requested one. 0 = off."
    echo "[provider]"
    echo "port = 18740"
    echo
    echo "# Where each engine's source + build lives. Default when absent:"
    echo "# ~/.local/share/ik-local-ai/engines/<engine>/src"
    for line in "${ENGINE_SRC_LINES[@]}"; do
      echo "[engines.${line%%=*}]"
      echo "src = $(_toml_str "${line#*=}")"
    done
  } >"$tmp"
  mv -f "$tmp" "$IK_CONFIG_FILE"
  log "Saved $IK_CONFIG_FILE"
}

step_packages() {
  step "4/8  System packages"
  local -a miss; mapfile -t miss < <(pkgs_missing "${CORE_PKGS[@]}")
  if (( ${#miss[@]} )); then
    echo "Needed by the CLI: ${miss[*]}"
    ask_yes "Install them now with sudo apt?" y || die "required packages missing: ${miss[*]}"
    apt_update
    sudo apt-get install -y "${miss[@]}" || die "apt could not install: ${miss[*]}"
  else
    log "All present: ${CORE_PKGS[*]}"
  fi
  local py; py="$(_python)"
  log "Python: $("$py" -V 2>&1 | cut -d' ' -f2) ($py); the project uses $(cat "$REPO_ROOT/.python-version")"
  echo "GPU runtimes, compilers and build tools are installed per engine from the CLI."
}

# The Python of .python-version when it is installed, else the system's (>= 3.11, for tomllib).
# Each one is run first: a pyenv shim exists even when that version isn't installed.
_python() {
  local c
  for c in "python$(cat "$REPO_ROOT/.python-version")" /usr/bin/python3 python3; do
    if "$c" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then command -v "$c"; return; fi
  done
  die "Python >= 3.11 required; found $(python3 -V 2>&1)"
}

# _venv DIR LOCKFILE: exactly the locked packages, checked by sha256, wheels only (no setup code runs).
_venv() {
  local py want have clear=(); py="$(_python)"
  want="$("$py" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
  have="$("$1/bin/python" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true)"
  [[ -d "$1" && "$have" != "$want" ]] && clear=(--clear)       # built by another Python: its packages don't fit
  log "Creating $1 (Python $want)"
  "$py" -m venv "${clear[@]}" "$1"
  "$1/bin/python" -m pip install --quiet --upgrade pip
  log "Installing $(grep -c '==' "$2") packages from ${2#"$REPO_ROOT/"}"
  "$1/bin/python" -m pip install --quiet --require-hashes --only-binary :all: -r "$2"
}

step_venv() {
  step "5/8  Python environment"
  _venv "$CLI_VENV" "$CLI_DIR/requirements.lock"
  "$CLI_VENV/bin/python" -c 'import textual, textual_plotext' || die "Python packages failed to import"
}

_rc_file() { case "$(basename "${SHELL:-bash}")" in zsh) echo "$HOME/.zshrc" ;; *) echo "$HOME/.bashrc" ;; esac; }

step_command() {
  step "6/8  The $CMD_NAME command"
  chmod +x "$CLI_DIR/$CMD_NAME"
  mkdir -p "$(dirname "$CMD_LINK")"
  ln -sfn "$CLI_DIR/$CMD_NAME" "$CMD_LINK"
  log "Linked $CMD_LINK -> $CLI_DIR/$CMD_NAME"
  if [[ -L "$OLD_LINK" && "$(readlink -f "$OLD_LINK")" == "$REPO_ROOT"/* ]]; then
    rm -f "$OLD_LINK"; log "Removed the old 'local-ai' link"
  fi
  local rc; rc="$(_rc_file)"
  case ":$PATH:" in
    *":$HOME/.local/bin:"*) log "$HOME/.local/bin is already in PATH" ;;
    *)
      if grep -qF "$RC_BEGIN" "$rc" 2>/dev/null; then
        log "PATH line already in $rc (open a new shell)"
      elif ask_yes "$HOME/.local/bin is not in PATH. Add it to $rc?" y; then
        printf '\n%s\nexport PATH="$HOME/.local/bin:$PATH"\n%s\n' "$RC_BEGIN" "$RC_END" >>"$rc"
        log "Added to $rc: open a new shell (or: source $rc)"
      else
        warn "Run it as $CMD_LINK, or add ~/.local/bin to PATH yourself"
      fi ;;
  esac
}

cmd_dev() {
  not_root
  command -v git >/dev/null || die "git missing"
  git -C "$REPO_ROOT" rev-parse --git-dir >/dev/null 2>&1 || die "$REPO_ROOT is not a git clone"
  _venv "$DEV_VENV" "$REPO_ROOT/tests/requirements.lock"
  (cd "$REPO_ROOT" && "$DEV_VENV/bin/pre-commit" install)
  log "Preparing hook environments (first run downloads and builds gitleaks)"
  (cd "$REPO_ROOT" && "$DEV_VENV/bin/pre-commit" install-hooks)
  (cd "$REPO_ROOT" && "$DEV_VENV/bin/pre-commit" run gitleaks --all-files) \
    || warn "gitleaks reported findings: fix them before committing"
  log "Every 'git commit' now runs gitleaks on the staged changes."
}

step_dev() {
  step "7/8  Git hooks (contributors)"
  if ! git -C "$REPO_ROOT" rev-parse --git-dir >/dev/null 2>&1; then log "Not a git clone: skipped"; return; fi
  if hook_installed; then log "Secret-scanning hook already installed"; return; fi
  if ask_yes "Install the gitleaks pre-commit hook (needed if you commit to this repo)?" y; then cmd_dev; fi
}

step_service() {
  step "8/8  Background model provider (optional)"
  if ! _systemd_user_ok; then log "systemd user services not available here: skipped (see wsl-settings.MD)"; return; fi
  if service_installed; then log "Service already installed: $(systemctl --user is-active "$SERVICE_NAME" 2>/dev/null)"; return; fi
  echo "  The provider runs while the UI is open. As a service it also runs in the"
  echo "  background (from WSL start), so agents can load models without the UI."
  if ask_yes "Install it as a systemd user service?" n; then cmd_service install; fi
}

_systemd_user_ok() { command -v systemctl >/dev/null && systemctl --user show-environment >/dev/null 2>&1; }
service_installed() { [[ -f "$SERVICE_FILE" ]]; }

cmd_service() {
  not_root
  case "${1:-install}" in
    install)
      _systemd_user_ok || die "systemctl --user does not work here (WSL: enable systemd in /etc/wsl.conf)"
      [[ -x "$CMD_LINK" ]] || die "$CMD_LINK missing: run ./install.sh first"
      mkdir -p "$(dirname "$SERVICE_FILE")"
      cat >"$SERVICE_FILE" <<EOF
# Written by local-ai/install.sh — ./install.sh service remove
[Unit]
Description=ik-local-ai model provider (loads local models on request)
After=network.target

[Service]
Type=simple
ExecStart=$CMD_LINK --headless --quiet
Environment=PYTHONUNBUFFERED=1
Restart=on-failure
RestartSec=10
KillMode=mixed
TimeoutStopSec=45
# systemd's default soft limit (1024) makes Level Zero allocations fail under WSL
LimitNOFILE=10240

[Install]
WantedBy=default.target
EOF
      systemctl --user daemon-reload
      systemctl --user enable --now "$SERVICE_NAME"
      log "Installed $SERVICE_FILE (logs: journalctl --user -u $SERVICE_NAME -f)"
      if [[ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null)" != yes ]]; then
        log "Enabling lingering so it starts with WSL, before you log in"
        loginctl enable-linger "$USER" 2>/dev/null || sudo loginctl enable-linger "$USER" \
          || warn "could not enable lingering: the service starts when you open a shell"
      fi
      sleep 2; systemctl --user --no-pager --lines=5 status "$SERVICE_NAME" || true ;;
    remove)
      if service_installed; then
        systemctl --user disable --now "$SERVICE_NAME" 2>/dev/null || true
        rm -f "$SERVICE_FILE"; systemctl --user daemon-reload
        log "Removed $SERVICE_FILE"
      else log "Service not installed"; fi ;;
    status)
      if service_installed; then systemctl --user --no-pager --lines=10 status "$SERVICE_NAME" || true
      else log "Service not installed (./install.sh service install)"; fi ;;
    *) die "usage: ./install.sh service [install|remove|status]" ;;
  esac
}

hook_installed() {
  local hook; hook="$(git -C "$REPO_ROOT" rev-parse --git-path hooks/pre-commit 2>/dev/null || true)"
  [[ -n "$hook" && "$hook" != /* ]] && hook="$REPO_ROOT/$hook"
  [[ -n "$hook" && -f "$hook" ]] && grep -q pre-commit "$hook"
}

# --------------------------------------------------------------- commands --
cmd_install() {
  printf '\033[1mik-local-ai-cli installer\033[0m  — core CLI only; engines are installed from the CLI.\n'
  step_preflight
  step_gpus
  step_models_dir
  step_migrate
  write_config
  step_packages
  step_venv
  step_command
  step_dev
  step_service
  step "Done"
  echo "Start it with:   $CMD_NAME            (terminal UI)"
  echo "Headless:        $CMD_NAME --headless --preset <id>     ($CMD_NAME --list presets)"
  echo "Model provider:  http://127.0.0.1:$(ik_conf port 18740 provider)/v1   (while the UI / headless / service runs)"
  echo "Next: open Engine settings in the UI to install an engine's dependencies, the engine and a model."
}

cmd_gpus() { not_root; step_gpus; }

cmd_status() {
  local ver; ver="$(sed -n 's/^__version__ = "\([^"]*\)".*/\1/p' "$CLI_DIR/localai_cli/__init__.py")"
  log "CLI         ik-local-ai-cli $ver ($(git -C "$REPO_ROOT" describe --tags --always 2>/dev/null || echo 'not a git clone')) · ./install.sh versions"
  log "Config      $IK_CONFIG_FILE $([[ -f "$IK_CONFIG_FILE" ]] || echo '(missing: run ./install.sh)')"
  [[ -f "$IK_CONFIG_FILE" ]] && sed 's/^/    /' "$IK_CONFIG_FILE" | grep -v '^    #'
  log "GPUs        $IK_GPUS_FILE"
  if [[ -f "$IK_GPUS_FILE" ]]; then
    awk '/^selected/ {print "    " $0} /^(id|name|arch|vendor)[ ]/ {printf "    %s", $0; if ($1=="arch") print ""; else printf "  "}' "$IK_GPUS_FILE"
  else echo "    not configured (./install.sh gpus)"; fi
  log "Packages"
  local p; for p in "${CORE_PKGS[@]}"; do printf '    %-22s %s\n' "$p" "$(dpkg-query -W -f='${Version}' "$p" 2>/dev/null || echo missing)"; done
  log "Python env  $CLI_VENV"
  if [[ -x "$CLI_VENV/bin/python" ]]; then
    "$CLI_VENV/bin/python" -c 'import importlib.metadata as m
for p in ("textual", "textual-plotext"):
    try: print(f"    {p:<22} {m.version(p)}")
    except m.PackageNotFoundError: print(f"    {p:<22} missing")'
  else echo "    not installed"; fi
  log "Command     $CMD_LINK $([[ -L "$CMD_LINK" ]] && echo "-> $(readlink "$CMD_LINK")" || echo '(not linked)')"
  command -v "$CMD_NAME" >/dev/null && echo "    on PATH: $(command -v "$CMD_NAME")" || echo "    not on PATH in this shell"
  log "Git hooks   $(hook_installed && echo installed || echo 'not installed (./install.sh dev)')"
  log "Provider    http://127.0.0.1:$(ik_conf port 18740 provider)/v1 · service $(service_installed && systemctl --user is-active "$SERVICE_NAME" 2>/dev/null || echo 'not installed (./install.sh service)')"
}

cmd_uninstall() {
  local purge=0 a rc; for a in "$@"; do [[ "$a" == --purge ]] && purge=1; done
  echo "Removes: $CLI_VENV, $CMD_LINK, the PATH block in $(_rc_file), the provider service$( ((purge)) && echo ", $IK_CONFIG_DIR")"
  echo "Keeps: engines (remove them from the CLI first), models, system packages."
  confirm "Continue?" || die "aborted"
  service_installed && cmd_service remove
  [[ -d "$CLI_VENV" ]] && rm -rf -- "$CLI_VENV" && log "Removed $CLI_VENV"
  [[ -L "$CMD_LINK" ]] && rm -f "$CMD_LINK" && log "Removed $CMD_LINK"
  rc="$(_rc_file)"
  if grep -qF "$RC_BEGIN" "$rc" 2>/dev/null; then
    sed -i --follow-symlinks "/$RC_BEGIN/,/$RC_END/d" "$rc" && log "Removed the PATH block from $rc"
  fi
  if (( purge )) && [[ -d "$IK_CONFIG_DIR" ]]; then safe_rm "$IK_CONFIG_DIR"; fi
}

_args=(); for a in "$@"; do case "$a" in -y|--yes) YES=1 ;; *) _args+=("$a") ;; esac; done
set -- "${_args[@]+"${_args[@]}"}"
case "${1:-}" in
  "")        cmd_install ;;
  gpus)      cmd_gpus ;;
  status)    cmd_status ;;
  dev)       cmd_dev ;;
  service)   shift; cmd_service "$@" ;;
  uninstall) shift; cmd_uninstall "$@" ;;
  versions)  shift; exec "$CLI_DIR/$CMD_NAME" --versions "$@" ;;
  update)    shift; v=(); [[ "${1:-}" == [0-9]* ]] && { v=("$1"); shift; }
             exec "$CLI_DIR/$CMD_NAME" --update "${v[@]}" ${YES:+--yes} "$@" ;;
  rollback)  shift; v=(); [[ "${1:-}" == [0-9]* ]] && { v=("$1"); shift; }
             exec "$CLI_DIR/$CMD_NAME" --rollback "${v[@]}" ${YES:+--yes} "$@" ;;
  -h|--help|help) sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
