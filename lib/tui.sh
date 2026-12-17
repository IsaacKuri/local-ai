# shellcheck shell=bash
# shellcheck disable=SC2034  # MENU_* globals are the results, read by install.sh
# lib/tui.sh — pure-bash interactive menus for install.sh (no whiptail/dialog).
# Sourced. Arrow keys move, Enter confirms, Space toggles (multi-select).
# Results are returned in globals (MENU_RESULT / MENU_RESULTS) so menus can be
# used without subshells (a subshell would lose the terminal state).
# Without a terminal (CI, `--yes`) the default answer is taken.

_tui_tty() { [[ -t 0 && -t 1 && "${YES:-0}" != 1 ]]; }

_tui_key() {  # read one key -> up|down|enter|space|q|other
  local k rest
  IFS= read -rsn1 k </dev/tty || { echo enter; return; }
  case "$k" in
    $'\e') IFS= read -rsn2 -t 0.05 rest </dev/tty || true
           case "$rest" in '[A'|'OA') echo up ;; '[B'|'OB') echo down ;; *) echo esc ;; esac ;;
    '') echo enter ;;
    ' ') echo space ;;
    k|K) echo up ;; j|J) echo down ;;
    q|Q) echo q ;;
    *) echo other ;;
  esac
}

# menu_select "Question" <default-index> item...   -> MENU_RESULT (index)
menu_select() {
  local title="$1" cur="$2"; shift 2
  local -a items=("$@"); local n=${#items[@]} i key
  MENU_RESULT="$cur"
  if ! _tui_tty; then printf '%s -> %s\n' "$title" "${items[$cur]}"; return 0; fi
  printf '\n\033[1m%s\033[0m  \033[2m(↑/↓ move · Enter select)\033[0m\n' "$title"
  tput civis 2>/dev/null || true
  while :; do
    for ((i = 0; i < n; i++)); do
      if (( i == cur )); then printf '\033[2K  \033[1;36m❯ %s\033[0m\n' "${items[i]}"
      else printf '\033[2K    %s\n' "${items[i]}"; fi
    done
    key="$(_tui_key)"
    case "$key" in
      up) cur=$(( (cur - 1 + n) % n )) ;;
      down) cur=$(( (cur + 1) % n )) ;;
      enter) break ;;
      q|esc) tput cnorm 2>/dev/null || true; echo; die "cancelled" ;;
    esac
    printf '\033[%dA' "$n"
  done
  tput cnorm 2>/dev/null || true
  MENU_RESULT="$cur"
}

# menu_multi "Question" "<default 0/1 per item, space separated>" item...
#   -> MENU_RESULTS (array of selected indexes)
menu_multi() {
  local title="$1"; local -a on; read -r -a on <<<"$2"; shift 2
  local -a items=("$@"); local n=${#items[@]} i cur=0 key box
  MENU_RESULTS=()
  if ! _tui_tty; then
    for ((i = 0; i < n; i++)); do [[ "${on[i]:-0}" == 1 ]] && MENU_RESULTS+=("$i"); done
    printf '%s -> %s\n' "$title" "${MENU_RESULTS[*]:-none}"; return 0
  fi
  printf '\n\033[1m%s\033[0m  \033[2m(↑/↓ move · Space toggle · Enter confirm)\033[0m\n' "$title"
  tput civis 2>/dev/null || true
  while :; do
    for ((i = 0; i < n; i++)); do
      [[ "${on[i]:-0}" == 1 ]] && box="[x]" || box="[ ]"
      if (( i == cur )); then printf '\033[2K  \033[1;36m❯ %s %s\033[0m\n' "$box" "${items[i]}"
      else printf '\033[2K    %s %s\n' "$box" "${items[i]}"; fi
    done
    key="$(_tui_key)"
    case "$key" in
      up) cur=$(( (cur - 1 + n) % n )) ;;
      down) cur=$(( (cur + 1) % n )) ;;
      space) [[ "${on[cur]:-0}" == 1 ]] && on[cur]=0 || on[cur]=1 ;;
      enter) break ;;
      q|esc) tput cnorm 2>/dev/null || true; echo; die "cancelled" ;;
    esac
    printf '\033[%dA' "$n"
  done
  tput cnorm 2>/dev/null || true
  for ((i = 0; i < n; i++)); do [[ "${on[i]:-0}" == 1 ]] && MENU_RESULTS+=("$i"); done
  return 0
}

# ask_yes "Question" <default y|n>   -> 0 for yes
ask_yes() {
  local def="${2:-y}"
  if ! _tui_tty; then [[ "$def" == y ]]; return; fi
  menu_select "$1" "$([[ "$def" == y ]] && echo 0 || echo 1)" "Yes" "No"
  (( MENU_RESULT == 0 ))
}

# ask_text "Question" "default"   -> MENU_TEXT
ask_text() {
  MENU_TEXT="$2"
  _tui_tty || { printf '%s -> %s\n' "$1" "$2"; return 0; }
  local a; read -r -e -p $'\n\033[1m'"$1"$'\033[0m '"[$2]: " -i "$2" a </dev/tty || true
  MENU_TEXT="${a:-$2}"
}

step() { printf '\n\033[1;35m━━ %s ━━\033[0m\n' "$*"; }
