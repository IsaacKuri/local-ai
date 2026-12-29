# shellcheck shell=bash
# shellcheck disable=SC2034  # the G_* globals are this file's results, read by install.sh
# lib/gpu.sh — GPU detection and the GPU registry (~/.config/ik-local-ai/gpus.toml).
# Sourced by install.sh. Needs lib/common.sh. Pure bash + standard tools.
#
# The registry records which GPU is which (vendor, PCI id, architecture) so the
# CLI can pick engine builds, dependencies and presets for the right hardware.

GPU_DB_DIR="${GPU_DB_DIR:-$REPO_ROOT/gpu-db}"

# gpu_detect -> lines "vendor_id<TAB>device_id<TAB>name<TAB>source"  (ids lower-case hex, no 0x)
gpu_detect() {
  local line ven dev name ps
  ps="$(ik_powershell || true)"
  if is_wsl && [[ -n "$ps" ]]; then
    # WSL has no PCI tree for the GPU; ask Windows.
    "$ps" -NoProfile -NonInteractive -Command \
      'Get-CimInstance Win32_VideoController | ForEach-Object { $_.PNPDeviceID + "|" + $_.Name }' 2>/dev/null \
      | tr -d '\r' | while IFS= read -r line; do
          [[ "$line" =~ VEN_([0-9A-Fa-f]{4})\&DEV_([0-9A-Fa-f]{4}) ]] || continue
          ven="${BASH_REMATCH[1],,}"; dev="${BASH_REMATCH[2],,}"; name="${line#*|}"
          # skip virtual / remote display adapters
          [[ "$ven" =~ ^(8086|10de|1002)$ ]] || continue
          printf '%s\t%s\t%s\t%s\n' "$ven" "$dev" "$name" "windows"
        done
  elif command -v lspci >/dev/null; then
    lspci -nn 2>/dev/null | grep -E 'VGA|3D|Display' | while IFS= read -r line; do
      [[ "$line" =~ \[(8086|10de|1002):([0-9a-f]{4})\] ]] || continue
      name="$(sed -E 's/^[^:]+:[^:]+: //; s/ \[[0-9a-f]{4}:[0-9a-f]{4}\].*//' <<<"$line")"
      printf '%s\t%s\t%s\t%s\n' "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}" "$name" "lspci"
    done
  fi
}

_vendor_name() { case "$1" in 8086) echo intel ;; 10de) echo nvidia ;; 1002) echo amd ;; *) echo unknown ;; esac; }

# gpu_vram_detect <vendor_id> <device_id>  -> whole GiB of the card's own memory, or nothing.
# Used when gpu-db can't say (one PCI id shared by cards with different memory, or an unknown id).
#   WSL:    Windows' display-adapter registry key (HardwareInformation.qwMemorySize, 64-bit;
#           Win32_VideoController.AdapterRAM stops at 4 GiB)
#   NVIDIA: nvidia-smi (native Linux and WSL)
#   AMD:    sysfs mem_info_vram_total (native Linux, amdgpu)
gpu_vram_detect() {
  local ven="$1" dev="$2" ps bytes="" line d
  ps="$(ik_powershell || true)"
  if is_wsl && [[ -n "$ps" ]]; then
    bytes="$("$ps" -NoProfile -NonInteractive -Command \
      "Get-ItemProperty -Path 'HKLM:\\SYSTEM\\ControlSet001\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0*' -ErrorAction SilentlyContinue | ForEach-Object { \$_.MatchingDeviceId + '|' + \$_.'HardwareInformation.qwMemorySize' }" 2>/dev/null \
      | tr -d '\r' | grep -i "ven_${ven}&dev_${dev}" | head -1 | cut -d'|' -f2)"
  fi
  if [[ -z "$bytes" && "$ven" == 10de ]] && command -v nvidia-smi >/dev/null; then
    while IFS=', ' read -r d line; do     # pci.device_id is 0x<device><vendor>, e.g. 0x268410DE
      [[ "${d,,}" == "0x${dev}${ven}" ]] && { bytes=$(( line * 1048576 )); break; }
    done < <(nvidia-smi --query-gpu=pci.device_id,memory.total --format=csv,noheader,nounits 2>/dev/null)
  fi
  if [[ -z "$bytes" && "$ven" == 1002 ]]; then
    for d in /sys/bus/pci/devices/*; do
      [[ "$(cat "$d/vendor" 2>/dev/null)" == "0x$ven" && "$(cat "$d/device" 2>/dev/null)" == "0x$dev" ]] || continue
      bytes="$(cat "$d/mem_info_vram_total" 2>/dev/null || true)"; [[ -n "$bytes" ]] && break
    done
  fi
  [[ "$bytes" =~ ^[0-9]+$ ]] && (( bytes > 0 )) && echo $(( (bytes + 536870912) / 1073741824 ))
  true
}

# gpu_resolve <vendor_id> <device_id> <name>
#   -> G_VENDOR G_ARCH G_FAMILY G_KIND G_VRAM G_PROFILE G_LABEL G_KNOWN (1 = exact id match)
gpu_resolve() {
  local ven="$1" dev="$2" name="$3" row cc mem
  G_VENDOR="$(_vendor_name "$ven")"; G_ARCH="unknown"; G_FAMILY="unknown"; G_KIND="discrete"
  G_VRAM=0; G_PROFILE=""; G_LABEL="$name"; G_KNOWN=0
  row="$(awk -F'\t' -v v="$ven" -v d="$dev" '!/^#/ && $1==v && $2==d {print; exit}' "$GPU_DB_DIR/known-gpus.tsv" 2>/dev/null)"
  if [[ -n "$row" ]]; then
    IFS=$'\t' read -r _ _ G_VENDOR G_ARCH G_FAMILY G_KIND G_VRAM G_LABEL G_PROFILE <<<"$row"
    [[ "$G_PROFILE" == "-" ]] && G_PROFILE=""
    G_KNOWN=1
    # 0 = several cards with different memory share this id: ask the driver
    [[ "$G_VRAM" == 0 ]] && G_VRAM="$(gpu_vram_detect "$ven" "$dev")" && G_VRAM="${G_VRAM:-0}"
    return 0                    # a bare return hands on the failed test above, which ends install.sh (set -e)
  fi
  # Unknown id: family rules from gpu-db/pci-families.tsv; the user confirms the arch.
  local v g a f k
  while IFS=$'\t' read -r v g a f k; do
    [[ "$v" == "#"* || -z "$v" || "$v" != "$ven" ]] && continue
    # shellcheck disable=SC2053  # $g is a glob on purpose
    if [[ "$dev" == $g ]]; then G_ARCH="$a"; G_FAMILY="$f"; G_KIND="${k:-discrete}"; break; fi
  done < "$GPU_DB_DIR/pci-families.tsv"
  [[ "$G_ARCH" == unknown ]] && case "$G_VENDOR" in
    nvidia)
      if command -v nvidia-smi >/dev/null; then
        # this card's line: a PC can have several
        IFS=', ' read -r _ cc mem < <(nvidia-smi --query-gpu=pci.device_id,compute_cap,memory.total --format=csv,noheader,nounits 2>/dev/null \
          | grep -i "^0x${dev}${ven}" | sed -n 1p) || true
        [[ -n "$cc" ]] && G_ARCH="sm_${cc/./}"
        [[ -n "$mem" ]] && G_VRAM=$(( mem / 1024 ))
      fi ;;
    amd)
      if command -v rocminfo >/dev/null; then
        # this card's agent: its name comes before its chip id, e.g. 29772(0x744c)
        G_ARCH="$(rocminfo 2>/dev/null | awk -v d="(0x${dev})" '/^ *Name: +gfx/ { n = $2 } /Chip ID:/ && index(tolower($0), d) && n && !f { print n; f = 1 }' || true)"
        G_ARCH="${G_ARCH:-unknown}"
      fi ;;
  esac
  [[ "$G_ARCH" != unknown && "$G_FAMILY" != unknown ]] && { [[ "$G_VRAM" == 0 ]] && G_VRAM="$(gpu_vram_detect "$ven" "$dev")" && G_VRAM="${G_VRAM:-0}"; return 0; }
  [[ "$G_VRAM" == 0 ]] && G_VRAM="$(gpu_vram_detect "$ven" "$dev")" && G_VRAM="${G_VRAM:-0}"
  if [[ "$G_ARCH" != unknown ]]; then
    G_FAMILY="$(awk -F'\t' -v v="$G_VENDOR" -v a="$G_ARCH" '!/^#/ && $1==v && $2==a {print $3; exit}' "$GPU_DB_DIR/archs.tsv")"
    G_FAMILY="${G_FAMILY:-unknown}"
  fi
}

# gpu_archs <vendor>  -> lines "arch<TAB>description"
gpu_archs() { awk -F'\t' -v v="$1" '!/^#/ && $1==v {print $2 "\t" $4}' "$GPU_DB_DIR/archs.tsv"; }

_toml_str() { local s="${1//\\/\\\\}"; printf '"%s"' "${s//\"/\\\"}"; }

# gpu_write_registry <selected-id>  using the arrays REG_ID REG_VENDOR REG_PCI REG_NAME
#   REG_NTH REG_ARCH REG_FAMILY REG_KIND REG_VRAM REG_PROFILE REG_DETECTED (same index = same GPU)
gpu_write_registry() {
  local sel="$1" i tmp
  mkdir -p "$IK_CONFIG_DIR"
  tmp="$(mktemp "$IK_CONFIG_DIR/.gpus.XXXXXX")"
  {
    echo "# ~/.config/ik-local-ai/gpus.toml — which GPU is which. Written by install.sh;"
    echo "# re-run './install.sh gpus' to detect again, or edit by hand (arch must be one"
    echo "# of gpu-db/archs.tsv so engines pick the right build and presets)."
    echo "selected = $(_toml_str "$sel")"
    for i in "${!REG_ID[@]}"; do
      echo
      echo "[[gpu]]"
      echo "id       = $(_toml_str "${REG_ID[i]}")"
      echo "vendor   = $(_toml_str "${REG_VENDOR[i]}")"
      echo "pci      = $(_toml_str "${REG_PCI[i]}")"
      (( ${REG_NTH[i]:-0} )) && echo "nth      = ${REG_NTH[i]}      # which of the cards with this PCI id"
      echo "name     = $(_toml_str "${REG_NAME[i]}")"
      echo "arch     = $(_toml_str "${REG_ARCH[i]}")"
      echo "family   = $(_toml_str "${REG_FAMILY[i]}")"
      echo "kind     = $(_toml_str "${REG_KIND[i]}")"
      echo "vram_gib = ${REG_VRAM[i]:-0}"
      echo "profile  = $(_toml_str "${REG_PROFILE[i]}")"
      echo "detected = ${REG_DETECTED[i]:-true}"
    done
  } >"$tmp"
  mv -f "$tmp" "$IK_GPUS_FILE"
}
