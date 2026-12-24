#!/usr/bin/env bash
# engines/xe-serve/helpers/engine.sh — xe-serve engine module helper.
# xe-serve: an Intel Arc Battlemage (Xe2) engine written directly on Level Zero,
# with prebuilt kernels. No oneAPI, SYCL, Python or PyTorch needed.
#
# Normally driven by ik-local-ai-cli (which passes ENGINE_SRC, MODELS_DIR,
# GPU_VENDOR/GPU_ARCH/GPU_PCI, the preset and the model env). Also usable on its
# own. Card-specific values come from presets, never from this file.
#
# Usage:  ./engine.sh <command>
#   install [ref]    clone/fetch xe-serve, check out <ref> (release tag, branch or
#                    commit; default: main) and build it (no sudo)
#   activate         point ~/.local/bin/xe-serve at this build
#   version          installed version (git describe), exit 1 if not installed
#   info             ports/paths as KEY=VALUE (used by the CLI)
#   check            list the Level Zero devices xe-serve sees
#   serve            run the server in the foreground
#   args             print the xe-serve command line serve would run
#   start            run the server in a detached tmux session
#   stop             stop the server (tmux session or anything on $PORT)
#   restart          stop + start
#   status           is it running, pid, health
#   bench            quick end-to-end speed test through the running server
#   download         download the XeBit4.3 checkpoint + PLE table (resumable)
#   catalog          the models this build lists for the selected card, as JSON (guided model setup)
#   repo <id> [rev]  what it can run from a Hugging Face repository, as JSON (guided model setup)
#   prepare          convert what needs converting after a download (a LoRA, DeepSeek's Engram hash data,
#                    16-bit weights to EXL3)
#   models [list]    model files, sizes, free disk space
#   models verify    check every file against Hugging Face (size + sha256)
#   uninstall        stop the server and delete the xe-serve checkout/build,
#                    ~/.local/bin link, cache and logs (models are kept)  (asks; -y skips)
#
# Every setting below can be overridden from the environment, e.g.
#   MAX_SEQ=65536 MTP_K=2 ./engine.sh start
#   MODEL_DIR=<models>/Inkling-2-Mini DSPARK=5 MAX_SEQ=65536 ./engine.sh start
#
# The model family comes from MODEL_DIR/config.json (model_type). Qwen4 gets the
# n-gram (PLE) table, MTP, prefill slicing and multi-slot batching; the other
# families xe-serve runs (Gemma-4, Inkling-2, ...) are served one request at a
# time with their own drafter (SUFFIX_DRAFT, DSPARK, DFLASH).
#
# Sources are in REFERENCES.MD: xe-serve, xe-serve-benchmarks, xe-serve-cli,
# xebit-qwen4, qwen4-ple, and our measurements m-gemma4 and m-inkling2-*.
set -euo pipefail

# ---------------------------------------------------------------- settings --
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$MODULE_DIR/../.." && pwd)"
# shellcheck source=../../../lib/common.sh
source "$REPO_ROOT/lib/common.sh"
SESSION="${SESSION:-ik-xe-serve}"
LOG_DIR="${LOG_DIR:-$MODULE_DIR/logs}"

XS_DIR="${XS_DIR:-$(ik_engine_src xe-serve "$IK_DATA_DIR/engines/xe-serve/src")}"   # checkout + build
XS_BIN="${XS_BIN:-$XS_DIR/build/xe-serve}"
GPU_VENDOR="${GPU_VENDOR:-$(ik_gpu vendor)}"
GPU_ARCH="${GPU_ARCH:-$(ik_gpu arch)}"
GPU_PCI="${GPU_PCI:-$(ik_gpu pci)}"     # vendor:device of the selected card
# Device index; empty = the one whose PCI id matches GPU_PCI (multi-GPU / iGPU safe)
DEVICE="${DEVICE:-}"

# Default Qwen4 checkpoint; manifests set TIER per model.
TIER="${TIER:-XeBit4.3}"
MODELS_ROOT="$(ik_models_dir)"
MODEL_DIR="${MODEL_DIR:-$MODELS_ROOT/Qwen4-35B-A3B-$TIER}"   # keep on ext4, NOT /mnt/c
PLE_DIR="${PLE_DIR:-$MODELS_ROOT/Qwen4-35B-A3B-PLE}"
# INT8 table (19.4 GiB, full precision) needs >= 32 GiB host RAM.
# ngram_lm4_row128.bin (9.5 GiB) is the half-RAM option.
PLE_FILE="${PLE_FILE:-ngram_int8_row128.bin}"

HOST="${HOST:-127.0.0.1}"          # never expose an unauthenticated API on 0.0.0.0
PORT="${PORT:-18742}"              # uncommon: below ephemeral ranges, outside Hyper-V exclusions
MAX_SEQ="${MAX_SEQ:-131072}"       # presets set it per card
# Qwen4 only (defaults below apply to Qwen4; other families reject or ignore them):
MAX_CONCURRENT="${MAX_CONCURRENT:-}"    # Qwen4 default 4: agent + subagents share the card; 1 = single stream
MTP_K="${MTP_K:-}"                 # Qwen4 default 3: native MTP draft depth
PREFILL_SLICE="${PREFILL_SLICE:-}"      # Qwen4 default 2: interleave decode between prefill slices
KV_QUANT="${KV_QUANT:-}"           # empty = engine default; int8 / k8v4 for longer context (Qwen4)
# Other families:
KV_DTYPE="${KV_DTYPE:-}"           # Gemma-4 KV layout: bf16 | bf16-shared | int8-shared
SUFFIX_DRAFT="${SUFFIX_DRAFT:-}"   # exact n-gram suffix drafting depth (Gemma-4: 4, upstream recipe)
DSPARK="${DSPARK:-}"               # Inkling-2 built-in DSpark drafter depth (upstream recipe: 5)
DFLASH="${DFLASH:-}"               # DFlash drafter directory (dense Gemma-4 12B)
DFLASH_K="${DFLASH_K:-}"
# Models larger than VRAM (DeepSeek-V4.1): experts in RAM, the rest and the Engram table on NVMe
MOE_HOST_GB="${MOE_HOST_GB:-}"     # GiB of host RAM for experts; lowered to fit the RAM limit (Headroom)
ENGRAM_DIR="${ENGRAM_DIR:-}"       # folder with the official checkpoint's Engram shards
VRAM_RESERVE_MB="${VRAM_RESERVE_MB:-}"   # least VRAM a preset leaves free; a larger Headroom wins. xe-serve doesn't see what other
                                   # programs use, and under WSL Windows then moves its memory to RAM: 6x slower [ref: m-xe-b60-nano]
HOT_PROFILE="${HOT_PROFILE:-}"     # file that remembers the most used experts, for a warm restart
LORA="${LORA:-}"                   # Qwen4: a LoRA as published (GGUF adapter or PEFT folder) ...
LORA_DIR="${LORA_DIR:-}"           # ... and the folder for the form xe-serve loads (lora.py)
LORA_SCALE="${LORA_SCALE:-}"       # its strength; empty = 1, 0 = the original model
CONVERT_FROM="${CONVERT_FROM:-}"   # 16-bit original that MODEL_DIR is made from (exl3.py) ...
CONVERT_BITS="${CONVERT_BITS:-4}"  # ... at this many bits per weight
CONVERT_LORA="${CONVERT_LORA:-}"   # a GGUF LoRA added first, as strongly as in the 8-bit GGUF at this address
CONVERT_STRENGTH_FROM="${CONVERT_STRENGTH_FROM:-}"
CONVERT_TOOLS="${CONVERT_TOOLS:-$IK_DATA_DIR/engines/xe-serve/convert}"    # PyTorch and the calibration texts
VISION="${VISION:-1}"              # 0 = --no-vision (frees the vision tower's VRAM); 1 = engine default (on when the checkpoint has one)
REASONING="${REASONING:-on}"       # off = --no-think (no reasoning unless a request asks); on = engine default
EXTRA_ARGS="${EXTRA_ARGS:-}"       # anything else, passed through verbatim
# Largest single GPU buffer, in MiB. Under WSL the driver reports 1024 MiB, and
# xe-serve refuses a bigger tensor before trying (Gemma-4 26B's embedding table is
# 1.38 GiB). The compute runtime's OverrideMaxMemAllocSizeMb debug key raises it;
# keep it below 4096 (the stateful-addressing limit). Default under WSL: 3584, since every model's
# KV/weight buffers outgrow 1 GiB at long contexts (Qwen3.8-27B at 100K: one 2.37 GiB buffer).
# Empty = driver default; native Linux reports the real limit.
MAX_ALLOC_MB="${MAX_ALLOC_MB-$(if is_wsl; then echo 3584; fi)}"
if [[ -n "$MAX_ALLOC_MB" ]]; then
  export NEOReadDebugKeys=1 OverrideMaxMemAllocSizeMb="$MAX_ALLOC_MB"
fi
# WSL2: Windows can refuse the driver's address reservations (dmesg: dxgkio_reserve_gpu_va -75), seen on a PC with an
# Arc Pro B60 and an integrated GPU. EXL3 models then lost the device after a few words. Intel's workaround, a debug
# key, reserves in bigger pieces [ref: neo-1032]. Empty = driver default.
WDDM_CHUNK_MB="${WDDM_CHUNK_MB-$(if is_wsl; then echo 4096; fi)}"
if [[ -n "$WDDM_CHUNK_MB" ]]; then
  export NEOReadDebugKeys=1 ForceWddmHugeChunkSizeMB="$WDDM_CHUNK_MB"
fi

# ----------------------------------------------------------------- helpers --
# WSL: Ubuntu's intel-opencl-icd also installs the legacy (Alchemist) Level
# Zero driver, which crashes the loader under WSL. Load only the current driver.
export ZE_ENABLE_ALT_DRIVERS="${ZE_ENABLE_ALT_DRIVERS:-libze_intel_gpu.so.1}"

# model_type from config.json: qwen4_moe, gemma4, inkling2_loop, ...
model_type() {
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("model_type",""))' \
    "$MODEL_DIR/config.json" 2>/dev/null || true
}
# Qwen4 (also when the model isn't downloaded yet: the default MODEL_DIR is Qwen4)
is_qwen4() { local t; t="$(model_type)"; [[ "$t" == qwen4* || -z "$t" ]]; }

# DEVICE, or the --list-devices index whose pci= matches GPU_PCI ("[0] ... | pci=0xe211 | ...").
device_index() {
  [[ -n "$DEVICE" ]] && { echo "$DEVICE"; return; }
  [[ -n "$GPU_PCI" ]] || return 0
  "$(find_bin)" --list-devices 2>/dev/null \
    | sed -n "s/^ *\[\([0-9]\+\)\].*pci=0x${GPU_PCI#*:}\b.*/\1/Ip" | head -1
}

find_bin() {
  for b in "$XS_BIN" "$XS_DIR/build/xe-serve" "$XS_DIR/xe-serve"; do
    [[ -x "$b" ]] && { echo "$b"; return; }
  done
  die "xe-serve binary not found in $XS_DIR; install the engine first ($0 install)"
}

# ---------------------------------------------------------------- commands --
cmd_install() {
  local ref="${1:-${XS_REF:-main}}"
  command -v cmake >/dev/null && command -v g++ >/dev/null \
    || die "needs cmake + g++ + Level Zero (dependencies: build-tools, intel-gpu-runtime)"
  case "$GPU_VENDOR:$GPU_ARCH" in
    intel:bmg-g21|intel:bmg-g31|:) ;;
    *) warn "selected GPU is $GPU_VENDOR/$GPU_ARCH: xe-serve kernels are for Battlemage (bmg-g21/g31) only" ;;
  esac
  ik_git_checkout https://github.com/SergiioB/xe-serve.git "$XS_DIR" "$ref"
  ik_apply_patches "$XS_DIR" xe-serve
  log "xe-serve at $(git -C "$XS_DIR" describe --tags --always) ($(git -C "$XS_DIR" log -1 --format='%h %cs %s'))"
  # Upstream installer: downloads the SHA-256-verified Xe2 kernel pack, builds,
  # and symlinks ~/.local/bin/xe-serve. Installs into $HOME only, no sudo.
  (cd "$XS_DIR" && ./install.sh --install-bin)
  log "Installed: $(find_bin)"
}

# ~/.local/bin/xe-serve follows the active build (the CLI calls this after switching)
cmd_activate() {
  local link="$HOME/.local/bin/xe-serve"
  if [[ -e "$link" && ! -L "$link" ]]; then warn "$link is not a link; left alone"; return 0; fi
  mkdir -p "$(dirname "$link")"
  ln -sfn "$(find_bin)" "$link"
}

cmd_version() {
  [[ -d "$XS_DIR/.git" && -x "$XS_BIN" ]] || { echo "not installed" >&2; return 1; }
  # Ask the binary which commit it was built from: the checkout moves before the build, so after a
  # failed build HEAD is a version that was never built.
  local commit
  commit="$("$XS_BIN" --version 2>/dev/null | sed -n 's/.*(commit \([0-9a-f]\{7,\}\).*/\1/p' || true)"
  git -C "$XS_DIR" describe --tags --always "${commit:-HEAD}" 2>/dev/null \
    || git -C "$XS_DIR" describe --tags --always
}

fetch() {  # fetch <hf-repo> <file> <dest-dir>   (resumable)
  local url="https://huggingface.co/$1/resolve/main/$2" dest="$3/$2"
  mkdir -p "$(dirname "$dest")"
  log "Downloading $1/$2"
  curl -L --fail --retry 5 --retry-delay 5 -C - -o "$dest" "$url"
}

cmd_download() {
  local repo="SergiioB/Qwen4-35B-A3B-$TIER" f
  # Every file in the checkpoint repo (weights, tokenizer, config, vision tower)
  for f in $(curl -fsSL "https://huggingface.co/api/models/$repo/tree/main?recursive=1" \
             | python3 -c 'import sys,json; [print(x["path"]) for x in json.load(sys.stdin) if x["type"]=="file" and not x["path"].startswith(".")]'); do
    fetch "$repo" "$f" "$MODEL_DIR"
  done
  fetch "SergiioB/Qwen4-35B-A3B-PLE" "$PLE_FILE" "$PLE_DIR"
  du -sh "$MODEL_DIR" "$PLE_DIR"
}

cmd_check() { "$(find_bin)" --list-devices; free -g; }

# The build's own model list: `xe-serve launcher` on a free loopback port, its recipe catalog
# (GET /api/state) converted by catalog.py. Only the selected card is visible to it, or it plans
# tensor parallelism across every Level Zero device (an iGPU too).
cmd_catalog() {
  local bin dev port pid tmp ok=""
  bin="$(find_bin)"
  tmp="$(mktemp)"
  port="$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
  dev="$(device_index)"
  ZE_AFFINITY_MASK="${dev:-0}" "$bin" launcher --host 127.0.0.1 --port "$port" --serve-port "$((port + 1))" \
    --models-dir "$MODELS_ROOT" >"$tmp.log" 2>&1 &
  pid=$!
  for _ in $(seq 60); do
    if curl -sf "http://127.0.0.1:$port/api/state" -o "$tmp"; then ok=1; break; fi
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.5
  done
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  if [[ -z "$ok" ]]; then
    cat "$tmp.log" >&2
    rm -f "$tmp" "$tmp.log"
    die "xe-serve launcher gave no catalog"
  fi
  python3 "$SCRIPT_DIR/catalog.py" "$tmp" "$MODELS_ROOT" "$(cmd_version 2>/dev/null || echo unknown)"
  rm -f "$tmp" "$tmp.log"
}

server_args() {
  local -a a=(serve --model "$MODEL_DIR" --max-seq "$MAX_SEQ" --host "$HOST" --port "$PORT")
  if is_qwen4; then
    a+=(--ngram-table "$PLE_DIR/$PLE_FILE"
        --max-concurrent "${MAX_CONCURRENT:-4}" --mtp-k "${MTP_K:-3}"
        --prefill-layer-slice "${PREFILL_SLICE:-2}")
  else
    [[ -n "$MAX_CONCURRENT" ]] && a+=(--max-concurrent "$MAX_CONCURRENT")
    [[ -n "$MTP_K" ]] && a+=(--mtp-k "$MTP_K")
    [[ -n "$PREFILL_SLICE" && "$PREFILL_SLICE" != 0 ]] && a+=(--prefill-layer-slice "$PREFILL_SLICE")
  fi
  [[ -n "$KV_QUANT" ]] && a+=(--kv-quant "$KV_QUANT")
  [[ -n "$KV_DTYPE" ]] && a+=(--kv-dtype "$KV_DTYPE")
  [[ -n "$SUFFIX_DRAFT" && "$SUFFIX_DRAFT" != 0 ]] && a+=(--suffix-draft "$SUFFIX_DRAFT")
  [[ -n "$DSPARK" ]] && a+=(--dspark "$DSPARK")     # 0 too: DeepSeek-V4.1 drafts by default
  [[ -n "$DFLASH" ]] && a+=(--dflash "$DFLASH")
  [[ -n "$DFLASH_K" ]] && a+=(--dflash-k "$DFLASH_K")
  if [[ -n "$MOE_HOST_GB" ]]; then
    local gb="$MOE_HOST_GB" room
    if [[ -n "${IK_RAM_LIMIT_MB:-}" ]]; then
      room=$(( IK_RAM_LIMIT_MB / 1024 - 8 ))         # the engine's own memory: 6.6 GiB measured with DeepSeek-V4.1
      (( room < 4 )) && room=4
      (( gb > room )) && gb=$room
    fi
    a+=(--moe-host-gb "$gb")
  fi
  [[ -n "$ENGRAM_DIR" ]] && a+=(--engram-dir "$ENGRAM_DIR")
  [[ -n "$LORA_DIR" ]] && a+=(--lora "$LORA_DIR" --lora-scale "${LORA_SCALE:-1}")
  if [[ -n "$HOT_PROFILE" ]]; then     # its size depends on drafting; xe-serve refuses to start on the wrong one
    [[ "$DSPARK" == 0 ]] && HOT_PROFILE="${HOT_PROFILE%.xeh1}-nodraft.xeh1"
    a+=(--moe-hot-profile "$HOT_PROFILE")
  fi
  [[ "$VISION" == 0 && " $EXTRA_ARGS " != *" --no-vision "* ]] && a+=(--no-vision)
  [[ "$REASONING" == off ]] && a+=(--no-think)
  # Keep VRAM free, as you set it in Safeguards; without one xe-serve keeps its own 1024 MiB
  if [[ -n "${IK_VRAM_RESERVE_MB:-}$VRAM_RESERVE_MB" && " $EXTRA_ARGS" != *" --vram-reserve-mb "* ]]; then
    local mb="${IK_VRAM_RESERVE_MB:-0}"                # xe-serve accepts 128..16384
    (( ${VRAM_RESERVE_MB:-0} > mb )) && mb=$VRAM_RESERVE_MB
    a+=(--vram-reserve-mb "$(( mb < 128 ? 128 : mb > 16384 ? 16384 : mb ))")
  fi
  # shellcheck disable=SC2206
  [[ -n "$EXTRA_ARGS" ]] && a+=($EXTRA_ARGS)
  local dev; dev="$(device_index)"
  [[ -n "$dev" ]] && a+=(--device "$dev")
  printf '%s\n' "${a[@]}"
}

cmd_repo() { python3 "$SCRIPT_DIR/repo.py" "${1:?usage: $0 repo <owner/name> [revision]}" "${2:-main}" "$XS_DIR"; }

# exl3.py's own Python environment and exllamav3's calibration texts, made on the first conversion
convert_tools() {
  local want="$SCRIPT_DIR/exl3-requirements.txt" have="$CONVERT_TOOLS/installed.txt" name sum
  local texts=https://raw.githubusercontent.com/turboderp-org/exllamav3/4a6d9e2255f475bad2dee41a3e07c7e6783f3733/exllamav3/conversion/standard_cal_data
  if ! cmp -s "$want" "$have"; then
    echo "status installing the conversion tools (PyTorch, about 7 GiB, once)"
    local free; mkdir -p "$CONVERT_TOOLS"
    free="$(df --output=avail -BG "$CONVERT_TOOLS" | tail -1 | tr -dc 0-9)"
    (( free >= 12 )) || die "the conversion tools need about 12 GiB while they install; $free GiB free in $CONVERT_TOOLS"
    rm -rf "$CONVERT_TOOLS/venv"
    python3 -m venv "$CONVERT_TOOLS/venv" || die "could not make a Python environment (package python3-venv)"
    "$CONVERT_TOOLS/venv/bin/python" -m pip install --quiet --disable-pip-version-check --no-cache-dir -r "$want" \
      || die "could not install the conversion tools"
    cp "$want" "$have"
  fi
  mkdir -p "$CONVERT_TOOLS/texts"
  while read -r sum name; do
    [[ -f "$CONVERT_TOOLS/texts/$name" ]] && echo "$sum  $CONVERT_TOOLS/texts/$name" | sha256sum --check --status && continue
    curl -fsSL --retry 5 -o "$CONVERT_TOOLS/texts/$name" "$texts/$name" || die "could not download the calibration text $name"
    echo "$sum  $CONVERT_TOOLS/texts/$name" | sha256sum --check --status || die "the calibration text $name isn't the expected file"
  done <<'TEXTS'
2daf1ef16e02dbd337f86296acd4c3f2eb703800ad21fd1f48b40280c699cd41 c4.utf8
12a80d96af7e16b3ecbf2e6899a9c70aee2f4e0003b581979fe6876944e2d891 code.utf8
68182e06506ead0d2676673fdee4bbe6564ccb06cee3b8373b7e4824297ea91e multilingual.utf8
7cac2a0ddd7bc4db19e52e3b12ced3812514059f1f11bfc427b7849e0077a2ee technical.utf8
51449c33b579f8b12e776dcbfa58ef47bab69f6ab7f44e972b7d98c4cfcac7fd tiny.utf8
d53fe0aeadf3355eb5d32b48bf8691575244c31caccae88ed46be8e1b40209c7 wiki.utf8
TEXTS
}

convert_model() {
  convert_tools
  local -a a=("$CONVERT_FROM" "$MODEL_DIR" --texts "$CONVERT_TOOLS/texts" --bits "$CONVERT_BITS")
  [[ -n "$CONVERT_LORA" ]] && a+=(--lora "$CONVERT_LORA")
  [[ -n "$CONVERT_STRENGTH_FROM" ]] && a+=(--strength-from "$CONVERT_STRENGTH_FROM")
  GPU_PCI="$GPU_PCI" PYTHONWARNINGS=ignore PYOPENCL_NO_CACHE=1 "$CONVERT_TOOLS/venv/bin/python" "$SCRIPT_DIR/exl3.py" "${a[@]}" \
    || die "the conversion to EXL3 failed"
}

cmd_prepare() {
  # conversion.json is written last. Without the original there is nothing to do here: serve says what is missing.
  if [[ -n "$CONVERT_FROM" && ! -f "$MODEL_DIR/conversion.json" && -f "$CONVERT_FROM/config.json" ]]; then convert_model; fi
  if [[ -n "$ENGRAM_DIR" && ! -f "$MODEL_DIR/engram_meta.safetensors" ]]; then
    log "Preparing the Engram hash data (once)"
    "$SCRIPT_DIR/engram-meta.sh" "$MODEL_DIR" "$ENGRAM_DIR" || die "could not prepare the Engram hash data"
  fi
  local lora_file="$LORA"
  if [[ -d "$LORA" ]]; then lora_file="$LORA/adapter_model.safetensors"; fi
  # missing, or older than the LoRA: a newer version was downloaded
  if [[ -n "$LORA_DIR" && ( ! -f "$LORA_DIR/adapter_model.safetensors" || "$lora_file" -nt "$LORA_DIR/adapter_model.safetensors" ) ]]; then
    log "Converting the LoRA for xe-serve (once)"
    python3 "$SCRIPT_DIR/lora.py" "$LORA" "$LORA_DIR" || die "could not convert the LoRA"
  fi
}

cmd_serve() {
  [[ -f "$MODEL_DIR/config.json" ]] || die "model missing: $MODEL_DIR (download it from the CLI: Models & storage)"
  if is_qwen4; then
    [[ -f "$PLE_DIR/$PLE_FILE" ]] || die "PLE table missing: $PLE_DIR/$PLE_FILE (download the model from the CLI)"
  fi
  cmd_prepare
  [[ -n "$HOT_PROFILE" ]] && mkdir -p "$(dirname "$HOT_PROFILE")"
  local bin; bin="$(find_bin)"
  mapfile -t args < <(server_args)
  log "$bin ${args[*]}"
  exec "$bin" "${args[@]}" "$@"
}

cmd_args() { echo "$(find_bin) $(server_args | tr '\n' ' ')"; }

cmd_start() { ik_start 'TIER|MODEL_DIR|PLE_DIR|PLE_FILE|MAX_SEQ|MAX_CONCURRENT|MTP_K|PREFILL_SLICE|KV_QUANT|KV_DTYPE|SUFFIX_DRAFT|DSPARK|DFLASH|DFLASH_K|MOE_HOST_GB|VRAM_RESERVE_MB|ENGRAM_DIR|HOT_PROFILE|LORA|LORA_DIR|LORA_SCALE|VISION|REASONING|MAX_ALLOC_MB|EXTRA_ARGS|XS_DIR|XS_BIN|DEVICE'; }
cmd_stop()    { stop_server; }
cmd_status()  { status_server; }
cmd_restart() { stop_server; sleep 1; cmd_start; }

cmd_bench() {
  # End-to-end through the HTTP server: a short coding prompt (decode speed)
  # and a ~4K-token prompt (prefill speed / time to first token).
  python3 - "$HOST" "$PORT" <<'PY'
import json, sys, time, urllib.request
host, port = sys.argv[1], sys.argv[2]
url = f"http://{host}:{port}/v1/chat/completions"
def run(prompt, max_tokens):
    body = json.dumps({"messages":[{"role":"user","content":prompt}], "max_tokens":max_tokens,
                       "stream":True, "stream_options":{"include_usage":True},
                       "chat_template_kwargs":{"enable_thinking":False}}).encode()
    req = urllib.request.Request(url, body, {"Content-Type":"application/json"})
    t0 = time.time(); first = None; usage = {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"): continue
            d = json.loads(line[5:])
            if d.get("usage"): usage = d["usage"]
            if first is None and d.get("choices") and (d["choices"][0].get("delta") or {}).get("content"):
                first = time.time()
    t1 = time.time()
    p, c = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
    ttft = (first or t1) - t0
    return p, c, ttft, c / max(t1 - (first or t0), 1e-9)
code = "Write a Python function that parses an nginx access log line into a dict, with a docstring and 3 unit tests."
long = ("Summarize the following log in 5 bullet points.\n" +
        "\n".join(f'10.0.{i%256}.{i%97} - - [12/Dec/2026:10:{i%60:02d}:00] "GET /api/v1/items/{i} HTTP/1.1" 200 {i*7%5000}' for i in range(220)))
run(code, 32)  # warm-up
for name, prompt, n in [("code", code, 600), ("code", code, 600), ("4K-prompt", long, 200)]:
    p, c, ttft, tps = run(prompt, n)
    print(f"{name:10s} prompt {p:5d} tok  TTFT {ttft:6.2f}s (~{p/max(ttft,1e-9):7.0f} tok/s prefill)  gen {c:4d} tok @ {tps:6.1f} tok/s")
PY
}

cmd_info() {
  printf '%s\n' "PORT=$PORT" "HOST=$HOST" "SESSION=$SESSION" "ENGINE_DIR=$XS_DIR" \
    "BIN=$([[ -x "$XS_BIN" ]] && echo "$XS_BIN")" \
    "MODEL_DIRS=$MODEL_DIR$(is_qwen4 && echo ":$PLE_DIR")" "LOG_FILE=$LOG_DIR/server.log" \
    "MODEL=$(basename "$MODEL_DIR")"
}

# ------------------------------------------------------- storage / removal --
cmd_models() {
  local sub="${1:-list}"; shift || true
  case "$sub" in
    list)
      log "Models for xe-serve (tier: $TIER, PLE table: $PLE_FILE)"
      storage_report "$MODEL_DIR" "$PLE_DIR"
      local d
      for d in "$MODEL_DIR" "$PLE_DIR"; do
        [[ -d "$d" ]] || continue
        find -L "$d" -maxdepth 1 -type f -size +1M -printf "%s $(basename "$d")/%P\n" \
          | sort -k2 | numfmt --field=1 --to=iec --padding=10 | sed 's/^/  /'
      done ;;
    verify)
      TIER="$TIER" MODEL_DIR="$MODEL_DIR" PLE_DIR="$PLE_DIR" PLE_FILE="$PLE_FILE" \
        python3 "$SCRIPT_DIR/verify-download.py" --sha ;;
    *) die "usage: $0 models [list|verify]  (download/delete: ik-local-ai-cli -> Models & storage)" ;;
  esac
}

cmd_uninstall() {
  local link="$HOME/.local/bin/xe-serve"
  echo "This removes the xe-serve engine build:"
  echo "  - stops the server (tmux '$SESSION' / port $PORT)"
  echo "  - deletes the xe-serve checkout + build: $XS_DIR"
  echo "  - deletes $link (if it points into $XS_DIR), ~/.cache/xe-serve, ~/.local/share/xe-serve"
  [[ -d "$CONVERT_TOOLS" ]] && echo "  - deletes the EXL3 conversion tools: $CONVERT_TOOLS"
  echo "  - deletes logs: $LOG_DIR"
  echo "Models stay in $MODELS_ROOT (delete them from the CLI: Models & storage)."
  echo "System packages stay; they may be shared with other engines."
  confirm "Continue?" || die "aborted"
  stop_server || die "nothing was removed: the server is still running"
  if [[ -L "$link" && "$(readlink -f "$link")" == "$XS_DIR"/* ]]; then rm -f "$link" && log "Removed $link"; fi
  safe_rm "$XS_DIR" "$CONVERT_TOOLS" "$HOME/.cache/xe-serve" "$HOME/.local/share/xe-serve" "$LOG_DIR"
  log "xe-serve uninstalled."
}

ik_main xe-serve "install activate version info download check serve args start stop restart status bench models uninstall catalog repo prepare" \
  "$XS_DIR" "${MODEL_DIR:-$TIER}" "$@"
