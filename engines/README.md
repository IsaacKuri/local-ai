# Engine modules

Every inference engine is a self-contained module in `engines/<id>/`. The CLI
(`ik-local-ai-cli`) discovers modules by their `engine.toml`. It never contains
engine-specific logic, so adding or restructuring an engine means editing only
its folder.

```
engines/<id>/
├── engine.toml                 metadata, GitHub source, GPU support matrix
├── deps.toml                   system dependencies per vendor / arch / platform
├── helpers/
│   ├── engine.sh               install <ref> · version · info · serve · start/stop/status · uninstall
│   └── deps.sh                 check | install | remove <dep-id>
├── gpu-profiles/<card>/
│   ├── _default.toml           curated presets (shipped; replaced on updates)
│   └── _custom.toml            the user's presets (git-ignored, never overwritten)
├── models/<model-id>.toml      model manifests (weights live in the user's models folder)
└── logs/                       server.log, install.log, models.log (git-ignored)
```

`strata/` is a **scaffold**: metadata and support matrix only, with
`scaffold = true` so the CLI lists it but disables install and start.

## `engine.toml`

| Key | Meaning |
|---|---|
| `[engine] id, name, summary, homepage` | Identity, as shown in the UI. |
| `helper`, `deps_helper` | Paths to the two helper scripts, relative to the module. |
| `metrics` | `/metrics` parser in the CLI: `xe-serve`, `llama.cpp` or `none`. |
| `health` | Path polled until the server is ready. |
| `default_port` | The engine's public port. With the CLI, the wake proxy listens here and the engine on port + 1. |
| `default_src` | Where `install` clones and builds. `{data}` is `~/.local/share/ik-local-ai`. Users can override it per engine in `config.toml`. |
| `priority` | Preferred engine when several fit the GPU (higher wins). |
| `scaffold` | `true` means listed but not installable or runnable. |
| `[provider] context_env`, `context_default`, `slots_env` | How presets show up in the model provider's `/v1/models`: the env var holding the per-request context length (fallback `context_default`) and the parallel slot count. |
| `[provider] features` | What the engine's HTTP server does, as verified through the provider: `chat`, `completions`, `responses`, `messages`, `count_tokens`, `tokenize`, `tools`, `json_schema`, `json_object`, `logprobs`, `reasoning`, `min_p`, `repeat_penalty`, `embeddings`, `rerank`. Endpoints and capabilities the engine lacks are refused or not advertised. |
| `[provider] reasoning_efforts`, `live_caps`, `live_efforts` | The `reasoning_effort` values the engine accepts (low → high, plus its "off" word). `live_caps` is a GET path whose JSON has the live list at the dotted key `live_efforts`, read once a model is loaded. Requests are mapped onto these levels. |
| `[source] github` | `owner/repo`. Its releases are the versions users can install or roll back to; release notes are the changelog. |
| `prereleases` | Also offer prereleases (llama.cpp publishes every build as one). |
| `build_time` | Shown before the user accepts a build. |
| `[[support]] vendor, archs, status, notes` | GPU support matrix. The **first** entry that matches the selected GPU's vendor and arch wins (`"*"` = any). `status` is `supported`, `experimental` or `unsupported`; anything but `supported` gets a warning before dependency installs, builds and starts. |

Architectures come from `gpu-db/archs.tsv` (e.g. `bmg-g21`, `acm-g10`, `sm_89`,
`gfx1100`). That is the same value the installer writes to `gpus.toml`.

## `deps.toml` + `helpers/deps.sh`

```toml
[[dep]]
id        = "oneapi"                 # deps.sh check|install|remove oneapi
name      = "Intel oneAPI 2026.2 …"
vendors   = ["intel"]                # "*" = any
archs     = ["*"]                    # e.g. ["bmg-g21", "bmg-g31"]
platforms = ["wsl", "linux"]
sudo      = true                     # the UI suspends so sudo can prompt
notes     = "…"
```

The CLI shows only the entries that apply to the selected GPU and platform.
`deps.sh` sources `lib/deps.sh` and dispatches to
`dep_<id>_check|install|remove`; `-` in the id becomes `_` in the function name.
Shared dependencies (Intel GPU runtime, oneAPI, CUDA toolkit, ROCm, build tools)
live in `lib/deps.sh`, so two engines that need the same runtime check the same
thing. Pin versions there.

`check` prints one status line and exits 0 when installed.

## `helpers/engine.sh` contract

The CLI calls the helper with this environment:

| Variable | Value |
|---|---|
| `ENGINE_SRC` | Source and build directory (from `config.toml` or `default_src`). |
| `MODELS_DIR` | The user's models folder. |
| `GPU_VENDOR`, `GPU_ARCH`, `GPU_PCI`, `GPU_NAME`, `GPU_VRAM_GIB` | The selected GPU from `gpus.toml`. Select the device by `GPU_PCI`, never by index 0. |
| `GPU_CARD` + card `[env]` | The matching card header `gpu-db/cards/<card>.toml` and its driver-quirk env. |
| `LOG_DIR` | `engines/<id>/logs`. |
| model env | The `[env]` table of the preset's model manifest, with `{models}` expanded. |
| preset env | The preset's `env` table. Overrides the model env. |
| `PORT` | For `serve`: the port to listen on (public port + 1 behind the CLI's proxy). |

| Command | Must |
|---|---|
| `info` | Print `KEY=VALUE` lines: `PORT HOST SESSION ENGINE_DIR BIN MODEL_DIRS LOG_FILE MODEL`. Fast, no side effects. |
| `version` | Print the installed version (`git describe --tags --always`), or exit 1 when not installed. |
| `install <ref>` | Fetch, check out `<ref>` (a release tag, branch or commit) and build it for `GPU_VENDOR`/`GPU_ARCH`. No sudo. Non-zero exit on failure. Upgrades and rollbacks both call this, and only the active build is kept. |
| `serve` | Run the server in the foreground on `HOST:PORT`, `exec`'d so signals reach it. |
| `uninstall [-y]` | Delete the source, build and logs. Never models or system packages. |
| `start` `stop` `status` `check` `bench` `download` `models verify` | Optional, for standalone use and `method = "helper"` models. |

The helpers also read `~/.config/ik-local-ai/{config,gpus}.toml` through
`lib/common.sh` (`ik_conf`, `ik_gpu`, `ik_engine_src`), so they work without
the CLI too.

## GPU profiles

Card facts live in one place, the **card header** `gpu-db/cards/<card>.toml`
(template: `gpu-db/cards/_template.toml`). A profile folder
`gpu-profiles/<card>/` must have a header with the same id, or it is skipped
with a warning. Engines get the card through `GPU_VENDOR`, `GPU_ARCH`, `GPU_PCI`,
`GPU_NAME`, `GPU_VRAM_GIB`, `GPU_CARD` and the header's `[env]`.

```toml
# gpu-db/cards/intel-arc-pro-b60.toml
[card]
name = "Intel Arc Pro B60"
vendor = "intel"
archs = ["bmg-g21"]
pci_ids = ["8086:e211"]        # an exact PCI match beats an arch match
vram_gib = 24
bandwidth_gbs = 456
verified = true
```

`gpu-profiles/<card>/_default.toml`:

```toml
[profile]
default_preset = "xe-agents"

[[preset]]
id = "xe-agents"               # unique across all engines (--preset <id>)
name = "Agents · 4 slots · 128K"
model = "qwen4-35b-a3b-xebit4.3"
description = "…"
env = { MAX_SEQ = "131072", MAX_CONCURRENT = "4" }
# optional, measured on this card (single stream); used by Recommended and Safeguards
decode_tps  = 104
prefill_tps = 4800
uses        = ["agents", "coding", "parallel"]   # agents coding chat reasoning long-context vision parallel
```

- **Matching:** the selected GPU's card id (`profile` in gpus.toml) first, then an exact PCI id, then vendor + arch.
- **Overrides:** `_custom.toml` has the same format (`[profile]` optional). A preset with the same `id` replaces the default; a new `id` adds a preset.
- **Editing:** the UI creates the file from a copy of the default preset (Engines → Customize presets).
- **Curated profiles:** these are meant to move to their own repository; only the `_default.toml` files would come from there.
- **New profile:** start from `engines/_template.gpu-profile.toml`.

## Model manifests

```toml
[model]
id = "qwen4-35b-a3b-xebit4.3"
name = "…"
family = "Qwen4-35B-A3B"       # base model: model provider ids are <family>-<preset id>
arch = "qwen4moe"              # model card for the Ollama / LM Studio listings:
params = "35B-A3B"             #   architecture, parameter label, quantization,
quant = "XeBit4.3"             #   bits per weight, file format, publisher
bits = 4.3
format = "safetensors"
capabilities = ["tools", "reasoning"]   # what the model can do on this engine (vision: see `vision`)
# thinking = "always"          # reasons on every request ("off-by-default": only when asked)
# features_off = ["json_schema", "json_object"]   # engine [provider] features this model lacks
vision = ["{models}/Qwen4-35B-A3B-XeBit4.3/qwen4_vision.safetensors"]  # image input when these exist
size_gib = 35.6
min_vram_gib = 20
min_ram_gib = 32
method = "hf"                  # or "helper": engine.sh download / models verify

[[source]]                     # method = "hf"
repo = "SergiioB/Qwen4-35B-A3B-XeBit4.3"
dest = "Qwen4-35B-A3B-XeBit4.3"   # under the models folder
include = ["*"]                # globs on repo paths

[env]                          # passed to serve; {models} = models folder
MODEL_DIR = "{models}/Qwen4-35B-A3B-XeBit4.3"
```

- **`hf` download:** files come from Hugging Face. Downloads resume and are size-checked; Verify also checks the sha256 against Hugging Face's LFS hash.
- **`helper` method:** for models that need post-processing (llama.cpp's engram table). List what they occupy in `paths = [...]`.
- **Model provider:** `family` names the base model in `/v1/models` (ids like `qwen4-35b-a3b-xe-agents`, names like `Qwen4-35B-A3B · Agents · …`); without it, the part of `name` before ` · ` is used. `vision` lists the files that make image input work (a vision tower, an `mmproj`); the model is advertised as `text+image` only when all of them exist and the preset doesn't set `VISION=0`.
- **Per-model limits:** an engine runs several model families, and not every family gets every feature. `capabilities` says what *this model on this engine* does natively, `features_off` removes engine features, and `thinking = "always"` marks a model whose reasoning can't be switched off. The provider advertises exactly that and refuses the rest with a 400 before loading anything.
- **Tools for every model:** when `capabilities` lacks `tools` (Inkling-2 on xe-serve), the provider does tool calling itself through the prompt (`tool_mode` `prompt`, see `cli/README.md`). Set `tool_mode = "prompt"` to use that even on an engine with native tools, or `tool_mode = "off"` to refuse tools for a model.
- **Model-specific engine settings** go in `[env]` too (e.g. Gemma-4's `MAX_ALLOC_MB`, see below).
- **Shared files:** manifests can share files. Deleting one keeps files that another downloaded manifest still uses.

## xe-serve: models other than Qwen4

`helpers/engine.sh` reads `model_type` from `MODEL_DIR/config.json`:

| Family | Manifest | Engine settings |
|---|---|---|
| Qwen4 (`qwen4_moe`) | `qwen4-35b-a3b-xebit4.3*` | n-gram table (`PLE_*`), `MTP_K`, `PREFILL_SLICE`, `MAX_CONCURRENT` up to the KV pool, `KV_QUANT` |
| Gemma-4 (`gemma4`) | `gemma-4-26b-a4b-int4` | `SUFFIX_DRAFT` (exact n-gram drafting), `KV_DTYPE`, `MAX_ALLOC_MB = 2048` |
| Inkling-2 (`inkling2_loop`) | `inkling-2-mini-nvfp4` | `DSPARK` (built-in drafter depth) |

- **Concurrency:** xe-serve batches slots on Qwen4 only, so Gemma-4 and Inkling-2 presets set `MAX_CONCURRENT = 1`.
- **`MAX_ALLOC_MB`:** under WSL the driver caps one GPU buffer at 1 GiB, and Gemma-4 26B's embedding table is 1.38 GiB. The setting exports the compute runtime's `OverrideMaxMemAllocSizeMb` debug key (with `NEOReadDebugKeys=1`); keep it below 4096.
- **`./engine.sh args`** prints the xe-serve command line a preset would run, without starting anything.

## Adding an engine

1. Copy an existing module, or start from `strata/` with `scaffold = true`.
2. Fill in `engine.toml` (the support matrix is the important part) and `deps.toml`.
3. Implement `helpers/engine.sh` per the contract above.
4. Add a manifest under `models/` and a profile under `gpu-profiles/<card>/` (the card needs a header in `gpu-db/cards/`).
5. Check it with `ik-local-ai-cli --list engines` and `--list presets`, then install it from the UI.
