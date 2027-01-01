# Engine modules

Every inference engine is a self-contained module in `engines/<id>/`. The CLI
(`ik-local-ai-cli`) discovers modules by their `engine.toml`. It never contains
engine-specific logic, so adding or restructuring an engine means editing only
its folder.

- [Adding an engine](#adding-an-engine)
- [`engine.toml`](#enginetoml)
- [Dependencies](#depstoml--helpersdepssh)
- [The helper program](#helper-contract)
- [Patches](#patches)
- [GPU profiles](#gpu-profiles)
- [Model manifests](#model-manifests) and [their safeguards](#safeguards-in-a-model-manifest)
- [Guided model setup](#guided-model-setup-setup): [catalog](#model-catalog), [repositories](#repositories)

```
engines/<id>/
├── engine.toml                 metadata, GitHub source, GPU support matrix
├── deps.toml                   system dependencies per vendor / arch / platform
├── helpers/
│   ├── engine.py               install <ref> · version · info · serve · start/stop/status · uninstall
│   └── deps.sh                 check | install | remove <dep-id>
├── gpu-profiles/<card>/
│   ├── _default.toml           curated presets (shipped; replaced on updates)
│   └── _custom.toml            older home of the user's presets (still read; new ones go to ~/.config/ik-local-ai/profiles/)
├── models/<model-id>.toml      model manifests (weights live in the user's models folder)
├── patches/*.patch             source patches listed in engine.toml (optional)
└── logs/                       engine.log (history, rotated), server.log, install.log, models.log (git-ignored)
```

## Adding an engine

1. Copy an existing module and set `scaffold = true` until it runs.
2. Fill in `engine.toml` (the support matrix is the important part) and `deps.toml`.
3. Write `helpers/engine.py` per [the contract](#helper-contract).
4. Add a manifest under `models/` and a profile under `gpu-profiles/<card>/` (the card needs a header in `gpu-db/cards/`).
5. Check it with `ik-local-ai-cli --list engines` and `--list presets`, then install it from the UI.

## `engine.toml`

| Key | Meaning |
|---|---|
| `[engine] id, name, summary, homepage` | Identity, as shown in the UI. |
| `helper`, `deps_helper` | Paths to the two helper scripts, relative to the module. |
| `[metrics] path` + names | Live statistics: where the Prometheus text is (default `/metrics`) and the engine's metric name for each dashboard key (`live_tokens`, `gen_tokens`, `decode_tokens`, `decode_seconds`, `prefill_tokens`, `prefill_seconds`, `prompt_tokens`, `cached_tokens`, `running`, `waiting`, `drafted`, `accepted`, `failed`). Leave out what the engine lacks; no `[metrics]` = no live statistics. |
| `health` | Path polled until the server is ready. |
| `default_port` | The engine's public port. With the CLI, the wake proxy listens here and the engine on port + 1. |
| `default_src` | Where `install` clones and builds. `{data}` is `~/.local/share/ik-local-ai`. Users can override it per engine in `config.toml`. |
| `platforms` | Where the helper works: `linux`, `wsl`, `windows`. Default: `["linux", "wsl"]`. Elsewhere the engine is shown as unsupported. For `windows`, `install` gets a ready-made program with `prebuilt()`; there are no dependencies to install. |
| `priority` | Preferred engine when several fit the GPU (higher wins). |
| `scaffold` | `true` means listed but not installable or runnable. |
| `[provider] context_env`, `context_default`, `slots_env` | How presets show up in the model provider's `/v1/models`: the env var holding the per-request context length (fallback `context_default`) and the parallel slot count. |
| `[provider] features` | What the engine's HTTP server does, as verified through the provider: `chat`, `completions`, `responses`, `messages`, `count_tokens`, `tokenize`, `tools`, `json_schema`, `json_object`, `logprobs`, `reasoning`, `min_p`, `repeat_penalty`, `embeddings`, `rerank`. Endpoints and capabilities the engine lacks are refused or not advertised. |
| `[provider] served_model` | `true` when the engine answers only to its own model name (Strata): the provider reads it from the engine's `/v1/models` and rewrites `model` before forwarding. |
| `[provider] reasoning_efforts`, `live_caps`, `live_efforts` | The `reasoning_effort` values the engine accepts (low → high, plus its "off" word). `live_caps` is a GET path whose JSON has the live list at the dotted key `live_efforts`, read once a model is loaded. Requests are mapped onto these levels. `live_default` is the dotted key of the model's default effort. |
| `[provider] broken_errors` | Texts in the engine's error replies that mean the loaded model is damaged; the provider then restarts the engine. |
| `[build] isolated` | `true`: every version is built in its own folder (a new, empty `ENGINE_SRC`) in a sandbox and load-tested before it becomes active. `install` may then only write to `ENGINE_SRC`. |
| `[build] disk_gib`, `activate` | Free disk space a build needs; `activate = true` calls the helper's `activate` after a switch, for things outside `ENGINE_SRC`. |
| `[[patch]] id, name, files, replaces, platforms, vendors, archs, notes` | Source patches for builds, see [Patches](#patches). |
| `[headroom] vram` | `"engine"`: the helper passes `IK_VRAM_RESERVE_MB` on to an engine that keeps it free. `"share"`: the engine fills the card, and the helper keeps it within `IK_VRAM_ROOM_MB`. `"check"` (default): only checked before a load. |
| `[source] github` | `owner/repo`. Its releases are the versions users can install or roll back to; release notes are the changelog. |
| `prereleases` | Also offer prereleases (llama.cpp publishes every build as one). |
| `broken` | Releases that aren't offered, per make of graphics card: `{ intel = ["v0.2.48"] }`. Say why in a comment, and check it again with each new release. |
| `build_time` | Shown before the user accepts a build. |
| `[[support]] vendor, archs, status, notes` | GPU support matrix. The **first** entry that matches the selected GPU's vendor and arch wins (`"*"` = any). `status` is `supported`, `experimental` or `unsupported`; anything but `supported` gets a warning before dependency installs, builds and starts. |

Architectures come from `gpu-db/archs.tsv` (e.g. `bmg-g21`, `acm-g10`, `sm_89`,
`gfx1100`). That is the same value the installer writes to `gpus.toml`.

## `deps.toml` + `helpers/deps.sh`

```toml
[[dep]]
id        = "oneapi"                 # deps.sh check|install|remove oneapi
name      = "Intel oneAPI compiler …"
vendors   = ["intel"]                # "*" = any
archs     = ["*"]                    # e.g. ["bmg-g21", "bmg-g31"]
platforms = ["wsl", "linux"]
sudo      = true                     # the UI suspends so sudo can prompt
notes     = "…"
[dep.not_needed]                     # optional: platforms where nothing has to be installed, and why
wsl = "it is the Windows driver"
```

The CLI shows only the entries that apply to the selected GPU and platform. An entry that is
`not_needed` there is shown as such, never counts as missing and can't be installed from the CLI.
Let its `install` refuse too when it would do harm.
`deps.sh` sources `lib/deps.sh` and dispatches to
`dep_<id>_check|install|remove`; `-` in the id becomes `_` in the function name.
Dependencies that several engines need (Intel GPU runtime, NVIDIA driver, build tools)
live in `lib/deps.sh`, so they check the same thing; the ones of a single engine are in its
own `helpers/deps.sh`. Install unversioned packages there, so an `apt upgrade` moves everything a
build needs together, and let `check` look for the files a build uses (compiler,
headers), not only package names.

`check` prints one status line and exits 0 when installed.

## Helper contract

`helper` in `engine.toml` names the program that installs and runs the engine. New ones are written in Python as
`helpers/engine.py`: a subclass of `Helper` (`cli/localai_cli/helper.py`), which brings `start`, `stop`, `status`, the logs, the choice
of the card, the checkout and the patches. The engine adds `info` and one `cmd_<command>` for each of its other commands.

- **Standard library only.** The CLI runs the helper with its own Python; by hand it runs with the system's (3.11 or newer).
- **Ask `HOST` (`cli/localai_cli/platforms/`) about the operating system:** processes, ports, locks, memory. `HOST.id` is `linux`,
  `wsl` or `windows`. Delete with `safe_rm`, and read files that others replace with `HOST.read_text`. Don't read `/proc` or test for WSL2 in another way.

The CLI calls the helper with this environment:

| Variable | Value |
|---|---|
| `ENGINE_SRC` | Source and build directory (from `config.toml` or `default_src`). |
| `MODELS_DIR` | The user's models folder. |
| `GPU_VENDOR`, `GPU_ARCH`, `GPU_PCI`, `GPU_NAME`, `GPU_VRAM_GIB` | The selected GPU from `gpus.toml`. Select the device by `GPU_PCI`, never by index 0. |
| `GPU_NTH` | 0, 1, ...: which of several cards with the same `GPU_PCI`. `Helper.nth` picks it from a list. |
| `GPU_CARD` + card `[env]` | The matching card header `gpu-db/cards/<card>.toml` and its driver-quirk env. |
| `LOG_DIR` | `engines/<id>/logs`. |
| model env | The `[env]` table of the preset's model manifest, with `{models}` expanded. |
| preset env | The preset's `env` table. Overrides the model env. |
| `PORT` | For `serve`: the port to listen on (public port + 1 behind the CLI's proxy). |
| `IK_PATCHES` | For `install`: the patches to apply, picked by the CLI. Pass them to `apply_patches`. |
| `ENGINE_SEED` | For `install`: an older checkout whose git history can be copied (`git_checkout` does). |
| `IK_VRAM_RESERVE_MB`, `IK_RAM_LIMIT_MB` | For `serve`: VRAM to keep free (only when the user set it), and the RAM limit the engine runs under. |
| `IK_VRAM_ROOM_MB` | For `serve`, with `[headroom] vram = "share"`: what the engine may take of the card now. Missing when it isn't known. |
| `IK_ACTIVITY_BY_CLI` | `1` when the CLI runs the helper: the CLI writes the activity-log line itself. |

| Command | Must |
|---|---|
| `info` | Print `KEY=VALUE` lines: `PORT HOST SESSION ENGINE_DIR BIN MODEL_DIRS LOG_FILE MODEL`. Fast, no side effects. |
| `version` | Print the installed version (`git describe --tags --always`), or exit 1 when not installed. |
| `install <ref>` | Fetch, check out `<ref>` (a release tag, branch or commit) and build it for `GPU_VENDOR`/`GPU_ARCH`. No sudo. Non-zero exit on failure. Must work in an empty folder. With `isolated` every version gets its own; otherwise upgrades and rollbacks run in place. |
| `serve` | Run the server in the foreground on `HOST:PORT`, `exec`'d so signals reach it. |
| `uninstall [-y]` | Delete the source, build and logs. Never models or system packages. |
| `start` `stop` `status` `check` `bench` `download` `models verify` | Optional, for standalone use and `method = "helper"` models. |
| `repo <owner/name> <revision>` | Engines with `[setup] repos = true`: print what the engine can run from a Hugging Face repository as JSON (*Repositories* below). Reads headers, never weights. |
| `prepare` | Engines with `[setup] prepare = true`: runs after a model's download with the model's env. Converts what the engine can't load as published; does nothing when there is nothing to do. Non-zero exit: the download counts as failed. Lines `status <text>` and `progress <0..1> left <seconds>` are shown as its progress. |
| `catalog` | Engines with `[setup] models = "catalog"`: print the installed build's model list as JSON (format below). Loopback only; leaves nothing running. |

The helpers also read `~/.config/ik-local-ai/{config,gpus}.toml`, so they work without
the CLI too. Run by hand, `install`, `uninstall` and `download` add a line with the result to the
activity log, and their output also goes to the engine log `logs/engine.log`, like that of a server
started with `start`. `Helper` does this. End with `raise Fail("...")`, or print failures as `error: <what went wrong>` on
stderr: the CLI shows the last such line as the cause of a failed job or a crash. The log format
and how to interpret it: [docs/ENGINE-LOGS.md](../docs/ENGINE-LOGS.md).

## Patches

An engine can need a fix that only matters on one platform or GPU. Put the diff in `patches/` and declare it:

```toml
[[patch]]
id        = "wsl-large-blocks"
name      = "Large GPU memory blocks on WSL2"        # shown in the install dialog
files     = ["patches/wsl-large-blocks.patch"]       # variants for other versions may follow, newest first
platforms = ["wsl"]                                  # wsl | linux | *  (detected by the CLI)
vendors   = ["intel"]                                # and archs, like dependencies
notes     = "What it is for, in one or two sentences."
```

- **One file per problem,** so each can be turned off, updated or deleted alone. Every patch must apply without the others.
  When you split or rename one, list the old id in `replaces = [...]`: builds that have it then don't need a rebuild.
- Driver settings aren't patches. The ones engines share are in `Helper` ([overview](../docs/WSL2.md#where-the-fixes-are-in-the-code)).
- The CLI picks the patches for the platform and the selected GPU. Each one is on by default and has an on/off
  row in the install dialog (`engine install --without ID` / `--with ID`); the choice is remembered.
- `install` calls `apply_patches(checkout, engine_id)` right after the checkout. If the lines around a change
  moved, it is merged. **A patch that doesn't fit fails the build**, and the active version stays.
- Make diffs with one line of context (`git diff -U1`), next to lines upstream rarely changes. An unrelated line added beside
  the change then doesn't break the patch. Check it on the oldest and newest version you support, and load a model with it.
- Applied ids are recorded in the build (`.ik-patches`). When the active build lacks one, Engine settings offers
  to rebuild.
- A model that can't run without a patch lists it in its manifest: `needs_patches = ["wsl-large-blocks"]`. It is
  then refused with an explanation, only where the patch applies.
- Remove a patch once upstream has the fix, and say so in the changelog.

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
id = "xe-agents"               # unique per card (--preset <id> picks the selected GPU's)
name = "Agents"                # what the preset is for; the title is built from data
model = "qwen4-35b-a3b-xebit4.3"
description = "MTP depth 3; prefill is sliced so subagents keep decoding."   # only what is specific to it
env = { MAX_SEQ = "131072", MAX_CONCURRENT = "4" }
# optional, measured on this card (single stream); used by Recommended and Safeguards
decode_tps  = 104
prefill_tps = 4800
uses        = ["agents", "coding", "parallel"]   # agents coding chat reasoning long-context vision parallel
```

- **Titles** are the same for every preset, built from data:
  `<model> · <context> · <quant> · <slots>`, e.g. `Qwen4-35B-A3B · 128K · XeBit4.3+INT8 · 4 slots`
  (context from the engine's `context_env`, quant from the manifest's `quant` or `[fit] label`,
  slots from `slots_env`). The UI and the model provider show this title; `name` is shown
  as the preset's purpose. If two presets of one card get the same title, `name` is appended.
- **Description standard:** one to three sentences about **this preset only**: why its
  settings, what it is good for, measurements that have no field (e.g. total speed with 4
  chats). Don't repeat what is generated from data: capabilities (tool calling, reasoning,
  vision, JSON mode, from the manifest and engine), context and slots, memory and whether it
  fits comfortably (`vram_gib` or the manifest's `[fit]`), speed (`decode_tps`,
  `prefill_tps`) and where the weights come from (`[[source]]` or `origin`).
- **Comfortable fit:** a curated preset should stay within 88 % of the card's VRAM
  (measured `vram_gib`, else the `[fit]` estimate). One that goes over is flagged in the
  UI; keep it only as an explicit long-context variant and say so in its description.
- **Matching:** the selected GPU's card id (`profile` in gpus.toml) first, then an exact PCI id, then vendor + arch.
  Among equal matches the largest `vram_gib` class that fits the GPU wins (an unknown 20 GB card
  gets the 16 GB presets, never the 24 GB ones).
- **Memory classes:** `[profile] cards = ["nvidia-rtx-3090", ...]` lets one profile folder serve
  several cards of the same memory; each listed card needs its header in `gpu-db/cards/`. The NVIDIA
  and AMD profiles are classes (12/16/24/32 GB) and their presets are *estimates*: no `vram_gib` or
  speeds until measured ([TESTING-GPUS.md](TESTING-GPUS.md)).
- **Your presets:** `~/.config/ik-local-ai/profiles/<engine>/<card>.toml`, same format (`[profile]` optional).
  - A preset with the same `id` replaces the default; a new `id` adds one.
  - They also work for cards without a curated profile. The card header can then be in `~/.config/ik-local-ai/cards/`.
  - The older `gpu-profiles/<card>/_custom.toml` is still read.
- **Editing:** the guided model setup writes presets there (Model setup view, `ik-local-ai-cli model preset`);
  Model profiles → a profile → *Customize…* or *Edit as text…* changes one (`ik-local-ai-cli profile set`).
- **Curated profiles:** these are meant to move to their own repository; only the `_default.toml` files would
  come from there.
- **New profile:** start from `engines/_template.gpu-profile.toml`.

## Model manifests

```toml
[model]
id = "qwen4-35b-a3b-xebit4.3"
name = "…"
family = "Qwen4-35B-A3B"       # base model: the provider groups profiles by it
arch = "qwen4moe"              # model card for the Ollama / LM Studio listings:
params = "35B-A3B"             #   architecture, parameter label, quantization,
quant = "XeBit4.3"             #   bits per weight, file format, publisher
bits = 4.3
format = "safetensors"
capabilities = ["tools", "reasoning"]   # what the model can do on this engine; add "vision" when the
                                        # checkpoint itself carries a vision tower the engine runs
                                        # (separate projector/vision files go in `vision`)
# thinking = "always"          # reasons on every request ("off-by-default": only when asked)
# features_off = ["json_schema", "json_object"]   # engine [provider] features this model lacks
vision = ["{models}/Qwen4-35B-A3B-XeBit4.3/qwen4_vision.safetensors"]  # image input when these exist
size_gib = 35.6
min_vram_gib = 20
min_ram_gib = 32
method = "hf"                  # or "helper": the helper's download / models verify
features = ["mtp", "parallel", "kv-quant"]   # which [[setup.param]] apply (their `needs`)
# license = "apache-2.0"

[[source]]                     # method = "hf"
repo = "SergiioB/Qwen4-35B-A3B-XeBit4.3"
dest = "Qwen4-35B-A3B-XeBit4.3"   # under the models folder
include = ["*"]                # globs on repo paths
# revision = "4.17bpw_h5_ng8"  # a branch/tag/commit instead of main (EXL3 repos keep sizes on branches)
# exclude = ["ngram_embedding.safetensors"]

# temporary = true             # only needed to make the model ([convert]); the user can delete it afterwards

# [convert]                    # the helper's `prepare` makes the model from the sources, with the GPU for itself
# to   = "My-Model-EXL3-4bpw"  # folder it makes; the model is there once this is complete
# note = "Takes 3 hours."      # shown before the download

# [defaults]                   # env the engine recommends for this model; the setup starts from it
# MAX_SEQ = "131072"

[env]                          # passed to serve; {models} = models folder
MODEL_DIR = "{models}/Qwen4-35B-A3B-XeBit4.3"

# origin = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF"   # where the weights come from, for
#                               method = "helper" manifests (otherwise taken from [[source]])

[fit]                          # memory model for Recommended: VRAM = gpu_gib + kv_kib_per_token x context
gpu_gib          = 17.87       # VRAM the engine uses before any context (measure it: see below)
file_gib         = 19.04       # this quant's files that go on the GPU (overhead = gpu_gib - file_gib)
host_gib         = 19.37       # what stays in host RAM (n-gram/engram tables, CPU-side embeddings)
kv_kib_per_token = 20          # KV cache per token, one sequence, the engine's default KV type
max_context      = 262144      # model / engine limit
# read_gib       = 14.8        # dense models: GPU weights read for one token (MoE: taken from params "35B-A3B")
layers           = 40          # for offload advice on engines with cpu_offload
uses             = ["agents", "coding", "chat", "reasoning", "long-context", "vision", "parallel"]
# label = "XeBit4.3 + INT8 table"   # when two manifests of a family share `quant`

[[fit.quant]]                  # other published quantizations for this engine (no manifest yet)
name     = "XeBit4.9"
file_gib = 21.54               # GPU files; the overhead above is added
repo     = "SergiioB/Qwen4-35B-A3B-XeBit4.9"
```

- **`[fit]`:** measure `gpu_gib` and `kv_kib_per_token` by loading the model at two
  context lengths and fitting a line to the VRAM in use (the engine's log, or the
  Windows GPU counters on WSL), and add the measurement to `REFERENCES.MD`. Without
  `[fit]` a model is listed as *Doesn't fit* with "no memory data".
- **Engines that can keep weights in host RAM** name the env var in `engine.toml`
  (`[engine] cpu_offload = "CPU_MOE"`); Recommended then suggests a value for
  models that only partially fit.
- **Engine `[fit]`** (in `engine.toml`): `context_per_slot` (the context setting is per
  slot, so the KV cache holds context x slots), `kv_env` (the env var choosing the KV
  type) and `kv_scale` (KV size per type, relative to the default). Preset memory
  estimates use them. `adaptive = true` (Strata) means the engine sizes its expert cache
  to the card: a model fits when VRAM covers its `[fit]` minimum (`file_gib` +
  `overhead_gib`) and host RAM holds `host_gib`.
- **Not measured yet:** leave out `gpu_gib` and give `overhead_gib` (compute buffers etc.,
  default 0.75) and a `kv_kib_per_token` estimate (2 × full-attention layers × KV heads ×
  head dim × bytes per element, from `config.json`); the UI marks the numbers *estimated*.
- **`vendors`** (`[model]`): the GPU makes this model runs on with this engine (Strata's
  Qwen3.6 and Inkling families: `["nvidia", "amd"]`); empty = all.
- **llama.cpp, any GGUF:** `[env] MODEL_FILE` (the first shard of a split GGUF) and
  `MMPROJ_FILE` (vision projector), downloaded with `method = "hf"`. Sampling then comes
  from the GGUF (`SAMPLING=model`); extra flags go in `EXTRA_ARGS`. Without `MODEL_FILE` the
  helper serves its Qwen4 model (engram table, MTP, Qwen sampling).
- **`hf` download:** files come from Hugging Face. Downloads resume, and a file gets its name once its size
  and Hugging Face's LFS sha256 match (`<file>.<version>.part` until then). Verify checks them again.
- **`helper` method:** for models that need post-processing (llama.cpp's engram table). List what they occupy
  in `paths = [...]`.
- **Names in the provider:** `family` is the base model in `/v1/models`. Without it, the part of `name` before ` · ` is
  used. Ids are the preset title as a slug.
- **Images:** `vision` lists the files that image input needs (a vision tower, an `mmproj`). The model is offered as
  `text+image` only when all of them exist and the preset doesn't set `VISION=0`.
- **What a model can do:** an engine runs several families, and not every family gets every feature.
  - `capabilities`: what *this model on this engine* does natively.
  - `features_off`: engine features it lacks.
  - `thinking = "always"`: its reasoning can't be switched off. `"off-by-default"`: it reasons only when asked, which a
    preset with `REASONING = "on"` makes the provider do.
  - Presets turn images and reasoning off with `VISION = "0"` and `REASONING = "off"`.
  - The provider advertises exactly this, and refuses the rest with a 400 before loading anything.
- **Tools for every model:** when `capabilities` lacks `tools` (Inkling-2 on xe-serve), the provider calls tools
  through the prompt (see [cli/README.md](../cli/README.md#how-requests-are-adapted)). `tool_mode = "prompt"` does that
  even on an engine with native tools; `tool_mode = "off"` refuses tools.
- **Model-specific engine settings** go in `[env]` too (e.g. Gemma-4's `MAX_ALLOC_MB`).
- **Shared files:** manifests can share files. Deleting one keeps files that another downloaded manifest still uses.
- **Models you add** with the guided setup are manifests in `~/.config/ik-local-ai/models/<engine>/<id>.toml`
  (same format, `origin` user); an id that a curated manifest already uses is skipped with a warning.

### Safeguards in a model manifest

A model that needs other limits than the rest can say so. Every key is optional. The user's own values for the model
win over these, and these over the values for the engine and for all models (`cli/localai_cli/safeguards.py` has the table):

```toml
[safeguards]
vram_free_gib = 2.0     # GiB, "auto" or 0 = off; ram_free_gib the same for host RAM
enforce       = true    # refuse loads that leave less, unload when memory runs short; sustain_s = for how long
stall_min     = 20      # longest pause inside a reply, 0 = off; first_min = longest wait for the first text
selftest      = true    # test this model when it may be damaged (off by default); noise = unreadable or empty text
```

## Guided model setup (`[setup]`)

How an engine finds models and which settings the setup offers (steps for people and agents:
[docs/MODEL-SETUP.md](../docs/MODEL-SETUP.md)):

```toml
[setup]
models  = "gguf"          # gguf: any GGUF on Hugging Face · catalog: the build's own list · manifests: curated only
catalog = "catalog.json"  # models = "catalog": the shipped list (helper `catalog` refreshes it)
repos   = true            # also takes Hugging Face repositories: the helper's `repo` says what runs
search  = ["exl3", ""]    # Hugging Face tags to search for, best first ("" = any; default "gguf")
prepare = true            # run the helper's `prepare` after a download

[setup.model_env]         # models = "gguf": env var that receives each downloaded file
model  = "MODEL_FILE"
vision = "MMPROJ_FILE"    # offered when the repo has mmproj-*.gguf
mtp    = "MTP_FILE"       # offered when the repo has mtp-*.gguf

[[setup.param]]           # one per setting, in order; values are env vars of the preset
id      = "context"
label   = "Context per request"
env     = "CTX"
kind    = "context"       # context | int | bool | choice | text
affects = "context"       # context | slots | kv | offload: what the memory estimate uses it for
# choices = ["q8_0", "f16"]   min = 1   max = 8   default = "1"
# needs   = "mtp"         # shown only for models with this feature/capability (mtp, vision, offload, reasoning, …)
# help    = "…"
```

- **Engine `[fit] max_buffer_gib` / `max_buffer_note`:** the largest single GPU buffer the engine
  handles on this platform. The setup compares the model's embedding table (vocab × hidden × 2,
  from its metadata) and warns before the download, except for the architectures in `max_buffer_ok`.
- **Engine `[fit] kv_bytes`:** bytes per KV element with the default KV type (q8_0 = 1.0625, bf16 = 2). The setup
  estimates `kv_kib_per_token` from the model's own metadata (GGUF header or `config.json`) [ref: gguf-spec]. Sliding-window,
  hybrid and shared-KV layers are counted apart.
- **Engine `[fit] host_tensors` / `expert_host_env`:** for the memory map: a regular expression for the
  tensors the engine keeps in host RAM, and the env var that holds the GiB of experts moved there.
- **Safe defaults** come from the parameters, then the model's `[defaults]`, then the machine:
  - the largest context that stays within 88 % of VRAM, at most 128K;
  - one request at a time;
  - CPU offload only when the weights don't fit;
  - features on when their files exist.

### Model catalog

`catalog.json` (shipped, regenerated by `tools/update-catalogs.sh`) and the copy the CLI keeps in
`~/.local/share/ik-local-ai/engines/<id>/catalog.json` after every install or update:

```json
{"format": 1, "engine": "xe-serve", "engine_version": "0.15.0", "generated": "2026-12-17",
 "generated_on": "Intel Arc Pro B60 (24 GB)", "source": "…",
 "models": [{
   "id": "qwen4-35b-a3b-exl3-365", "name": "Qwen4-35B-A3B · EXL3 3.65", "family": "Qwen4-35B-A3B",
   "quant": "EXL3 3.65", "format": "exl3", "description": "…", "badge": "Alternative",
   "capabilities": ["tools", "reasoning"], "features": ["mtp", "parallel", "kv-quant"],
   "sources": [{"repo": "…", "revision": "…", "include": ["*"], "exclude": [], "dest": "…", "size_gib": 15.3}],
   "env": {"MODEL_DIR": "{models}/…"}, "defaults": {"MAX_SEQ": "131072"},
   "fit": {"vram_gib": 15.3, "at_context": 131072, "host_gib": 19.4, "file_gib": 15.3},
   "options": [{"id": "table", "label": "…", "choices": [
       {"id": "default", "label": "…", "sources": […], "env": {…}, "host_gib": 19.4, "default": true}]}],
   "fits_here": true}]}
```

`fit.vram_gib` at `fit.at_context` is the engine's own number; with the KV estimate from the
model's `config.json` it gives the overhead. `options` are files the user chooses between (an
n-gram/engram table size); each choice adds its sources, env and memory. Paths use `{models}`.

### Repositories

The helper's `repo <owner/name> <revision>` prints one of:

```json
{"models": [{"id": "…", "name": "…", "quant": "…", "sources": […], "env": {…}, "fit": {"file_gib": 15.3}, "notes": ["…"]}]}
{"branches": [{"name": "4.00bpw", "size_gib": 7.8}]}
{"error": "it holds GGUF files, which this engine can't read"}
```

`models` entries have the format of the catalog; `notes` are shown before anything is downloaded. `branches`: the
repository keeps each size on its own branch, and the user picks one. `error` is shown to the user after the
repository's name, so say what to do instead.

An engine that makes a model from what was downloaded adds `convert = {"to": "<folder>", "note": "<what it takes>"}` to the
entry and `"temporary": true` to the sources it doesn't need afterwards, and does the work in the helper's `prepare`.
