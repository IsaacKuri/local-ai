# Model setup

Add a model to an engine, check that it fits your GPU, download it and make a preset for your
card. The terminal UI (**✚ Model setup**) and the command line (`ik-local-ai-cli model …`) run the
same steps with the same code (`cli/localai_cli/modelsetup.py`), so a person and an agent get the
same result.

## For agents: the short version

To install engines and then *tune* a model's speed and capabilities with measured trials, see
[AI-TUNING.md](AI-TUNING.md); this page covers adding models.

Every command takes `--json` and exits 0 on success, 1 on an error (the message is on stderr,
as `{"error": …}` with `--json`).

```bash
ik-local-ai-cli model engines --json                         # 1. engines, their setup mode and settings
ik-local-ai-cli model list xe-serve --json                   # 2a. catalog/curated models with their fit
ik-local-ai-cli model search "gemma-4-E4B" --json            # 2b. gguf engines: Hugging Face repos
ik-local-ai-cli model files unsloth/gemma-4-E4B-it-GGUF --json   #   its quantizations, options and fit
ik-local-ai-cli model add llama-cpp unsloth/gemma-4-E4B-it-GGUF:Q4_K_M --download   # 3+4. add + download
ik-local-ai-cli model search "Qwen4 abliterated" --engine xe-serve --json   # 2c. a custom version for another engine
ik-local-ai-cli model files <owner/name> --engine xe-serve --json   #   can it run? (exit 1 says why not)
ik-local-ai-cli model add xe-serve <owner/name> --download   #   :QUANT when the repository has several
ik-local-ai-cli model check xe-serve --json                  #    sources hold the weights? (--fix repairs added ones)
ik-local-ai-cli model params llama-cpp gemma-4-e4b-it-q4_k_m --json    # 5. settings + safe defaults + memory
ik-local-ai-cli model preset llama-cpp gemma-4-e4b-it-q4_k_m --name Chat --json   # 6. preset for this card
ik-local-ai-cli --headless --preset <preset-id>              # 7. run it (or call it through the provider)
```

Rules for agents:

1. **Pick a quantization that fits.** In `model list` / `model files`, `fit` is `gpu` (fits on
   the GPU), `partial` (only with CPU offload or a short context) or `none`. Prefer `gpu`, then
   the largest `size_gib` among those. `max_context` is the largest context that fits the plan.
2. **Keep the safe defaults** unless the user asked for something: `model preset` without `--set`
   uses them. Check `estimate.fits` in `model params --json` before overriding (`--set context=…`,
   `--set slots=…`); never save a preset the estimate says is over the plan without telling the user.
3. **Download before running.** `model preset` works before the download finishes, but a preset
   whose files are missing can't start (`downloaded: false` in the JSON).
4. **Don't edit curated files** (`engines/*/models`, `engines/*/gpu-profiles/*/_default.toml`).
   Everything the setup writes goes to `~/.config/ik-local-ai/` (below).
5. **Back up before risky changes:** `ik-local-ai-cli settings export <path>`.
6. `ik-local-ai-cli model guide` prints these steps.

## The steps

### 1. Engine

`model engines` / the first screen of the wizard. Each engine declares how it finds models
(`engine.toml [setup] models`):

| Mode | Meaning | Engines today |
|---|---|---|
| `gguf` | Any GGUF on Hugging Face, plus the curated manifests | llama.cpp |
| `catalog` | Only the checkpoints its build supports: the build's own list, plus the curated manifests | xe-serve (also takes repositories, below) |
| `manifests` | The curated manifests only | Strata |

### 2. Model and quantization

- **Catalog engines** list what the installed build says it runs on this card. xe-serve's list
  comes from `xe-serve launcher`'s recipe catalog. The CLI asks the build again after every engine
  install or update, so the list always matches the build you run; `engines/<id>/catalog.json` is
  the copy shipped with the repo (used before the engine is installed). Refresh by hand:
  `ik-local-ai-cli model catalog xe-serve --refresh`, or Model setup → Refresh engine model lists.
- **GGUF engines:** search Hugging Face (most downloaded first), open a repo, and every
  quantization (single files and `-00001-of-0000N` shard sets) is listed with its fit.
- **Custom versions on Hugging Face** (engines with `repos: yes` in `model engines`): search, or give a
  repository or its link. The engine's helper reads the file list and headers, no weights, and
  answers with what it can run or why it can't. See *Custom models on xe-serve*.
- **The fit** is the same as in Recommended: the weights plus the KV cache for the context must
  stay within 88 % of the card's VRAM; host-RAM tables must fit the RAM left for models. For a
  model without a curated manifest the KV cache per token is read from the model's own metadata
  (the GGUF header, streamed from Hugging Face without downloading the file, or `config.json`),
  counting full-attention, sliding-window, hybrid and shared-KV layers apart. Numbers are marked
  *estimate* until a preset is measured.

### 3. Options

Files the model can use besides its weights, each with a default:

- **N-gram / engram table** (Qwen4 on xe-serve: INT8 19.4 GiB or 4-bit 9.5 GiB, in host RAM)
- **Vision projector** (`mmproj-*.gguf`: F16 first; or none for text only)
- **MTP drafter** (`mtp-*.gguf`: a small draft model for multi-token prediction)

The fit is recomputed for each choice.

### 4. Add and download

Before anything is added, the setup lists every source on Hugging Face (`model check` does the
same for all models an engine lists). A source that names no branch while its `main` branch holds
no weights gets the branch matching its bits and expected size (EXL3 repos keep each size on its
own branch); a source still holding less than half the expected size is refused. Downloads apply
the same rule, and Models & storage shows such a model as *incomplete*, not downloaded.

`model add` writes a manifest to `~/.config/ik-local-ai/models/<engine>/<id>.toml`, in the same
format as the curated ones (`engines/README.md`), with the sources, the env the engine needs and
the memory estimate. Downloads resume, and each file is checked (sha256)
before it counts as downloaded; until then it is a `.part` file. Verify checks the files again, and *Download again /
repair* replaces the damaged ones.
Progress: the **Downloads** view (stop, retry/resume, a notification when it's done), Logs →
*&lt;engine&gt; models*, or the CLI's progress lines. Deleting files is in Models & storage.

### 5. Settings

The engine's settings for this model (`engine.toml [[setup.param]]`; only those whose `needs`
the model has): context, parallel requests, KV cache type, MTP, vision, reasoning, CPU offload,
… The safe defaults come from this machine:

- the largest context that fits the plan (at most 128K; halved until the estimate fits),
- one request at a time,
- CPU offload only when the weights don't fit the GPU otherwise,
- MTP, vision and reasoning on when the model has them (turn MTP off if the engine build rejects
  it; turn vision off to free its VRAM for context, reasoning off for quick replies),
- the engine's own recommendations for the model (`[defaults]`, e.g. from its catalog).

In the UI: Enter changes a setting (toggle, next choice, or type a value: `64k`, `65536`),
←/→ step down/up, and the memory estimate updates as you go.

### 6. Preset

Saved to `~/.config/ik-local-ai/profiles/<engine>/<card>.toml` for the selected GPU's card
(`gpu-db/cards`; a GPU it doesn't know gets a header in `~/.config/ik-local-ai/cards/`). Its title
is generated like every other preset (`<model> · <context> · <quant> · <slots>`), the name you
give becomes its purpose, and it shows up in Model profiles and in the provider's `/v1/models`.
The same id replaces the preset (`--id`).

## Custom models on xe-serve

xe-serve reads its own weight formats, not GGUF. What the setup accepts from a repository:

| In the repository | Result |
|---|---|
| EXL3 (`mul1`) or XeBit weights of Qwen4, Gemma-4, Muse Glimmer or Qwen3.5/3.8 | Runs as it is, when the build's own checker accepts it. `--revision` picks a branch when each size has its own. |
| A LoRA for Qwen4-35B-A3B (GGUF adapter or PEFT) | Runs on the XeBit4.3 weights. Several fine-tunes share those weights and the n-gram table, so each one adds only its LoRA. |
| 16-bit weights of Muse Glimmer 1.5 | Converted to EXL3 on this machine, see below. |
| GGUF weights and a LoRA for Muse Glimmer 1.5 | The LoRA is added to the 16-bit original the repository names, and the result is converted. |
| GGUF weights without a LoRA, 16-bit weights of other models, other quantizations | Refused, with the reason. GGUF runs on llama.cpp; for the others look for an EXL3 version. |

Example: `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` holds GGUF weights and the LoRA they were made with.
xe-serve runs the original model in XeBit4.3 with that LoRA. This is the same edit on another
quantization, so replies are not word for word those of the GGUF files.

- **Conversion:** xe-serve can't change single experts. "Abliterated" LoRAs make the same change in all 256 experts
  of a layer, and `helpers/lora.py` turns that into one change of their sum. It checks every expert first and refuses
  a LoRA where they differ. It runs once after the download (a few minutes at most) and reads about 160 MiB of
  the original weights from Hugging Face.
- **Strength:** the *LoRA strength* setting (`--set lora=0.6`) goes from 1, as published, to 0, the original model.
- **MTP on Qwen4 EXL3 weights** uses xe-serve's separate drafter (0.43 GiB, downloaded with the model): the drafter
  inside these checkpoints stops xe-serve 0.19.0 [ref: m-xe-lora].
- **Accepted isn't tested:** the checker compares formats. The setup shows a note on models nobody has run here yet.

### Converting to EXL3 on this machine

exllamav3's converter needs an NVIDIA or AMD card. `helpers/exl3.py` does the same on an Intel one, so the setup offers a
model's 16-bit weights as *EXL3 4 bpw* (also 5 and 3), marked *converted here*. The steps are the same as for any model;
*Download* includes the conversion. How it works, and which code does it: [EXL3-CONVERSION.md](EXL3-CONVERSION.md).

```bash
ik-local-ai-cli model files <owner/name> --engine xe-serve                      # converted_here says what it takes (--json)
ik-local-ai-cli model add xe-serve "<owner/name>:EXL3 4 bpw"
ik-local-ai-cli model download xe-serve <model-id>                              # hours: agents run it in the background
ik-local-ai-cli model originals xe-serve <model-id> --delete                    # or --delete-originals on download
```

- **Time:** about 3 hours for a 30B model on an Arc Pro B60, plus the download. Progress is in Downloads and in the
  engine's `models.log`. Stop it at any time: Retry goes on with the next layer.
- **The GPU is taken** meanwhile. No model can start, and a conversion doesn't start while one is loaded.
- **Disk:** the 16-bit originals, the result, and about 7 GiB once for the tools (PyTorch, in the engine's data folder;
  uninstalling xe-serve removes them). When it is done you are asked whether to delete the originals. Nothing is deleted
  without an answer.
- **Quality is measured, not assumed.** Text the conversion never saw runs through the original and the converted
  layers. `conversion.json` in the model's folder has the result: how often both choose the same next word
  (`same_top_word`), the distance between their predictions (`kl`, 0 = the same) and the perplexity of each.
- **Images and the drafter:** the image part is stored in 4 and 8 bits, so both fit next to a 128K context on 24 GB.
  Meta's drafter for Muse Glimmer 1.5 30B is downloaded with the model.
- **A LoRA's strength** isn't in its file. The converter compares one tensor of the repository's 8-bit GGUF with the
  original and uses what it finds. If the published model differs in more than the LoRA, it stops.
- **Other models** are added to `CONVERTS` in `helpers/repo.py` once one was converted and run. Mixture-of-experts models
  need more than that: their experts see too little of the calibration text.

## Your files

| Path | What |
|---|---|
| `~/.config/ik-local-ai/models/<engine>/<id>.toml` | models you added |
| `~/.config/ik-local-ai/profiles/<engine>/<card>.toml` | your presets |
| `~/.config/ik-local-ai/cards/<card>.toml` | headers for GPUs `gpu-db/cards` lacks |
| `~/.local/share/ik-local-ai/engines/<id>/catalog.json` | the installed build's model list |
| `~/.local/share/ik-local-ai/activity.log` | every add, preset, download, delete, export, import |

Nothing here is touched by updates. Remove a model you added with `model remove` or Model setup →
the model → Remove (its files stay until you delete them in Models & storage).

## Export and import

```bash
ik-local-ai-cli settings export ~/ik-local-ai-settings.zip
ik-local-ai-cli settings import ~/ik-local-ai-settings.zip            # another machine
ik-local-ai-cli settings import ~/ik-local-ai-settings.zip --paths    # same machine / reinstall
```

The zip holds `config.toml`, `gpus.toml`, the UI settings, your presets, the models you added
(manifests, not weights), card headers, benchmark results and the activity log. Import saves the
current settings to `~/.local/share/ik-local-ai/backups/` first. `config.toml` (models folder,
engine source folders) and `gpus.toml` are machine-specific: they are restored only with
`--paths` (UI: "Restore everything"). Presets from the older `_custom.toml` files are merged into
`profiles/`. Model weights aren't in the zip: download them again (the activity log and the
manifests say exactly what you had).

## For maintainers: engines that take repositories

An engine that makes a model from what was downloaded adds `convert = {"to": "<folder>", "note": "<what it takes>"}` to the
entry and `"temporary": true` to the sources it doesn't need afterwards, and does the work in `engine.sh prepare`.

Set `[setup] repos = true` and implement `helpers/engine.sh repo <owner/name> <revision>`; the setup, the UI and the
command line need nothing else. Format: `engines/README.md` → *Repositories*.

## For maintainers: catalogs ship with the builds

- An engine that runs listed models only sets `[setup] models = "catalog"` and implements
  `helpers/engine.sh catalog` (print the build's model list as JSON, format in
  `engines/README.md` → *Model catalog*).
- Before a release, with the engine version you release against installed, run
  `tools/update-catalogs.sh` and commit the changed `engines/<id>/catalog.json`.
- The CLI refreshes its private copy after every engine install or update, so users of a newer
  or older build get that build's list.
