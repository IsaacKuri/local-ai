# local-ai

`ik-local-ai-cli` runs large language models on your own GPU, under Linux or WSL2, and as an experiment
[on Windows itself](docs/WINDOWS.md). It is a terminal UI, with a headless mode for scripts and services. It:

- detects your GPUs and installs inference engines built for them, with updates and rollback;
- downloads models, shows which ones fit your machine, and picks safe settings;
- serves them to your apps through the OpenAI, Anthropic, Ollama and LM Studio APIs;
- measures them: speed, memory, power, and an [official benchmark](benchmarks/README.md) whose results you can publish.

[![The dashboard: graphs of tokens per second, prompt processing, memory and GPU use while Qwen4 answers three chats](docs/images/dashboard.png)](docs/images/dashboard.png)

> **Made with AI.** The code, presets and documentation were written with an AI coding assistant,
> working with the repository owner, who made the decisions. Benchmark numbers were measured on the
> owner's machine. Review the scripts before you run them, especially the ones that call `sudo` or
> delete files.

## Quick start

You need an apt-based distribution (Ubuntu or Debian). On WSL, read
[`wsl-settings.MD`](wsl-settings.MD) first: it covers the memory setting and GPU access. For Windows without WSL2,
follow [docs/WINDOWS.md](docs/WINDOWS.md#set-up) instead.

```bash
git clone https://github.com/IsaacKuri/local-ai && cd local-ai
./install.sh            # asks about GPUs, the models folder and packages
ik-local-ai-cli         # opens the UI, from any directory
```

In the UI:

1. **Engine settings** → your engine → **Dependencies**, then **Install**.
2. **Model setup** → *Set up a model*: pick one that fits, download it, save a profile.
   For a curated profile, choose it in **Model profiles** and download its model there.
3. **Model profiles** → the profile → **Start**.

### Connect your apps

While the UI or `--headless` runs, every ready profile is a model at `http://127.0.0.1:18740`
(OpenAI base URL: `http://127.0.0.1:18740/v1`). A request that names a model loads it. See
[Model provider](cli/README.md#model-provider).

### Without the UI

```bash
ik-local-ai-cli --headless                       # serve models on request
ik-local-ai-cli --headless --preset xe-agents    # serve one profile
ik-local-ai-cli --list presets                   # profiles for your GPU
./install.sh service install                     # run the provider in the background
```

## A look at the UI

You move with the arrow keys and Enter. Click a picture to enlarge it.

| **Recommended:** which models fit, and the memory they use | **Model profiles:** pick one and start it |
|---|---|
| [![Recommended: models grouped by engine, with the memory the selected one will use](docs/images/recommended.png)](docs/images/recommended.png) | [![Model profiles: the list of profiles and the details of the selected one](docs/images/model-profiles.png)](docs/images/model-profiles.png) |
| **Memory map:** where a model's memory goes | **Live output:** replies as they are written |
| [![Memory map: parts of the model in VRAM and host RAM, by context length](docs/images/memory-map.png)](docs/images/memory-map.png) | [![Live output: the list of replies and the text of the newest one](docs/images/live-output.png)](docs/images/live-output.png) |

All views are explained in [cli/README.md](cli/README.md#views).

## Documentation

| I want to… | Read |
|---|---|
| Use the UI, the command line or the APIs | [cli/README.md](cli/README.md) |
| Set up WSL, or get disk space back | [wsl-settings.MD](wsl-settings.MD) |
| Know what WSL2 limits, and why | [docs/WSL2.md](docs/WSL2.md) |
| Run it on Windows without WSL2 (experimental) | [docs/WINDOWS.md](docs/WINDOWS.md) |
| Install an engine, on Intel, NVIDIA or AMD | [docs/INSTALLING-ENGINES.md](docs/INSTALLING-ENGINES.md) |
| Add a model from Hugging Face | [docs/MODEL-SETUP.md](docs/MODEL-SETUP.md) |
| Let an AI agent tune a model | [docs/AI-TUNING.md](docs/AI-TUNING.md) |
| Find out why an engine failed | [docs/ENGINE-LOGS.md](docs/ENGINE-LOGS.md) |
| Understand the EXL3 conversion | [docs/EXL3-CONVERSION.md](docs/EXL3-CONVERSION.md) |
| Add an engine, a GPU profile or a curated model | [engines/README.md](engines/README.md) |
| Test an NVIDIA or AMD card | [engines/TESTING-GPUS.md](engines/TESTING-GPUS.md) |
| Update the CLI's own dependencies | [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md) |
| See what changed, or what is planned | [CHANGELOG.md](CHANGELOG.md), [ROADMAP.md](ROADMAP.md) |
| Check a source or a measurement | [REFERENCES.MD](REFERENCES.MD) |
| Work on this repository with an AI agent | [AGENTS.md](AGENTS.md) |

## Engines

| Engine | Intel Arc | NVIDIA | AMD |
|---|---|---|---|
| [xe-serve](https://github.com/SergiioB/xe-serve) | **supported** on Battlemage | – | – |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | **supported** | **supported** | **supported** |
| [Strata](https://github.com/Niko1221/Strata), for large MoE models | experimental | experimental | experimental, native Linux only |
| [vLLM](https://github.com/vllm-project/vllm), for safetensors models | experimental | experimental | experimental, native Linux only |

On Windows without WSL2 only xe-serve and llama.cpp run.
You are warned before you install or start an *experimental* engine. Tested so far, under WSL2: all four
engines on an Arc Pro B60, and llama.cpp on an RTX 4090. vLLM only gets part of an Intel card under
WSL2, so choose a model about 7 GB smaller than the card [ref: m-vllm-b60-wsl]. What each engine needs on your
card, and the special cases of WSL2: [docs/INSTALLING-ENGINES.md](docs/INSTALLING-ENGINES.md). The presets for NVIDIA (12–32 GB) and AMD (16–32 GB)
cards have estimated memory use and speeds; [help by measuring yours](engines/TESTING-GPUS.md).

## Curated models

Measured on an Intel Arc Pro B60 (24 GB) under WSL2, one request at a time
[ref: m-xe-b60-presets] [ref: m-xe-b60-nano] [ref: m-xe-b60-deepseek] [ref: m-strata-b60-wsl]:

| Model | Engine | Longest context | Writing | Reading the prompt |
|---|---|---|---|---|
| Qwen4-35B-A3B | xe-serve | 640K | 105 tok/s | 5,940 tok/s |
| Qwen4-35B-A3B | Strata | 256K | 71 tok/s | 1,140 tok/s |
| Qwen4-35B-A3B | llama.cpp | 64K | 44 tok/s | 1,000 tok/s |
| Gemma-4-26B-A4B | xe-serve | 256K | 75 tok/s | 960 tok/s |
| Muse Glimmer 1.5 30B | xe-serve | 512K | 61 tok/s | 1,700 tok/s |
| Inkling-2-Mini | xe-serve | 80K | 53 tok/s | 200 tok/s |
| Mistral 5 Nano 95B-A7B | xe-serve | 256K | 43 tok/s | 1,790 tok/s |
| DeepSeek-V4.1-Flash 763B | xe-serve | 64K | 6 tok/s, partly from the SSD | 730 tok/s |

Speeds are those of each model's default profile; longer contexts are slower. With four chats at
once, Qwen4 on xe-serve writes about 171 tok/s in total. Tools work with every model: where the
engine can't call them itself, the provider does it through the prompt.

llama.cpp also runs GGUF models from Hugging Face, and xe-serve runs some custom versions: see
[docs/MODEL-SETUP.md](docs/MODEL-SETUP.md).

## Your files

These live outside the repository, and updates don't touch your settings, profiles or models
([their places on Windows](docs/WINDOWS.md#where-your-files-are)):

| Path | What |
|---|---|
| `~/.config/ik-local-ai/config.toml` | models folder, provider port, engine source folders |
| `~/.config/ik-local-ai/gpus.toml` | your GPUs, and which one is selected |
| `~/.config/ik-local-ai/settings.json` | UI settings: idle unload, safeguards, LAN access. A damaged one is kept as `settings.json.damaged` |
| `~/.config/ik-local-ai/{profiles,models,cards}/` | profiles and models you added, headers for unknown GPUs |
| `~/.local/share/ik-local-ai/` | engine builds, benchmark results, tuning trials, activity log |
| `~/models` (you choose) | model weights |

## Maintenance

On Windows, `.\install.ps1` takes the place of `./install.sh`; there is no background service.

| Task | Command |
|---|---|
| Show what is installed | `./install.sh status` |
| Detect GPUs again | `./install.sh gpus` |
| Update, or go back | `ik-local-ai-cli --update`, `--rollback` (or Engine settings → *Version*) |
| Remove the background service | `./install.sh service remove` |
| Remove the CLI | `./install.sh uninstall` (`--purge` also deletes your settings) |

The CLI is in **beta** (`0.1.0-beta.N`). Channels and rollback:
[Versions of the CLI](cli/README.md#versions-of-the-cli).

## How GPU support works

- **Detection:** the installer reads the PCI ids (from Windows, also on WSL; with `lspci` on Linux) and looks
  up the architecture in `gpu-db/`. It asks you when it doesn't know the card.
- **Support:** each engine lists the architectures it supports. You are warned before you install or
  start one that isn't *supported* on your card.
- **Dependencies** depend on the card. llama.cpp needs oneAPI on Intel, only the driver on NVIDIA (under
  WSL that is the Windows one, so nothing is installed), and ROCm on AMD.
- **Profiles** belong to a card, or to a group of cards with the same memory. An unknown card gets
  those of its architecture that fit its memory.

## Repository layout

```
install.sh          installer of the CLI (install.ps1: on Windows itself)
cli/                ik-local-ai-cli (Python, Textual)
engines/<engine>/   everything about one engine: build, dependencies, models, profiles per card
gpu-db/             known GPUs and architectures
lib/                shell code shared by the installer and the engines
docs/               guides
tests/              tests without a GPU (tests/run.sh) and with one (tests/gpu/run.sh)
tools/              releases, dependency updates, model catalogs
scratch/            temporary work, ignored by git
```

## Contributing

```bash
./install.sh dev       # test packages, and a git hook that looks for secrets
./tests/run.sh         # every check that needs no GPU; CI runs the same
```

- **Card and driver:** every issue and pull request has to name the graphics card and the driver version, so we know where a
  problem or a change comes from. The templates ask for both. A check fails on pull requests without them.
- **Secrets:** [gitleaks](https://github.com/gitleaks/gitleaks) scans every commit through
  [pre-commit](https://pre-commit.com), and CI scans the full history. Never skip the hook with
  `--no-verify`. For a false positive, put `# gitleaks:allow` on that line.
- **Sources:** claims about engines, models and drivers cite an entry in
  [REFERENCES.MD](REFERENCES.MD) as `[ref: <id>]`.
- **Rules** for code, releases and AI agents: [AGENTS.md](AGENTS.md).
- **Citing this project:** [CITATION.cff](CITATION.cff).

## License

[MIT](LICENSE). Engines and models have their own licenses:

| | License |
|---|---|
| xe-serve, vLLM | Apache-2.0 |
| llama.cpp, Strata | MIT |
| Qwen4, Qwen3.6, Qwen3.8-Flash-Next | Apache-2.0 |
| Muse Glimmer 1.5 (Meta) | Apache-2.0 |
| Inkling-2-Mini (Thinking Machines) | Apache-2.0 |
| gpt-oss-20b (OpenAI) | Apache-2.0 |
| Gemma-4 (Google) | Apache-2.0; the INT4 version for xe-serve is under the Gemma license |
| DeepSeek-V4.1-Flash | MIT |
| Mistral 5 Nano | Mistral 5 Ecosystem Open-Weight License: restricted if you sell access to the model or your company makes over 1 billion USD a year [ref: mistral5-nano-exl3] |
