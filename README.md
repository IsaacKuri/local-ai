# local-ai

`ik-local-ai-cli` makes custom LLM inference engines easy to run on WSL2 and Linux, on
any number of GPUs. It is a terminal UI first, with a headless mode for scripts.
It detects your GPUs and builds each engine for the right architecture. It installs
engines, their dependencies and models from one place, and keeps engines up to date
(with changelogs and rollback).

Engines are **modules** in [`engines/`](engines/README.md), one folder each:

| Engine | Status | Measured (Intel Arc Pro B60, WSL2) |
|---|---|---|
| [xe-serve](https://github.com/SergiioB/xe-serve) (native Level Zero) | supported, recommended | ~104 tok/s one stream, ~149 tok/s with 4 chats, ~4,800 tok/s prompt processing (Qwen4-35B-A3B) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) (SYCL / CUDA / HIP / Vulkan) | supported on Battlemage; experimental on NVIDIA and AMD (prebuilt CUDA/ROCm releases) | ~44 tok/s decode, 1,000–1,750 tok/s prompt processing |
| [Strata](https://github.com/Niko1221/Strata) (large MoE, experts in RAM) | experimental: NVIDIA (WSL2, Linux), AMD (native Linux), Intel Arc (native Linux) | — |

NVIDIA (RTX 30/40/50, 12–32 GB) and AMD (RX 6800–9070, R9700) cards get presets per memory
class, estimated from file sizes until someone measures them ([test recipe](engines/TESTING-GPUS.md)).

Models with curated presets (Intel Arc Pro B60 so far): **Qwen4-35B-A3B** (xe-serve and llama.cpp; text + images),
**Gemma-4-26B-A4B** (xe-serve; ~75 tok/s, 256K, tools) and **Inkling-2-Mini** (xe-serve;
~53 tok/s, tools through the provider, slow prompt processing). Every model accepts tools:
where the engine has no native tool calling, the provider does it through the prompt.

> **Made with AI.** This repository (scripts, terminal UI, presets and documentation)
> was created with the help of an AI coding assistant, working interactively with
> the repository owner. The owner chose the direction and decisions; the AI did the
> research, wrote the code and ran the tests on real hardware. Benchmark numbers
> were measured on the owner's machine. Review the scripts before running them,
> especially the ones that call `sudo` or delete files.

## Quick start

```bash
git clone https://github.com/IsaacKuri/local-ai && cd local-ai
./install.sh            # interactive: GPUs, models folder, packages, the ik-local-ai-cli command
ik-local-ai-cli         # from any directory
```

In the UI, go to **Engine settings** and, for the engine you want:
1. **Dependencies:** installs the GPU runtime and compilers for *your* GPU. Steps that need sudo run in the terminal.
2. **Install engine:** shows the release notes; you accept, and it builds for your GPU's architecture.
3. **Models:** downloads a model; resumable, and checked by sha256.

Then go to **Model profiles**, pick one and Start.

**Model provider:** while the UI or `--headless` runs, `127.0.0.1:18740` serves every ready
preset as a model through the OpenAI (`/v1`), Ollama (`/api`) and LM Studio (`/api/v1`) APIs,
with each model's capabilities (context, vision, tools, reasoning). A request naming a model
loads it, swapping out the loaded one once its requests finish. Point agents such as Hermes at
it, and see [`cli/README.md`](cli/README.md#model-provider).
`./install.sh service install` keeps it running in the background without the UI.

Headless, for scripts and services:

```bash
ik-local-ai-cli --headless                  # provider only: models load on request
ik-local-ai-cli --list provider             # what /v1/models offers
ik-local-ai-cli --list presets
ik-local-ai-cli --headless --preset xe-agents --idle 30m
ik-local-ai-cli --headless --engine xe-serve --model qwen4-35b-a3b-xebit4.3
```

On WSL, read [`wsl-settings.MD`](wsl-settings.MD) first. It covers the `.wslconfig`
memory setting, GPU access and the WSL-specific driver fixes.

## Layout

```
install.sh                interactive installer for the core CLI (pure bash)
lib/                      common.sh, tui.sh (arrow-key menus), gpu.sh (detection), deps.sh (shared deps)
gpu-db/                   known GPUs (PCI id -> arch), PCI family rules, archs, cards/<card>.toml headers
cli/                      ik-local-ai-cli: terminal UI + headless (Python, Textual)
engines/<engine>/         engine.toml, deps.toml, helpers/, gpu-profiles/, models/
wsl-settings.MD           WSL configuration and troubleshooting
REFERENCES.MD             sources and our measurements, dated; cited as [ref: <id>]
CITATION.cff              how to cite this project
CHANGELOG.md              release notes per version (Unreleased = what's coming)
tools/release.py          cut a release: version bump, dated changelog, tag
```

Your configuration lives outside the repo:

| Path | What |
|---|---|
| `~/.config/ik-local-ai/config.toml` | models folder; provider port; per-engine source folders |
| `~/.config/ik-local-ai/gpus.toml` | which GPU is which (vendor, PCI id, architecture); the selected GPU |
| `~/.config/ik-local-ai/settings.json` | UI settings (auto-unload, last preset) |
| `~/.local/share/ik-local-ai/engines/<id>/state.json` | installed release, previous release, GPU it was built for |

**Versions:** the CLI is in **beta** (`0.1.0-beta.N`). Releases follow SemVer
with beta → rc → stable channels; see [`CHANGELOG.md`](CHANGELOG.md) and
[Versions of the CLI](cli/README.md#versions-of-the-cli). Update or roll back from
Engine settings → *Version*, or with `ik-local-ai-cli --update` /
`--rollback [version]`.

`./install.sh gpus` detects GPUs again. `./install.sh status` shows everything,
`./install.sh service install|remove` manages the background provider, and
`./install.sh uninstall` removes the CLI.

## GPUs and engine support

- **GPU registry:** the installer detects GPUs (through Windows on WSL, `lspci` on Linux) and maps PCI ids to architectures using `gpu-db/`. When a card isn't in the database, it asks you to confirm the architecture. You choose which GPUs to use and which is the default.
- **Engine support:** each engine declares a support matrix per vendor/architecture. The CLI warns before installing dependencies, building or starting an engine that isn't `supported` on the selected GPU.
- **Dependencies:** they're tracked per vendor, architecture and platform. For example, llama.cpp needs oneAPI on Intel, only the driver on NVIDIA (its prebuilt release bundles CUDA), and ROCm on AMD under WSL.
- **Cards:** each supported card has a header, `gpu-db/cards/<card>.toml` (name, PCI ids, archs, VRAM). Every engine's `gpu-profiles/<card>/` needs it; nothing else in the code knows about specific cards. Multi-GPU machines pick the selected card by PCI id.
- **Memory classes:** a profile can serve several cards (`cards = [...]`, e.g. RTX 3090 uses the RTX 4090's presets). An unknown card gets the presets of its vendor + arch with the largest memory class that fits its VRAM.
- **Presets:** each card has `_default.toml` presets (curated; these will move to their own repository) and your own or customized ones in `~/.config/ik-local-ai/profiles/`, which updates never touch (Model profiles → Customize).

## Contributing: secret scanning

Every commit is scanned for tokens, keys and credentials with
[gitleaks](https://github.com/gitleaks/gitleaks), run through
[pre-commit](https://pre-commit.com). `./install.sh` offers the hook; or:

```bash
./install.sh dev       # .venv-dev + pre-commit + gitleaks hook
./install.sh status    # "Git hooks installed"
```

- **Configuration:**
  - `.pre-commit-config.yaml`: the pinned gitleaks hook.
  - `.gitleaks.toml`: the default rules plus rules for `*_TOKEN=`-style assignments and Bearer headers.
- **Backstop:** a local hook can be skipped. `.github/workflows/gitleaks.yml` scans the full history on every push and pull request, and GitHub push protection is on.
- **Rules for AI agents:** see [`AGENTS.md`](AGENTS.md). Never use `--no-verify`.
- **Sources:** every outside source and our measurements, with dates, are in [`REFERENCES.MD`](REFERENCES.MD). To cite this project, see [`CITATION.cff`](CITATION.cff).
- **False positives:** put a `# gitleaks:allow` comment on that line rather than weakening the config.

## License

[MIT](LICENSE). The engines and models the CLI downloads have their own licenses:
- xe-serve: Apache-2.0
- llama.cpp: MIT
- Strata: MIT
- Qwen4 weights: Apache-2.0
- Gemma-4 weights: Apache-2.0 (Google); the INT4 conversion is published under the Gemma license
- Inkling-2-Mini weights: Apache-2.0 (Thinking Machines)
- gpt-oss-20b weights: Apache-2.0 (OpenAI)
- Qwen3.6-35B-A3B and Qwen3.8-Flash-Next weights (Strata): Apache-2.0 (Qwen; GGUF packs by Unsloth and ISTA-DASLab)
