# local-ai

Scripts and a terminal UI for running local LLMs on Intel Arc GPUs under WSL2.
The current target is **Qwen4-35B-A3B** on an **Intel Arc Pro B60 (24 GB)**, with two engines:

| Engine | Folder | Measured on a B60 (WSL2) |
|---|---|---|
| [xe-serve](https://github.com/SergiioB/xe-serve) (native Level Zero) | `qwen4/xe-serve/` | ~185 tok/s decode, ~4,800 tok/s prompt processing |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) SYCL | `qwen4/llama-cpp/` | ~44 tok/s decode, 1,000–1,750 tok/s prompt processing |

xe-serve is the recommended engine; llama.cpp is kept as a fallback.

> **Made with AI.** This repository (scripts, terminal UI, presets and documentation)
> was created with the help of an AI coding assistant, working interactively with
> the repository owner. The owner chose the direction and decisions; the AI did the
> research, wrote the code and ran the tests on real hardware. Benchmark numbers
> were measured on the owner's machine. Review the scripts before running them,
> especially the ones that call `sudo` or delete files.

## Quick start

```bash
git clone https://github.com/IsaacKuri/local-ai && cd local-ai
./install-deps.sh base      # sudo: Intel GPU runtime, build tools, GPU groups
./install-deps.sh cli       # terminal UI (Python venv in cli/.venv)
# PowerShell: wsl --shutdown   (applies group membership + .wslconfig)

cd qwen4/xe-serve
./xe-serve.sh install       # build xe-serve (no sudo)
./xe-serve.sh download      # ~36 GB of model files
cd ../..
local-ai                    # terminal UI: pick a preset, Start, watch the graphs
```

Before you start, read [`wsl-settings.MD`](wsl-settings.MD). It covers the required `.wslconfig`
memory setting, GPU access in WSL, and the WSL-specific driver fixes.

## Layout

```
install-deps.sh               system dependencies: base | oneapi | cli | all | status | remove-*
lib/common.sh                 helpers shared by the engine scripts
qwen4/xe-serve/xe-serve.sh    install, download, serve/start/stop/status, bench, models, uninstall
qwen4/llama-cpp/llama-cpp-server.sh   build, download, serve/start/stop/status, bench, models, uninstall
cli/                          terminal UI (Textual): presets, live graphs, storage, logs
cli/profiles/                 per-card presets (intel-arc-pro-b60.toml, _template.toml)
wsl-settings.MD               WSL configuration and troubleshooting notes
```

Every engine script prints its commands when run without arguments. All of them
support `stop`, `status`, `models [list|verify|move|rm]` and `uninstall [--models]`.

## Terminal UI

`local-ai` (or `cli/local-ai-cli.sh`) is navigated with arrow keys and Enter:
- **Start/stop servers.** A server started here is bound to the UI and stops when the UI exits.
- **Card presets.** The UI detects the GPU and loads the matching profile.
- **Live graphs.** Throughput, VRAM, RAM and GPU utilisation.
- **Model storage.** Sizes and locations of the model files.
- **Logs.** A separate live log view.

See [`cli/README.md`](cli/README.md).

## Adding hardware

Copy `cli/profiles/_template.toml`, then set the card's PCI id, VRAM and presets.
Engines are registered in `cli/engines.toml`.

## Contributing: secret scanning

Every commit is scanned for tokens, keys and credentials with
[gitleaks](https://github.com/gitleaks/gitleaks), run through
[pre-commit](https://pre-commit.com). Install the hook once per clone, without sudo:

```bash
./install-deps.sh dev      # .venv-dev + pre-commit + gitleaks hook
./install-deps.sh status   # check that the hook shows "installed"
```

- **Configuration:**
  - `.pre-commit-config.yaml`: the pinned gitleaks hook.
  - `.gitleaks.toml`: the default rules plus rules for `*_TOKEN=`-style assignments and Bearer headers.
- **Backstop:** a local hook can be skipped. `.github/workflows/gitleaks.yml` scans the full history on every push and pull request.
- **Rules for AI agents:** see [`AGENTS.md`](AGENTS.md). Never use `--no-verify`.
- **False positives:** put a `# gitleaks:allow` comment on that line rather than weakening the config.

## License

[MIT](LICENSE). The engines and models these scripts download have their own licenses:
- xe-serve: Apache-2.0
- llama.cpp: MIT
- Qwen4 weights: Apache-2.0
