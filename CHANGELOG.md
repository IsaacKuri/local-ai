# Changelog

All notable changes to ik-local-ai-cli. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/) with pre-releases for the channels:
`X.Y.Z-beta.N` (beta) → `X.Y.Z-rc.N` (release candidate) → `X.Y.Z` (stable).
See "Versioning and releases" in [AGENTS.md](AGENTS.md).

- **Unreleased** collects changes as they land; `tools/release.sh` turns it into
  the next version's section. It is also the backlog of what the next release
  will contain.
- **Big changes** (breaking changes, removed features, new subsystems, data or
  config migrations) go under `### Breaking` or `### Highlights` with what users
  must do, so `--update` and the UI show it before anyone accepts.
- The UI and `ik-local-ai-cli --update` show these sections as the release notes:
  what you gain on an update, what you lose on a rollback.

## [Unreleased]

## [0.1.0-beta.1] - 2026-12-16

First public beta.

### Highlights
- `ik-local-ai-cli`: terminal UI first (arrow keys and Enter), `--headless` second.
- Engines are modules in `engines/<id>/`: xe-serve (Intel Arc, Level Zero) and
  llama.cpp (SYCL / CUDA / HIP); Strata as a scaffold. Install, update with
  changelog and rollback, dependencies per GPU, uninstall.
- GPU cards are data: `gpu-db/cards/<card>.toml` headers, PCI family rules, and
  presets per engine and card. Engines select the card by PCI id (multi-GPU and iGPU safe).
- Model provider on `127.0.0.1:18740` speaking the OpenAI, Anthropic, Ollama and
  LM Studio APIs; models load on request and swap when another is asked for.
- Tools on every model: native tool calling where the engine has it, prompt-based
  tool calling otherwise.
- Models with Intel Arc Pro B60 presets: Qwen4-35B-A3B, Gemma-4-26B-A4B,
  Inkling-2-Mini (including a 124K long-context preset).

### Added
- Installer (`install.sh`): GPUs, models folder, packages, Python environment,
  command link, git hooks, optional systemd service, `status`, `uninstall`.
- Dashboard with live generation, prefill, memory and GPU graphs; full-screen logs.
- Auto-unload when idle, with reload on the next request.
- Recommended view and `--list recommend`: presets ranked per application for
  this machine's GPUs, RAM and CPU.
- Hardware safeguards (off by default): VRAM and RAM limits checked before a load
  and watched while running.
- Benchmarks: a local web page (math, time and dates, proofs, visual A/B, speed),
  bound to the UI.
- Versions of the CLI itself: `--versions`, `--update [V]`, `--rollback [V]`,
  `--channel stable|rc|beta`, the same in the Engines view, and GitHub releases
  from tags.
- `REFERENCES.MD` (dated sources and measurements), `CITATION.cff`, `AGENTS.md`
  standards.

[Unreleased]: https://github.com/IsaacKuri/local-ai/compare/v0.1.0-beta.1...HEAD
[0.1.0-beta.1]: https://github.com/IsaacKuri/local-ai/releases/tag/v0.1.0-beta.1
