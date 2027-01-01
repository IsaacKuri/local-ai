# Changelog

All notable changes to ik-local-ai-cli. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/) with pre-releases for the channels:
`X.Y.Z-beta.N` (beta) → `X.Y.Z-rc.N` (release candidate) → `X.Y.Z` (stable).
See "Versioning and releases" in [AGENTS.md](AGENTS.md).

- **Unreleased** collects changes as they land; `tools/release.py` turns it into
  the next version's section. It is also the backlog of what the next release
  will contain.
- **Big changes** (breaking changes, removed features, new subsystems, data or
  config migrations) go under `### Breaking` or `### Highlights` with what users
  must do, so `--update` and the UI show it before anyone accepts.
- The UI and `ik-local-ai-cli --update` show these sections as the release notes:
  what you gain on an update, what you lose on a rollback.

## [Unreleased]

### Highlights
- **Windows without WSL2 (experimental).** `install.ps1` sets up the app on Windows itself, with xe-serve (v0.20.1 or newer),
  llama.cpp and Strata ready-made, and `install.ps1 service install` runs the provider in the background from sign-in on. vLLM still needs
  WSL2 or Linux. Tested on one PC with an Intel Arc Pro B60; NVIDIA and AMD cards
  haven't been tried. See `docs/WINDOWS.md`.

### Breaking
- **llama.cpp on AMD cards under native Linux is now compiled on your PC**, because llama.cpp stopped publishing a
  ready-made AMD version for Linux. Before you update llama.cpp, install its dependency *AMD ROCm* under Engine settings →
  llama.cpp → Dependencies: the app does it on Ubuntu 26.10, and links AMD's guide on older releases, which need ROCm 7.2.1 or newer. The version you have installed
  keeps working. Not tested on an AMD card yet.

### Changed
- Strata v0.2.48 and v0.2.49 aren't offered for Intel cards, because they can't load a newly prepared Qwen4.
- The engines' helpers are Python programs now: `engines/<engine>/helpers/engine.py` instead of `engine.sh`, with the same commands and
  settings. Change your own scripts if they call `engine.sh`. Installed engines, models and profiles stay as they are.
- What depends on the operating system is in one place (`cli/localai_cli/platforms/`), as a base for other platforms. Linux and WSL2
  work as before.

### Fixed
- Installing llama.cpp's prebuilt version with its helper and no version number works again. llama.cpp's "latest" release is now a
  `v1.2.0` without Linux programs, so the helper takes the newest `b…` build that has the files for your card.
- Uninstalling an engine works when the app is in a folder outside your home folder. It stopped at the logs.
- `--versions` and `--update` say so when git isn't installed, instead of showing a Python error.
- **API keys no longer get lost** when their file can't be read at the moment they are used. The app then wrote an empty list back.
- A request whose client gives up while a model loads no longer blocks others. Many of them stopped the provider from answering at
  all, and a switch to another model could cut off a reply that had just begun.
- Repositories on Hugging Face with more than 1000 files are listed and downloaded completely.
- *Quit* closes the app even when an engine doesn't end, and stopping a job ends its command after 15 seconds at the latest.
- The headless mode stops its engine properly when its terminal is gone.
- The GPU graphs come back after the driver was updated or restarted.
- A `settings.json` with a typing mistake is kept as `settings.json.damaged` instead of being overwritten.

## [0.1.0-beta.9] - 2026-12-29

### Highlights
- **Official benchmark.** The same tests for every model: tokens per second, prefill, whether all tests passed, context and
  tokens per watt. Run it under *Benchmarks* or with `bench official`, and publish the result as an issue or a pull request.
  Nothing is sent without you. The results are in `benchmarks/README.md`.
- **Power and energy.** The dashboard and the benchmark page show watts and tokens per watt over time, and the kWh of each session.
  On Intel Battlemage cards the driver reports only the GPU chip, without its memory.

### Added
- `bench energy`: kWh and tokens per watt of your sessions. `tune trials` shows tokens per watt too.
- On a small terminal, `g` switches the dashboard to the power graphs.

### Fixed
- **Strata no longer crashes on Intel cards under WSL2.** It lost the card after a few new prompts ("prefill: no error"). The driver
  now compiles Strata's GPU code itself. The first prompts after the update take about 25 seconds longer, once.
- **xe-serve 0.20.0 and 0.20.1 can be installed under WSL2.** The build stopped with "the optimization 'wsl-large-blocks' doesn't fit
  this version yet".
- After switching to another graphics card, the dashboard went on showing the memory and load of the old one.
- Yellow lines in the dashboard's graphs were drawn in blue.

## [0.1.0-beta.8] - 2026-12-29

### Breaking
- **vLLM on Intel cards under WSL2 must be installed again** (Engine settings → vLLM → Versions). Until then its models don't
  start.

### Highlights
- **vLLM keeps long prompts fast on Intel cards under WSL2.** A new patch keeps the context memory on the card: on an Arc Pro
  B60, Gemma-4 26B now holds about 115K tokens instead of 70K.

### Added
- A guide to the limits of WSL2: GPU memory, wrong or slow answers, and what the app does about each (`docs/WSL2.md`).
- Templates for issues and pull requests. Both require the graphics card and the driver version.
- Two cards of the same model are registered apart and can be selected. After switching to a card of another make, the app goes
  back to the engine build kept for it, or names the engines to install again.

### Changed
- vLLM takes what is free on the card at each start, instead of a fixed share.
- Under WSL2, the check before a load knows how much of an Arc Pro B60 can really be used.
- The WSL2 patches are split into one file per problem. xe-serve doesn't need a rebuild.

### Fixed
- An unknown NVIDIA or AMD card next to another one was registered with the other card's architecture and memory.

## [0.1.0-beta.7] - 2026-12-28

### Highlights
- **New engine: vLLM** (experimental), for safetensors models as published. Each version is a separate Python environment;
  nothing is compiled. It comes with two models in 4 bits: Gemma-4 26B, at 60 tok/s on an Arc Pro B60 under
  WSL2, and Qwen4-35B-A3B, which is far too slow there (0.6 tok/s) because Windows gives WSL only part of the card. NVIDIA
  and AMD cards are not tested yet.
- **Strata runs on Intel Arc under WSL2** (experimental). Two presets for the Arc Pro B60: Qwen4-35B-A3B with 128K and 256K
  context, at 71-73 tok/s. If you already had Strata installed, update it to 0.2.44
  and add *bubblewrap* under *Dependencies*.

### Added
- An install guide for the engines on Intel, NVIDIA and AMD cards: dependencies, what gets compiled, disk space, and the
  special cases of WSL2 (`docs/INSTALLING-ENGINES.md`).

### Fixed
- `tune trial` told you to use `--force` for an experimental engine, but didn't accept it.
- The load test after an engine build works with engines that only answer to their own model name.

## [0.1.0-beta.6] - 2026-12-27

### Breaking
- xe-serve's `engine.sh download` and `engine.sh models verify` are gone. Use `ik-local-ai-cli model download`, or Models &
  storage in the UI.

### Highlights
- **NVIDIA under WSL: check for a Linux driver.** Installing the CUDA toolkit from *Dependencies* put a Linux NVIDIA driver
  into WSL, which breaks the one from Windows. If you did that, open *Engine settings → llama.cpp → Dependencies*, choose
  the CUDA toolkit and *Remove*, then run `wsl --shutdown` in Windows. Both are now marked as not needed under WSL and
  can't be installed there.
- **llama.cpp is supported on NVIDIA, AMD and Arc Alchemist,** no longer experimental. Tested on an RTX 4090 under WSL2.
- **Convert models to EXL3 on an Intel GPU.** Model setup and `model add|download … xe-serve` take the 16-bit weights of
  Muse Glimmer 1.5, or a GGUF repository with a LoRA for it, and make the EXL3 version xe-serve runs. It takes about
  3 hours on an Arc Pro B60, can be stopped and resumed, and measures how close the result is to the original. Images and
  Meta's drafter fit next to a 128K context on 24 GB. The text and image steps were each tested, but not yet together in
  one run from start to finish. How it works: `docs/EXL3-CONVERSION.md`.
- **Memory map.** A new view in the menu shows which layers and parts of a model are in VRAM, in host
  RAM or only on disk, and what other context lengths need. Also on the benchmark page and as
  `profile memory ID [--context N]`.
- **Recommended shows the memory a model will use,** also before you download it: what goes into VRAM and host RAM, and
  what other context lengths need.
- **Benchmark scores and leaderboard.** Two scores from 0 to 100 combine accuracy and time: *Single* (one question, one
  reply) and *Agentic* (eight new tasks worked through with tools). Runs you already have count for *Single*. Charts save
  as PNG or SVG, the table as CSV, and `bench scores` prints it.
- **Downloads queue up.** A second download or check for the same engine waits for its turn; it was refused before.

### Added
- **Benchmark page: search and groups.** Profiles are grouped by model; models, runs, results and memory maps have a search.
- `model originals ENGINE MODEL [--delete]` and a question after the conversion: delete the files a model was made from.

### Fixed
- **AMD ROCm on WSL:** point the dependency instructions to AMD's current installation guide. [ref: rocm-wsl-install]
- **EXL3 models on xe-serve under WSL2** lost the GPU after a few words or on the second prompt (Muse Glimmer, Gemma-4
  12B). The engine now starts with Intel's workaround for a driver fault. `WDDM_CHUNK_MB=` (empty) turns it off.
- `tests/run.sh` stops when pyflakes finds something; it went on before.
- LoRAs in PEFT format for Qwen4-35B-A3B on xe-serve failed with an `AttributeError`.
- PgUp and PgDn in a dialog with a long text (release notes, deletes) moved the choice below it instead of the text.
- Installing, switching or uninstalling an engine tried for ever to stop a server that couldn't be stopped.
- `engine.sh start` of xe-serve lost a changed `WDDM_CHUNK_MB` when tmux was already running.
- Green and red text was nearly invisible on the highlighted row of every list.
- Muse Glimmer repositories no longer show a warning that they may not run.
- The check for the NVIDIA driver said nothing when it found none, or a broken one.

### Changed
- Models you added and half-finished downloads are now in one place, Models & storage: resume, make a profile, delete or
  remove them there. Model setup and Downloads no longer list them, and *Hide from this list* is gone.

### Removed
- `install.sh` no longer looks for engine builds and settings from before the first release (`~/src`, `~/.config/local-ai`).

## [0.1.0-beta.5] - 2026-12-23

### Added
- **Custom models for xe-serve from Hugging Face.** Model setup → Search Hugging Face, or
  `model search|files|add … --engine xe-serve`, takes a repository or its link and says whether xe-serve can run it, and
  why not. Works for EXL3 and XeBit weights and for LoRAs made for Qwen4-35B-A3B, which run on the XeBit4.3 weights.
  *LoRA strength* sets how much a LoRA changes the model.
- `model search` shows the format of each repository; `--engine` searches for what that engine can run.

### Changed
- Running `./install.sh` again keeps your `config.toml` and changes only what you answered differently.
- Stopping or uninstalling an engine never ends another program that uses its port, and such a program no longer counts
  as a running engine.
- A model you add from a repository whose name or id is taken gets a folder or id with the owner's name.
- After a Stop, requests that were waiting for the model get an error instead of loading it again.

### Fixed
- **Installer:** it ended without a message on most recognised GPUs, skipped the packages when one apt source was broken,
  failed after the clone was moved, and replaced a linked `.bashrc` or `.zshrc` on uninstall.
- **Downloads:** a file of another version could be mixed into a download or accepted because its size matched, *repair*
  kept damaged files, a download stopped past halfway counted as complete, and names with spaces or `#` failed.
- **Engines:** a lost GPU device (xe-serve) now reloads the model instead of failing every later request. An engine that is
  slow to exit, a full disk or one failed engine check no longer leave it stuck.
- **Model switches:** a model the safeguards refuse no longer costs you the running one. Requests sent while
  `--headless --preset` loads wait for it.
- **Provider:** a client that disconnects frees the engine. A plain JSON answer is no longer taken for a tool call, nor
  tool arguments for images. Errors have the shape of the API that was called, and URL-encoded model ids work.
- **UI:** quick key presses, text in `[brackets]`, `--2` in a number field or an unreadable answer from GitHub no longer
  close it. Files of a running model or download can't be deleted, and quitting doesn't wait for the network.
- **Headless:** works with `nohup` and exits promptly.
- VRAM is read from the selected card when a PC has several (WSL2), and NVIDIA cards that don't report their load still
  show their memory.
- An interrupted `--update` goes back to the version you had, and a damaged settings export changes nothing.
- A `tune trial` that is killed no longer leaves its model loaded.

## [0.1.0-beta.4] - 2026-12-23

### Breaking
- The `--json` output of `settings safeguards`, `settings headroom` and `settings reply-checks` has a new shape. Scripts
  that read it must be adapted.

### Highlights
- **The UI is reorganised** into Run, Models, Settings and Tools. *Server & presets* is now **Model profiles**: profiles
  are grouped by model, downloaded ones first, and Enter opens a profile's menu. *Engines* is now **Engine settings**:
  one row per engine, plus idle unload, GPU, version, export and import. The provider's details are in Network & keys.
- **Headroom and the safeguard limits are one setting.** *Keep VRAM free* and *Keep RAM free* replace the percentages and
  the headroom, and each can be off on its own. *Enforce the limits* is the former on/off switch. Your settings are taken
  over; where both named an amount, the one that keeps more free wins. With it on, a running model is unloaded when less
  than half of the amount is left, instead of at the limit itself.

### Added
- **Live output.** A new view shows the text the engine is writing and the last 20 replies, so a model that writes
  garbage is visible at once. Kept in memory only.
- **Self-test: damaged models are found and loaded again.** It catches readable nonsense that no text filter can: the model
  answers three easy questions after loading, and again when GPU memory was moved out of VRAM or a reply looks like
  garbage. Off by default; turn it on in Safeguards → *Self-test*.
- **Customize any profile.** Model profiles → a profile → *Customize…* (a list of settings with a live memory estimate) or
  *Edit as text…* (opens the profile filled in). Changed curated profiles are tagged *customized*, show what differs, and
  can go back. Without the UI: `ik-local-ai-cli profile list|show|set|copy|save|reset`.
- **Safeguards for one engine or one model**, as exceptions to the values for all models. A model file can carry them too.
- **Mistral 5 Nano (95B MoE) on one 24 GB card**, with xe-serve 0.19 or newer: presets `nano-single` (128K) and
  `nano-long` (256K), about 43 tok/s. Over half of the model is kept in host RAM: needs 64 GB of RAM (WSL2: 48 GB or more
  for WSL) and, under WSL2, xe-serve built with the WSL2 optimization.
- xe-serve presets can set the VRAM they leave free (`VRAM_RESERVE_MB`); a larger *Keep VRAM free* still wins.

### Changed
- `settings safeguards` covers everything; `settings headroom`, `settings reply-checks`, `--on`, `--off`, `--vram-max` and
  `--ram-max` still work.

### Fixed
- **The VRAM limit also holds when a model is loaded right after another one.** The check used to count the whole card as
  free then, so a profile could be refused or loaded depending on what ran before. With *Enforce the limits* on, such a
  load now waits a few seconds for a fresh reading.
- A profile that was unloaded because memory ran low is allowed again as soon as one of its limits changes, also when
  the change comes from the command line or the app runs without the UI.
- **An open UI no longer undoes settings changed from the command line**, or the other way round: each saves only what it changed.
- Settings given for one run (`--set`, or the smaller context offered when memory is short) stay when the model is
  unloaded and loaded again. Before, the reload silently used the saved profile.
- `engine install` without `--yes` shows the release notes again, not just the word "upgrade".
- `--headless --set NAME` without a value, or `--set` without a profile, is an error instead of being ignored.
- **An engine that dies in the middle of a reply** is reported to the client as an error, in every API. With xe-serve
  the reply used to look finished. The next request loads the model again, also when it arrives at once.
- Ollama's `raw` and `suffix` are refused before a model is loaded when its engine can't do them.
- `engine.sh start` keeps settings that contain spaces. `stop` and `uninstall` of an engine leave a server alone that
  the UI manages, and uninstall then removes nothing.
- **A model damaged in GPU memory is noticed and restarted.** Under WSL2, another program filling the card (a Blender
  render, a game) can damage the loaded model. It then generated tokens without any text and clients waited forever.
  The provider now ends such a reply with an error and starts the engine fresh. The Mistral 5 Nano presets leave 7 GB
  of VRAM free to avoid it.

## [0.1.0-beta.3] - 2026-12-22

### Highlights
- **DeepSeek-V4.1-Flash 1214 (763B) on one 24 GB card**, with xe-serve: preset `xe-deepseek-v41`. Most of the model
  stays on the SSD, so it writes 3-9 tok/s; use it for single hard questions. Needs 360 GiB on an NVMe SSD, 64 GB of
  RAM, and under WSL2 xe-serve built again with the WSL2 optimization (*Engines → xe-serve*).
- **Platform optimizations for engine builds.** The CLI detects WSL2 or native Linux and builds engines with the
  source patches meant for it. Turn them on or off in the install dialog (`engine install --without`). A patch
  that doesn't fit a version stops the build instead of being left out, and the Engines view says when the
  installed build lacks one. Engines declare them in `engine.toml` (`[[patch]]`).
- **Engine updates can't break a working engine.** llama.cpp and xe-serve versions are now built side by
  side in a sandbox (your home folder is hidden, memory is limited), have to load a model and answer
  before they become active, and the previous build is kept: *Versions → Switch back* or `engine rollback`
  is instant. Your current build stays where it is and becomes the kept one on the first update.
- **Memory headroom.** Choose how much VRAM and host RAM engines leave free, for all or per engine
  (*Settings → Headroom*, `settings headroom`). A preset that would leave too little VRAM asks first and
  offers a context that fits; an engine that exceeds its RAM limit is stopped, not the machine. **On by
  default** with 1 GiB VRAM and 6 GiB RAM.
- **Broken engines are noticed.** When a reply turns into unreadable characters or stops moving, the
  provider ends it with an error and starts the engine fresh for the next request.
- **Retuned Qwen4 and new Muse Glimmer 1.5 presets for the Arc Pro B60**, each measured on the card
  (xe-serve 0.17.1). Qwen4: *Agents* (128K, 4 slots), new *Agents · 8 slots* (64K), *Single agent*
  (128K) and *Long context* now 640K (was 256K) — MTP depth 2 instead of 3 (~10% faster) and INT8 KV
  for the shared pool, plus agent-loop guards (reasoning capped at 8K tokens, replies at 16K unless asked).
  Muse Glimmer: *Single agent* (128K), *Long context* (256K) and *Maximum context* (512K); it runs one
  request at a time, so no multi-slot preset. Muse Glimmer is now a curated model.
- **Optional API keys and LAN access.** A new **Network & keys** view generates API keys (shown
  once, stored as fingerprints) and turns LAN access on and off. From the network every request
  needs a key; on this computer a key is optional. Under WSL the provider still listens on
  127.0.0.1 only: a gateway on 127.0.0.1:18749 is forwarded by Windows to port 18748, set up once
  with an administrator prompt; after that the toggle needs no prompt. Off by default; nothing
  changes until you turn it on. Same from the terminal: `ik-local-ai-cli provider key|lan|local-key`.

### Added
- **Memory speed test** (*Benchmarks → Measure memory speed*, `bench memory`): reads VRAM, RAM and the models disk for
  about 10 seconds and shows how fast each model can write on this machine. *Recommended* uses the result too.
- WSL: the CLI says when WSL's disk file could give a lot of space back to Windows, which doesn't happen by itself after
  deleting models, and shows the commands with what to know first (*Models & storage → w*, `settings disk`).
- WSL: free disk space also counts the space Linux can reuse inside its disk file.
- `scratch/`: a git-ignored folder for temporary work on this project.
- `.python-version` (3.14) says which Python the project uses; the installer picks it when it is there and
  rebuilds its environment after a Python upgrade.
- `tools/deps.py` and `tools/deps-routine.sh` keep the CLI's dependencies current (docs/DEPENDENCIES.md).
- Automatic tests (`tests/run.sh`, GitHub Actions): builds, sandbox, rollback, headroom, broken replies, crash
  loops and the UI against a scripted engine; `tests/gpu/run.sh` runs the UI with real engines.
- `settings headroom|reply-checks|safeguards` and `engine rollback` from the terminal.
- Engine logs for debugging: `engines/<id>/logs/engine.log` keeps every engine's history (server
  output of each start and exit, builds, downloads, verifications, uninstalls; also helpers run by
  hand), each line timestamped with a level and its source. Files are capped at 100 MiB and
  rotated over 3 files (`IK_ENGINE_LOG_MAX_MB`, `IK_ENGINE_LOG_FILES`). Shown first per engine in
  Logs; `ik-local-ai-cli logs [engine] [--errors]` reads them from scripts.
- AI tuning for agents (`docs/AI-TUNING.md`): `ik-local-ai-cli tune trial <preset> [--set k=v]` starts a
  preset with changed settings on test ports, measures decode/prefill speed, time to first token
  and GPU memory, tests long-context recall, tool calls, JSON mode, reasoning and vision through
  the provider, then stops and records the trial; `tune trials` compares them; `tune save` keeps
  the best as a preset marked AI-tuned (`tuning.by = "ai"` with the agent, date, trial and
  baseline; titles end in "· AI-tuned", provider model ids in "-ai-tuned"; labelled in the UI);
  `tune remove` deletes AI-tuned presets only. Trials never change the user's settings.
- `ik-local-ai-cli engine list|status|deps|versions|install`: engines without the UI. `install`
  shows the plan and release notes until `--yes`; missing dependencies return exit code 3 with
  the commands for the user (sudo).
- Headless `--set KEY=VALUE` changes a preset's setting for one run; `--exit-on-crash` exits
  when the engine crashes, also while serving the provider.
- `docs/ENGINE-LOGS.md`: how to read and interpret the engine logs (line format, markers, levels,
  `logs --json` output, triage steps, exit codes, common causes), for agents and people.

### Changed
- xe-serve's model list for the guided setup is the one of 0.19.0 and includes Muse Glimmer 1.5.
- Safeguards also work with `--headless`, and refuse loads that wouldn't leave the headroom free, counting
  the VRAM other programs use.
- A preset that fails 3 times in 10 minutes is no longer reloaded by every request; starting it by hand
  always works.
- Builds check the free disk space first, and only one install per engine runs at a time.
- Crash and failure messages name the cause: the engine's most telling error line, plus where
  the full history is (UI, `--headless`, provider errors and failed jobs). A job that raises
  keeps its traceback in the engine log.

### Security
- **LAN:** a device without a key could make the provider hold a request of any size in memory. The key is
  now checked before the body is read, bodies are limited to 128 MiB (`IK_MAX_BODY_MB`), and connections
  that haven't shown a key are limited in number and time.
- **Websites:** a page open in your browser could use the models through a sandboxed frame (`Origin: null`),
  through a domain name pointed at 127.0.0.1 (DNS rebinding), or through the engine's own port, which
  checked nothing. All are refused. Local HTML files opened from disk send `null` too: serve them from
  `http://localhost`. A foreign host name (a tunnel) works with an API key.
- With *API key on this computer* on, the engine's own port asks for it too.
- The network could reach engine endpoints that aren't offered, through `/v1/responses/../`.
- Your API keys are no longer passed on to the engine.
- Importing a settings file can't turn on LAN access or add API keys, and its *Allowed devices* text can no
  longer run commands in the Windows administrator step.
- Python packages install from lock files, checked by sha256; GitHub Actions are pinned to commits.

### Fixed
- Free disk space under WSL counts what the Windows drive has left. Linux reported up to 1 TB free, so a large
  download could fill the drive.
- xe-serve: `DSPARK=0` turns drafting off for models that draft by default.
- xe-serve works on native Linux again: its helper stopped without a message outside WSL.
- Stopping an engine at the moment it ended by itself raised an error and left its port taken.
- A failed or repeated install no longer replaces the version you can roll back to.
- A first llama.cpp install from source failed because git doesn't clone into a folder with files.
- A reply cut off by an engine crash looked complete to streaming clients; it now ends with an error.
- llama.cpp (SYCL) failed to build with "icx ... not found in the PATH" after an `apt upgrade` that
  installed a newer oneAPI runtime without its compiler. Builds now use the newest compiler, MKL and
  oneDNN that are completely installed, and a missing compiler is named with the command for it.
- The oneAPI dependency follows apt: compiler, MKL and oneDNN are installed unversioned and upgrade
  together (before, the compiler was pinned to 2026.2 while other parts moved). Existing installs
  keep working; Dependencies → Intel oneAPI → Reinstall switches them. `ONEAPI_VER` still pins.
- llama.cpp: a build after a compiler upgrade no longer reuses object files of the old compiler, and
  a build whose libraries a system upgrade removed says so and asks for a rebuild.
- llama.cpp and xe-serve: after a failed build the Engines view showed the version that failed as installed; it
  now shows the version of the binaries that are really there.
- `tune trial`: the recall (needle) test asks without reasoning, so models that think at length by
  default (Muse Glimmer) no longer fail it with an empty answer; a trial whose engine crashed while
  the provider was still up is reported as `crashed` instead of `ok`; new `--request-timeout` for
  deep needles (a 600K-token prompt takes minutes).
- Models added from the xe-serve catalog showed no vision, reasoning or native tools when xe-serve
  supports them (Muse Glimmer 1.5: all three; Gemma-4 and Qwen3.8: reasoning). The catalog now
  knows xe-serve 0.17's model families, and a manifest can declare vision built into the weights
  (`capabilities = [..., "vision"]`). Gemma-4 on xe-serve stays text only: xe-serve has no
  Gemma vision encoder (use the llama.cpp Gemma-4 models with their vision projector for images).
- xe-serve capabilities re-checked on 0.17.1 against every downloaded model: Gemma-4-26B now
  offers JSON mode (the 0.14 whitespace loop is fixed), Llama-3.1 from the catalog no longer
  claims native tool calling (xe-serve has none for it; the provider handles tools), and the two
  Inkling-2-Mini presets, which no longer started (over VRAM by 0.4 GiB), use 48K (DSpark) and
  80K windows. Inkling-2 stays text only with prompt-based tools.
- **Vision and reasoning are settings in the model setup for xe-serve too** (llama.cpp had
  them), on by default whenever the model has them. Off passes `--no-vision` (frees the vision
  tower's VRAM) or `--no-think`. For a model that only reasons when asked (Gemma-4 on xe-serve),
  a preset with reasoning on makes the provider ask for it on requests that don't say.
- An engine helper without its executable bit (after a copy or an edit from Windows) failed
  every build with `PermissionError`; it now runs through `bash` with a warning.
- `server.log` was overwritten on every start, so the output of a crash was lost after a
  restart; the engine log keeps it.

## [0.1.0-beta.2] - 2026-12-17

### Highlights
- **Guided model setup** (new *✚ Model setup* view, and `ik-local-ai-cli model …` for scripts and
  agents, `--json` everywhere): pick an engine; pick a model from the curated ones, from the
  engine build's own catalog (xe-serve: its launcher's recipes, refreshed after every install or
  update; `engines/xe-serve/catalog.json` ships with the repo, `tools/update-catalogs.sh`
  regenerates it) or from a Hugging Face search (llama.cpp: any GGUF); see each quantization's
  fit on this GPU (KV cache estimated from the GGUF header or `config.json`); choose options
  (n-gram/engram table, vision projector, MTP drafter); download; then set context, parallel
  requests, KV type, MTP, vision… with safe defaults for this machine and a live memory
  estimate, and save it as a preset for the card. Steps: `docs/MODEL-SETUP.md`.
- **Downloads view:** live progress, speed and time left, half-downloaded models on disk, and
  what finished this session, with Stop, Stop and clear, Retry/Resume, Clear and Hide as menu
  entries. A model whose files on disk all belong to models you have (a variant that only lacks
  its own table) isn't listed as unfinished. Finished and failed
  downloads raise a notification (and the terminal bell).
- **Downloads check what they fetch.** Before a model is added, its sources are listed on Hugging
  Face: a source without a branch whose main branch has no weights gets the branch that matches
  its bits and size (xe-serve 0.15's recipe for Qwen3.8-27B EXL3 names the repo without its
  `SCP_4.00bpw` branch, so only 13.7 MiB of calibration files came down, marked as downloaded).
  Downloads refuse sources holding less than half the expected size, a model whose files on disk
  are less than half its size shows as *incomplete*, and `ik-local-ai-cli model check ENGINE
  [MODEL] [--fix]` audits (and repairs) every model an engine lists. GGUF repos' EAGLE3/DFlash
  drafters are no longer offered as quantizations.
- **xe-serve under WSL raises the per-buffer limit** (`MAX_ALLOC_MB`, default 3584 under WSL):
  the WSL driver reports 1 GiB, which refused Qwen3.8-27B ("Single GPU allocation 2.37 GiB exceeds
  device maxMemAllocSize"). Engines can declare `[fit] max_buffer_gib`; the setup and `model check`
  warn when a model's embedding table is larger (xe-serve 0.15: 2 GiB — Qwen3.8-27B then loads but
  loses the GPU, Level Zero `0x70000001`, on the chat template's special tokens).
- **Removing a model you added removes your presets that run it**, and deleting such a model in
  Models & storage or Engines removes it from the lists too (it can't run without its files).
  Model setup → Remove offers "Remove and delete its files" or "keep the files"; CLI:
  `model remove ENGINE MODEL [--files]` (also clears presets left from a model already removed).
  A preset of yours whose model is gone is hidden, with a warning.
- **Preset names are suggested:** the name field starts with the model and a purpose in the curated
  presets' style, made from the settings ("gemma-4-E4B-it · Long context · MTP 2"; Chat, Agent +
  subagent, Agents, plus "· F16 KV")
  and unique for the model on this card ("#2"); edit it freely. The CLI uses it when `--name` is
  left out, and `model params --json` reports it as `suggested_name`.
- **Settings export / import:** one zip with config, GPUs, UI settings, your presets, the models
  you added and the activity log (`settings export|import`, or Model setup → Export / Import).
  Import backs up the current settings first and keeps this machine's paths unless asked.
- **Your presets moved to `~/.config/ik-local-ai/profiles/<engine>/<card>.toml`** (models you add:
  `models/`, unknown cards: `cards/`), so uninstalling or recloning the repo can't lose them. The
  older `_custom.toml` files are still read, and settings import moves them over.
- llama.cpp: `MTP_FILE` runs a separate MTP drafter GGUF (`--model-draft`); Hugging Face
  downloads take a `revision` (branch/tag) and `exclude` globs.
- **NVIDIA and AMD cards (experimental).** llama.cpp installs llama.cpp's prebuilt CUDA
  release on NVIDIA (CUDA 13.5 with driver R580+, else 12.8; only the driver is needed, the
  Windows one under WSL), the prebuilt ROCm release on AMD with native Linux, and builds
  against ROCm under WSL. `BACKEND=vulkan` works on any vendor, `BACKEND=cpu` for tests. The
  selected card is pinned with `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES` or
  `GGML_VK_VISIBLE_DEVICES` from its PCI id.
- **Cards and presets:** headers for RTX 30/40/50 (12–32 GB) and RX 6800–9070 / R9700, chip
  families from pci.ids, and presets per memory class (12/16/24/32 GB) with new llama.cpp
  models: Gemma-4-26B-A4B (UD-Q4_K_XL, UD-IQ4_XS), gpt-oss-20b (MXFP4) and Qwen4-35B-A3B
  UD-Q4_K_XL. They are estimates until measured; see `engines/TESTING-GPUS.md`.
- **Strata** is installable: the Strata Terminal pinned to a release plus the signed engine
  for the card, with presets for Qwen3.8-Flash-Next, Flash-Next Coder, Qwen3.6-35B-A3B and
  Inkling-2-Mini. NVIDIA on WSL2/Linux, AMD on native Linux (its HIP engines hang under WSL),
  Intel Arc on native Linux. Checked end to end with Strata's mock engine.

### Added
- **Activity log** (`~/.local/share/ik-local-ai/activity.log`): one line per engine install,
  update and uninstall, model download, verify and delete, and CLI update or rollback, with
  time, where it came from (UI, CLI, an engine helper run by hand), size, path and result.
  Shown in Logs → *Activity* and as "Last change" in Models & storage.
- Every install, download or delete refreshes all the views that show it (Engines, Models &
  storage, Recommended, the server menu and the provider's model list). Models & storage
  rescans when opened if its last scan is older than 30 s, so files changed outside the UI show up.
- **Models & storage** works on its own: sizes and status (downloaded, partial, in use) in
  the table, biggest first; **Enter** for download / verify / delete, **d** to delete,
  **Space** to mark several and delete them together, **a** to show models that aren't
  downloaded. Files in the models folder that no model uses (leftovers, partial downloads)
  are listed and can be deleted too. Engines are only removed through Enter → Uninstall.
- Live VRAM and GPU % from `nvidia-smi` on NVIDIA and from amdgpu sysfs on AMD (native Linux).
- VRAM detection when several cards share a PCI id (RX 7900 GRE/XT/XTX): Windows registry
  under WSL, `nvidia-smi`, or sysfs.
- An unknown card gets the presets of its vendor and architecture with the largest memory
  class that fits; `[profile] cards = [...]` lets one profile serve several cards.
- Recommended understands engines that size themselves to the card (Strata) and models
  that only run on some vendors.
- Preset details show CPU offload ("experts of 17 layers in host RAM") and the VRAM it saves.
- `engine.sh args` prints the llama-server command line a preset would run.

- llama.cpp's prebuilt downloads resume after an interruption and are checked against the
  release's size and sha256 (GitHub asset digest).
- Strata pins the selected card on PCs with several cards of one make (`CUDA_VISIBLE_DEVICES`,
  `HIP_VISIBLE_DEVICES`), like llama.cpp.
- Strata's uninstall also removes the folders its install created (`~/.local/share/strata`,
  `~/.local/state/strata`), and keeps them when a separate Strata app had them first.

### Fixed
- llama.cpp on Intel: an AOT build (when `intel-ocloc` is installed) shipped no GPU kernels and
  segfaulted on load, because ggml-sycl's AOT link options don't reach statically linked programs.
  AOT builds now use shared libraries, and every SYCL build is checked for its GPU kernels before
  it replaces the working one. Measured on an Arc Pro B60 (Qwen4-35B-A3B UD-IQ4_XS): prefill at
  16K context 1,239 → 1,372 tok/s, ~3.5 s faster load; decode unchanged.
- Engine versions: an installed build older than every release in the feed (the feed lists the
  newest 40) was called "newer than the listed releases"; it now shows as behind, with upgrades.
- After an engine upgrade the "↑ updates" notice stayed until the next release check: the refresh
  after a job now compares the cached releases with the version installed now.
- A llama.cpp model that shares only its vision projector with a downloaded one no longer
  counts as downloaded (it was listed in Models & storage and offered by the provider).
- Deleting Strata's Qwen3.8-Flash-Next also deletes the copy Strata builds for Intel cards
  (`strata/packs/iq2_xs`).

### Changed
- Engine modules declare their live-statistics metric names in `engine.toml` `[metrics]`
  instead of the CLI knowing them (module format in `engines/README.md`).
- Strata models take tools through the provider's prompt emulation until native tool calls are
  tested on a real model.
- **Recommended** is now a list of models grouped by engine and sorted into *Fits on
  GPU*, *Partially fits* and *Doesn't fit*. The detail shows what each model is good
  for and, per quantization (including published ones not packaged yet), the largest
  recommended context and the GPU and RAM it needs. `--list recommend` matches.
- `wsl-settings.MD` is generic: placeholders for user paths, RAM sizing per host,
  the maintainer's values marked as examples. User-specific paths and "measured here"
  wording removed from scripts and presets.

- **Preset names** follow one pattern everywhere, `<model> · <context> · <quant> · <slots>`
  (e.g. `Qwen4-35B-A3B · 128K · XeBit4.3+INT8 · 4 slots`), in the UI and the provider's
  model names. Provider model ids follow the title too
  (`qwen4-35b-a3b-128k-xebit4.3-int8-4slots`, Ollama `qwen4-35b-a3b:128k-xebit4.3-int8-4slots`);
  the older ids (`qwen4-35b-a3b-xe-agents`, `qwen4-35b-a3b:xe-agents`, `xe-agents`) keep working. The preset's own `name` is now its
  purpose ("Agents", "Long context").
- **Preset details** use one generated layout: capabilities (tool calling, reasoning,
  vision, JSON mode), context, memory and comfortable fit, speed, where the weights come
  from. The provider's model descriptions use the same facts. Curated descriptions are
  shortened to what is specific to each preset.
- **Server & presets** shows only the actions that apply; auto-unload and safeguards
  moved under *Settings*.

### Added
- Model manifests: `[fit]` memory data (measured on the B60) and `[[fit.quant]]`
  alternatives. llama.cpp: `CPU_MOE` keeps MoE experts of N layers in host RAM.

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

[Unreleased]: https://github.com/IsaacKuri/local-ai/compare/v0.1.0-beta.9...HEAD
[0.1.0-beta.9]: https://github.com/IsaacKuri/local-ai/releases/tag/v0.1.0-beta.9
[0.1.0-beta.8]: https://github.com/IsaacKuri/local-ai/releases/tag/v0.1.0-beta.8
[0.1.0-beta.7]: https://github.com/IsaacKuri/local-ai/releases/tag/v0.1.0-beta.7
[0.1.0-beta.6]: https://github.com/IsaacKuri/local-ai/releases/tag/v0.1.0-beta.6
[0.1.0-beta.5]: https://github.com/IsaacKuri/local-ai/releases/tag/v0.1.0-beta.5
[0.1.0-beta.4]: https://github.com/IsaacKuri/local-ai/releases/tag/v0.1.0-beta.4
[0.1.0-beta.3]: https://github.com/IsaacKuri/local-ai/releases/tag/v0.1.0-beta.3
[0.1.0-beta.2]: https://github.com/IsaacKuri/local-ai/releases/tag/v0.1.0-beta.2
[0.1.0-beta.1]: https://github.com/IsaacKuri/local-ai/releases/tag/v0.1.0-beta.1
