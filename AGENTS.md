# Notes for AI coding agents

`ik-local-ai-cli` makes custom LLM inference engines easy to run on **WSL2 and
Linux**, on **any number of GPUs**. The terminal UI comes first; headless mode
second. Everything below serves that.

## Principles

- **Prove it works.** Review your own change, then test it on real hardware
  where it matters. "Done" means you can show the output: test results, a log,
  a measured number. Say plainly what you couldn't verify.
- **Respect the machine.** Models run on the user's own GPU and RAM, next to
  everything else they use. Check free VRAM, RAM and ports before you load
  anything. Load one model at a time, and stop what you start. Expect
  out-of-memory errors and crashes: catch them, clean up (processes, ports,
  temporary files), and tell the user what happened and what to change.
  Never leave the system half-broken.
- **Cite sources.** Every claim about an engine, model, driver or card has a
  source: docs, an issue, a release note, or our own measurement. Sources live
  in [`REFERENCES.MD`](REFERENCES.MD), each with the date it was referenced
  (pages change; the date says which version we relied on) and the date it was
  last checked. Code, docs, preset descriptions and commit messages cite them
  as `[ref: <id>]` instead of repeating URLs. Add new sources there first;
  measurements go under "Our measurements" with the date, card and engine
  version. How to cite this project is in `CITATION.cff`.
- **Write comments for people.** A comment explains to the next human reader
  why the code is the way it is. It is not a note to yourself, a changelog
  ("now fixed", "new"), or a summary of the conversation. Write full,
  plain sentences, and keep them short.
- **Less is more.** Every feature should leave the code easier to read, and
  smaller where that is possible.
  - Before you write something, look for code that already does it, and extend
    that. When the same logic exists twice, merge it in the same change.
  - Keep every feature when you consolidate. Removing one, or changing what the
    user sees, is the owner's decision: ask first.
  - Delete what nothing uses: functions, parameters, settings, old text. Search
    the whole repository first, including tests, helpers and names in strings.
    Code that reads files of a released version is in use.
  - Prefer a table or a data field to a chain of special cases, and one shared
    function to three similar ones. Don't add a layer that only passes calls on.
  - Fewer lines are not the goal by themselves: don't make code denser or harder
    to follow to save some. Error handling and security checks stay.
  - Prove that nothing changed: run the tests, and compare the output before and
    after when you rewrite something that loads or saves data.

## Repository rules

This repository is public. Follow these rules for every change:

- **Never commit secrets.** That includes tokens, API keys, passwords, private keys,
  `gh`/Hugging Face credentials, and the contents of `~/.config`, `.env` or
  `hosts.yml`. Read secrets from the environment at runtime instead.
- **Never bypass the hooks.** Do not use `git commit --no-verify`, `-n`,
  `SKIP=gitleaks`, or edit or delete `.git/hooks/*`.
  - If gitleaks blocks a commit, remove the secret from the staged change and
    stop to tell the user. Do not weaken `.gitleaks.toml` to make the commit pass.
- **Setup:** `./install.sh dev` installs the hooks. Check with
  `./install.sh status`.
- **Commits:** commit only when the owner asks; push only when explicitly asked.
- **Issues and pull requests** must name the graphics card and the driver version, or they
  are not accepted.
  - Read both from the machine (the command is in `.github/PULL_REQUEST_TEMPLATE.md`).
    Never guess them or make them up. If you can't read them, ask the user.
  - Pull requests: fill in `.github/PULL_REQUEST_TEMPLATE.md`. The `pr-hardware` check
    fails without both.
  - Issues: `gh issue create` and the API skip the forms. Give every required field of the
    matching form in `.github/ISSUE_TEMPLATE/` as a heading with its answer.
  - Name the card and driver the work was tested on. If it wasn't tested on a card, give
    those of the machine you work on and say that it wasn't tested.
- **Servers bind to 127.0.0.1 only.**
- **Dependencies:** follow `docs/DEPENDENCIES.md`. Change versions with `tools/deps.py`,
  never by editing a lock file.
- **Scratch files:** test scripts, trial builds, engine checkouts and copied configs go in
  `scratch/<task>/` in this repository (git-ignored), never in the home folder, `~/src` or
  `~/.cache`. Delete the task's folder when it is done. Don't keep the only copy of anything
  there.

## Where code goes

| Layer | Path | May contain |
|---|---|---|
| Core | `cli/`, `lib/`, `install.sh` | Generic logic only. No card names, PCI ids, VRAM sizes, engine flags or model names. |
| GPU data | `gpu-db/` | Card and architecture facts: `known-gpus.tsv`, `pci-families.tsv`, `archs.tsv`, `cards/<card>.toml`. |
| Engines | `engines/<id>/` | Everything about one engine: build, run, deps, models, presets per card. |
| Presets | `engines/<id>/gpu-profiles/<card>/` | Measured settings for one engine on one card. |

- If the core needs to know something about a card, engine or model, add a field
  to the data files and read it. Never add a special case for one of them.
- Shared shell code goes in `lib/` (`common.sh`, `deps.sh`, `gpu.sh`, `tui.sh`, `wsl.sh`);
  shared Python goes in `cli/localai_cli/`.
- Keep `_default.toml` presets curated, and never commit user files: presets and
  models users add live in `~/.config/ik-local-ai/{profiles,models,cards}/` (the
  older `_custom.toml` is still read).

## Code style

- **Comments are concise:** usually one line on *why* (a limit, a bug, a
  measured number), not *what* the code does. Workarounds cite their source
  (an issue or doc URL).
- **Python:** 3.12+, standard library plus Textual. Type hints, dataclasses,
  no new dependency without a reason in the commit. Must be pyflakes-clean.
- **Bash:** `set -euo pipefail`, quote everything, pass `bash -n` (and
  shellcheck when available). Every setting is `VAR="${VAR:-default}"` with a
  one-line comment, so the environment can override it.
- **Paths:** XDG layout: config in `~/.config/ik-local-ai/`, data in
  `~/.local/share/ik-local-ai/`, models in the user's models folder (ext4, never
  `/mnt/c`). Nothing is written to the repo at runtime except `logs/`
  (git-ignored).

## UI first, headless second

- A feature is done when it works in the UI. Add the headless flag
  (`--headless`, `--list …`) afterwards, sharing the same code path.
- **Navigation:** arrow keys and Enter only. Actions are `OptionList` entries,
  not hidden key bindings. Logs open full-screen.
- **Never block the UI thread.** Long work (builds, downloads, deps) runs as a
  `JobRunner` job with a log. Update widgets through `App._on_ui`, which calls
  directly on the UI thread and uses `call_from_thread` elsewhere.
- Anything that needs `sudo` or an editor suspends the UI and runs in the terminal.
- Destructive or risky actions ask first, and **Cancel is the default**:
  deletes, upgrades, and unsupported engine/GPU combinations.

## Installations: install, update, uninstall

Every installable thing supports all of these: the CLI, the provider service,
dependencies, engines and models.

| Must | How |
|---|---|
| Install | Idempotent; re-running repairs. No `sudo` except package installs through `deps.sh`, run in the terminal. |
| Status | One command shows what is installed and its version (`install.sh status`, `deps.sh check`, `engine.py version`). |
| Update | Shows the changelog and needs an explicit **Accept**. Records the previous version for rollback. Keeps the active and the previous build where the engine supports side-by-side builds (`[build] isolated`); otherwise only the active one. |
| Uninstall | Removes exactly what install created (source, build, links, service, logs). Keeps models, configuration and shared system packages unless the user asks (`--purge`, delete model). |

- Downloads resume and are verified (size, and sha256 where the host provides it).
- Files shared by two installs (models, deps) are removed only when nothing uses them.

## Versioning and releases

The CLI is versioned with [Semantic Versioning](https://semver.org/) `MAJOR.MINOR.PATCH`
and three channels. The current line is **beta, 0.1** (`0.1.0-beta.N`).

| Channel | Version form | Meaning | Who gets it |
|---|---|---|---|
| beta | `X.Y.Z-beta.N` | Feature work; may change or break between betas | beta channel |
| rc (release candidate) | `X.Y.Z-rc.N` | Feature-complete; only fixes until stable | rc and beta channels |
| stable | `X.Y.Z` | Tested release | every channel |

Order: `0.2.0-beta.1 < 0.2.0-beta.2 < 0.2.0-rc.1 < 0.2.0`. Tags are `v<version>`.

- **Which number to bump:** PATCH for fixes only; MINOR for features or anything a
  user notices; MAJOR for breaking changes once 1.0.0 is out. Before 1.0.0, a
  breaking change bumps MINOR.
- **Breaking change** means: a removed or renamed flag, command, API endpoint or
  config key; a changed on-disk format (config, settings, state, presets, manifests)
  without automatic migration; or a dropped engine, card or model.
- **Path to stable:** betas until the feature set is done, then `-rc.1`. An rc
  gets fixes only; any new feature goes back to a beta. Stable is the last rc,
  unchanged, after it was used on real hardware.
- **Changelog (`CHANGELOG.md`):** every user-visible change adds a line under
  `## [Unreleased]` in the same commit (Added / Changed / Fixed / Removed /
  Security). **Big changes** (breaking changes, new subsystems, migrations) also get
  an entry under `### Breaking` or `### Highlights` that says what users must do.
  `[Unreleased]` is the backlog of the next release, and the UI shows these
  sections before anyone accepts an update or rollback.
- **Version sources:** `cli/localai_cli/__init__.py` (`__version__`) and
  `CITATION.cff`. Never edit them by hand for a release.
- **Cutting a release** (owner only, on request): `tools/release.py prepare <version>`
  dates the changelog, bumps both version sources, commits and tags. Pushing the
  tag (`git push origin main v<version>`) publishes the GitHub release via
  `.github/workflows/release.yml`; beta and rc are pre-releases. Ask before pushing.
- **Updates and rollbacks** of the CLI go through `selfupdate.py` (`--update`,
  `--rollback`, Engine settings → *Version*): changelog first, explicit Accept, automatic
  restore of the previous version if the switch fails. Never switch a development
  clone (a clone on a branch).
- **Compatibility:** code reads the config, settings and state files of older
  versions (missing keys get defaults), so a rollback within the same MINOR line
  keeps working. Note any exception under `### Breaking`.
- **Engines have their own versions** (their upstream releases, in
  `engines/<id>/`); they are not part of the CLI's version.

## Adding GPU (video card) support

1. **Identify the card:** verify the PCI id (Windows Device Manager →
   Hardware Ids, or `lspci -nn`) and add it to `gpu-db/known-gpus.tsv`. Never
   guess a GPU id. New architectures go in `archs.tsv`; family fallbacks for
   unknown ids go in `pci-families.tsv`.
2. **Card header:** copy `gpu-db/cards/_template.toml` to
   `gpu-db/cards/<card>.toml` (`<vendor>-<model>`, lower case). It holds the
   card's facts and any driver-quirk `[env]`. Put its id in the last column of
   `known-gpus.tsv`.
3. **Support matrix:** add the arch to each engine's `[[support]]` in
   `engine.toml`. Mark untested combinations `experimental`.
4. **Presets:** create `engines/<id>/gpu-profiles/<card>/_default.toml` from
   `engines/_template.gpu-profile.toml`. A profile without a card header is skipped.
5. **Measure:** every preset's numbers come from a run on that card: load it,
   send a short and a long prompt, record VRAM, decode and prefill speed in the
   description. Set `verified = true` in the card header only after that.

Engines must select the card by `GPU_PCI` (multi-GPU and iGPU machines), never
by device index 0 or a hard-coded name.

## Implementing an engine

Contract: `engines/README.md`. Copy an existing module (`llama-cpp/` builds or
downloads per vendor; `strata/` drives an upstream CLI) and keep
`scaffold = true` in its `engine.toml` until it runs.

- **Module:** `engine.toml`, `deps.toml`, `helpers/engine.py`, `helpers/deps.sh`,
  `models/`, `gpu-profiles/`. The CLI never learns engine specifics: features,
  ports, metrics and context handling are declared in `engine.toml`.
- **`engine.py`:** a subclass of `Helper` (`cli/localai_cli/helper.py`), standard
  library only. Implements `info`, `version`, `install <ref>`, `serve`,
  `uninstall [-y]`. It must:
  - build for `GPU_VENDOR`/`GPU_ARCH`;
  - run on the card given by `GPU_PCI`;
  - `exec` the server on `HOST:PORT` (default `127.0.0.1`);
  - log to `LOG_DIR`;
  - also work standalone (`Helper` reads config.toml and gpus.toml).

  `strata` and `vllm` still use `engine.sh` with `lib/common.sh`; new engines use Python.
- **Operating system:** ask `HOST` (`cli/localai_cli/platforms/`) for processes,
  ports, locks, memory and the desktop. Don't read `/proc` or test for WSL2
  anywhere else in the Python code. Linux and WSL2 come first: a change for
  another platform must not alter them.
- **Defaults are card-neutral.** Card-specific values (context, slots, batch,
  drafter depth) come from presets; model-specific ones from the manifest's `[env]`.
- **Model setup:** declare `[setup]` (`models` = `gguf` | `catalog` | `manifests`,
  and `[[setup.param]]` for each setting). Catalog engines implement
  `helpers/engine.py catalog` and refresh the shipped `catalog.json` with
  `tools/update-catalogs.sh` before a release.
  Engines that can run models from Hugging Face repositories set
  `repos = true` and implement `helpers/engine.py repo`.
- **Dependencies:** each one has `check`, `install` and `remove`, in
  `lib/deps.sh` when two engines share it. Install unversioned packages, so an
  `apt upgrade` moves everything together.
- **Versions:** `[source] github` releases are what users install, upgrade to
  and roll back to. Never track an unpinned branch silently.
- **`[provider] features`:** declare only what was verified through the provider
  (see Testing). Anything not declared is refused or emulated, never passed through.

## Implementing a model

- **For a user (not the repo):** follow `docs/MODEL-SETUP.md`:
  `ik-local-ai-cli model guide`, then `model add/download/preset` with `--json`.
  Keep the safe defaults unless asked, and never save a preset whose estimate is
  over the plan without saying so.
- **Tuning for a user (speed, context, capabilities):** follow `docs/AI-TUNING.md`:
  measure with `ik-local-ai-cli tune trial` on test ports, change one setting per
  trial, and save only measured winners with `tune save --agent "<you>"` (marked
  AI-tuned). Never edit presets by hand to tune them, never present an untested or
  failing preset as tuned, and ask the user before sudo dependency installs.
- **Manifest:** `engines/<engine>/models/<model-id>.toml` (format in
  `engines/README.md`). `<model-id>` = `<family>-<params>-<quant>`, lower case.
- **Be truthful about capabilities:**
  - `capabilities` lists only what was tested on this engine;
  - `features_off` lists engine features that are broken for this model;
  - `thinking` (`"always"` / `"off-by-default"`) records how its reasoning behaves;
  - `vision` lists the files that image input needs.
- **Tools work on every model.** Native tool calling where the engine has it;
  otherwise the provider emulates it through the prompt (`tool_mode`). Only
  `tool_mode = "off"` refuses tools, and that needs a written reason.
- **Downloads:** `[[source]]` from Hugging Face with `include` globs, or
  `method = "helper"` when files need post-processing. Give `size_gib`,
  `min_vram_gib` and `min_ram_gib`.
- **Memory data (`[fit]`):** measured VRAM before context and KV per token (two
  context lengths, a straight line), host-RAM tables, the context limit and `uses`.
  Recommended depends on it. Other published quantizations go in `[[fit.quant]]`
  with their file sizes; cite both in `REFERENCES.MD`.
- **Presets:** each card gets at least two presets per model:
  - a default one;
  - a long-context one: the largest window that loads and answers a prompt
    filling it, measured on the card.

  Preset ids are unique on a card (the same id on another card is the same
  role there). Provider model ids are the preset title as a slug
  (`<family>-<context>-<quant>-<slots>`), one model per preset; older
  `<family>-<preset id>` ids stay as aliases so clients keep working.
- **Preset titles and descriptions:** the title is generated,
  `<model> · <context> · <quant> · <slots>`; the preset's `name` is its purpose.
  The description is one to three sentences about this preset only;
  capabilities, memory, speed and the weights' origin are generated from data.
- **Licences:** add the weights' licence to the root `README.md`.

## Implementing API endpoints

The provider (port 18740) speaks four dialects to clients and one to engines:

| Dialect | File |
|---|---|
| OpenAI `/v1/*` (chat, completions, responses), Anthropic `/v1/messages` | `api_openai.py` |
| Ollama `/api/*` | `api_ollama.py` |
| LM Studio `/api/v0/*`, `/api/v1/*` | `api_lmstudio.py` |
| Shared generation, streaming, HTTP | `api_common.py`, `httpio.py`, `toolemu.py` |

- **One engine dialect:** translate every request to the engine's
  OpenAI-compatible API in one place (`api_common`), then back. Don't add
  engine-specific branches to an endpoint.
- **Capabilities come from `ModelEntry`** (manifest + engine `[provider]`).
  Refuse unsupported requests with a 400 in that dialect's error shape *before*
  loading a model. Never advertise what isn't served.
- **Both modes:** every generating endpoint supports streaming and
  non-streaming, returns usage and the dialect's finish reasons, and keeps the
  client's model name in responses.
- **Model switching:** a request naming another model waits for in-flight
  requests, then swaps; other callers queue FIFO. Never block the event loop;
  engine I/O is async.
- **Security:** bind to 127.0.0.1; accept browser origins only from local pages.
- **Documentation:** document each new endpoint in `cli/README.md` (Model
  provider), including what is refused and why.

## Testing

- **Never disturb the user's running UI or servers**: ports 18740, 18742 and
  18743. Use test ports 28740–28743 (`IK_PROVIDER_PORT=28740 PORT=28742`) after
  checking they are free, and stop everything you started.
- **Before reporting done:**
  - `./tests/run.sh` passes, and `tests/gpu/run.sh` for changes to the UI, engines
    or model setup;
  - `ik-local-ai-cli --list engines|presets|provider` loads without warnings;
  - provider changes passed the review suite (OpenAI, Ollama and LM Studio
    sections) against a real model for each affected engine.
- **Report measured results only.** If something couldn't be run, say so.
- **Debugging an engine:** read its history with `ik-local-ai-cli logs <engine> --errors --json`
  and follow `docs/ENGINE-LOGS.md` (format, markers, triage). Never delete or truncate
  `engines/<id>/logs/engine.log*` while investigating.
