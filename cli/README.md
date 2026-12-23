# ik-local-ai-cli

Terminal UI and headless runner for the engine modules in [`../engines/`](../engines/README.md).
It installs engines and their dependencies, models and updates, runs presets for the
selected GPU, and shows live throughput and memory graphs and logs.

```bash
../install.sh                  # once: config, GPU registry, cli/.venv, ~/.local/bin/ik-local-ai-cli
ik-local-ai-cli                # terminal UI, from any directory
ik-local-ai-cli --help         # headless and listing flags
```

## Command line

| Command | What it does |
|---|---|
| `ik-local-ai-cli` | Terminal UI |
| `ik-local-ai-cli --preset xe-single` | UI with that preset selected |
| `ik-local-ai-cli --headless` | Model provider only: loads models when requests ask for them |
| `ik-local-ai-cli --headless --preset <id>` | Serve a preset in the foreground (plus the provider); Ctrl+C / SIGTERM stops it |
| `ik-local-ai-cli --headless --engine <id> [--model <id>]` | The engine's default preset for the GPU (or the one using that model) |
| `--gpu <id>` | Use another registered GPU than the selected one |
| `--idle off\|15\|30m\|2h\|1h30m` | Headless auto-unload (default: the UI setting) |
| `--force` | Run an engine that isn't `supported` on the GPU |
| `--quiet` | Headless: don't mirror the engine log to stdout |
| `--versions` · `--update [V]` · `--rollback [V]` · `--channel stable\|rc\|beta` | Versions of the CLI itself (see below); `--yes` accepts the changelog |
| `--list presets\|engines\|models\|gpus\|provider\|recommend` | Print and exit (`provider` = what `/v1/models` offers; `recommend` = what to run here, per application) |
| `engine list\|status\|deps\|versions\|install` | Engines without the UI, for scripts and agents (`--json`; `install` shows the plan until `--yes`) |
| `provider status\|key\|lan\|local-key` | API keys and LAN access of the model provider (see *API keys and LAN access*) |
| `tune guide\|knobs\|trial\|trials\|show\|save\|list\|remove` | Measured tuning trials on test ports, and saving the best as an **AI-tuned** preset ([docs/AI-TUNING.md](../docs/AI-TUNING.md)) |
| `--set KEY=VALUE` · `--exit-on-crash` | Headless with `--preset`: change a setting for this run only; exit when the engine crashes |
| `logs [engine] [--errors] [--source S] [--since T] [-n N] [--json]` | Read the persistent engine logs (see *Engine logs*) |
| `model guide\|engines\|list\|search\|files\|add\|download\|check\|params\|preset\|remove\|catalog` | Guided model setup without the UI, for scripts and agents (`--json` on each; [docs/MODEL-SETUP.md](../docs/MODEL-SETUP.md)) |
| `engine install ENGINE [REF] [--no-test] [--without PATCH\|all]` · `engine rollback ENGINE` | Build and load-test a release, then switch to it · switch back to the kept build |
| `settings headroom [--vram GIB] [--ram GIB] [--engine ID]` · `settings reply-checks` · `settings safeguards` | [Memory to keep free](#memory-headroom), [broken-engine checks](#when-an-engine-breaks), load limits |
| `settings disk` | WSL: how much space its disk file could give back to Windows, and how ([wsl-settings.MD](../wsl-settings.MD)) |
| `settings export [PATH]` · `settings import ZIP [--paths]` | Save / restore your settings, presets and added models as one zip |

Headless refuses to start when the engine isn't supported on the GPU (unless
`--force`), isn't installed, or the preset's model isn't downloaded. It exits
with code 2 and says how to fix it.

## Navigation

| Key | Action |
|---|---|
| `↑` / `↓` | Move in the menu or list. The view follows the menu highlight. |
| `Enter` / `→` | Enter the highlighted view, or run the highlighted action |
| `Esc` / `←` | Back (closes a dialog, or returns to the menu) |
| `l` | Logs (full screen): `←/→` switch log (engine log / server / install / models per engine), `f` follow, `e` errors only, `c` clear |
| `r` | Rescan (storage, engines, recommendations) |
| `q` / `Ctrl+C` | Quit. This also stops a server the UI started, and cancels running jobs. |

Dialogs work the same way: arrows to choose, Enter to confirm, Esc to cancel,
PgUp/PgDn to scroll long text such as release notes.

## Views

- **Network & keys:** LAN access on/off, the one-time Windows forwarding, allowed devices,
  API keys (new, revoke, last use) and whether this computer needs a key too (see *API keys and
  LAN access* below).
- **Dashboard:** server state, preset, PID, uptime and endpoint, plus 3-minute graphs:
  - **Generation:** live tok/s across all requests (line), plus each request's decode speed (●).
  - **Prompt processing:** prefill tok/s over time. Each request's prefill is drawn back into the seconds it ran once the request finishes, because that's when the engine reports it.
  - **Memory:** VRAM used, host RAM, server RSS (trend; current values are in the text area).
  - **GPU utilisation.**

  Below the graphs:
  - **Now:** idle / prefilling / generating.
  - **Last request:** TTFT, prefill and decode speed, prompt and cached tokens. TTFT is shown here only, not graphed.
  - **Last 3 minutes:** averages over the graph window.
  - **Totals:** requests, tokens, prefix-cache hit rate, MTP acceptance.

  xe-serve publishes prefill/decode tokens and seconds only when a request
  finishes, so per-request numbers appear at completion.

  **TTFT** is the server's prefill time per request, not a client-side
  measurement. Checked against client-measured streaming TTFT on a B60, it
  matched within 0.02–0.05 s for 0.4K–63K-token prompts (for example 6.82 s vs
  6.84 s at 30K tokens). It does **not** include time spent waiting for a
  free slot, which happens with more concurrent requests than the preset's slots. On WSL, VRAM and GPU % are the
  real numbers from Windows performance counters, streamed by one long-lived
  `powershell.exe` (`Get-Counter`).
- **Live output:** the text the engine is writing now, and the last 20 replies: reasoning in grey, tool calls in
  cyan, the self-test in yellow. A reply that looks like garbage is marked `?`, one that ended with an error `✖`. *Reload
  the model* is the first aid. Shows requests through the model provider (not the engine's own port). The text is kept in
  memory only, 64K characters per reply, and never saved. It costs about 0.4 µs per token and, while the view is open,
  3 % of a CPU core; the speed of the model doesn't change [ref: m-wsl-evict].
- **Server & presets:** only the actions that apply now (*Start*, or *Stop*, *Switch to*
  the selected preset and *Unload model now* while one runs), *Settings* (auto-unload when
  idle, safeguards), the model provider, a GPU switch (with more than one registered GPU), and the presets
  for the selected GPU from every engine, grouped by engine with its support status.
  - **Preset titles** are `<model> · <context> · <quant> · <slots>`; the provider uses the same names.
  - **Preset details:** what the preset is for, then the same rows for every model: capabilities (tool calling, reasoning, vision, JSON mode), context, memory (and whether it fits comfortably), measured speed, where the weights come from and whether they're downloaded, the engine, the provider model id, then the engine settings and the `--headless` command.
  - **Custom presets** are marked ✎.
- **Engines:** for each engine module:
  - **Support** on the selected GPU (✓ supported / ⚠ experimental / ✖ unsupported, with the engine's notes).
  - **Dependencies:** what this GPU and platform need, with live checks. Installing runs in the terminal; the UI steps aside so sudo can prompt.
  - **Install / Update:** the release notes for everything you'd gain, then *Accept*. Builds run as background jobs with progress here and in the install log.
  - **Versions & rollback:** every release, marked installed / newer / older. A rollback shows the notes you'd **lose**. llama.cpp and xe-serve are [built side by side](#engine-builds): the previous build is kept and switching back to it is instant.
  - **Models:** download (resumable), verify (size + sha256), delete (files shared with another downloaded model are kept).
  - **Customize presets:** opens your presets for the card (`~/.config/ik-local-ai/profiles/<engine>/<card>.toml`, created from a copy of the default preset) in `$EDITOR`.
  - **Uninstall engine:** removes the source, build and logs. Models stay.

  Updates are checked against GitHub at startup (cached for an hour); *Check for
  updates now* forces it. Anything not `supported` on the GPU asks first.
- **Model setup:** the guided setup — engine, model (curated, the engine build's own catalog,
  or a Hugging Face search for GGUF engines), quantization with its fit on this GPU, options
  (n-gram/engram table, vision projector, MTP drafter), download, then the settings with safe
  defaults for this machine and a live memory estimate, saved as a preset for the card. Also: the
  models you added (download, make a preset, remove), **Export / Import settings** (one zip), and
  *Refresh engine model lists*. Same steps on the command line: see below and
  [docs/MODEL-SETUP.md](../docs/MODEL-SETUP.md).
- **Downloads:** what is downloading now (progress bar, size, speed, time left, the last log
  lines), models left half-downloaded on disk (only files of their own count), and what
  finished this session. Enter on one: **Stop** (the files stay), **Stop and clear**,
  **Retry** / **Resume** (continues where it stopped), **Clear** (delete its unfinished files;
  files other models use stay), **Hide**, or its log. A
  notification (and the terminal bell) says when a download finishes or fails. Deleting files
  is done in Models & storage.
- **Models & storage:** the models folder, disk space, and a table of what is stored, biggest
  first: models (✓ downloaded / ◐ partial / ● in use), files in the models folder that no model
  uses, and engine builds. **Enter** on a row: download, verify, delete, mark several for one
  delete, show models that aren't downloaded (shortcuts: d, Space, a). Engines are removed only
  through Enter → Uninstall. The last change is shown under the totals.
- **Recommended:** what to run on this machine, per application (see below).
- **Benchmarks:** opens and closes the local benchmark page, and measures memory speed (see below).
- **Logs:** per engine its **engine log** (the whole history, below), then live tails of
  `server.log`, `install.log` and `models.log` (the latest run of each), and
  **Activity**: every install, update, uninstall, download, verify and delete.

### Engine logs (for debugging an engine)

`engines/<id>/logs/engine.log` keeps everything an engine did, across restarts: server output
of every start, reload and exit, builds, downloads, verifications and uninstalls, from the UI,
`--headless`, and the helpers when you run them by hand (`engine.sh install`, `start`, …).
Each line has a time, a level (`I`, `W`, `E`) and where it came from:

```
2026-12-18 16:38:51.352 E [server] error: invalid argument: --no-such-flag
2026-12-18 16:38:51.382 E [server] === server exited with code 1 (crash: error: invalid argument: --no-such-flag)
```

Each file is capped at 100 MiB and rotated, keeping 3 files (`engine.log`, `.1`, `.2`; at most
300 MiB per engine). Change it with `IK_ENGINE_LOG_MAX_MB` and `IK_ENGINE_LOG_FILES`.
Read it in Logs (`e` shows only errors and warnings), or:

```bash
ik-local-ai-cli logs                         # every engine: size and its last errors
ik-local-ai-cli logs llama-cpp --errors      # one engine's error history
ik-local-ai-cli logs xe-serve --source server --since "2026-12-18 09:00" -n 500 [--json]
```

How to read and interpret the logs (format, markers, levels, JSON, triage steps, common causes):
[docs/ENGINE-LOGS.md](../docs/ENGINE-LOGS.md).

When a server crashes or a job fails, the message names the cause (the most telling error line
the engine printed) and points at the engine log. A helper that lost its executable bit (a copy
or an edit from Windows) runs through `bash` with a warning, instead of failing.

### Activity log

`~/.local/share/ik-local-ai/activity.log` keeps one line per change to what is installed or
stored, from the UI, `--update`/`--rollback`, and the engine helpers when you run them by hand:

```
2026-12-16 22:06:04  ui        ok         delete      strata      Qwen3.8-Flash-Next · IQ2_XS (Strata pack)  [64.8 GiB]  ~/models/strata/models/IQ2_XS  — 4 files
2026-12-16 21:54:12  helper    ok         install     xe-serve    v0.15.0
```

Columns: time, source (`ui`, `cli`, `helper`), result, action, engine, what, then size, path
and details when known. It rotates at 2 MiB (one previous file, `activity.log.1`).
After any install, download or delete every view that shows it is rebuilt; Models & storage
also rescans when opened if its last scan is older than 30 s.

## Versions of the CLI

The CLI is versioned with [SemVer](https://semver.org/) and three channels:

| Channel | Versions | Offers |
|---|---|---|
| beta | `0.2.0-beta.3` | everything (beta, rc, stable) |
| rc | `0.2.0-rc.1` | release candidates and stable releases |
| stable | `0.2.0` | stable releases only |

`0.2.0-beta.3` < `0.2.0-rc.1` < `0.2.0`. A clone follows the channel of the version
it runs until you pick another one (saved in `~/.local/share/ik-local-ai/cli-state.json`).

- **In the UI:** Engines → *ik-local-ai-cli … versions*. It fetches the release tags
  and lists the releases in your channel, plus *Roll back to the previous version*.
  The detail shows what you gain, or what a rollback loses, from `CHANGELOG.md`.
  Accept runs the switch in the terminal; restart the UI afterwards.
- **Headless:** `ik-local-ai-cli --versions`, `--update` (newest in the channel),
  `--update 0.2.0-rc.1`, `--rollback` (the previous version), `--rollback 0.1.0-beta.1`,
  `--channel stable|rc|beta`. `./install.sh versions|update|rollback` do the same.
- **How a switch works:** `git checkout` of the tag `v<version>`, then the Python
  requirements are reinstalled if they changed and the new code must import. If any
  step fails, it goes back to the version you had.
- **Refused:** a clone on a branch (a development checkout: use git, or
  `--force-detach`) and a clone with modified tracked files. Your `_custom.toml`
  presets and everything in `~/.config` and `~/.local/share` are untouched.
- **Releases** are published on GitHub from the same tags, with the changelog
  section as notes; beta and rc are marked as pre-releases.

## Recommended

A list of the models this machine can run, **grouped by engine** and sorted into
three fits:

| Fit | Meaning |
|---|---|
| ✔ Fits on GPU | Some quantization fits in VRAM with at least 16K tokens of context |
| ◐ Partially fits | Only with part of the weights in host RAM (engines that can offload, e.g. llama.cpp's `CPU_MOE`; slower), or only with a short context |
| ✖ Doesn't fit | Not even that, with any quantization |

Each row shows the model's best quantization and its largest recommended context.
Highlighting a model shows, on the right:

- **Good for:** its applications (agents, coding, chat, reasoning, long documents,
  images, several clients), with why: tool calling, window size, reasoning mode.
- **Quantizations:** every quantization known for that engine, with its fit, the
  **largest recommended context**, and the GPU and host RAM it needs at that
  context. Ones marked *not packaged* are published upstream but have no manifest
  here yet; *est.* means estimated from file sizes rather than measured.
- **Next step, presets, description.** Presets longer than the comfortable context
  are flagged. **Enter** selects the model's best preset; `r` refreshes.

How the numbers are made: each manifest's `[fit]` section has the VRAM the engine
uses before any context (measured), the KV cache per token, the host-RAM tables and
the model's context limit. A model may plan 88 % of a GPU's VRAM (the rest is for the
driver, the display and other apps) and the host RAM minus 6 GiB. The *This machine*
entry shows what was detected: platform (WSL or Linux), CPU and its vector features,
host RAM (on WSL, `.wslconfig` sets it) and each GPU. `--list recommend` prints the
same list.

## Engine builds

llama.cpp and xe-serve versions are built side by side (`[build] isolated` in `engine.toml`). An
install or update:

1. checks the free disk space;
2. builds in a new folder, `~/.local/share/ik-local-ai/engines/<engine>/versions/<version>-<time>`, inside a
   sandbox: only that folder is writable, your home folder, Windows drives and credentials are hidden,
   and the build's memory is limited. The network stays on for downloads;
3. loads your smallest downloaded model with the new build and asks one question. This is skipped,
   with a note in the log, when no model is downloaded or the GPU is in use;
4. switches to it, and keeps the build you had. **Versions → Switch back** or
   `ik-local-ai-cli engine rollback <engine>` returns to it without rebuilding.

If a step fails or you cancel, the installed version was never touched. A build you had before this
layout (for example `~/src/llama.cpp`) becomes the kept one on the first update and is never deleted
automatically. The sandbox needs `bubblewrap` and memory limits need a systemd user session; without
them the build runs unprotected and the log says so (`IK_BUILD_SANDBOX=off` turns the sandbox off,
`require` refuses to build without it). It protects against a bad build, not against a malicious engine:
the result runs as your user. Strata is prebuilt and installs in place.

## Memory headroom

Server & presets → *Settings* → *Headroom*, or `ik-local-ai-cli settings headroom`: memory an engine
leaves free for everything else, for all engines or per engine. Automatic is 1 GiB of VRAM, and 6 GiB of
RAM (a fifth of the RAM on small machines).

| Engine | VRAM | Host RAM |
|---|---|---|
| all | Before a load, the preset's need is compared with what is free. If it is too tight you are asked, and offered a context that fits. Never reduced silently. | The engine is stopped when it uses more than was available at start minus the headroom |
| xe-serve | also keeps the value you set free itself (`--vram-reserve-mb`) | |
| llama.cpp | | its prompt cache (8 GiB) shrinks to a quarter of the limit when RAM is short |
| Strata | also keeps it free itself on NVIDIA and AMD (`vram-reserve-mib`; not tested on hardware) | |

Loads from the provider or `--headless` can't ask: they go ahead with a warning in the engine log, or
are refused when [safeguards](#safeguards) are on. VRAM used by other programs is known in the UI, and
headless with safeguards on; otherwise the whole card counts as free.

## When an engine breaks

An engine can go wrong without crashing. For requests through the model provider (Settings → *Reply
checks*, or `ik-local-ai-cli settings reply-checks`):

- **Damaged model (self-test):** another program that fills the card can damage the loaded model, seen under WSL2
  [ref: m-wsl-evict]. It may then write readable nonsense that no filter can tell from an answer. So the model answers
  three easy questions after every load (0.7 to 4 s), and again before the next request when GPU memory was moved out
  of VRAM or a reply looked like garbage. If it gets most of them wrong it is loaded again and the request goes to the
  fresh model; the client only waits longer. A reply that is being written while the damage happens ends with an
  error. Closing a program that used much VRAM also causes a test. On engines with one slot, the test costs the
  prompt cache, so the next long prompt is read again. GPU memory is watched through the Windows counters (WSL2);
  elsewhere only the text gives the reason.
- **Empty output:** a reply that generates 8,192 tokens without new text (3,000 when GPU memory was just moved), or ends
  after 64 without any.
- **Unreadable output:** when at least 48 of the last 256 characters are invalid (and 20 %), the
  reply ends with an error. Requests that contain such characters themselves aren't checked.
- **Stalls:** no text for 60 minutes at the start of a reply (long prompts are slow), or for 10 minutes
  inside one.

Either way the engine is unloaded, and the next request starts it fresh. A reply cut off by a crash also
ends with an error instead of looking finished. A preset that fails 3 times in 10 minutes isn't loaded
automatically until the window has passed; starting it by hand always works. The engine's own port
isn't checked.

## Safeguards

Off by default. Server & presets → *Settings* → *Safeguards* turns them on and sets the limits
(VRAM 80–98 % of the GPU, host RAM 70–95 %, and how many seconds over a limit
count). When on:

- **Before a load:** a preset is refused if its VRAM need (measured `vram_gib`, else
  the model's `min_vram_gib`) is over the VRAM limit, or if host RAM is already over
  the RAM limit. This applies to Start, the model provider and reloads after an
  idle unload, with the reason in the error.
- **While loading or running:** if RAM or VRAM stays over its limit, a load in
  progress is stopped and a running model is unloaded. That preset is then refused
  until you change the limits, so it can't load, cross the limit and unload in a loop.
- **VRAM in use** is read from the Windows GPU counters on WSL. Where it can't be
  read, only the pre-load VRAM check applies.

Engines that size their KV cache to fill the card (xe-serve's multi-slot Qwen4
presets) sit near 97 % VRAM by design; use the 98 % limit for them.

### Safeguards for one model

Server & presets → *Settings* → *Per-model safeguards* gives a model its own memory limits and reply checks. What is
set there wins over the global value; everything else follows it, also when it changes later. The same without the UI:

    ik-local-ai-cli settings safeguards --model xe-serve/<model id> --on --vram-max 85
    ik-local-ai-cli settings reply-checks --model xe-serve/<model id> --stall 20 --self-test off
    ik-local-ai-cli settings safeguards --model xe-serve/<model id> --clear

A model file can carry defaults in `[safeguards]` ([engines/README.md](../engines/README.md)); your own values win over them.

## Benchmarks

### Memory speed

Benchmarks → *Measure memory speed* (or `ik-local-ai-cli bench memory`, `--show` for the last result, `--json`) reads
VRAM, host RAM and the models disk at full speed for about 10 seconds. Writing a token means reading the model's
active weights once, so the slowest place they are in sets the limit:

    tokens/s ≤ 1 ÷ (GB read from VRAM ÷ VRAM speed + GB read from RAM ÷ RAM speed)

- **What is read:** all weights of a dense model (`[fit] read_gib`), the active share of a mixture-of-experts model
  (3/35 of a `35B-A3B`). Models whose files don't say it show no limit.
- **It is a limit, not a forecast:** for one chat without drafting. MoE models usually stay well below it; drafting
  (MTP, DSpark, DFlash) can go above it. Presets measured on the card are shown next to it.
- **How:** VRAM with an OpenCL kernel on the selected GPU (the card's listed bandwidth where OpenCL is missing, for
  example NVIDIA under WSL2), RAM with read-only scans on several threads, disk with direct reads of your largest model
  files (a 1 GiB temporary file, deleted afterwards, when there are none).
- **When:** no model may be running. Downloads, builds and games also lower the result.
- The result is saved per GPU in `~/.local/share/ik-local-ai/bench/memory.json` and used in *Recommended*.

### Model benchmarks

Benchmarks → *Open benchmark server* starts a local web page
(`http://127.0.0.1:18745/`, or a free port if that one is taken) and *Open the page
in a browser* opens it (on WSL it opens in Windows). It measures **raw model
output** through the model provider; there are no tools or agent harness.

| Category | Graded by | What |
|---|---|---|
| Math | the page | Final-answer problems; the reply must end with `ANSWER: …` |
| Time & dates | the page | Time-zone and DST edges, weekdays, ISO weeks, durations |
| Proofs | you | *Correct* / *Flawed* per reply, or A/B between two models |
| Visual | you, A/B | SVG drawings and an HTML canvas animation, rendered side by side |
| Speed | measured | TTFT, prefill and decode tok/s, with an 8K and a 32K-token prompt |

- **Runs:** pick models and prompts; they run one model at a time. Each model is
  loaded first, so load time isn't counted as TTFT.
- **Measurements:** TTFT is the first streamed token (answer or reasoning); decode
  = completion tokens ÷ time after it; prefill = prompt tokens ÷ TTFT.
- **Results and votes** are saved in `~/.local/share/ik-local-ai/bench/` (one JSON
  file per run, `votes.jsonl`), so they survive restarts and can be compared later.
- **Prompts** live in `localai_cli/bench/prompts.toml`. Every expected answer was
  checked with Python; borrowed prompts cite their source in `REFERENCES.MD`.
- **Lifetime:** the server is part of the UI process. It stops when the UI quits,
  with the page's *Close server* button, with *Close* in the UI, or after 30 minutes
  without page activity while no run is going.
- **Isolation:** the module (`localai_cli/bench/`) talks to models only through the
  provider's HTTP API and is imported only when opened. It listens on 127.0.0.1,
  accepts requests only from its own page, and shows generated SVG/HTML in sandboxed
  frames that can run their own scripts but can't reach the network or the page.

## Model provider

While the UI or `--headless` runs, `ik-local-ai-cli` is also a local **model provider** on
`127.0.0.1:18740` (`[provider] port` in `~/.config/ik-local-ai/config.toml`; `0` turns it off).
It speaks the three APIs local tools usually expect, so agents written for **OpenAI**,
**Ollama** or **LM Studio** work without changes:

| API | Base URL | Endpoints |
|---|---|---|
| OpenAI (+ Anthropic Messages) | `http://127.0.0.1:18740/v1` | `GET /models`, `GET /models/{id}`, `POST /chat/completions`, `/completions`, `/responses`, `/messages`, `/messages/count_tokens`; `POST /tokenize`, `/detokenize` (no `/v1`) |
| Ollama | `http://127.0.0.1:18740` | `GET /api/tags`, `/api/ps`, `/api/version`; `POST /api/show`, `/api/chat`, `/api/generate`, `/api/pull` |
| LM Studio | `http://127.0.0.1:18740` | `GET /api/v1/models`; `POST /api/v1/models/load`, `/api/v1/models/unload`, `/api/v1/chat`; `GET /api/v0/models[/{id}]`; `POST /api/v0/chat/completions`, `/completions` |
| Provider | `http://127.0.0.1:18740` | `GET /health`, `/status`, `/` (never load a model) |

**Models.** Every **preset** for the selected GPU whose engine is installed (and not
`unsupported` on the GPU) and whose model is downloaded is one model, named after the preset
title `<model> · <context> · <quant> · <slots>`:

| | Example |
|---|---|
| Display name | `Qwen4-35B-A3B · 128K · XeBit4.3+INT8 · 4 slots` |
| Id (`"model"`) | `qwen4-35b-a3b-128k-xebit4.3-int8-4slots` |
| Ollama name | `qwen4-35b-a3b:128k-xebit4.3-int8-4slots` |
| Older ids, still accepted | `qwen4-35b-a3b-xe-agents`, `qwen4-35b-a3b:xe-agents`, `xe-agents` |

The id changes when a preset's context, quant or slots change; the preset id
(`xe-agents`) never does, so pin that in configs that must survive edits. The description
lists capabilities, context, the preset's note and where the weights come from. Any name
above works in `"model"`, as do `ik-local-ai/<id>`, `<id>:latest` and a model manifest id. With no `"model"`, the loaded preset
answers. Responses report the name the client asked for, not the engine's own name or file path.

**Loading and switching.** A request for a model that isn't loaded waits while the provider
loads it. Only one model fits the GPU, so a **switch** waits for the requests running on the
current model to finish (including clients of the engine's own port, read from its `/metrics`).
Other callers wait in line, first come first served. Explicit control: Ollama `keep_alive: 0`
(unload) or an empty prompt (load), and LM Studio `/api/v1/models/load|unload`. Auto-unload
when idle applies as before, and the next request loads the model again.

**Capabilities, so agents know what each model can do:**

- **`/v1/models`:** `context_length` and `capabilities`, with these keys:
  - `vision`, `tools`, `reasoning`, `reasoning_efforts`
  - `structured_outputs`, `json_mode`, `logprobs`, `embeddings`, `parallel_requests`
  - Also `supported_parameters` (OpenRouter style) and `architecture.input_modalities` (`image`
    when the vision weights are on disk).
- **Ollama `/api/show`:**
  - `capabilities` (`completion`, `tools`, `thinking`, `vision`)
  - `details` (family, parameter size, quantization)
  - `model_info.<arch>.context_length`, and `parameters` with `num_ctx`
- **LM Studio `/api/v1/models`:**
  - `capabilities` (`vision`, `trained_for_tool_use`, `reasoning.allowed_options`)
  - `max_context_length`
  - `loaded_instances` for the loaded model, with its context and parallel slots
- **Where the data comes from:** the model manifest (`tools`, `reasoning`, `vision` files) and the
  engine's `engine.toml` `[provider] features`.

**Request adaptation:**

- **Reasoning effort:** `reasoning_effort` / `reasoning.effort` (`minimal` … `max`, `off`/`none`,
  `on`) is mapped onto the levels the engine accepts. Example: llama.cpp rejects `medium` for
  Qwen4, so it becomes `high`. The engine's live list comes from `/v1/capabilities` (xe-serve) or
  `/props` (llama.cpp) once the model is loaded.
- **Ollama `think`:**
  - `false` turns thinking off.
  - `true` / a level turns it on.
  - Thinking comes back in `message.thinking`.
- **Ollama tool calls:** arguments come back as objects. `role: tool` results with `tool_name` are
  matched to their calls.
- **Tools on every model:** models whose engine has no native tool calling (Inkling-2 on xe-serve)
  get it from the provider (`capabilities.tool_mode: "prompt"`; native ones say `"native"`):
  - the tool list goes into the system prompt, and the model is asked to answer with
    `<tool_call>{"name": …, "arguments": {…}}</tool_call>` blocks;
  - those blocks come back as normal `tool_calls` (finish reason `tool_calls`), streamed or not,
    on `/v1/chat/completions`, Ollama `/api/chat` and LM Studio `/api/v0/chat/completions`;
  - earlier tool calls and `tool` results in the history are rewritten as text, so the engine only
    sees plain chat. `tool_choice` (`none` / `required` / a named function) and
    `parallel_tool_calls: false` are honoured;
  - while streaming, text that could be the start of a call is held back until it is clear;
  - `/v1/responses` and `/v1/messages` with tools return a 400 for these models (use chat completions).
- **Ollama images:** `images` (base64) become image parts.
- **Ollama `format`:** `json` / a schema becomes `response_format`.
- **Ollama `options`:** `temperature`, `top_p`, `top_k`, `seed`, `stop`, `num_predict`, penalties,
  and on llama.cpp also `min_p` and `repeat_penalty`.
- **Anthropic `thinking: {type: disabled}`:** works on both engines.
- **LM Studio `/api/v1/chat`:**
  - `input` text / image parts, `system_prompt`, `reasoning`, `max_output_tokens`
  - stateful `previous_response_id` (the last 256 chats, in memory)
  - streaming as LM Studio's named SSE events (`chat.start` … `chat.end`)

**Refused up front, before any model switch:**

- Images for a model without vision (`image_input_not_supported`).
- Tools for a model whose manifest sets `tool_mode = "off"`.
- Embeddings (`/v1/embeddings`, `/api/embed`): the presets are chat models.
- A `context_length` above the preset's (LM Studio): the error lists presets that fit.
- Model management (`/api/create|copy|delete|push|blobs`, `/api/v1/models/download`): models are
  managed here (Engines → Models). `/api/pull` succeeds for models that are already downloaded.
- LM Studio `integrations` (MCP). Unknown models get `404 model_not_found` with the list of
  available ids.

**Security:**

- The provider binds to 127.0.0.1 only and needs no API key unless you turn that on.
- Browsers can call it only from local pages (`http://localhost`, `127.0.0.1`, `app://`), not from an HTML
  file opened from disk.
  Requests with another `Origin` get `403`, like Ollama's default `OLLAMA_ORIGINS`.
  Neither do requests with a foreign `Host` name (DNS rebinding) unless they carry an API key. The
  engine's own port follows the same rules. The engine itself listens one port higher (18743), for the
  provider only: programs on this computer can reach it without a key.

**In the background without the UI:** `./install.sh service install` adds a systemd user
service that runs `ik-local-ai-cli --headless`, starting with WSL (`./install.sh service
remove` to undo). While it runs, the UI shows its servers as *running outside the GUI*
and doesn't serve the provider itself. Stop the service (`systemctl --user stop
ik-local-ai`) to manage servers from the UI.

**Hermes:**

- **Setup:** `hermes config set providers.ik-local-ai.base_url http://127.0.0.1:18740/v1`,
  `...model qwen4-35b-a3b-128k-xebit4.3-int8-4slots` (or the stable preset id `xe-agents`), `...discover_models true`.
- **Detection:** Hermes sees the LM Studio API and reads it for context lengths and reasoning
  options.
- **Images:** Hermes doesn't take vision from any listing for a custom provider. Set
  `providers.ik-local-ai.models.<id>.supports_vision true` so images go to the model directly
  instead of through a separate vision model.

### API keys and LAN access (Network & keys)

Both are off by default: the provider answers on `127.0.0.1` without a key, as before.

- **API keys:** Network & keys → *New API key…* generates a key (`ik-…`, 256 bits), shows it
  once and copies it to the clipboard; only its SHA-256 is kept
  (`~/.config/ik-local-ai/provider-keys.json`, mode 600, never in settings exports). Give each
  device or app its own key and revoke it there. Clients send it as
  `Authorization: Bearer <key>` (OpenAI, Ollama and LM Studio clients) or `x-api-key: <key>`
  (Anthropic clients).
- **Require a key on this computer** (off by default): local apps need a key too. Clients that
  can't send one (some Ollama apps) stop working; the benchmark page keeps working.
- **Not encrypted:** LAN traffic is plain HTTP. Anyone who can listen on the network can read prompts and
  keys, so use it on networks you trust, give every device its own key, and revoke keys you no longer use.
  For untrusted networks put a VPN or an HTTPS tunnel in front.
- **LAN access** (WSL on Windows): other devices use `http://<windows-ip>:18748/v1` and always
  need a key. Nothing listens on another address inside WSL: the provider opens a *gateway* on
  WSL `127.0.0.1:18749`, WSL's localhost forwarding brings it to Windows, and a Windows port
  proxy exposes it on port 18748 [ref: wsl-networking] [ref: netsh-portproxy]. The Windows part
  is set up **once**: the first time you turn LAN access on, Windows shows an administrator
  (UAC) prompt to add the port proxy and a firewall rule (your subnet, or the addresses you list,
  on Private networks only). After that the toggle opens and closes the gateway without a prompt;
  while it is off, connections to 18748 are refused. *Windows forwarding → Remove* undoes the
  setup. On native Linux, LAN access isn't available yet.

The same from a terminal (for scripts and agents; `--json` on each):

```bash
ik-local-ai-cli provider key new laptop       # prints the key once
ik-local-ai-cli provider key list | revoke laptop
ik-local-ai-cli provider lan setup            # once, administrator prompt [--allow 192.168.1.20,192.168.1.21]
ik-local-ai-cli provider lan on | off | status | remove
ik-local-ai-cli provider local-key on | off
```

Settings changed with the CLI apply when the UI or `--headless` starts; the Network & keys
view applies them at once. Rejected requests get HTTP 401 and are counted in the view.

## Server lifetime

A server started from the UI (or `--headless`) is **bound** to it:
- It runs in its own process group, so Stop and Quit terminate the whole process tree.
- `PR_SET_PDEATHSIG` makes the kernel stop it if the UI dies in any way, including
  a crash, `kill -9`, or the terminal being closed.

A server started outside (an engine helper's `start` in tmux) is detected by its
port and shown as *running (outside GUI)*. Stop works on it too, but quitting
leaves it running. The helpers refuse to `stop`/`start` over a server the UI manages.

## Auto-unload when idle

A model loaded from the UI is unloaded after a period with no requests, which frees
its VRAM (about 18 GiB for the Agents preset) and host RAM.

- **Wait time:** the default is **30 min**. Choose *Off*, 15 min, 30 min, 60 min,
  2 hours or *Custom* (`45`, `90m`, `1h30m`, up to 7 days) under Server & presets →
  *Settings* → *Auto-unload when idle*. The setting is saved in `~/.config/ik-local-ai/settings.json`.
- **Same endpoint after unload:** the UI keeps the engine's normal port open
  (`127.0.0.1:18742` for xe-serve) through a small proxy, and runs the engine on the
  next port (18743).
- **Reload on request:** when a request arrives while the model is unloaded, the UI
  loads it again, holds the request until the model is ready, then answers it. That
  first request takes about the model's load time longer than usual.
- **What counts as use:** any request moving data. Polls of `/health` and `/metrics`
  don't count and don't wake the model; while unloaded they get a `503` with
  `{"status": "unloaded"}`.
- **Scope:** servers started from this UI or with `--headless`, while that process
  runs (`--idle` overrides the setting in headless mode). Servers started with an
  engine helper's `start` command are not affected.

## Layout

```
cli/
├── ik-local-ai-cli        launcher (uses cli/.venv; linked into ~/.local/bin)
├── requirements.txt       textual, textual-plotext (requirements.lock: exact versions and sha256)
└── localai_cli/
    ├── __main__.py        flags: UI, --headless, --list
    ├── app.py             Textual UI (views, navigation)
    ├── engines_ui.py      Engines view: deps, install/update/rollback, models, custom presets
    ├── screens.py         log view, confirm / pick dialogs, idle and safeguard pickers
    ├── config.py          user config, GPU registry, engine modules, profiles, manifests
    ├── updates.py         GitHub releases, changelogs, install state
    ├── models.py          manifest status, download, verify, delete
    ├── jobs.py            background jobs (builds, downloads) with logs + progress
    ├── enginelog.py       persistent per-engine log (capped, rotated) + error detection
    ├── logs_cli.py        `logs` command: read the engine logs
    ├── headless.py        --headless runner and --list
    ├── provider.py        model provider: catalog + capabilities, routing, on-demand load/switch
    ├── api_ollama.py      Ollama API on the provider (/api/*)
    ├── api_lmstudio.py    LM Studio API on the provider (/api/v1/*, /api/v0/*)
    ├── api_common.py      one generation through the engine's OpenAI stream (shared by both)
    ├── httpio.py          small async HTTP/1.1 server + engine client helpers
    ├── server.py          bound start/stop, unload, external server detection
    ├── idle.py            auto-unload settings + wake-on-request proxy
    ├── stats.py           /metrics, /proc, Windows GPU counters
    ├── storage.py         model and engine storage
    ├── recommend.py       Recommended view and --list recommend
    ├── selfupdate.py      versions of the CLI: channels, update, rollback
    ├── guard.py           hardware safeguards (limits, pre-load check, watchdog)
    ├── overrides.py       one model's own safeguards and reply checks; the table of all settings
    ├── selftest.py        is the loaded model damaged? questions with known answers
    ├── replies.py         the text of the last replies (memory only)
    ├── output_ui.py       Live output view
    ├── headroom.py        VRAM and RAM to keep free: settings, check before a load, RAM limit
    ├── builds.py          side-by-side engine builds: sandbox, load test, switch, rollback
    ├── sandbox.py         bubblewrap and memory-limited scopes
    ├── health.py          reply checks (noise, stalls) and the crash-loop limit
    └── bench/             benchmark web page (separate module, opened on demand)
        ├── server.py      HTTP server bound to the UI, JSON API, sandboxed /artifact
        ├── runner.py      runs through the provider, timing, grading
        ├── prompts.toml   the prompt set
        └── static/        index.html + app.js (plain HTML and JavaScript)
```
