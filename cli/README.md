# ik-local-ai-cli

The manual of the terminal UI, the command line and the model provider. To install it, see the
[quick start](../README.md#quick-start). Paths such as `~/.config/ik-local-ai` are those of Linux and WSL2; [Windows has its
own](../docs/WINDOWS.md#where-your-files-are).

**Use it**
- [Command line](#command-line)
- [Navigation](#navigation) and [views](#views)
- [Recommended](#recommended): which models fit this machine
- [Customizing profiles](#customizing-profiles)
- [Auto-unload when idle](#auto-unload-when-idle)
- [Benchmarks](#benchmarks): [official benchmark](#official-benchmark), [power and energy](#power-and-energy), [memory speed](#memory-speed), [memory map](#memory-map), [model benchmarks](#model-benchmarks)

**Connect apps**
- [Model provider](#model-provider): OpenAI, Anthropic, Ollama and LM Studio APIs
- [API keys and LAN access](#api-keys-and-lan-access-network--keys)

**When something goes wrong**
- [Safeguards](#safeguards): memory limits and broken replies
- [When an engine breaks](#when-an-engine-breaks)
- [Logs](#logs)
- [Known issues](#known-issues)

**How it works**
- [Versions of the CLI](#versions-of-the-cli)
- [Engine builds](#engine-builds)
- [Server lifetime](#server-lifetime)

Two words used everywhere: a **profile** (the command line also says *preset*) is a model with its
settings, such as context length and parallel requests. A **slot** is one request the engine can work
on at the same time as others.

## Command line

Without arguments, `ik-local-ai-cli` opens the UI. `--preset ID` opens it with that profile selected.

### Serve without the UI

| Command | What it does |
|---|---|
| `--headless` | Model provider only: loads models when requests ask for them |
| `--headless --preset ID` | Also loads that profile at once |
| `--headless --engine ID [--model ID]` | The same with the engine's default profile, or the one that uses that model |

| Option | |
|---|---|
| `--gpu ID` | Use another registered GPU than the selected one |
| `--idle off\|15\|30m\|2h\|1h30m` | Unload after this long without requests (default: the UI setting) |
| `--set KEY=VALUE` | With `--preset`: change a setting for this run only |
| `--exit-on-crash` | Exit with code 1 when the engine crashes |
| `--force` | Run an engine that isn't *supported* on the GPU |
| `--quiet` | Don't repeat the engine's log on the terminal |

Ctrl+C or SIGTERM stops it, and on Windows also closing the window. It exits with code 2, and says how to fix it, when the engine isn't
installed or supported, or the model isn't downloaded.

### Look things up

`--list` prints one of these and exits:

| `--list …` | |
|---|---|
| `presets` | Profiles for the selected GPU |
| `engines`, `models`, `gpus` | What is known, and what is installed or downloaded |
| `provider` | The models the provider offers |
| `recommend` | What to run on this machine |

### Commands

Each has `--help`, and nearly all take `--json` for scripts and agents.

| Command | What it does |
|---|---|
| `engine list\|status\|deps\|versions\|install\|rollback` | Engines. `install` only shows the plan until you add `--yes` |
| `model guide\|engines\|list\|search\|files\|add\|check\|download\|originals\|params\|preset\|remove\|catalog` | [Model setup](../docs/MODEL-SETUP.md) |
| `profile list\|show\|memory\|set\|copy\|save\|reset` | [Profiles](#customizing-profiles) and the [memory map](#memory-map) |
| `bench official\|results\|publish` | The [official benchmark](#official-benchmark), and sharing its results |
| `bench memory\|scores\|energy` | [Memory speed](#memory-speed), the [leaderboard](#model-benchmarks) and [energy per session](#power-and-energy) |
| `tune guide\|knobs\|trial\|trials\|show\|save\|list\|remove` | [Measured tuning](../docs/AI-TUNING.md), saved as *AI-tuned* profiles |
| `provider status\|key\|lan\|local-key` | [API keys and LAN access](#api-keys-and-lan-access-network--keys) |
| `settings safeguards` | [Safeguards](#safeguards), for all models, one engine or one model |
| `settings disk` | WSL: space its disk file could [give back to Windows](../wsl-settings.MD#disk-space-wsls-disk-doesnt-shrink-by-itself) |
| `settings export [PATH]`, `settings import ZIP` | [Save and restore](../docs/MODEL-SETUP.md#export-and-import) settings, profiles and added models |
| `logs [ENGINE] [--errors]` | [Engine logs](#logs) |
| `--versions`, `--update`, `--rollback`, `--channel` | [Versions of the CLI](#versions-of-the-cli) |

## Navigation

| Key | Action |
|---|---|
| `↑` / `↓` | Move in the menu or list |
| `Enter` / `→` | Open the highlighted view, or run the highlighted action |
| `Esc` / `←` | Back |
| `PgUp` / `PgDn` | Scroll a long text in a dialog |
| `g` | Dashboard on a small terminal: the other graphs |
| `l` | Logs, full screen: `←/→` another log, `f` follow, `e` errors only, `c` clear |
| `r` | Refresh the view |
| `q` / `Ctrl+C` | Quit. Stops the server the UI started, and running jobs |

## Views

In the order of the menu.

### Run

**Dashboard** shows the running server and graphs of the last three minutes:

- *Generation:* tokens per second over all requests (line) and of each finished request (●).
- *Prompt processing:* how fast prompts are read. xe-serve reports it when a request ends, so it is
  drawn back into the seconds it took.
- *Memory* (VRAM, host RAM, the server's own) and *GPU utilisation*. On WSL they come from Windows'
  performance counters.
- *Power* of the graphics card and the processor, and *Tokens per watt* ([what they mean](#power-and-energy)). On a small
  terminal they are on a second page: `g`.

Below them are the last request, averages, totals and the energy of this session. **TTFT**, the time to the first token, is the
engine's own number. It matched what a client measures within 0.05 s, but leaves out waiting for a free
slot.

**Live output** shows the text being written and the last 20 replies: reasoning in grey, tool calls in
cyan, the self-test in yellow. `?` marks a reply that looks like garbage, `✖` one that ended with an
error; *Reload the model* is the first aid. Only requests through the model provider appear. The text
stays in memory, up to 64K characters per reply, and is never saved. It doesn't slow the model down
[ref: m-wsl-evict].

**Model profiles** lists every profile for the selected GPU, downloaded models first. **Enter** opens
its menu:

- *Start*, *Restart* or *Download the model*; *Select* chooses it without starting.
- *Customize…* changes common settings with a live memory estimate. *Edit as text…* opens the whole
  profile in `$EDITOR`. *Copy to a new profile…* leaves the original as it is.
- *Memory map* opens the profile's [memory map](#memory-map).
- *Safeguards for this model…* sets its own limits.
- *Back to the curated profile…* or *Delete this profile…* undoes your changes.

Tags say where a profile comes from: *customized* (a curated one you changed), *yours*, or *AI-tuned*.

### Models

**Recommended** shows what fits this machine: [below](#recommended).

**Memory map** shows where the model of each profile goes: VRAM, host RAM or only the disk. **Enter** shows the
same for other context lengths. More: [below](#memory-map).

**Model setup** guides you through adding a model: engine, model, quantization with its fit, options such
as images or a drafter, download, settings. The result is a profile for your card. Details and the same
steps on the command line: [docs/MODEL-SETUP.md](../docs/MODEL-SETUP.md).

**Downloads** shows running downloads with speed and time left, the ones that wait, and those finished in this
session. Each engine downloads one model at a time; start more and they queue up. Closing the app empties the queue.
**Enter** on one offers *Stop* (the files stay), *Stop and clear*, *Retry* (goes on where it stopped),
*Clear* and its log. You get a notification when a download ends.

**Models & storage** lists everything on disk, biggest first: models (✓ downloaded, ◐ partial, ● in
use), files no model uses, and engines. **Enter** on a row:

- download or resume, verify, delete, or mark several to delete together;
- for a model you added: *Make a profile*, *Remove*, and for a converted one *Delete the originals*;
- for an engine: *Uninstall*.

Shortcuts: `d` delete, `Space` mark, `a` also show models that aren't downloaded, `w`
[WSL's disk file](../wsl-settings.MD#disk-space-wsls-disk-doesnt-shrink-by-itself). Files that another
downloaded model uses are always kept.

### Settings

**Engine settings** starts with the app: unload when idle, the GPU, versions, checking for updates, export
and import. Then comes a row per engine; **Enter** opens its actions:

- *Install* / *Update* shows the release notes first. The build runs in the background.
- *Dependencies* lists what your GPU needs, and installs it in the terminal so `sudo` can ask. What WSL doesn't
  need, such as an NVIDIA driver, is marked and never installed.
- *Versions & rollback* lists every release, with the notes you would gain or lose. For llama.cpp and
  xe-serve the previous build is kept, so [going back](#engine-builds) is instant.
- *Memory to keep free, reply checks* are this engine's own [safeguards](#safeguards).
- *Uninstall* removes the build and logs. Models stay.

**Safeguards** covers memory to keep free and broken replies: [below](#safeguards).

**Network & keys** covers API keys and access from other devices:
[below](#api-keys-and-lan-access-network--keys).

### Tools

**Benchmarks** runs the official benchmark and shares its results, opens the benchmark page, and measures memory speed:
[below](#benchmarks).

**Logs** opens full screen: [below](#logs).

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

- **Memory:** the [memory map](#memory-map) of the best quantization at its largest recommended context: what goes
  into VRAM and host RAM, and what other context lengths need. It is an estimate until you download the model.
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

## Customizing profiles

Curated profiles are never changed themselves. Your version is saved in
`~/.config/ik-local-ai/profiles/<engine>/<card>.toml` under the same id, replaces the curated one in every list, is tagged
*customized*, and shows what differs. It survives updates and is part of the settings export. *Back to the curated
profile* removes it.

- Measured numbers (VRAM, speed) belong to the settings they were measured with. They are dropped when you change a
  setting, and memory is estimated instead. An AI-tuned profile you edit keeps its mark and says that it was edited.
- Text is checked before it is saved; when it can't work you can go back to the editor. Another `id` saves it
  as a new profile.
- A running model keeps its settings until it is restarted; you are asked.

The same without the UI:

    ik-local-ai-cli profile list                                  # what is curated, customized or yours
    ik-local-ai-cli profile set xe-single --set context=65536     # setting ids: model params; or an env variable
    ik-local-ai-cli profile show xe-single > p.toml               # edit it, then:
    ik-local-ai-cli profile save xe-single p.toml
    ik-local-ai-cli profile copy xe-single "Long context"
    ik-local-ai-cli profile reset xe-single

## Auto-unload when idle

A model loaded from the UI is unloaded after a period with no requests, which frees
its VRAM (about 19 GiB for the Agents profile) and host RAM.

- **Wait time:** the default is **30 min**. Choose *Off*, 15 min, 30 min, 60 min,
  2 hours or *Another value…* (`45`, `90m`, `1h30m`, up to 7 days) under Engine settings →
  *Unload when idle*. The setting is saved in `~/.config/ik-local-ai/settings.json`.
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

## Benchmarks

### Official benchmark

The same tests with the same settings for every model, so results from different computers can be compared. *Benchmarks →
Official benchmark* asks for a profile. Or:

```bash
ik-local-ai-cli bench official xe-single     # run it: about 2 to 10 minutes
ik-local-ai-cli bench results                # your results
ik-local-ai-cli bench publish <id>           # the filled-in form on GitHub; --pr writes the file for a pull request
```

- **It measures** tokens per second, prefill, whether all tests passed, the context size and tokens per watt.
  [How, and all published results](../benchmarks/README.md).
- **It loads the model itself,** on its own ports. Stop running models first and don't use the computer meanwhile.
- **Nothing is sent by the app.** *Publish a result* shows everything that is shared, then opens a form on GitHub that you
  submit yourself. Paths and free-form engine arguments are left out.
- Results are saved in `~/.local/share/ik-local-ai/bench/official/`.

### Power and energy

| Where | What |
|---|---|
| Dashboard | Watts and tokens per watt over the last 3 minutes, and the kWh of this session |
| Benchmark page, *Run* and *Results* | Watts over the time of a run, energy and tokens per watt of each prompt |
| Benchmark page, *Energy* | kWh and tokens per watt per day, per profile and per session |
| `bench energy`, `tune trials` | The same as text |

- **Tokens per watt** = tokens per second ÷ watts, the same as tokens per joule. Higher is better.
- **A session** lasts from loading a model until it is unloaded. Its energy is in **kWh** (watts × time) and includes the time the
  model waited. Tokens per watt count only the time it worked. Sessions of the UI and of `--headless` are saved in
  `~/.local/share/ik-local-ai/energy/sessions.jsonl`.
- **What counts:** the graphics card and the processor, also what other programs use of them. RAM modules, disks and the power
  supply's losses don't, so the wall socket shows more.

What a computer reports:

| | WSL2 and Windows | Native Linux |
|---|---|---|
| **NVIDIA** | Whole card, from `nvidia-smi` | The same |
| **Intel** | GPU chip only, from the Windows driver | From the kernel driver, whole card if it has that |
| **AMD** | Not available | From the kernel driver |
| **Processor** | Windows' *Energy Meter* counters | RAPL, which usually only root may read |

- **GPU chip only** means without the card's memory: Intel's driver returns 0 for the rest on Battlemage cards
  [ref: igcl-card-energy]. These numbers look better than they are, so don't compare them with those of a whole card.
- Tested on an Arc Pro B60 under WSL2 [ref: m-power-b60-wsl] and on Windows. The other sources are written after their documentation and tested with
  simulated readings only.
- To read RAPL without root, change the permissions of `/sys/class/powercap/intel-rapl:*/energy_uj` yourself. They are
  closed on purpose: other programs could learn something about your computer from exact power readings.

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

### Memory map

The *Memory map* view, the *Memory* tab of the benchmark page, or
`ik-local-ai-cli profile memory ID [--context N] [--json]` show where a model's memory goes:

![Memory map: parts of the model in VRAM and host RAM, by context length](../docs/images/memory-map.png)

- **By place:** VRAM, host RAM and *on disk only* (in the files but not loaded, such as images when they are off).
- **By part:** layers, experts, word tables, images, drafter, lookup tables, context (KV cache) and working memory.
- **By layer:** the size of each layer and how much of it is in VRAM.
- **By context length:** the VRAM each length needs, and whether it fits.

Part and layer sizes are read from the headers of the downloaded files. The total is measured for the profile where a
measurement exists, else estimated; *working memory* is what the total holds beyond the parts. A model that isn't
downloaded is estimated from its file size, evenly per layer. When an engine picks by itself which experts go to host
RAM, every layer is shown with the same share.

### Model benchmarks

Benchmarks → *Open benchmark server* starts a local web page
(`http://127.0.0.1:18745/`, or a free port if that one is taken) and *Open the page
in a browser* opens it (on WSL it opens in Windows). It tests models through the model provider.

| Category | Score | Graded by | What |
|---|---|---|---|
| Math | Single | the page | Final-answer problems; the reply must end with `ANSWER: …` |
| Time & dates | Single | the page | Time-zone and DST edges, weekdays, ISO weeks, durations |
| Agentic | Agentic | the page | Tasks worked through with tools: fix a config, refund by a policy, trace an outage |
| Proofs | – | you | *Correct* / *Flawed* per reply, or A/B between two models |
| Visual | – | you, A/B | SVG drawings and an HTML canvas animation, rendered side by side |
| Speed | – | measured | TTFT, prefill and decode tok/s, with an 8K and a 32K-token prompt |

Every category also shows [energy and tokens per watt](#power-and-energy).

- **Leaderboard:** one row per profile, ranked by either score, with search, an engine filter and *only the best
  profile of each model*. Charts save as PNG or SVG, the table as CSV. `ik-local-ai-cli bench scores [--json]` prints it.
- **Scores (0 to 100):** each result earns `100 × quality × (0.7 + 0.3 × par ÷ (par + seconds))`.
  - Par is 60 s for a question and 120 s for a task. A right answer earns 85 at par and at least 70 however
    long it takes. A wrong one earns nothing.
  - The score is the average over the suite's prompts, from the last three results of each. After you change a
    profile, a new result replaces the older ones.
  - Models that haven't done the whole suite rank below those that have.
  - The weights are our choice, not a standard. Compare scores from the same machine only.
- **Agentic tasks** (`localai_cli/bench/tasks.toml`) are small made-up worlds of files and records in memory. Nothing on
  this machine is read or changed. Quality is the share of the goals reached, and 0 if the model did something it wasn't
  asked to, such as a second refund.
- **Runs:** pick models (grouped by model, with search) and prompts; they run one model at a time. Each model is
  loaded first, so load time isn't counted. Runs with other options than the defaults get a row of their own.
- **Measurements:** TTFT is the first streamed token (answer or reasoning); decode
  = completion tokens ÷ time after it; prefill = prompt tokens ÷ TTFT.
- **Results and votes** are saved in `~/.local/share/ik-local-ai/bench/` (one JSON
  file per run, `votes.jsonl`), so they survive restarts and can be compared later.
- **Prompts** live in `localai_cli/bench/prompts.toml`. Every expected answer was checked with Python;
  changing a prompt drops its older results from the scores; borrowed prompts cite their source in
  `REFERENCES.MD`.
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
It speaks the APIs local tools usually expect, so programs written for **OpenAI**, **Anthropic**,
**Ollama** or **LM Studio** work without changes:

| API | Base URL | Endpoints |
|---|---|---|
| OpenAI (+ Anthropic Messages) | `http://127.0.0.1:18740/v1` | `GET /models`, `GET /models/{id}`, `POST /chat/completions`, `/completions`, `/responses`, `/messages`, `/messages/count_tokens`; `POST /tokenize`, `/detokenize` (no `/v1`) |
| Ollama | `http://127.0.0.1:18740` | `GET /api/tags`, `/api/ps`, `/api/version`; `POST /api/show`, `/api/chat`, `/api/generate`, `/api/pull` |
| LM Studio | `http://127.0.0.1:18740` | `GET /api/v1/models`; `POST /api/v1/models/load`, `/api/v1/models/unload`, `/api/v1/chat`; `GET /api/v0/models[/{id}]`; `POST /api/v0/chat/completions`, `/completions` |
| Provider | `http://127.0.0.1:18740` | `GET /health`, `/status`, `/` (never load a model) |

### Models and names

Every **preset** for the selected GPU whose engine is installed (and not
`unsupported` on the GPU) and whose model is downloaded is one model, named after the preset
title `<model> · <context> · <quant> · <slots>`:

| | Example |
|---|---|
| Display name | `Qwen4-35B-A3B · 128K · XeBit4.3+INT8 · 4 slots` |
| Id (`"model"`) | `qwen4-35b-a3b-128k-xebit4.3-int8-4slots` |
| Ollama name | `qwen4-35b-a3b:128k-xebit4.3-int8-4slots` |
| Older ids, still accepted | `qwen4-35b-a3b-xe-agents`, `qwen4-35b-a3b:xe-agents`, `xe-agents` |

The id changes when a preset's context, quant or slots change; the preset id (`xe-agents`) never does, so pin
that in configs that must survive edits. The description lists capabilities, context, the preset's note and
where the weights come from. Any name above works in `"model"`, as do `ik-local-ai/<id>`, `<id>:latest` and a
model manifest id. With no `"model"`, the loaded preset answers. Responses report the name the client asked
for, not the engine's own name or file path.

### Loading and switching

A request for a model that isn't loaded waits while the provider
loads it. Only one model fits the GPU, so a **switch** waits for the requests running on the
current model to finish (including clients of the engine's own port, read from its `/metrics`).
Other callers wait in line, first come first served. Explicit control: Ollama `keep_alive: 0`
(unload) or an empty prompt (load), and LM Studio `/api/v1/models/load|unload`. A model that was
[unloaded when idle](#auto-unload-when-idle) is loaded again by the next request.

### What each model can do

The listings tell programs the capabilities of each model:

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

### How requests are adapted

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
- **Anthropic `thinking: {type: disabled}`:** works on xe-serve and llama.cpp.
- **LM Studio `/api/v1/chat`:**
  - `input` text / image parts, `system_prompt`, `reasoning`, `max_output_tokens`
  - stateful `previous_response_id` (the last 256 chats, in memory)
  - streaming as LM Studio's named SSE events (`chat.start` … `chat.end`)

### What is refused

Before any model is switched:

- Images for a model without vision (`image_input_not_supported`).
- Tools for a model whose manifest sets `tool_mode = "off"`.
- Embeddings (`/v1/embeddings`, `/api/embed`): the presets are chat models.
- A `context_length` above the preset's (LM Studio): the error lists presets that fit.
- Model management (`/api/create|copy|delete|push|blobs`, `/api/v1/models/download`): models are
  managed here (Models & storage). `/api/pull` succeeds for models that are already downloaded.
- LM Studio `integrations` (MCP).
- Unknown models: `404 model_not_found`, with the list of available ids.

### Security

- The provider binds to 127.0.0.1 only and needs no API key unless you turn that on.
- Browsers can call it only from local pages (`http://localhost`, `127.0.0.1`, `app://`), not from an HTML file
  opened from disk. Requests with another `Origin` get `403`, like Ollama's default `OLLAMA_ORIGINS`.
- Requests with a foreign `Host` name (DNS rebinding) are refused, unless they carry an API key.
- The engine's own port follows the same rules. The engine itself listens one port higher (18743 for xe-serve), for
  the provider only: programs on this computer can reach it without a key.

### In the background, without the UI

On Linux and WSL2, `./install.sh service install` adds a systemd user
service that runs `ik-local-ai-cli --headless`, starting with WSL (`./install.sh service
remove` to undo). While it runs, the UI shows its servers as *running outside the GUI*
and doesn't serve the provider itself. Stop the service (`systemctl --user stop
ik-local-ai`) to manage servers from the UI.

On Windows, `.\install.ps1 service install` does the same from sign-in on ([more](../docs/WINDOWS.md#in-the-background)).

### Hermes

- **Setup:** `hermes config set providers.ik-local-ai.base_url http://127.0.0.1:18740/v1`,
  `...model qwen4-35b-a3b-128k-xebit4.3-int8-4slots` (or the stable preset id `xe-agents`), `...discover_models true`.
- **Detection:** Hermes sees the LM Studio API and reads it for context lengths and reasoning
  options.
- **Images:** Hermes doesn't take vision from any listing for a custom provider. Set
  `providers.ik-local-ai.models.<id>.supports_vision true` so images go to the model directly
  instead of through a separate vision model.

### API keys and LAN access (Network & keys)

Both are off by default: the provider answers on `127.0.0.1` without a key.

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
- **LAN access** (WSL2 and Windows): other devices use `http://<windows-ip>:18748/v1` and always
  need a key. The app itself listens on no other address: the provider opens a *gateway* on
  `127.0.0.1:18749`, which WSL's localhost forwarding also brings to Windows, and a Windows port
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

## Safeguards

The Safeguards view, or `ik-local-ai-cli settings safeguards`. Every value applies to all models; an exception for one
engine or one model wins over it, value by value.

**Memory.** One amount per kind stays free for everything else. Each can be off on its own.

| Setting | Default | What it does |
|---|---|---|
| Keep VRAM free | 1 GiB | If loading a profile would leave less, you are asked, and offered a context that fits. Never reduced silently. |
| Keep RAM free | 6 GiB (a fifth on small machines) | The same question; and the engine is stopped when it uses more than was available at start minus this. |
| Enforce the limits | off | Refuses such loads instead of asking, and unloads a model when memory runs short while it loads or runs. |
| Unload when low for | 5 s | How many seconds in a row memory has to be short before that. Not the same as *Unload when idle*. |

- **Loads that programs request** (the provider, `--headless`) can't ask: they go ahead with a warning in the engine log,
  or are refused with *Enforce the limits*.
- **Running short** means less than half of the amount is left. An engine that fills the card leaves exactly the amount
  itself, and other programs always take a little of it. The profile is then refused until you change one of its
  memory limits, so it can't load, run short and unload in a loop.
- **What a profile needs** is its measured VRAM, else an estimate, else the model's minimum. VRAM used by other programs
  is read from the Windows GPU counters on WSL2 and Windows; elsewhere the whole card counts as free and only loads are checked.
- **What engines do with an amount you set:** xe-serve keeps the VRAM free itself (`--vram-reserve-mb`), Strata too on
  NVIDIA and AMD (`vram-reserve-mib`; not tested on hardware). vLLM takes a smaller share of the card. llama.cpp shrinks its prompt cache (8 GiB) to a quarter
  of the RAM limit when RAM is short.

**Broken replies.** Self-test, unreadable or empty text, and how long a reply may stand still: [When an engine
breaks](#when-an-engine-breaks).

    ik-local-ai-cli settings safeguards                                             # show
    ik-local-ai-cli settings safeguards --keep-vram 2 --keep-ram off --enforce on   # GiB, auto or off
    ik-local-ai-cli settings safeguards --engine llama-cpp --keep-vram 1.5
    ik-local-ai-cli settings safeguards --model xe-serve/<model id> --stall 20 --self-test on
    ik-local-ai-cli settings safeguards --model xe-serve/<model id> --clear

`settings headroom` and `settings reply-checks` still work, and so do `--on`, `--off`, `--vram-max` and
`--ram-max` (percent). A model file can carry its own values in `[safeguards]`
([engines/README.md](../engines/README.md)); they rank between the engine's and yours for the model.

## When an engine breaks

An engine can go wrong without crashing. The provider watches the replies that pass through it, and ends one with
an error when something is wrong. The limits are in [Safeguards](#safeguards) → *Broken replies*.

| Problem | When a reply is ended |
|---|---|
| Unreadable text | At least 48 invalid characters that make up a fifth of the last 256, or one character repeats 1,000 times. Not checked when the request itself contains such characters |
| No text | 8,192 tokens without any new text, or a finished reply of 64 tokens or more without any |
| Standing still | No text for 60 minutes at the start (long prompts are slow), or for 10 minutes later on |

The engine is then unloaded, and the next request starts it fresh. A reply cut off by a crash also ends with an
error instead of looking finished. A profile that fails 3 times in 10 minutes isn't loaded automatically until that
time has passed; starting it by hand always works. Requests to the engine's own port aren't checked.

### The self-test

Under WSL2, another program that fills the card can damage the loaded model [ref: m-wsl-evict]. It may then write
readable nonsense, which no filter can tell from an answer. The self-test finds this. It is off by default; turn it on
before you load the model, because later answers are compared with the first ones.

- The model answers three easy questions after every load (0.7 to 4 s). It answers them again before the next request
  when GPU memory was moved out of VRAM, or when a reply looked like garbage.
- If it gets most of them wrong, it is loaded again and the request goes to the fresh model. The client only waits longer.
- A reply being written while the damage happens ends with an error.
- Closing a program that used much VRAM also causes a test.
- On engines with one slot a test costs the prompt cache, so the next long prompt is read again.
- GPU memory is watched through the Windows counters, so only on WSL2 and Windows. Elsewhere only garbage text causes a test.

With the self-test off, a reply that looks like garbage is only marked `?` in Live output.

## Logs

| Log | What it holds |
|---|---|
| Engine log | Everything an engine did, across restarts: output, builds, downloads, crashes |
| `server`, `install`, `models` | The latest run of each |
| Activity | One line per install, update, uninstall, download, verify and delete |

When a server crashes or a job fails, the message names the cause and points at the engine log. Read it
in the UI (`l`, then `e` for errors only) or with `ik-local-ai-cli logs <engine> --errors`. Format,
sizes and how to find a cause: [docs/ENGINE-LOGS.md](../docs/ENGINE-LOGS.md).

The activity log is `~/.local/share/ik-local-ai/activity.log`. Its columns are time, source (`ui`,
`cli` or `helper`), result, action, engine, what, and then size, path and details when known:

```
2026-12-16 21:54:12  helper    ok         install     xe-serve    v0.15.0
```

## Known issues

- **vLLM on Intel cards under WSL2 is very slow with models that don't fit.** An Arc Pro B60 (24 GB) gives WSL 22.3 GiB minus
  what Windows programs use. Gemma-4 26B fits and writes 57-60 tokens per second; Qwen4 doesn't, and writes 0.6. Use xe-serve
  or Strata for Qwen4 [ref: m-wsl-vram-limit].
- **One graphics card at a time.** A PC can have several, also of different brands, but models are not split over them
  ([details](../docs/WSL2.md#several-graphics-cards)).

## Versions of the CLI

The CLI is versioned with [SemVer](https://semver.org/) and three channels:

| Channel | Versions | Offers |
|---|---|---|
| beta | `0.2.0-beta.3` | everything (beta, rc, stable) |
| rc | `0.2.0-rc.1` | release candidates and stable releases |
| stable | `0.2.0` | stable releases only |

`0.2.0-beta.3` < `0.2.0-rc.1` < `0.2.0`. A clone follows the channel of the version
it runs until you pick another one (saved in `~/.local/share/ik-local-ai/cli-state.json`).

- **In the UI:** Engine settings → *Version*. It fetches the release tags
  and lists the releases in your channel, plus *Roll back to the previous version*.
  The detail shows what you gain, or what a rollback loses, from `CHANGELOG.md`.
  Accept runs the switch in the terminal; restart the UI afterwards.
- **Headless:** `ik-local-ai-cli --versions`, `--update` (newest in the channel),
  `--update 0.2.0-rc.1`, `--rollback` (the previous version), `--rollback 0.1.0-beta.1`,
  `--channel stable|rc|beta`. On Linux and WSL2, `./install.sh versions|update|rollback` do the same.
- **How a switch works:** `git checkout` of the tag `v<version>`, then the Python
  requirements are reinstalled if they changed and the new code must import. If any
  step fails, it goes back to the version you had.
- **Refused:** a clone on a branch (a development checkout: use git, or
  `--force-detach`) and a clone with modified tracked files. Your
  profiles and everything in `~/.config` and `~/.local/share` are untouched.
- **Releases** are published on GitHub from the same tags, with the changelog
  section as notes; beta and rc are marked as pre-releases.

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

If a step fails or you cancel, the installed version was never touched. The sandbox needs `bubblewrap` and
memory limits need a systemd user session; without them the build runs unprotected and the log says so
(`IK_BUILD_SANDBOX=off` turns the sandbox off, `require` refuses to build without it). Windows itself has neither. It protects against a
bad build, not against a malicious engine: the result runs as your user. Strata is prebuilt and installs in
place.

## Server lifetime

A server started from the UI (or `--headless`) is **bound** to it:
- It runs in its own process group, so Stop and Quit terminate the whole process tree.
- The system stops it if the UI dies in any way, including a crash, `kill -9`, or the terminal being
  closed (`PR_SET_PDEATHSIG` on Linux, a job object on Windows).

A server started outside (an engine helper's `start` in tmux) is detected by its
port and shown as *running (outside GUI)*. Stop works on it too, but quitting
leaves it running. The helpers refuse to `stop`/`start` over a server the UI manages.

## Code

The code is in `cli/localai_cli/`: one module per subject, with what it does in its first lines. `*_ui.py` are the views,
`*_cli.py` the commands, `api_*.py` the provider's dialects.
