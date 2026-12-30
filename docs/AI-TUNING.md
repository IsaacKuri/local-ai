# AI tuning: how an agent installs, loads and tunes models

This guide is for AI agents (and the people running them) that want to make local models
faster or more capable with ik-local-ai-cli. Every step has a command with `--json` output, so
an agent can do the whole loop without the terminal UI. Anything an agent tunes is saved as a
preset marked **AI-tuned**, so people can always tell it apart from curated and hand-made
presets.

- [Rules for agents](#rules-for-agents)
- [The whole loop at a glance](#the-whole-loop-at-a-glance)
- [Step 1: engines](#step-1-engines)
- [Step 2: models and presets](#step-2-models-and-presets)
- [Step 3: tuning](#step-3-tuning)
- [Step 4: saving the result](#step-4-saving-the-result-the-ai-tuned-identifier)
- [Reporting to the user](#reporting-to-the-user)
- [Exit codes](#exit-codes)

Related guides: [MODEL-SETUP.md](MODEL-SETUP.md) (adding models in detail) and
[ENGINE-LOGS.md](ENGINE-LOGS.md) (reading the logs when something fails).

## Rules for agents

1. **Don't disturb the user's setup.** Their UI, provider and servers use ports 18740–18760.
   Trials run on test ports (provider 28741, engine 28742 and 28743), and `tune trial` refuses
   the user's ports. Never stop the user's servers. If a trial says an engine holds the GPU,
   ask the user to stop it.
2. **Ask before you install anything system-wide.** Missing dependencies need `sudo`: show the
   user the commands that `engine deps` prints and let them run them. Building an engine
   (`engine install … --yes`) and downloading models (`model download`) are fine once the user
   has asked for that model or engine. Both take time and disk space, so say how much first.
3. **Measure; don't guess.** Every claim of "faster" or "works" comes from a trial. Report the
   numbers of the baseline and of the tuned trial.
4. **Never pass a failing preset off as tuned.** `tune save` refuses trials with failed tests
   unless you pass `--force`, and then the failure is written into the preset. Say so.
5. **Identify yourself.** Pass `--agent "<model name> via <tool>"` to trials and saves. The
   agent name is stored in the preset and shown in the UI.
6. **Change only the user's files through the CLI.** Don't edit `engines/` in the repo or the
   TOML files in `~/.config/ik-local-ai` by hand. Use `tune save`, `tune remove` and the `model`
   commands.

## The whole loop at a glance

```bash
# 1. Machine and engines
ik-local-ai-cli engine list --json
ik-local-ai-cli engine status <engine> --json
ik-local-ai-cli engine deps <engine> --json            # exit 3 = the user must install something (sudo)
ik-local-ai-cli engine install <engine> --json         # shows the plan + changelog (exit 3)
ik-local-ai-cli engine install <engine> <tag> --yes --json

# 2. A model and a preset
ik-local-ai-cli model list <engine> --json             # or: model search / model files (Hugging Face)
ik-local-ai-cli model add <engine> <id> --download --json
ik-local-ai-cli model preset <engine> <model-id> --json   # safe defaults for this card; prints the preset id

# 3. Tune
ik-local-ai-cli tune knobs <preset> --json
ik-local-ai-cli tune trial <preset> --agent "<you>" --json                 # baseline
ik-local-ai-cli tune trial <preset> --set <knob>=<value> --agent "<you>" --json
ik-local-ai-cli tune trials --preset <preset> --json
ik-local-ai-cli tune save <trial-id> --agent "<you>" --baseline <baseline-trial-id> --notes "<why>" --json

# 4. Check and report
ik-local-ai-cli tune trial <new-preset-id> --agent "<you>" --json
ik-local-ai-cli tune list --json
```

`ik-local-ai-cli tune guide` prints the same loop.

## Step 1: engines

| Command | What it tells you |
|---|---|
| `engine list` | Each engine, whether it supports this GPU (`supported`, `experimental`, `unsupported`), installed version |
| `engine status E` | Version, support notes, dependencies, this GPU's presets (with `ai_tuned`), the engine log path |
| `engine deps E` | Each dependency ✔/✖. Exit code 3 and `install_command` for what is missing (sudo: the user runs it) |
| `engine versions E` | The releases, newest first, and which is installed |
| `engine install E [TAG]` | Without `--yes`: the plan and the release notes, exit 3. With `--yes`: builds it as a job and waits |

An install never replaces a working build with a broken one: if the build fails, the previous
build stays, and the failure and its cause are in the engine log. Builds can take 5–25 minutes
(SYCL and HIP compile from source). With `--json`, wait for the command to return.

## Step 2: models and presets

See [MODEL-SETUP.md](MODEL-SETUP.md) for the details. In short:

- `model list <engine>` shows what the engine can run, with the fit on this GPU
  (`gpu`, `partial` or `none`), memory and the largest context.
- `model add <engine> <id|REPO:QUANT> --download` adds it and downloads it. Downloads resume
  and are checked (size and sha256).
- `model preset <engine> <model-id>` saves a preset with safe defaults for this card and prints
  its id. Start tuning from that preset.

Presets that exist already are listed by `ik-local-ai-cli --list presets`. The third column
shows `curated`, `customized` (a curated one the user changed), `yours` (made by the user) or `ai-tuned`.

## Step 3: tuning

### Knobs

`tune knobs <preset> --json` lists what can change for that preset: the setting id, its env
var, current value, choices or range, and what it affects. `--set` takes either the id
(`context=65536`) or the env var (`CTX=65536`). Env vars in CAPITALS that the list doesn't show
(for example `EXTRA_ARGS`, `UBATCH`, `GGML_SYCL_*`) are passed to the engine unchecked. They
are explained in the settings at the top of the engine's helper, `engines/<engine>/helpers/engine.py` or `engine.sh`.

Typical knobs and what they trade:

| Knob | Engine env | Faster when… | Costs |
|---|---|---|---|
| `context` | `CTX`, `MAX_SEQ`, `STRATA_CONTEXT` | smaller (less KV cache, faster attention at long prompts) | the longest prompt it accepts |
| `slots` | `PARALLEL`, `MAX_CONCURRENT` | more slots = more total throughput for several clients | memory; per-request speed and context (shared context on some engines) |
| `kv` | `KV_TYPE`, `KV_QUANT` | smaller types (`q8_0`, `q4_0`, `int8`) save memory, allow more context | small quality loss; speed can go either way: measure |
| `mtp`, `mtp_depth` | `MTP`, `MTP_DEPTH`, `MTP_K` | multi-token prediction usually raises decode speed | some prefill speed and memory; depth beyond 2–3 often stops paying |
| `offload` | `CPU_MOE` | — (only to make a model fit) | much slower; use only when it doesn't fit otherwise |
| `reasoning`, `vision` | `REASONING`, `VISION` | off = less work and memory | the capability |
| batch sizes | `BATCH`, `UBATCH` (llama.cpp) | larger ubatch can raise prefill | memory |

The safe defaults that `model preset` chose are the starting point; they keep the model inside
about 88 % of VRAM.

### A trial

`tune trial <preset> [--set K=V …]` does this, and changes nothing in the user's settings:

1. Checks that the test ports are free and that no other engine holds the GPU.
2. Starts the preset with your changes (`--headless --set …` on the test ports) and waits until
   it serves (`--load-timeout`, default 900 s).
3. Sends one warm-up request (first-use kernel compiles don't count against the speed).
4. Runs the tests through the model provider, the same path the user's clients take:

   | Test | Checks | Passes when |
   |---|---|---|
   | `speed` | Streams a ~`--prompt-tokens` prompt (default 4096) and `--gen-tokens` (256) of output, `--repeat` times (2) | it produced output; reports the median decode and prefill tok/s and the time to the first token |
   | `needle` | A code at the start of a long prompt (`--needle-tokens`), asked for at the end | the answer has the code: long context still works |
   | `tools` | A `get_weather` tool and a question that needs it | the model calls `get_weather` with `Paris` |
   | `json` | `response_format: json_object` | the reply parses, with a string `name` and an integer `year` |
   | `math` | A short word problem | the final `ANSWER:` is right (a sanity check of reasoning, not a benchmark) |
   | `vision` | A red image (only when the preset has vision on) | the reply says red |

   Pick tests with `--tests speed,tools`.
5. Records GPU memory: the peak during the trial minus the use before it started.
6. Stops the engine, writes the trial file and returns. Exit code 0 when it loaded and the tests
   ran (some may have failed), 1 when it didn't load (`load_failed`, `load_timeout`, `crashed`).

Each prompt starts with a random prefix, so the prompt cache never makes a run look faster.

### The trial record

`tune trial --json` prints it, `tune show <id>` reads it back, and it is stored in
`~/.local/share/ik-local-ai/tuning/trials/<engine>/<id>.json` with the run's output in `<id>.log`.

```jsonc
{
 "id": "20261218-171229-gemma-4-e4b-it-q4_k_m-128k",   // time + preset; prefixes work in commands
 "agent": "…", "note": "…", "engine": "llama-cpp", "engine_version": "b13435", "gpu": "…",
 "preset": {"id": "…", "title": "…", "model": "…", "ai_tuned": false},
 "overrides": {"MTP": "0"},             // what this trial changed (env vars)
 "env": {…},                            // the full settings it ran with (what `save` stores)
 "context": 131072, "slots": 1,
 "status": "ok",                        // ok | load_failed | load_timeout | crashed
 "cause": "",                           // why it failed: the engine's error line
 "load_s": 3.0,
 "decode_tps": 57.2, "prefill_tps": 4293.7,
 "vram_gib": 10.86, "vram_peak_gib": …, "vram_baseline_gib": …, "vram_source": "…",
 "tests": [{"name": "speed", "ok": true, "decode_tps": 57.2, "prefill_tps": 4293.7, "ttft_s": 0.8,
            "source": "engine timings", "runs": […], "detail": "…", "seconds": 9.1}, …],
 "skipped_tests": ["vision"],
 "score": {"passed": 6, "failed": 0, "total": 6},
 "engine_errors": ["… E [server] …"],   // error lines of the engine log during the trial
 "log": "…/<id>.log", "engine_log": "…/engines/<engine>/logs/engine.log"
}
```

### Reading the numbers

- **decode_tps** (tokens generated per second) is what a chat feels like. **prefill_tps**
  (prompt tokens processed per second) decides how long the wait is before a long prompt
  answers. `source: "engine timings"` means the engine measured them (most accurate);
  `"client clock"` means they were timed from the stream.
- **Noise:** runs vary by a few percent, and prefill varies more than decode. Treat a difference
  under about 3 % in decode, or 10 % in prefill, as noise: run both trials again (`--repeat 3`)
  before deciding.
- **vram_gib** comes from the system's GPU counters, which include other programs (on Windows
  with WSL, the desktop and browsers). It is an estimate. Compare trials taken close together,
  and keep a margin below the card's memory.
- **Trade-offs are the user's call.** A setting can raise decode and lower prefill (example from
  one run: MTP on gave 94.8 decode / 2,510 prefill tok/s, MTP off gave 57.2 / 4,294). Pick by
  what the user does (chat and agents want decode; long documents want prefill), and state the
  trade-off in `--notes`.

### A good tuning order

1. Baseline of the preset as saved.
2. Context and slots to what the user needs (largest context they use, number of parallel
   clients). Don't tune a 128K preset if they never pass 16K.
3. The KV cache type.
4. Speculative decoding (MTP or a drafter) and its depth.
5. Engine-specific env vars, one at a time, only after reading what they do in the helper.
6. Run the winner again with `--repeat 3` and, for long contexts, `--needle-tokens` near the
   context you set.

Change one knob per trial. When a trial fails, read its `cause` and `engine_errors`, then the
engine log ([ENGINE-LOGS.md](ENGINE-LOGS.md)), and go back to the last setting that worked.

## Step 4: saving the result (the AI-tuned identifier)

```bash
ik-local-ai-cli tune save <trial-id> --agent "<model via tool>" --baseline <baseline-trial-id> \
    [--name "<purpose>"] [--notes "<why>"] [--id <preset-id>] [--force] --json
```

This writes a preset for the card into the user's presets
(`~/.config/ik-local-ai/profiles/<engine>/<card>.toml`) with the trial's settings and
measurements, and marks it:

```toml
[[preset]]
id          = "gemma-4-e4b-it-q4_k_m-128k-ai"
name        = "Fast prefill"
model       = "gemma-4-e4b-it-q4_k_m"
description = "AI-tuned by <agent> on <date> from preset … (MTP=0). Measured: decode … tok/s, …"
vram_gib    = 10.86
decode_tps  = 57.2
prefill_tps = 4293.7
tuning      = { by = "ai", agent = "<agent>", at = "<date>", trial = "<trial-id>", base_preset = "…",
                changes = "MTP=0", engine_version = "b13435", baseline = "<trial-id>", notes = "…" }
env = { CTX = "131072", … }
```

How the mark shows:

| Where | How |
|---|---|
| Preset file | `tuning.by = "ai"` with the agent, date, trial and baseline |
| Title (UI, notifications, provider display names) | ends in `· AI-tuned` |
| Provider model id | ends in `-ai-tuned` (for example `gemma-4-e4b-it-128k-q4_k_m-1slot-ai-tuned`) |
| Preset id | ends in `-ai` unless you pass `--id` |
| UI | an **AI-tuned** label in Model profiles; the detail names the agent, date, trial and changes |
| `--list presets` | origin `ai-tuned` |
| Provider `/v1/models` | `ik_local_ai.ai_tuned: true` and `ik_local_ai.tuning` |
| Activity log | `ai` lines for each trial, save and remove |

The base preset is never changed. Saving the same id again replaces your earlier AI-tuned
preset. A UI that was already open picks the new preset up after a restart or a reload.

To undo: `ik-local-ai-cli tune remove <preset-id>`. It removes AI-tuned presets only; the
user's own and curated presets can't be removed with it.

## Reporting to the user

Give them:

- the preset id and title of the result, and the base preset;
- a table of the baseline vs the tuned trial: decode, prefill, time to first token, VRAM, tests;
- what changed and why, including trade-offs (what got slower or what capability was turned off);
- anything that failed along the way, with the cause from the trial or the engine log;
- how to undo it (`tune remove`).

## Exit codes

| Command | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| `engine …` | done | error | usage | needs the user (sudo dependencies, or `install` without `--yes`) |
| `tune trial` | loaded, tests ran | did not load or error | usage | — |
| `tune …` (others) | done | error | usage | — |

Errors go to stderr; with `--json`, as `{"error": "…"}`.
