# Engine logs

Every engine keeps a persistent debug log. When an engine fails to build, download, start or
serve, look in this log first: it holds the history across restarts, while `server.log`,
`install.log` and `models.log` only show the latest run of each.

- [Quick start for an agent](#quick-start-for-an-agent)
- [Where the logs are](#where-the-logs-are)
- [Line format](#line-format)
- [The `logs` command](#the-logs-command)
- [Triage steps](#triage-steps)
- [Reading exit codes](#reading-exit-codes)
- [Common causes](#common-causes)

## Quick start for an agent

```bash
ik-local-ai-cli logs --json                                   # every engine: files, size, last 5 errors
ik-local-ai-cli logs <engine> --errors -n 50 --json            # that engine's error history
ik-local-ai-cli logs <engine> --since "YYYY-MM-DD HH:MM" -n 500 --json   # context around an error
```

Then follow the [triage steps](#triage-steps). Engine ids: `ik-local-ai-cli --list engines`
(for example `llama-cpp`, `xe-serve`, `strata`, `vllm`).

## Where the logs are

| File | What it holds | Kept |
|---|---|---|
| `engines/<id>/logs/engine.log` | **The history**: everything below, timestamped | rotated (see below) |
| `engines/<id>/logs/engine.log.1`, `.2` | Older history (`.1` is newer than `.2`) | rotated |
| `engines/<id>/logs/server.log` | Raw output of the current/last server run | overwritten at each start |
| `engines/<id>/logs/install.log` | Raw output of the last build | the one before is `install.log.1` |
| `engines/<id>/logs/models.log` | Raw output of downloads and verifications | capped, one previous file |
| `~/.local/share/ik-local-ai/activity.log` | One line per install, update, download, delete (*what* changed) | 2 MiB, one previous file |

`engines/<id>/logs/` is git-ignored. Logs can contain local paths and model names; don't paste
them into public issues without checking.

**Size limit:** each `engine.log*` file is capped at 100 MiB. When a write would cross the cap,
`engine.log` becomes `.1`, `.1` becomes `.2`, and the oldest is deleted: at most 3 files, so
300 MiB per engine. `IK_ENGINE_LOG_MAX_MB` and `IK_ENGINE_LOG_FILES` change this. Read the
files in this order for the full history: `.2` → `.1` → `engine.log`. `ik-local-ai-cli logs`
does this for you.

## Line format

```
2026-12-18 16:38:51.352 E [server] error: invalid argument: --no-such-flag
└────── time ─────────┘ │ └source┘ └──────────── text ───────────────────┘
                      level
```

Regex: `^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}) ([IWE]) \[([^\]]*)\] ?(.*)$`

- **time:** local time of the machine, with milliseconds. Times only go forward within a file,
  but separate writers (the UI, `--headless`, a helper run by hand) can interleave lines from
  different sources at the same moment. Each line is written whole; lines never mix.
- **level:** `I` info, `W` warning, `E` error (see [How levels are assigned](#how-levels-are-assigned)).
- **source:** what produced the line (see the next table).
- **text:** the original output line with terminal colours removed.

### Sources

| Source | Comes from |
|---|---|
| `server` | The engine server: output of every start, idle reload and exit (UI, `--headless`, provider, the helper's `start`) |
| `build` | An engine install or upgrade started from the CLI |
| `rollback` | A switch back to the kept build |
| `download`, `verify` | Model downloads and checks started from the CLI |
| `uninstall` | Engine uninstall |
| `install` | The helper's `install` run by hand (and `uninstall`, `download` by hand use their own names) |

### Marker lines

Lines starting with `===` are written by ik-local-ai-cli, not by the engine. Use them to find
where a run starts and how it ended:

| Marker | Meaning |
|---|---|
| `=== started by ik-local-ai-cli <time> preset=<id> model=<id> gpu=<card> env={…}` | A server run starts: which preset, model, card and settings it used |
| `=== reloaded on request after idle unload by …` | Same, for a reload after an idle unload |
| `=== server exited with code 0 (stopped)` | Normal stop (by the user, a model switch or the idle unload) |
| `=== server exited with code N (crash: <cause>)` | **The engine died on its own.** `<cause>` is its most telling error line |
| `=== <time>  <job title>` | A job starts, e.g. `build b13435`, `download gemma-4-e4b-it-q4_k_m` |
| `$ <command>` | The exact command the job ran |
| `=== OK` / `=== CANCELLED` | The job ended normally / was stopped by the user |
| `=== FAILED: <message> Cause: <line>` | The job failed; `Cause:` is the most telling error line of its output |
| `=== <action> exited with code N` | A helper run by hand ended (0 = success) |

A server run is everything from its `=== started` marker to the next `=== server exited`
marker with the `server` source.

### How levels are assigned

The level is a **heuristic**, so treat it as a filter, not a verdict:

1. If the engine prints its own level (llama.cpp: `0.04.341.864 E …`), that level is used.
2. Otherwise a line containing `warn`/`warning`/`deprecated` is `W`, even if it also says
   "error" or "not found".
3. Otherwise a line matching error words is `E`: error, fatal, panic, abort, segfault, core
   dumped, traceback, exception, out of memory, OOM, failed, killed, device lost, not found,
   permission denied, no such file, `exited with code` > 0. Harmless forms are excluded
   (`0 errors`, `-Werror`, …).
4. Everything else is `I`.

So: an `E` line can be harmless (an engine logging a recovered error), and a real problem can
sit in an `I` line (an engine that prints `could not load model` without an error word). When the
`E` lines don't explain a failure, read the full run around it, not only `--errors`.

## The `logs` command

```
ik-local-ai-cli logs [engine] [--errors] [--source S] [--since T] [-n N] [--path] [--json]
```

| Option | Effect |
|---|---|
| *(no engine)* | Summary of every engine: files, total size, last 5 error lines |
| `--errors`, `-e` | Only `E` lines |
| `--source S`, `-s S` | Only lines whose source starts with `S` (`server`, `build`, …) |
| `--since T` | Only lines at or after `T`, written `YYYY-MM-DD[ HH:MM[:SS]]` (compared as text) |
| `-n N` | The last N matching lines (default 100), oldest first |
| `--path` | Print the log file paths, newest first |
| `--json` | JSON output (below) |

Exit codes: `0` ok (also when nothing matched), `1` unknown engine, `2` bad arguments.

JSON shapes:

```jsonc
// ik-local-ai-cli logs --json
{"cap": "100 MiB x 3 files",
 "engines": [{"engine": "llama-cpp", "path": ".../engines/llama-cpp/logs/engine.log",
              "files": [".../engine.log", ".../engine.log.1"], "bytes": 7518,
              "errors": ["2026-12-18 16:38:51.352 E [server] error: invalid argument: --no-such-flag"]}]}

// ik-local-ai-cli logs <engine> --json   (oldest first)
[{"time": "2026-12-18 16:38:51.352", "level": "E", "source": "server",
  "text": "error: invalid argument: --no-such-flag", "file": ".../engine.log"}]

// ik-local-ai-cli logs <engine> --path --json   (newest first)
[".../engine.log", ".../engine.log.1"]
```

Plain `grep` works too: `grep -h ' E \[server\]' engines/<id>/logs/engine.log*`.

## Triage steps

1. **Find the failure.** `logs <engine> --errors -n 50 --json`. Take the newest
   `=== server exited … (crash: …)` or `=== FAILED: …` line; its `<cause>` is usually the answer.
2. **Get the run around it.** Use `--since` with a time shortly before the failure (the
   matching `=== started …` or `=== <time> <job>` marker) and read every line, not only errors.
   The first error in a run usually matters more than the last: later errors are often
   follow-on failures.
3. **Note the conditions** from the start marker: preset, model, card and env. Compare with an
   earlier run of the same preset that worked (search for its `preset=<id>`): what changed?
4. **Check whether it repeats.** The same cause in several runs points at a setting, the model
   or the build; a one-off points at the moment (memory used by other apps, a network error).
5. **Report** the cause line, the preset/model/card, the engine version
   (Engine settings, or the helper's `version`), how often it happened, and the fix you propose. Don't
   delete or truncate the logs while investigating; rotation handles the size.

## Reading exit codes

| Code | Usual meaning |
|---|---|
| `0` | Success, or a normal stop |
| `1`, `2` | The engine refused to start: bad argument, missing file, bad config. The line before says why |
| `127` | Command not found (the helper or a binary it calls is missing) |
| `134` | Aborted (`SIGABRT`): an assertion or a fatal runtime error. Look for the line before it |
| `137` | Killed (`SIGKILL`): often the Linux OOM killer, when host RAM ran out |
| `139` | Segmentation fault: a crash inside the engine or driver |
| `143`, `-15` | Terminated (`SIGTERM`): stopped from outside |
| negative `-N` | Ended by signal N (how Python reports it) |

## Common causes

| Text in the log | What it means | What to try |
|---|---|---|
| `out of memory`, `failed to allocate`, `cannot allocate` | Not enough VRAM (or host RAM) for the model + context | Smaller context or fewer slots, a smaller quant, a KV cache type like q8_0; close other GPU apps |
| `exceeds device maxMemAllocSize` | One buffer is larger than the driver allows in one piece | The engine's allocation limit setting (xe-serve: `MAX_ALLOC_MB`), or a smaller context |
| `device lost`, `Level Zero error 0x70000001`, `UR_RESULT_ERROR_DEVICE_LOST` | The GPU reset during work: a kernel bug, driver bug or hang | On WSL2 with EXL3 models, check that `WDDM_CHUNK_MB` isn't set to empty ([wsl-settings.MD](../wsl-settings.MD#xe-serve)). Otherwise retry once; then a smaller context, another build of the engine, or an updated GPU driver; report upstream with the start marker |
| `invalid argument: --x` | A preset or `EXTRA_ARGS` passes a flag this engine build doesn't know | Remove the flag, or install an engine version that has it |
| `error while loading shared libraries: X.so` | A runtime library is missing (e.g. oneAPI not loaded, a driver package missing) | Engine settings → Dependencies; for SYCL, that oneAPI is installed |
| `Permission denied` on `engine.sh` | The helper lost its executable bit | `chmod 755 engines/<id>/helpers/engine.sh` (the CLI now runs it through bash with a warning) |
| `No such file or directory` on a model path | The model isn't downloaded, or a preset points at a removed model | Models & storage, or `ik-local-ai-cli model check <engine> <model>` |
| `the checksum doesn't match`, `SHA-MISMATCH` | A model file is damaged | Retry the download, or Models & storage → the model → download again |
| `sha256 mismatch; run install again` | A downloaded llama.cpp release is damaged | Install it again |
| `the SYCL build has no GPU kernels` | An Intel build compiled without usable kernels; the old build was kept | Rebuild; if it repeats, build with `SYCL_ARCH=""` (JIT) |
| `port N is busy`, `address already in use` | Another process uses the port | Stop that process, or change the port in the config |
| `fatal: …` from git, `curl 56`, `RPC failed` | Network error during a clone or download | Retry; downloads resume where they stopped |

When none of these match, search the engine's upstream issues for the exact cause line, and
include the start marker (preset, model, card, env) in any report.
