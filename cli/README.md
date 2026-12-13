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
| `ik-local-ai-cli --headless --preset <id>` | Serve a preset in the foreground; Ctrl+C / SIGTERM stops it |
| `ik-local-ai-cli --headless --engine <id> [--model <id>]` | The engine's default preset for the GPU (or the one using that model) |
| `--gpu <id>` | Use another registered GPU than the selected one |
| `--idle off\|15\|30m\|2h\|1h30m` | Headless auto-unload (default: the UI setting) |
| `--force` | Run an engine that isn't `supported` on the GPU |
| `--quiet` | Headless: don't mirror the engine log to stdout |
| `--list presets\|engines\|models\|gpus` | Print and exit |

Headless refuses to start when the engine isn't supported on the GPU (unless
`--force`), isn't installed, or the preset's model isn't downloaded. It exits
with code 2 and says how to fix it.

## Navigation

| Key | Action |
|---|---|
| `↑` / `↓` | Move in the menu or list. The view follows the menu highlight. |
| `Enter` / `→` | Enter the highlighted view, or run the highlighted action |
| `Esc` / `←` | Back (closes a dialog, or returns to the menu) |
| `l` | Logs (full screen): `←/→` switch log (server / install / models per engine), `f` follow, `e` errors only, `c` clear |
| `r` | Rescan (storage, engines) |
| `q` / `Ctrl+C` | Quit. This also stops a server the UI started, and cancels running jobs. |

Dialogs work the same way: arrows to choose, Enter to confirm, Esc to cancel,
PgUp/PgDn to scroll long text such as release notes.

## Views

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
- **Server & presets:** Start / Stop / Restart, *Unload model now*, the *Auto-unload
  when idle* setting, a GPU switch (with more than one registered GPU), and the presets
  for the selected GPU from every engine, grouped by engine with its support status.
  - **Preset details:** the model and whether it's downloaded, anything blocking a start, the settings, the endpoint and the equivalent `--headless` command.
  - **Custom presets** are marked ✎.
- **Engines:** for each engine module:
  - **Support** on the selected GPU (✓ supported / ⚠ experimental / ✖ unsupported, with the engine's notes).
  - **Dependencies:** what this GPU and platform need, with live checks. Installing runs in the terminal; the UI steps aside so sudo can prompt.
  - **Install / Update:** the release notes for everything you'd gain, then *Accept*. Builds run as background jobs with progress here and in the install log.
  - **Versions & rollback:** every release, marked installed / newer / older. A rollback shows the notes you'd **lose**. Only the active build is kept, so switching rebuilds.
  - **Models:** download (resumable), verify (size + sha256), delete (files shared with another downloaded model are kept).
  - **Customize presets:** creates `_custom.toml` from a copy of the default preset and opens `$EDITOR`.
  - **Uninstall engine:** removes the source, build and logs. Models stay.

  Updates are checked against GitHub at startup (cached for an hour); *Check for
  updates now* forces it. Anything not `supported` on the GPU asks first.
- **Models & storage:** the models folder, disk space, each model manifest's size and
  files, and engine source/build sizes.
- **Logs:** live tails of each engine's `server.log`, `install.log` and `models.log`.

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
  *Auto-unload when idle*. The setting is saved in `~/.config/ik-local-ai/settings.json`.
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
├── requirements.txt       textual, textual-plotext
└── localai_cli/
    ├── __main__.py        flags: UI, --headless, --list
    ├── app.py             Textual UI (views, navigation)
    ├── engines_ui.py      Engines view: deps, install/update/rollback, models, custom presets
    ├── screens.py         log view, confirm / pick dialogs, idle picker
    ├── config.py          user config, GPU registry, engine modules, profiles, manifests
    ├── updates.py         GitHub releases, changelogs, install state
    ├── models.py          manifest status, download, verify, delete
    ├── jobs.py            background jobs (builds, downloads) with logs + progress
    ├── headless.py        --headless runner and --list
    ├── server.py          bound start/stop, unload, external server detection
    ├── idle.py            auto-unload settings + wake-on-request proxy
    ├── stats.py           /metrics, /proc, Windows GPU counters
    └── storage.py         model and engine storage
```
