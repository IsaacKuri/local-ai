# local-ai CLI (terminal UI)

A terminal UI for the engines in this repo: start/stop servers with card-specific
presets, watch live throughput and memory graphs, check model storage, and
follow server logs.

```bash
./install-deps.sh cli          # once: creates cli/.venv (Textual), links ~/.local/bin/local-ai
local-ai                       # or: cli/local-ai-cli.sh
```

## Navigation

| Key | Action |
|---|---|
| `↑` / `↓` | Move in the menu or list. The view follows the menu highlight. |
| `Enter` / `→` | Enter the highlighted view, or run the highlighted action |
| `Esc` / `←` | Back to the menu |
| `l` | Logs (a separate full-screen view): `←/→` switch engine log, `f` follow/pause, `e` errors only, `c` clear, `Esc` back |
| `r` | Rescan storage |
| `q` / `Ctrl+C` | Quit. This also stops a server the GUI started. |

## Views

- **Dashboard:** server state, preset, PID, uptime and endpoint, plus 3-minute graphs:
  - generation tok/s, from `/metrics` across all requests;
  - prompt-processing tok/s;
  - memory: VRAM used, host RAM, server RSS;
  - GPU utilisation.

  On WSL, VRAM and GPU % are the real numbers from Windows performance
  counters, streamed by one long-lived `powershell.exe` (`Get-Counter`).
- **Server & presets:** Start / Stop / Restart, and the presets of the detected card.
  Highlight a preset to see its settings; press Enter to select it.
- **Model storage:** the models root folder, disk free space, size per model
  folder (including folders moved with `models move`), engine checkout sizes and
  per-file sizes.
- **Logs:** live tail of `qwen4/<engine>/logs/server.log`, with errors in red and warnings in yellow.

## Server lifetime

A server started from the GUI is **bound** to it:
- It runs in its own process group, so Stop and Quit terminate the whole process tree.
- `PR_SET_PDEATHSIG` makes the kernel stop it if the GUI dies in any way, including
  a crash, `kill -9`, or the terminal being closed.

A server started outside the GUI (`./xe-serve.sh start` in tmux) is detected by
its port and shown as *running (outside GUI)*. Stop works on it too, but quitting
the GUI leaves it running.

## Card profiles and presets

- `profiles/*.toml` holds one file per card, matched by PCI id against the detected GPU.
  - On WSL the GPU is detected through Windows (`Win32_VideoController`); on native Linux through `lspci`.
  - `intel-arc-pro-b60.toml` ships 4 xe-serve presets (agents, single, 256K INT8 KV, low RAM)
    and 2 llama.cpp presets.
- To add a card, copy `profiles/_template.toml`. Files starting with `_` are ignored.
- A preset is `engine` + `env`. The env vars are passed to the engine script's
  `serve` command, so any setting the script documents can be used.
- `engines.toml` registers the engines. Each engine is a repo folder whose script
  implements `serve`, `stop` and `paths`, and has a metrics parser (`xe-serve`, `llama.cpp`).

## Layout

```
cli/
├── local-ai-cli.sh        launcher (uses cli/.venv)
├── requirements.txt       textual, textual-plotext
├── engines.toml           engine registry
├── profiles/              card profiles (+ _template.toml)
└── localai_cli/
    ├── app.py             Textual UI (views, navigation)
    ├── config.py          engines/profiles loading, GPU detection
    ├── server.py          bound start/stop, external server detection
    ├── stats.py           /metrics, /proc, Windows GPU counters
    └── storage.py         model folder sizes
```
