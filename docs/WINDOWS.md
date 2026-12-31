# Windows without WSL2 (experimental)

The app also runs on Windows itself. It is new and tested on one PC, so [WSL2](WSL2.md) and Linux stay the recommended way.

- [Set up](#set-up)
- [What works](#what-works)
- [Where your files are](#where-your-files-are)
- [What is different](#what-is-different)
- [When something goes wrong](#when-something-goes-wrong)
- [Update and remove](#update-and-remove)

## Set up

You need Windows 11, your card's normal driver, [Python](https://www.python.org/) 3.11 or newer, and git. In PowerShell:

```powershell
winget install Python.Python.3.14 Git.Git      # skip what you have; then open a new terminal
git clone https://github.com/IsaacKuri/local-ai; cd local-ai
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

The installer needs no administrator rights. It

1. creates a Python environment in `cli\.venv`,
2. finds your graphics cards,
3. asks where to keep models,
4. puts the command `ik-local-ai-cli` on your PATH.

Open a new terminal and run `ik-local-ai-cli`. Install an engine under **Engine settings**, then follow the [quick
start](../README.md#quick-start) from step 2.

| Command | What it does |
|---|---|
| `.\install.ps1 -ModelsDir D:\models -Yes` | Sets up without questions |
| `.\install.ps1 gpus` | Finds the cards again |
| `.\install.ps1 status` | Shows what is set up |

Running the installer again repairs the setup and keeps your settings.

## What works

| Engine | On Windows |
|---|---|
| xe-serve | Its own Windows package, from v0.20.1 on |
| llama.cpp | Ready-made for Intel, NVIDIA and AMD |
| Strata, vLLM | Not yet: use WSL2 or Linux |

Nothing is compiled on your PC. The app checks each download against the checksum of its release.

**Tested** on an Arc Pro B60 with both engines, for 20 minutes under load [ref: m-windows-b60]. **Not tested:** NVIDIA and AMD
cards, Windows 10, and the administrator step of [LAN access](../cli/README.md#api-keys-and-lan-access-network--keys).

## Where your files are

The other guides give the Linux folders. On Windows they are:

| In the guides | On Windows |
|---|---|
| `~/.config/ik-local-ai/` | `%APPDATA%\ik-local-ai\` |
| `~/.local/share/ik-local-ai/` | `%LOCALAPPDATA%\ik-local-ai\` |
| `./install.sh` | `.\install.ps1` |
| `engines/<engine>/helpers/engine.py …` | `cli\.venv\Scripts\python.exe engines\<engine>\helpers\engine.py …` |

Profiles you edit as text open in Notepad, or in the program named in `EDITOR`. Save the file, then press Enter in the terminal.

## What is different

- **No background service.** Leave the UI or `ik-local-ai-cli --headless` open.
- **The app and its engines end together,** also when you close the window or the app crashes. The helpers have no `start`.
- **No sandbox** while an engine is installed.
- **xe-serve's model list** is the one that comes with this app. *Refresh* in Model setup gives an error, because
  `xe-serve launcher` crashes on Windows in v0.20.1 [ref: m-windows-b60].

## When something goes wrong

| What you see | What to do |
|---|---|
| Windows refuses to run `install.ps1` | Start it as shown above, with `-ExecutionPolicy Bypass` |
| `ik-local-ai-cli` isn't found | Open a new terminal. If you moved the folder, run `install.ps1` again |
| "port 18740 is used by …" | The app also runs in WSL: its ports show up in Windows. Stop one of them, or give one another `[provider] port` in `config.toml` |
| A model doesn't fit in RAM, though little is running | WSL can hold much of your RAM as file cache. `wsl --shutdown` frees it, and ends everything that runs in WSL |
| The first answer of llama.cpp takes up to a minute on an Intel card | Once per version: the driver compiles the GPU code and keeps it |
| "git is not installed" | `winget install Git.Git`: the app gets its own updates through git |

## Update and remove

`ik-local-ai-cli --update` and `--rollback` work as on [Linux](../cli/README.md#versions-of-the-cli).

To remove the app, uninstall the engines in it first. Then run `.\install.ps1 uninstall`; with `-Purge` your settings go too.
Your models and the folder of the clone stay.
