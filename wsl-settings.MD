# WSL settings for local-ai

How to set up WSL2 (Windows Subsystem for Linux) to run local models. Values marked *example* come from
the maintainer's machine (Intel Arc Pro B60 24 GB, 64 GB RAM); adjust them to yours.

In a hurry: set `memory=` in [section 1](#1-userprofilewslconfig-windows-side), keep the Windows GPU driver
current, and keep models on the Linux disk.

Why models can be slow, wrong or refused under WSL2, and what the app does about it: [docs/WSL2.md](docs/WSL2.md).

1. [`.wslconfig`: memory](#1-userprofilewslconfig-windows-side)
2. [GPU access](#2-gpu-access-inside-wsl)
3. [Filesystem](#3-filesystem) and [disk space](#disk-space-wsls-disk-doesnt-shrink-by-itself)
4. [Intel runtime settings](#4-intel-runtime-settings)
5. [Order of operations](#5-order-of-operations)
6. [Storage and removal](#6-storage-and-removal)

Paths below use these placeholders:

| Placeholder | Meaning | Find it with |
|---|---|---|
| `%UserProfile%` | Your Windows profile folder, e.g. `C:\Users\<you>` | `echo %UserProfile%` (cmd) |
| `<repo>` | Where you cloned this repository inside WSL | `pwd` in the clone |
| `<models>` | The models folder chosen in `./install.sh` (default `~/models`) | `models_dir` in `~/.config/ik-local-ai/config.toml` |

## 1. `%UserProfile%\.wslconfig` (Windows side)

By default WSL gets 50 % of the host RAM. Raise it when a model keeps large data
in system RAM (for example Qwen4's ~22 GB n-gram table, "engram", which is read
from the model file through the page cache), and leave enough for Windows.

```ini
[wsl2]
# Host RAM WSL may use. Rule of thumb: the model's host-RAM need (min_ram_gib in
# its manifest) + ~8 GB for Linux and your tools, while leaving Windows >= 8-12 GB.
memory=52GB        # example: 64 GB host, Qwen4 with its Q8_0 engram
# Safety net so a large prompt or a second model doesn't get OOM-killed.
swap=16GB
```

| Host RAM | Suggested `memory=` | Notes |
|---|---|---|
| 32 GB | 24GB | Models that keep little in host RAM (Gemma-4, Inkling-2); Qwen4 with `ENGRAM=IQ4_NL` |
| 64 GB | 48–52GB | Everything in this repo, including Qwen4 with the Q8_0 engram |
| 96 GB+ | host − 16GB | Room for page cache and other work |

Apply it with `wsl --shutdown` from PowerShell or cmd. That stops **every**
running distro and everything inside it (tmux sessions, servers, agents). Reopen
your distro and check `free -g` shows the new total.

Notes:
- Leave `networkingMode` at its default (NAT). WSL forwards `localhost`, so
  Windows apps (IDEs, agents, browsers) reach the servers at `http://127.0.0.1:<port>`.
- Don't set `autoMemoryReclaim=dropCache`. Dropping the page cache evicts model data
  read through mmap, and it then has to be read from disk again.
- Lower `memory=` if Windows feels starved. The **Recommended** view in the UI
  shows which presets fit the RAM WSL sees.

## 2. GPU access inside WSL

- **Windows driver:** WSL uses the GPU driver installed on Windows; there is no
  Linux kernel driver to install. Keep the Windows driver current (*example:* Arc
  Pro driver 32.0.101.8976 was used for the B60 measurements).
- **Devices:** the GPU appears as `/dev/dxg` and `/dev/dri/renderD*`. Your user must
  be in the `render` and `video` groups. The GPU runtime dependency
  (ik-local-ai-cli → Engine settings → Dependencies) adds them; they apply in a new shell.
- **Intel user-space runtime:** Level Zero / OpenCL come from distro packages
  (`libze1`, `libze-intel-gpu1`, `intel-opencl-icd`); the `intel-gpu-runtime`
  dependency installs them.
- **`intel-ocloc`** (the offline kernel compiler) is needed for ahead-of-time SYCL
  builds (`SYCL_ARCH=<arch>`, e.g. `bmg-g21` for Battlemage). Without it a build can
  report success but have no usable GPU kernels, so the llama.cpp helper falls back
  to JIT kernels.
- **Vulkan:** WSL has no Intel Vulkan driver, so use **SYCL** (or Level Zero
  engines) inside WSL. Vulkan only makes sense on native Windows.
- **Several GPUs:** an integrated GPU usually enumerates too. Engines pick the GPU
  registered in `./install.sh gpus` by its PCI id, so register only the card(s) you
  want to use. Check the choice with `engines/<engine>/helpers/engine.py check` (Strata and vLLM: `engine.sh`).

## 3. Filesystem

- Keep `<models>` on the WSL ext4 disk (e.g. `~/models`), **never under `/mnt/c`**
  or another Windows drive: reads over 9P are far slower, and models read through
  mmap suffer most. `./install.sh` warns if you pick a Windows drive.
- Keep the clone (`<repo>`) on ext4 too. Editing it from Windows through
  `\\wsl.localhost\<distro>\...` works, but such writes can reset file modes; run
  `git status` and restore executable bits if scripts stop running.
- Engine sources and builds live outside the repo, by default in
  `~/.local/share/ik-local-ai/engines/<id>/`. Config is in
  `~/.config/ik-local-ai/`. Model files and logs are git-ignored.

### Disk space: WSL's disk doesn't shrink by itself

WSL keeps a distribution's files in one file on a Windows drive (`ext4.vhdx`, usually under
`%LocalAppData%\wsl\`). It grows when you add files. **When you delete models, Linux can reuse the
space, but Windows doesn't get it back** until you compact the file. Models are large, so this
adds up: after deleting about 400 GiB here, the file still took 567 GiB with 157 GiB in it.
Compacting took 3 minutes and left 160 GiB [ref: m-wsl-compact].

`ik-local-ai-cli` compares the two sizes and tells you when Windows could get back 50 GiB or more
(10 GiB when the Windows drive is over 90 % full). To check yourself: **Models & storage → w**, or
`ik-local-ai-cli settings disk`.

> **Before you compact**
> - It stops **everything** in WSL: engines, downloads, other distributions and Docker Desktop.
>   Save your work and close them first.
> - Back up what you can't replace (push your commits). Compacting keeps your files, but it
>   rewrites the disk file.
> - Don't turn off the PC, start WSL or stop the command while it runs.

In PowerShell on Windows (no administrator needed; your distribution's name is in `wsl -l -v`):

```powershell
wsl --shutdown
wsl --manage Ubuntu --compact
```

- `--compact` needs WSL 2.9.8 or newer [ref: wsl-compact]. If it isn't recognized, run `wsl --update`.
- "In use" or "not stopped": something started WSL again (often Docker Desktop, an editor or a
  terminal tab). Close it and start over with `wsl --shutdown`.
- **Don't switch to sparse mode** (`--set-sparse true`, `sparseVhd=true`) to avoid this. It gives space
  back automatically, but WSL itself warned of data corruption with it [ref: wsl-sparse].
- Linux reports up to 1 TB free, whatever the Windows drive has left. The CLI counts what can
  really be written: the unused space in the file plus what the Windows drive has left.

## 4. Intel runtime settings

The engine helpers set these, the shared ones through `cli/localai_cli/helper.py` and `lib/wsl.sh`. They are listed so you can recognise them in logs and bug reports.

### xe-serve

| Setting | On WSL | Why |
|---|---|---|
| `ZE_ENABLE_ALT_DRIVERS` | `libze_intel_gpu.so.1` | Loads only the current driver, see below |
| `MAX_ALLOC_MB` | `3584` | The driver reports 1 GiB as the largest single buffer; larger ones work and are needed for long contexts |
| `WDDM_CHUNK_MB` | `4096` | Intel's workaround for refused address reservations, which made EXL3 models lose the GPU [ref: neo-1032]. Empty turns it off |
| `wsl-large-blocks` | patch, applied when building | Builds GPU memory blocks of 4 GiB or more from small ones. DeepSeek-V4.1-Flash and Mistral 5 Nano need it [ref: m-xe-b60-deepseek] |
| `wsl-staging-memory` | patch, applied when building | Lets the driver allocate the memory for copies from RAM. The same models need it |

### llama.cpp (SYCL)

| Variable | Value | Why |
|---|---|---|
| `ONEAPI_DEVICE_SELECTOR` | `level_zero:<idx>` | Pins the registered GPU and skips others. In WSL Intel GPUs are listed only by PCI id (e.g. `Intel(R) Graphics [0xe211]`), so the helper matches on it. |
| `ZE_ENABLE_ALT_DRIVERS` | `libze_intel_gpu.so.1` | **Required in WSL.** `intel-opencl-icd` also installs the legacy (Alchemist) Level Zero driver; when the loader picks it up, `sycl-ls` and llama.cpp segfault. This loads only the current driver. |
| `SYCL_CACHE_PERSISTENT` | `0` | `1` crashes on Battlemage [ref: intel-llvm-21972]. Many guides set it anyway. |
| `ZES_ENABLE_SYSMAN` | `1` | Lets llama.cpp query free VRAM |
| `GGML_SYCL_MMID_SCHED` | `3` | Runs MoE experts on the grouped XMX path, the biggest prefill gain |
| `GGML_SYCL_SPARSE_FA` | `1` | Sparse flash attention; large decode gain past 32K context |
| `GGML_SYCL_FA_ONEDNN` | default `1` | oneDNN flash attention. **Don't** pass `-fa on`: it overrides this path and costs about 20 % prefill. |

Card-specific values (arch, VRAM, extra environment) come from the card header in
`gpu-db/cards/<card>.toml`, not from these scripts.

## 5. Order of operations

```bash
cd <repo>
./install.sh              # GPUs, models folder, packages, ~/.local/bin/ik-local-ai-cli
# PowerShell: wsl --shutdown   (applies .wslconfig and new group membership)
ik-local-ai-cli           # Engine settings -> <engine>: Dependencies, Install; Model setup for models
```

Per engine, the UI installs only what the registered GPU needs, for example:
- **xe-serve (Intel Arc):** build tools plus the Intel GPU runtime. No oneAPI: it
  ships its own kernels. Its helper sets `ZE_ENABLE_ALT_DRIVERS`.
- **llama.cpp (Intel):** build tools, the Intel GPU runtime, `intel-ocloc` and oneAPI.

The engine helpers also work on their own (tmux, no UI):

```bash
engines/xe-serve/helpers/engine.py check      # lists devices; the registered GPU must be found
engines/xe-serve/helpers/engine.py start      # tmux "ik-xe-serve", OpenAI API on 127.0.0.1:18742
engines/xe-serve/helpers/engine.py bench
engines/llama-cpp/helpers/engine.py start     # tmux "ik-llama-cpp", 127.0.0.1:8080
```

## 6. Storage and removal

- **Models:** download, verify and delete in Models & storage. After deleting large ones, see
  [Disk space](#disk-space-wsls-disk-doesnt-shrink-by-itself).
- **Engines:** uninstall in Engine settings → the engine → *Uninstall* (models are kept).
- **Dependencies:** remove in Engine settings → Dependencies → Remove.
- **The CLI itself:** `./install.sh uninstall` (add `--purge` to also delete
  `~/.config/ik-local-ai`).
- **WSL memory setting:** to undo it, delete `%UserProfile%\.wslconfig` and run
  `wsl --shutdown`.

## Sources
In [REFERENCES.MD](REFERENCES.MD), with the date each was referenced:
[wsl-config](REFERENCES.MD#wsl-config), [wsl-compact](REFERENCES.MD#wsl-compact),
[wsl-sparse](REFERENCES.MD#wsl-sparse), [wsl-12634](REFERENCES.MD#wsl-12634),
[llama-cpp-sycl](REFERENCES.MD#llama-cpp-sycl), [b70-qwen4](REFERENCES.MD#b70-qwen4),
[compute-runtime-1078](REFERENCES.MD#compute-runtime-1078),
[intel-llvm-21972](REFERENCES.MD#intel-llvm-21972), [unsloth-qwen4](REFERENCES.MD#unsloth-qwen4).
