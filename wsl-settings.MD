# WSL settings for local-ai (Intel Arc Pro B60)

Settings WSL2 needs to run local models on the Arc Pro B60. They apply to every model/engine folder in this repo. Script references below point to the engine scripts `qwen4/xe-serve/xe-serve.sh` and `qwen4/llama-cpp/llama-cpp-server.sh`.

## 1. `C:\Users\isaac\.wslconfig` (Windows side)

```ini
[wsl2]
# By default WSL gets 50% of host RAM (31 GB of 64 GB).
# Qwen4 keeps its 20.5B-value n-gram table ("engram", ~22 GB as Q8_0) in
# system RAM, read lazily from the mmap'd GGUF, so it needs page-cache room
# on top of the OS and your other work. Leaves ~12 GB for Windows.
memory=52GB
# Safety net so a big prompt / second model doesn't OOM-kill llama-server.
swap=16GB
```

Apply it with `wsl --shutdown` from PowerShell/cmd. That stops **every** running distro, including tmux sessions and Hermes inside WSL. Then reopen Ubuntu and check that `free -g` shows about 51 GB total.

Notes:
- Leave `networkingMode` at its default (NAT). WSL forwards `localhost` ports, so Windows apps (IDE agents, browsers) reach the server at `http://127.0.0.1:8080`.
- Don't set `autoMemoryReclaim=dropCache`. Dropping the page cache evicts the engram, and the next tokens have to read it back from disk.
- Lower `memory=` if Windows feels starved. The floor is about 40 GB with the Q8_0 engram, or about 30 GB with `ENGRAM=IQ4_NL`.

## 2. GPU access inside WSL

- **Windows driver:** WSL uses the Windows Arc driver. There is no Linux kernel driver to install. Keep the Windows Arc Pro driver current (tested here: 32.0.101.8976).
- **Devices:** the GPU appears as `/dev/dxg` and `/dev/dri/renderD128`. Your user must be in the `render` and `video` groups. `./install-deps.sh base` adds them, and they take effect in a new shell.
- **User-space runtime:** the Level Zero / OpenCL user-space runtime comes from Ubuntu packages (`libze1`, `libze-intel-gpu1`, `intel-opencl-icd`). `./install-deps.sh base` installs them.
- **`intel-ocloc`** (the offline kernel compiler) is required for AOT builds (`SYCL_ARCH=bmg-g21`). Without it the build reports success, but the binary has no usable GPU kernels and segfaults on the first op. Until it's installed, build with `SYCL_ARCH= ./llama-cpp-server.sh build` (JIT).
- **Vulkan:** WSL has no Intel Vulkan driver, so use **SYCL** inside WSL. Vulkan only makes sense on native Windows (for example LM Studio).
- **Choosing the right GPU:** the Core Ultra 7 270K Plus iGPU may enumerate too. `llama-cpp-server.sh` auto-selects the B60 through `ONEAPI_DEVICE_SELECTOR=level_zero:<idx>`. Check the choice with `./llama-cpp-server.sh check`.

## 3. Filesystem

- Keep models on the WSL ext4 disk (`~/models`), **never under `/mnt/c`**. The engram is read lazily through mmap, and 9P reads from the Windows drive are far slower.
- llama.cpp is cloned into `~/src/llama.cpp`, outside this repo. Model files and logs are git-ignored.

## 4. llama.cpp SYCL runtime environment (set by `qwen4/llama-cpp/llama-cpp-server.sh`, documented here for reference)

| Variable | Value | Why |
|---|---|---|
| `ONEAPI_DEVICE_SELECTOR` | `level_zero:<B60 idx>` | Pins the dGPU and skips the iGPU. In WSL the B60 is listed only as `Intel(R) Graphics [0xe211]` and the iGPU as `[0x7d67]`, so the script matches on the PCI id. |
| `ZE_ENABLE_ALT_DRIVERS` | `libze_intel_gpu.so.1` | **Required in WSL.** Ubuntu's `intel-opencl-icd` also installs `libze-intel-gpu-legacy1` (the Alchemist driver). When the Level Zero loader loads it, `sycl-ls` and llama.cpp segfault. This loads only the current driver. |
| `SYCL_CACHE_PERSISTENT` | `0` | `1` crashes on Battlemage (intel/llvm#21972). Many guides set it anyway. |
| `ZES_ENABLE_SYSMAN` | `1` | Lets llama.cpp query free VRAM |
| `GGML_SYCL_MMID_SCHED` | `3` | Runs the MoE experts on the grouped XMX path, the biggest prefill gain |
| `GGML_SYCL_SPARSE_FA` | `1` | Sparse flash attention; large decode gain past 32K context |
| `GGML_SYCL_FA_ONEDNN` | default `1` | oneDNN flash attention. **Don't** pass `-fa on`: it overrides this path and costs about 20% prefill. |

## 5. Order of operations

### System dependencies (once, repo root)

```bash
cd ~/repositories/local-ai
./install-deps.sh base    # sudo: GPU runtime, ocloc, build tools, render/video groups (enough for xe-serve)
./install-deps.sh oneapi  # sudo: oneAPI 2026.2 compiler/MKL/oneDNN (only for llama.cpp SYCL)
./install-deps.sh cli     # no sudo: terminal UI venv (cli/.venv) + ~/.local/bin/local-ai
# PowerShell: wsl --shutdown   (applies .wslconfig + group membership)
./install-deps.sh status
```

### xe-serve (fastest; `qwen4/xe-serve/`)

xe-serve talks to Level Zero directly, so it needs no oneAPI and no sudo, only `install-deps.sh base`. The only WSL-specific setting it needs is the `ZE_ENABLE_ALT_DRIVERS` fix above, and the script sets it.

```bash
cd ~/repositories/local-ai/qwen4/xe-serve
./xe-serve.sh install     # builds ~/src/xe-serve, links ~/.local/bin/xe-serve
./xe-serve.sh download    # XeBit4.3 (16 GiB) + INT8 PLE table (19 GiB)
./xe-serve.sh check       # B60 must show as arch=bmg_g21
./xe-serve.sh start       # tmux "qwen4-xe-serve", OpenAI API on 127.0.0.1:18742
./xe-serve.sh bench
```

### llama.cpp SYCL (`qwen4/llama-cpp/`)

```bash
cd ~/repositories/local-ai/qwen4/llama-cpp
./llama-cpp-server.sh check       # B60 must show up as [level_zero:gpu]
./llama-cpp-server.sh build
./llama-cpp-server.sh download    # ~40 GB, resumable
./llama-cpp-server.sh bench
./llama-cpp-server.sh start       # tmux session "qwen4-llama-cpp", OpenAI API on 127.0.0.1:8080
```

## 6. Day-to-day, storage and removal

The terminal UI (`local-ai`, see `cli/README.md`) covers starting and stopping servers with
card presets, live graphs, storage and logs. A server started from the UI stops
when the UI exits. The script commands below do the same things from a shell:

Both engine scripts have the same management commands:

| Command | What it does |
|---|---|
| `stop` / `restart` / `status` | Stop the tmux session and anything else holding the port. `status` shows the pid and health. |
| `models` | List the model files, their sizes, and free disk space. |
| `models verify` | Compare the downloaded files with Hugging Face (size + sha256). |
| `models move /path` | Move the models to another ext4 location and leave a symlink, so the defaults keep working. Avoid `/mnt/c`, because it is slow. |
| `models rm` | Delete this engine's models. It asks first; `-y` skips the prompt. |
| `uninstall [--models]` | Stop the server and delete the engine checkout/build, its links, cache and logs. Models are kept unless `--models` is given. |

System packages are removed separately, from the repo root:
`./install-deps.sh remove-oneapi`, which only llama.cpp used, `./install-deps.sh remove-gpu`, which every engine needs, and `./install-deps.sh remove-cli`, which removes the UI venv.
To undo the WSL memory setting, delete `C:\Users\<you>\.wslconfig` and run `wsl --shutdown`.

## Sources
- WSL config reference: https://learn.microsoft.com/windows/wsl/wsl-config
- Level Zero over `/dev/dxg`, no Intel Vulkan driver in WSL: https://github.com/microsoft/WSL/issues/12634
- llama.cpp SYCL env vars: https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md
- B70 recipe (MMID_SCHED, sparse FA, `-fa` pitfall): https://github.com/kairo-local/b70-qwen4
- `SYCL_CACHE_PERSISTENT=0` fix: https://github.com/intel/compute-runtime/issues/1078
- Engram in RAM: https://unsloth.ai/docs/models/qwen4
