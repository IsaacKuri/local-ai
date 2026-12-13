# WSL settings for local-ai (Intel Arc Pro B60)

Settings WSL2 needs to run local models on the Arc Pro B60. They apply to every engine module in this repo. Script references below point to the engine helpers `engines/xe-serve/helpers/engine.sh` and `engines/llama-cpp/helpers/engine.sh`.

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
- **Devices:** the GPU appears as `/dev/dxg` and `/dev/dri/renderD128`. Your user must be in the `render` and `video` groups. The `intel-gpu-runtime` dependency (ik-local-ai-cli → Engines → Dependencies) adds them, and they take effect in a new shell.
- **User-space runtime:** the Level Zero / OpenCL user-space runtime comes from Ubuntu packages (`libze1`, `libze-intel-gpu1`, `intel-opencl-icd`). The `intel-gpu-runtime` dependency installs them.
- **`intel-ocloc`** (the offline kernel compiler) is required for AOT builds (`SYCL_ARCH=bmg-g21`). Without it the build reports success, but the binary has no usable GPU kernels and segfaults on the first op. It is the llama.cpp dependency `intel-ocloc`; without it the helper now builds JIT kernels automatically.
- **Vulkan:** WSL has no Intel Vulkan driver, so use **SYCL** inside WSL. Vulkan only makes sense on native Windows (for example LM Studio).
- **Choosing the right GPU:** the Core Ultra 7 270K Plus iGPU may enumerate too. The llama.cpp helper auto-selects the B60 through `ONEAPI_DEVICE_SELECTOR=level_zero:<idx>`. Check the choice with `engines/llama-cpp/helpers/engine.sh check`. Register only the dGPU in `./install.sh gpus`.

## 3. Filesystem

- Keep models on the WSL ext4 disk (`~/models`), **never under `/mnt/c`**. The engram is read lazily through mmap, and 9P reads from the Windows drive are far slower.
- Engine sources/builds live outside this repo (default `~/.local/share/ik-local-ai/engines/<id>/src`; existing `~/src/...` builds are adopted by `./install.sh`). The models folder is chosen in `./install.sh`. Model files and logs are git-ignored.

## 4. llama.cpp SYCL runtime environment (set by `engines/llama-cpp/helpers/engine.sh`, documented here for reference)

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

```bash
cd ~/repositories/local-ai
./install.sh              # GPUs, models folder, packages, ~/.local/bin/ik-local-ai-cli
# PowerShell: wsl --shutdown   (applies .wslconfig; later also new GPU group membership)
ik-local-ai-cli           # Engines -> <engine> -> Dependencies, Install engine, Models
```

Per engine, the UI installs only what the selected GPU needs:
- **xe-serve:** build tools plus the Intel GPU runtime. No oneAPI: it ships its own Xe2 kernels. The `ZE_ENABLE_ALT_DRIVERS` fix above is set by its helper.
- **llama.cpp (Intel):** build tools, the Intel GPU runtime, `intel-ocloc` (AOT kernels) and oneAPI 2026.2.

The engine helpers also work on their own (tmux, no UI):

```bash
engines/xe-serve/helpers/engine.sh check      # B60 must show as arch=bmg_g21
engines/xe-serve/helpers/engine.sh start      # tmux "ik-xe-serve", OpenAI API on 127.0.0.1:18742
engines/xe-serve/helpers/engine.sh bench
engines/llama-cpp/helpers/engine.sh start     # tmux "ik-llama-cpp", 127.0.0.1:8080
```

## 6. Day-to-day, storage and removal

- **Day to day:** `ik-local-ai-cli` (see `cli/README.md`) starts and stops servers with GPU presets, and shows live graphs, storage and logs. A server started from the UI stops when the UI exits. For services, use `ik-local-ai-cli --headless --preset <id>`.
- **Models:** download, verify and delete in Engines → Models.
- **Engines:** uninstall in Engines → Uninstall engine (models are kept).
- **Dependencies:** remove in Engines → Dependencies → Remove.
- **The CLI itself:** `./install.sh uninstall` (add `--purge` to also delete `~/.config/ik-local-ai`).
- **WSL memory setting:** to undo it, delete `C:\Users\<you>\.wslconfig` and run `wsl --shutdown`.

## Sources
- WSL config reference: https://learn.microsoft.com/windows/wsl/wsl-config
- Level Zero over `/dev/dxg`, no Intel Vulkan driver in WSL: https://github.com/microsoft/WSL/issues/12634
- llama.cpp SYCL env vars: https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md
- B70 recipe (MMID_SCHED, sparse FA, `-fa` pitfall): https://github.com/kairo-local/b70-qwen4
- `SYCL_CACHE_PERSISTENT=0` fix: https://github.com/intel/compute-runtime/issues/1078
- Engram in RAM: https://unsloth.ai/docs/models/qwen4
