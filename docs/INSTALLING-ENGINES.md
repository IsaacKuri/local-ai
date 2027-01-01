# Installing the engines

What each engine needs on Intel, NVIDIA and AMD cards, how to install it, and what is different under WSL2. You don't need
this guide for a normal install: the app shows the same steps for your card. It is for knowing what will happen
beforehand, and for when something doesn't work.

- [At a glance](#at-a-glance)
- [Before you start](#before-you-start)
- [How an install works](#how-an-install-works)
- [Intel](#intel)
- [NVIDIA](#nvidia)
- [AMD](#amd)
- [WSL2 on any card](#wsl2-on-any-card)
- [When something goes wrong](#when-something-goes-wrong)
- [Update, go back, uninstall](#update-go-back-uninstall)

## At a glance

| Engine | Runs | Intel Arc | NVIDIA | AMD |
|---|---|---|---|---|
| **xe-serve** | Models made for it, EXL3 | compiles, 3-6 min | – | – |
| **llama.cpp** | GGUF | compiles, 10-25 min | ready-made | compiles, 10-25 min |
| **Strata** | Its own model list, large MoE models | ready-made | ready-made | ready-made, not under WSL2 |
| **vLLM** | Safetensors | ready-made | ready-made | ready-made, Linux only |

**On Windows without WSL2,** xe-serve (Intel), llama.cpp and Strata (every make) are ready-made, and the app installs nothing
else for them. The steps are in [WINDOWS.md](WINDOWS.md); the rest of this guide is about Linux and WSL2.

*Compiles* means the engine is built on your PC, so it needs a compiler. *Ready-made* means it is only downloaded.

| Engine | Status | Tested by this project |
|---|---|---|
| xe-serve | supported on Battlemage | Arc Pro B60, WSL2 and Windows |
| llama.cpp | supported | Arc Pro B60, WSL2 and Windows; RTX 4090, WSL2 |
| Strata | experimental | Arc Pro B60, WSL2 and Windows |
| vLLM | experimental | Arc Pro B60, WSL2 |

Everything else in this guide follows the engines' own instructions and has not been tried here: AMD cards, native Linux,
and Strata and vLLM on NVIDIA. If you try one, [tell us how it went](../engines/TESTING-GPUS.md).

**Which one?** On an Arc B-series card start with xe-serve, on any other card with llama.cpp.

## Before you start

1. **A Linux with apt:** Ubuntu or Debian, either installed directly or in WSL2. The tests ran on Ubuntu 26.04.
2. **The GPU driver.** Under WSL2 it is the Windows driver. On native Linux it is the one of your distribution. Details
   are in the section of your card.
3. **The app itself:** `./install.sh` in the clone. It finds your GPUs, asks where to keep models, and installs a few
   basic packages (`python3`, `python3-venv`, `git`, `curl`, `tmux`). Run it as your normal user; it asks for `sudo` when
   needed.
4. **Disk space**, without models:

| Engine | Space | Of which |
|---|---|---|
| xe-serve | about 1 GB | |
| llama.cpp, Intel | about 8 GB | Intel's compiler 6.6 GB |
| llama.cpp, NVIDIA or AMD | 1 GB or less | |
| Strata | about 1 GB | |
| vLLM, Intel | 11 GB, 16 GB while installing | PyTorch and Intel's libraries |

The previous version is kept for xe-serve, llama.cpp and vLLM, so count these twice after the first update.

## How an install works

**In the UI:** *Engine settings* → the engine → *Dependencies*. Install what is missing, then choose *Install*.

**On the command line** (the engine ids are `xe-serve`, `llama-cpp`, `strata` and `vllm`):

```bash
ik-local-ai-cli engine list                   # what is supported on your card
ik-local-ai-cli engine deps llama-cpp         # what is missing, with the command that installs it
ik-local-ai-cli engine install llama-cpp      # shows the plan and the changelog
ik-local-ai-cli engine install llama-cpp --yes
```

An experimental engine needs `--force` as well. You can add the name of a release, for example `engine install vllm
v0.36.0 --yes`.

**What happens:**

- Dependencies are system packages, so they need `sudo`. Installing an engine never does.
- xe-serve, llama.cpp and vLLM are installed in a new folder, inside a sandbox that can't see your files. The app then
  loads one of your models with the new version and asks it a question. Only when that works does it switch over.
- The sandbox needs the package `bubblewrap`. Without it the install runs unprotected and says so.
- Strata is installed in place and checks its own downloads.

## Intel

**Cards:** Arc B-series (B570, B580, Pro B50, B60, B70) run all four engines. Arc A-series (A310 to A770) run llama.cpp,
and Strata untested. Integrated graphics aren't supported.

### Intel: driver

| | What to do |
|---|---|
| **WSL2** | Install Intel's graphics driver **in Windows**. Install no kernel driver in Linux. |
| **Native Linux** | The kernel's own driver (`xe` for the B-series, `i915` for the A-series). Use a recent kernel. |

Both also need the **Intel GPU runtime** inside Linux, for every engine. It is the dependency *Intel GPU compute runtime*:

```bash
sudo apt install ocl-icd-libopencl1 intel-opencl-icd libze1 libze-intel-gpu1 libze-dev clinfo
sudo usermod -aG render,video "$USER"
```

The group change needs a new login. Under WSL2, run `wsl --shutdown` in Windows and open it again.

### Intel: what each engine needs

| Engine | Dependencies besides the runtime | Compiled here |
|---|---|---|
| xe-serve | Build tools (`build-essential`, `cmake`, `git`, `curl`, `libssl-dev`) | The program, yes. The GPU part comes ready-made. |
| llama.cpp | Build tools, `intel-ocloc`, and Intel oneAPI (compiler, MKL, oneDNN) from Intel's apt repository | Yes, for your card |
| Strata | WSL2 only: `bubblewrap` | No |
| vLLM | `python3-venv`, `git`, `curl`, `g++` | No |

- **xe-serve** doesn't need oneAPI.
- **llama.cpp:** `intel-ocloc` is optional but worth it. Without it, the GPU code is compiled each time a model loads for
  the first time.
- **oneAPI** is installed without a fixed version, so `apt upgrade` keeps its parts together. After a big oneAPI update
  llama.cpp may ask to be built again.
- **vLLM** brings its own Python 3.14 and PyTorch. It doesn't use or change the Python of your system.

### Intel: WSL2

The app takes care of the first five. They matter if you run an engine by hand.

- **Crash right at the start.** Ubuntu's package also installs the driver for older cards, and it crashes under WSL2.
  Every engine here is started with `ZE_ENABLE_ALT_DRIVERS=libze_intel_gpu.so.1`, which skips it.
- **Large models in xe-serve.** WSL2 refuses GPU memory blocks of 4 GiB and more, and large copies from RAM. Two patches,
  *Large GPU memory blocks* and *Copying from RAM to the GPU*, are applied while building. Leave them on; some models need them.
- **Strata can't find the card.** WSL2 doesn't list Intel cards where Strata looks. The app shows Strata a description of
  your card, with `bubblewrap`. That is why it is a dependency here.
- **vLLM stops at the start.** WSL2 doesn't report free GPU memory, and can't share a large table between RAM and the
  card. The patches *Free GPU memory* and *Large lookup tables in RAM* solve this.
- **vLLM's first start is slower.** PyTorch's ready-made GPU code gives wrong results under WSL2, so the app has your driver
  compile it again. The driver keeps the result, so this happens once per vLLM version. By hand: `NEOReadDebugKeys=1
  RebuildPrecompiledKernels=1`. Without it, Gemma-4 26B wrote nonsense [ref: m-vllm-b60-wsl].
- **vLLM is very slow.** The model doesn't fit: a 24 GB Arc Pro B60 gives WSL2 22.3 GiB minus what Windows programs use, and
  the rest goes to normal RAM without an error. Choose a model about 7 GB smaller than the card. If only long prompts are
  slow, install vLLM again with the patch *Context memory in pieces* on [ref: m-wsl-vram-limit].
- **No Vulkan.** There is no Intel Vulkan driver in WSL2. llama.cpp uses SYCL there.

## NVIDIA

**Cards:** RTX 20, 30, 40 and 50 series, for llama.cpp, Strata and vLLM. Nothing is compiled, and you don't need the CUDA
toolkit: each engine brings the CUDA files it uses.

### NVIDIA: driver

| | What to do |
|---|---|
| **WSL2** | Install NVIDIA's driver **in Windows** and nothing in Linux. `nvidia-smi` then works in WSL2 by itself. |
| **Native Linux** | `sudo ubuntu-drivers install`, then restart. The dependency *NVIDIA driver* does the same. |

Driver **R580 or newer** is recommended: it can run CUDA 13. With an older one, llama.cpp installs its CUDA 12.8 version
instead. RTX 50 cards need R580 for Strata.

### NVIDIA: what each engine needs

| Engine | Dependencies besides the driver | Compiled here |
|---|---|---|
| llama.cpp | Build tools (they are listed, though the ready-made version doesn't compile anything) | No |
| Strata | None | No |
| vLLM | `python3-venv`, `git`, `curl`, `g++` | No |

Compiling llama.cpp yourself is possible with `INSTALL_METHOD=source`, on native Linux with the CUDA toolkit. The normal
install doesn't need it.

No vLLM profile comes with the app for NVIDIA cards, so you have to [write one](../engines/README.md#model-manifests).

### NVIDIA: WSL2

- **Never install an NVIDIA driver inside WSL2.** It replaces the link to the Windows driver, and the GPU disappears [ref:
  nvidia-wsl-cuda].
- **Never install Ubuntu's `nvidia-cuda-toolkit` there either.** It brings a Linux driver along. The app refuses both.
- **Already happened?** *Engine settings* → *llama.cpp* → *Dependencies* → the CUDA toolkit → *Remove*. Then run `wsl
  --shutdown` in Windows.
- **Strata** can only lock about 1 GB of RAM for the GPU under WSL2, according to its documentation, so it reads prompts
  more slowly than on native Linux.

## AMD

**Cards:**

| Series | llama.cpp | Strata | vLLM |
|---|---|---|---|
| RX 9000, Radeon AI Pro R9700 | yes | Linux only | Linux only |
| RX 7700 XT and higher | yes | Linux only | Linux only |
| RX 7600 | yes | Linux only | – |
| RX 6000 | Linux only | RX 6700 XT and higher, Linux only | – |
| Ryzen AI Max (Strix Halo) | yes | Linux only | – |
| Radeon 880M and 890M | yes | – | – |

**Native Linux is the easier choice for AMD.** Under WSL2 only llama.cpp can work, and it has to be compiled.

### AMD: driver

| | What to do |
|---|---|
| **WSL2** | AMD Adrenalin with WSL support **in Windows**, then AMD's *ROCm for WSL* in Linux (see below). |
| **Native Linux** | The kernel's own `amdgpu` driver. Your user must be in the group `render`: `sudo usermod -aG render,video "$USER"`, then log in again. |

On native Linux, check with `ls /dev/kfd`. If the file is missing, the engines can't use the card.

### AMD: what each engine needs

| Engine | Dependencies besides the driver | Compiled here |
|---|---|---|
| llama.cpp, native Linux | Build tools and ROCm | Yes, for your card |
| llama.cpp, WSL2 | Build tools and ROCm for WSL | Yes, for your card |
| Strata, native Linux | None | No |
| vLLM, native Linux | `python3-venv`, `git`, `curl`, `g++` | No |

- **ROCm on native Linux** is only for llama.cpp, which no longer publishes a ready-made AMD version for Linux
  [ref: llama-cpp-releases]. It has to be ROCm 7.2.1 or newer [ref: llama-cpp-34167]. On Ubuntu 26.10 the app installs it from
  Ubuntu's packages. Older releases, 26.04 included, have a ROCm that is too old: follow [AMD's guide](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/), and make sure that
  `hipconfig --version` works before you install llama.cpp. Strata and vLLM bring what they use.
- **vLLM** has AMD packages only for Python 3.14, which the app installs in vLLM's own folder.
- **Vulkan** is a way out when ROCm doesn't work with your card on native Linux: install the dependency *Vulkan runtime*,
  then install llama.cpp again from an app started with `BACKEND=vulkan ik-local-ai-cli`. Start the app that way from then
  on.

### AMD: WSL2

- **Only what AMD lists for ROCm on WSL:** RX 7000 and RX 9000 cards, not all of them [ref: rocm-wsl]. Look yours up in
  AMD's guide first.
- **ROCm for WSL is a manual step.** The app only checks for it. Follow [AMD's
  guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html), and make
  sure that `hipconfig --version` works before you install llama.cpp.
- **Strata hangs,** because WSL2 has no `/dev/kfd`. The app refuses to start it.
- **vLLM:** don't try it here. Its packages expect native Linux.

## WSL2 on any card

The reasons behind these, and how to manage GPU memory: [WSL2.md](WSL2.md).

- **The GPU driver belongs in Windows.** Linux inside WSL2 only gets the libraries that talk to it.
- **RAM:** WSL2 takes half of your RAM unless you change it. Models that keep a part in RAM need more: [set
  `memory=`](../wsl-settings.MD#1-userprofilewslconfig-windows-side).
- **Models belong on the Linux disk** (`~/models`), never under `/mnt/c`, which is much slower.
- **Windows doesn't get disk space back by itself** after you delete an engine or a model. See [Disk
  space](../wsl-settings.MD#disk-space-wsls-disk-doesnt-shrink-by-itself).
- **After a driver update or a group change,** run `wsl --shutdown` in Windows. It stops everything that runs in WSL2.
- **Other programs use the same card.** The Windows desktop, a browser or a game take GPU memory from the model. Leave
  some free in *Safeguards*.

## When something goes wrong

Ask the engine which cards it sees (from the folder you cloned):

```bash
engines/llama-cpp/helpers/engine.py check     # also: xe-serve, strata, vllm
```

| What you see | Likely cause |
|---|---|
| "packages ok, but … is not in the 'render' group" | Log in again, or run `wsl --shutdown` in Windows. |
| `missing: nvidia-smi` under WSL2 | No NVIDIA driver in Windows, or a Linux driver was installed in WSL2 ([what to do](#nvidia-wsl2)). |
| `missing: /dev/kfd` | AMD on native Linux: the `amdgpu` driver isn't loaded. Under WSL2 it is normal. |
| "llama.cpp was built with libraries that are gone after a system upgrade" | oneAPI was updated. Install the same llama.cpp version again. |
| "the optimization … doesn't fit this version yet" | The engine's newest release changed the code we patch. Choose an earlier version. |
| "was built but failed its load test" | The new version can't run your model. The old one is still active, and the reason is in the log. |
| "not enough disk space to build" | Free the amount it names. Under WSL2, the Windows drive counts too. |
| It works, but is many times slower than it should be | The model doesn't fit into GPU memory. Use a smaller one, or less context. |

The full output is in *Logs*, or in `engines/<id>/logs/install.log`. How to read it: [ENGINE-LOGS.md](ENGINE-LOGS.md).

## Update, go back, uninstall

- **Update:** *Engine settings* → the engine → *Versions & rollback*, or `ik-local-ai-cli engine install <id> --yes`.
- **Go back:** the same menu, or `ik-local-ai-cli engine rollback <id>`. xe-serve, llama.cpp and vLLM switch at once,
  because the previous version is still there. For Strata, install the older version from the menu.
- **Uninstall:** *Engine settings* → the engine → *Uninstall*. Your models stay; delete them in *Models & storage*. System
  packages stay too, since other programs may use them; remove them under *Dependencies*.
