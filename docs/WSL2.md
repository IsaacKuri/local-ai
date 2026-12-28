# What makes WSL2 hard for LLM engines

The problems we met while getting four engines to run under WSL2, why they happen, and what the app does about them. To
set up WSL2, read [wsl-settings.MD](../wsl-settings.MD). To install an engine, read
[INSTALLING-ENGINES.md](INSTALLING-ENGINES.md).

- [The short version](#the-short-version)
- [Why WSL2 is different](#why-wsl2-is-different)
- [GPU memory](#gpu-memory)
- [Wrong answers without an error](#wrong-answers-without-an-error)
- [Finding and starting the card](#finding-and-starting-the-card)
- [Losing the card](#losing-the-card)
- [RAM and disk](#ram-and-disk)
- [What each engine needed](#what-each-engine-needed)
- [What still doesn't work](#what-still-doesnt-work)
- [How to look for a WSL2 problem](#how-to-look-for-a-wsl2-problem)

**Where this comes from:** almost all of it was measured on one PC, with an Intel Arc Pro B60 (24 GB) and 64 GB of RAM.
llama.cpp was also tested on an RTX 4090. AMD cards were not tested. We have no measurements of the same PC under native
Linux, so this page can't say how much speed WSL2 costs overall.

## The short version

The errors were the easy part. The hard problems gave **no error at all**: the engine kept running, but slowly or with
wrong answers.

| | Problem | What you see | Solved? |
|---|---|---|---|
| 1 | PyTorch's ready-made GPU code gives wrong results (Intel) | Fast nonsense | Yes, with a driver setting |
| 2 | The model doesn't get the whole card, and the rest silently goes to RAM | 2 to 100 times slower | Avoided: use less memory |
| 3 | Another program pushes a loaded model out of GPU memory | Nonsense or empty replies until a restart | Detected with the self-test on (off by default), not prevented |
| 4 | Large memory blocks are refused | Doesn't load, or hangs at the first request | Yes, with patches |
| 5 | Windows refuses the driver's address reservations | The card is lost after a few words | Yes, with a driver setting |
| 6 | The driver doesn't report free memory | The engine stops at start, or takes too much | Yes, with a patch and an allowance |
| 7 | The usual Linux ways to find a card are missing | "No GPU found" | Yes, except for Strata on AMD |

The order is our judgement of how hard they were to find, not how often they happen.

## Why WSL2 is different

On native Linux, the kernel has a driver for the card, and an engine talks to that driver. Under WSL2 the driver is **in
Windows**. Linux only has `/dev/dxg`, a door to it. Everything in this page follows from three consequences:

- **Windows owns the GPU memory.** It decides what stays in it, and can move a program's data to RAM without telling the
  program.
- **The desktop shares the card.** Windows itself, the browser and games use the same memory as the model.
- **Linux doesn't see a normal card.** Files that engines read on native Linux, such as `/sys/class/drm` for Intel and
  `/dev/kfd` for AMD, are missing or empty.

## GPU memory

This took the most work, on every engine.

### You don't get the whole card

On the 24 GB card, a test program that held 21 GiB had only 18.3 GiB of it in GPU memory [ref: m-vllm-b60-wsl]. Windows
held about 4 GiB of reservations at that time.

That is one measurement, not a fixed limit. On other days Qwen4 ran on xe-serve at full speed with 22.0 GiB in use [ref:
m-xe-b60-presets]. We don't know what decides the amount.

### What doesn't fit goes to RAM, without an error

The engine asks for memory and gets it. Part of it is in RAM, and reading that part was 16 times slower: 24 GiB/s instead
of 385. The model has to read its weights for every token, so a small part in RAM slows down everything:

| Model and engine | Fits | A little too much |
|---|---|---|
| Gemma-4 26B on vLLM, 74 % or 77 % of the card | 60 tok/s | 28 tok/s |
| Mistral 5 Nano on xe-serve, 2-3 GiB or 1 GiB kept free | 52-67 tok/s | 6-11 tok/s after a longer prompt |
| Qwen4 on vLLM | needs 19.1 GiB, never fit | 0.6 tok/s |

[ref: m-vllm-b60-wsl] [ref: m-xe-b60-nano]

So **using less memory can make a model faster.** Filling the card, which is good advice on native Linux, is the wrong
goal here.

### Engines can't see how much is free

- **Intel:** the driver doesn't report free memory to PyTorch. vLLM stops at start because of it. Our patch counts what
  vLLM itself uses, and leaves an allowance of 1.2 GiB for Windows.
- **xe-serve** doesn't count what other programs use. Its profiles therefore keep a fixed amount free.
- **The app** reads the Windows performance counters instead. They are the only place that shows the whole card.

### Large blocks are refused

A driver may have plenty of free memory and still refuse to give it in one piece. These are the limits we found on the Arc
Pro B60:

| Limit | What happens | What we do |
|---|---|---|
| **1 GiB** per block | The driver reports this as its maximum, so engines refuse larger ones before trying | `MAX_ALLOC_MB=3584` raises the reported value |
| **4 GiB** per block | The request fails, however much memory is free | xe-serve patch: 1 GiB pieces, joined into one address range |
| **About 16 MiB** of ordinary RAM shared with the card at once | Refused. A later try can report success while every copy from it fails | xe-serve patch: let the driver allocate that memory itself |
| **A 19.6 GiB table** in RAM shared with the card (Qwen4 on vLLM) | Refused, although the driver says it can | vLLM patch: keep it in ordinary RAM and copy what is needed |

The 4 GiB and 16 MiB limits were measured with xe-serve [ref: m-xe-b60-deepseek]. Without the patch Mistral 5 Nano doesn't
load, and DeepSeek-V4.1 hung at the first request.

### A loaded model can be damaged

When another program fills the card, Windows moves the model out of GPU memory. In our test, a Blender render was enough:
afterwards Mistral 5 Nano and Qwen4 gave no usable answer until they were restarted, although the engine still looked
healthy [ref: m-wsl-evict].

Moving data out and back shouldn't change it. We don't know why it does.

### How to manage it

1. **Choose a model that leaves room.** For vLLM on a 24 GB Intel card, about 7 GB smaller than the card. Context needs
   memory too.
2. **Keep some GPU memory free** in *Safeguards*. The default is 1 GiB. Use more if you work with other programs on the
   same card: with 7 GiB free, Mistral 5 Nano survived two renders and was about 10 % slower than with 2.5 GiB.
3. **Turn on the self-test** in *Safeguards* if you render or play games while a model is loaded. It asks the model three
   easy questions when its memory was moved, and loads it again if the answers are wrong.
4. **If a model is slower than it should be,** give it *less* memory first: less context, or a lower `GPU_UTIL` in vLLM.

The settings are explained in [Safeguards](../cli/README.md#safeguards).

## Wrong answers without an error

Gemma-4 26B on vLLM wrote "our our our" at 70 tokens per second. Model, download and engine were all fine.

The cause was one level deeper. PyTorch comes with GPU code that is already compiled for each card. Under WSL2 with
Ubuntu's Intel driver (26.05), some of that code calculates wrongly, and only for some data sizes. Of 53 operations we
compared with the CPU, 35 were right [ref: m-vllm-b60-wsl].

- **Fix:** `RebuildPrecompiledKernels=1` makes the driver compile the code itself. Then 52 operations were right, and the
  last one only differs by the same rounding as on the CPU. The app sets this for vLLM. The first start takes longer.
- **What pointed to it:** the same routine, compiled on this PC, was right.
- **Not known:** why the ready-made code fails, and whether native Linux has the same problem.

The lesson for testing: **a fast model proves nothing.** Before trying it with real weights we had measured this model
with random ones. It was fast, and nobody could have seen that its answers would be wrong.

## Finding and starting the card

- **The wrong driver loads (Intel).** Ubuntu's package also installs a driver for older cards, which crashes under WSL2
  before the engine starts. `ZE_ENABLE_ALT_DRIVERS=libze_intel_gpu.so.1` loads only the right one. All engines here need
  it.
- **Newer drivers aren't a way out.** Intel's versions 26.27, 26.35 and 26.44 crashed at start with PyTorch under WSL2.
- **Strata looks in `/sys/class/drm`,** where Intel cards aren't described. The app shows Strata, and only Strata, a small
  folder that describes your card [ref: m-strata-b60-wsl].
- **A Linux NVIDIA driver breaks the card.** Under WSL2 the driver comes from Windows. Ubuntu's CUDA package brings a
  Linux driver along, which replaces it [ref: nvidia-wsl-cuda]. The app refuses to install either.
- **AMD needs `/dev/kfd`,** which WSL2 doesn't have. llama.cpp can use AMD's own ROCm for WSL instead, for some RX 7000
  and 9000 cards [ref: rocm-wsl]. Strata's AMD engines hang.
- **No Vulkan for Intel.** There is no Intel Vulkan driver in WSL2 [ref: wsl-12634].

## Losing the card

"Device lost" means that the driver gave up on the card, and every later request fails.

- **EXL3 models on xe-serve** wrote a few correct words and then lost the card. The PC has two Intel GPUs, and Windows
  refused the driver's address reservations. Intel's own workaround, `ForceWddmHugeChunkSizeMB=4096`, fixed it [ref:
  neo-1032]. The app sets it for xe-serve.
- **Long jobs:** while converting a model, the driver refused memory after about 20 minutes of work, with more than half
  of it free. A new process could always go on, so the converter starts a fresh one every 10 minutes. We don't know the
  cause.

The address workaround, the larger blocks and the recompiled GPU code all use *debug keys* of Intel's driver. Intel may
change or remove them, so they have to be tested again after a driver update.

## RAM and disk

- **WSL2 gets half of the PC's RAM** unless you change it. Large models need more, because some keep a part in RAM: [set
  `memory=`](../wsl-settings.MD#1-userprofilewslconfig-windows-side).
- **Windows drives are slow from Linux.** Keep models on the Linux disk, not under `/mnt/c`.
- **Deleted models still take space in Windows** until you [compact WSL's
  disk](../wsl-settings.MD#disk-space-wsls-disk-doesnt-shrink-by-itself).
- **Linux reports up to 1 TB free,** whatever the Windows drive really has left. The app checks both.

## What each engine needed

On an Intel card, besides the driver setting that all of them need:

| Engine | Changes for WSL2 | Result on the Arc Pro B60 |
|---|---|---|
| **xe-serve** | Larger blocks, address workaround, one patch for large models | The fastest here for Qwen4 and Gemma-4 26B |
| **llama.cpp** | None. It is compiled here, for this driver | Runs without a patch |
| **Strata** | A description of the card | Qwen4 at 71-73 tok/s |
| **vLLM** | One patch, recompiled GPU code, a smaller share of the card | Gemma-4 26B at 60 tok/s, Qwen4 too slow to use |

llama.cpp needed the least. It is compiled on your PC, and doesn't use PyTorch.

These changes are applied only under WSL2.

## What still doesn't work

- **Qwen4 on vLLM** on a 24 GB Intel card. Use xe-serve or Strata.
- **Strata and vLLM on AMD.** Use llama.cpp, or native Linux.
- **Protection against other programs.** With the self-test on, the app notices a damaged model. It can't stop
  Windows from moving it.
- **Copying blocks over 1 GiB in PyTorch.** It lost the card in one test and worked in another. Reading 1.4 GiB back in
  one piece failed. vLLM with Gemma-4 didn't run into it.
- **Qwen4 in EXL3 format with its built-in draft layer** crashes xe-serve at the first request. With a separate draft
  model it works [ref: m-xe-lora]. We don't know whether WSL2 is the cause.

## How to look for a WSL2 problem

1. **Slow?** Open the Task Manager in Windows → *Performance* → your GPU. If *Shared GPU memory* grows while the model
   loads, it doesn't fit.
2. **Nonsense?** Restart the model and ask again. If it is right now, its memory was damaged. If it is still wrong, try
   another engine with the same model.
3. **Card not found?** Run `engines/<engine>/helpers/engine.sh check`. Then run `wsl --shutdown` in Windows and try again.
4. **Card lost or memory refused?** Look for `dxg` in the output of `sudo dmesg`. Requests that Windows refused are listed
   there.
5. **Read the log:** [ENGINE-LOGS.md](ENGINE-LOGS.md) explains the usual errors.

The full measurements, with versions and dates, are in [REFERENCES.MD](../REFERENCES.MD#our-measurements).
