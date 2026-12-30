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
- [Several graphics cards](#several-graphics-cards)
- [RAM and disk](#ram-and-disk)
- [What each engine needed](#what-each-engine-needed)
- [Where the fixes are in the code](#where-the-fixes-are-in-the-code)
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
| 2 | What doesn't fit on the card silently goes to RAM | 2 to 100 times slower | Mostly: the app works out what is free, and vLLM asks for smaller blocks |
| 3 | Another program pushes a loaded model out of GPU memory | Nonsense or empty replies until a restart | Detected with the self-test on (off by default), not prevented |
| 4 | Large memory blocks are refused | Doesn't load, or hangs at the first request | Yes, with patches |
| 5 | Windows refuses the driver's address reservations | The card is lost after a few words | Yes, with a driver setting |
| 6 | The driver doesn't report free memory | The engine stops at start, or takes too much | Yes, with a patch and the Windows counters |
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

### How much of the card you get

On the Arc Pro B60 (24 GB) it is a simple sum [ref: m-wsl-vram-limit]:

> **22.3 GiB, minus what Windows programs use at that moment**

| Windows uses | Fits | Goes to RAM |
|---|---|---|
| 2.0 GiB (desktop, browser, chat programs) | 20.0 GiB | 20.5 GiB |
| 5.0 GiB (the same and a program holding 3 GiB) | 17.0 GiB | 17.5 GiB |

The last 1.7 GiB of the 24 can't be used, even when they look free. Other cards will have another number; we measured
only this one.

The number that counts is *Dedicated GPU memory* in the Task Manager, for the whole card. Don't add up the programs: Windows
listed 4.6 GiB for the desktop alone while the whole card had 2.0 GiB in use.

### What doesn't fit goes to RAM, without an error

The engine asks for memory and gets it, but part of it is in RAM. Reading that part was 16 times slower: 24 GiB/s instead of
390. The model reads its weights for every token, so a small part in RAM slows down everything:

| Model and engine | Fits | A little too much |
|---|---|---|
| Gemma-4 26B on vLLM | 60 tok/s | 28 tok/s |
| Mistral 5 Nano on xe-serve, 2-3 GiB or 1 GiB kept free | 52-67 tok/s | 6-11 tok/s after a longer prompt |
| Qwen4 on vLLM | needs about 21 GiB, not tried with enough room | 0.6 tok/s |

[ref: m-vllm-b60-wsl] [ref: m-xe-b60-nano]

It can stay hidden: with only the context memory in RAM, short prompts ran at full speed and long ones at 8 tok/s.

### One large block needs one large gap

This was behind most of vLLM's problems, and we first took it for a fixed limit of 18.3 GiB. Windows puts a block either on
the card or in RAM, **as a whole**. If no single gap on the card is large enough, all of it goes to RAM, however much is
free in total. With 15 GiB already in use [ref: m-wsl-vram-limit]:

| Asked for | On the card |
|---|---|
| 4 GiB in blocks of 0.25 GiB | all |
| 4 GiB in blocks of 1 GiB | 3 GiB |
| 4 GiB in blocks of 2 GiB | 2 GiB |
| 3 GiB in one block | nothing |

vLLM asks for the memory of all context in one block. Our patch asks for each group of layers separately:

| Gemma-4 26B, 80 % of the card | One block | In pieces |
|---|---|---|
| Context memory in RAM | all 4.3 GiB | none |
| Reading 45K tokens | over a minute | 14 s |
| Writing after that | 8 tok/s | 57 tok/s |

### Engines can't see how much is free

- **The app** reads the Windows performance counters. They are the only place that shows the whole card.
- **Before every load** it compares what the profile needs with the sum above, and asks you, or refuses with *Enforce the
  limits* on. This uses measured profiles on cards whose unusable part is known (`wsl_reserved_gib` in `gpu-db/cards/`).
- **vLLM** gets its share of the card from that sum, each time it starts. What Windows leaves free becomes context.
- **vLLM's driver** doesn't report free memory on Intel cards, and vLLM stops at start. Our patch counts what vLLM uses.
- **xe-serve** doesn't count what other programs use. Its profiles keep a fixed amount free.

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
2. **Close programs that use the card,** or [move your displays to another GPU](#displays-on-another-gpu).
3. **Keep some GPU memory free** in *Safeguards*. The default is 1 GiB. Use more if you work with other programs on the
   same card: with 7 GiB free, Mistral 5 Nano survived two renders and was about 10 % slower than with 2.5 GiB.
4. **Turn on the self-test** in *Safeguards* if you render or play games while a model is loaded. It asks the model three
   easy questions when its memory was moved, and loads it again if the answers are wrong.
5. **If a model is slower than it should be,** give it *less* memory first: less context, or a lower `GPU_UTIL` in vLLM.

The settings are explained in [Safeguards](../cli/README.md#safeguards).

## Wrong answers without an error

Gemma-4 26B on vLLM wrote "our our our" at 70 tokens per second. Model, download and engine were all fine.

The cause was one level deeper. PyTorch comes with GPU code that is already compiled for each card. Under WSL2 with
Ubuntu's Intel driver (26.05), some of that code calculates wrongly, and only for some data sizes. Of 53 operations we
compared with the CPU, 35 were right [ref: m-vllm-b60-wsl].

- **Fix:** `RebuildPrecompiledKernels=1` makes the driver compile the code itself. Then 52 operations were right, and the
  last one only differs by the same rounding as on the CPU. The app sets this for vLLM and Strata. The first use takes longer.
- **Strata crashed instead.** It lost the card after a few new prompts, in 5 of 5 starts. With this setting it didn't crash
  [ref: m-strata-b60-crash].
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

## Several graphics cards

The app uses **one card at a time**: the one selected in *Engine settings → GPU*. Models are not split over cards, and only one
model runs at a time.

| Your PC | What happens |
|---|---|
| **A graphics card and an integrated GPU** | The card is used, the integrated GPU is left alone. Tested. |
| **Cards of different brands** | Each has its own profiles, driver checks, fixes and builds. After you switch, the app goes back to the kept build for that card, or tells you which engines to install again. |
| **Two cards of the same model** | Registered as two, the second one as *#2*. Run `./install.sh gpus` once if you added it later. |

Only the first row was tested on real hardware. The others were tested with simulated cards.

**Limits**
- **One spare build.** The app keeps the active build of an engine and the one before it. If you update an engine twice on one
  card, the build for the other card is gone and has to be installed again.
- **Two equal Intel cards:** the memory display can't tell them apart in WSL2, and shows the busier one. Strata chooses between
  them itself.
- **Splitting one model over two brands** isn't possible with these engines.

### Displays on another GPU

If your monitors are connected to another GPU, such as the integrated one, the graphics card has more room for models. On the
PC above, the desktop used 2 GiB.

- **What adapts by itself:** vLLM turns the free memory into context, and the check before each load counts it.
- **What doesn't:** fixed amounts in xe-serve profiles. The Mistral 5 Nano profiles keep 7 GiB free for other programs. If you
  don't need that, lower `VRAM_RESERVE_MB` with *Customize*.
- **Windows can still use the card** for programs. *Settings → System → Display → Graphics* sets the GPU for each one.
- **The unusable 1.7 GiB** probably stays. We haven't tested a card without displays.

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
| **xe-serve** | Larger blocks, address workaround, two patches for large models | The fastest here for Qwen4 and Gemma-4 26B |
| **llama.cpp** | None. It is compiled here, for this driver | Runs without a patch |
| **Strata** | A description of the card, recompiled GPU code | Qwen4 at 71-73 tok/s |
| **vLLM** | Three patches, recompiled GPU code, a share of the card that follows what is free | Gemma-4 26B at 57-60 tok/s with 115K tokens of context, Qwen4 too slow to use |

llama.cpp needed the least. It is compiled on your PC, and doesn't use PyTorch.

These changes are applied only under WSL2.

## Where the fixes are in the code

| Kind | Where | Rule |
|---|---|---|
| Changes to an engine's source | `engines/<engine>/patches/wsl-*.patch` | One file per problem, declared in `engine.toml`. Each can be turned off when installing. |
| What the app itself does differently | `cli/localai_cli/platforms/wsl.py` | WSL2 is Linux plus the differences in this file. |
| Driver settings that engines share | `cli/localai_cli/helper.py`, and `lib/wsl.sh` for Strata and vLLM | One function each. Your own value always wins. |
| Values for one engine | `helpers/engine.py` or `engine.sh` of the engine | |
| What one card can't use | `wsl_reserved_gib` in `gpu-db/cards/<card>.toml` | Only when measured |

When a new engine version solves a problem, its patch file can be deleted without touching the others.

## What still doesn't work

- **Qwen4 on vLLM** on a 24 GB Intel card that also runs the desktop. Use xe-serve or Strata.
- **Large blocks in xe-serve.** Its patch builds them from pieces of 1 GiB. Smaller ones would fit into smaller gaps; not
  tried yet.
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
3. **Card not found?** Run `engines/<engine>/helpers/engine.py check` (Strata and vLLM: `engine.sh`). Then run `wsl --shutdown` in Windows and try again.
4. **Card lost or memory refused?** Look for `dxg` in the output of `sudo dmesg`. Requests that Windows refused are listed
   there.
5. **Read the log:** [ENGINE-LOGS.md](ENGINE-LOGS.md) explains the usual errors.

The full measurements, with versions and dates, are in [REFERENCES.MD](../REFERENCES.MD#our-measurements).
