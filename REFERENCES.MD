# References

Every outside source this project relies on, and our own measurements, in one
place. Code and docs point here by id (`[ref: <id>]`) instead of repeating URLs.

- **Referenced** is when the source was first used, taken from the git history
  (or the file's creation date for uncommitted work). Pages change, so this is
  the date our claims match.
- **Checked** is the last time the link was opened and answered HTTP 200.
- When you re-read a source and something changed, update the entry and the
  code that relies on it, and set both dates.

Entry format:

```markdown
### <id>
<Title> — <URL>
- Referenced: YYYY-MM-DD · Checked: YYYY-MM-DD
- Used for: what we took from it.
- Cited in: files.
```

## Engines

### xe-serve
xe-serve (SergiioB) — https://github.com/SergiioB/xe-serve
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: the engine itself (Apache-2.0), its build, and its per-model recipes.
- Cited in: `engines/xe-serve/engine.toml`, `engines/xe-serve/helpers/engine.py`, `README.md`.

### xe-serve-benchmarks
xe-serve docs/BENCHMARKS.md — https://github.com/SergiioB/xe-serve/blob/main/docs/BENCHMARKS.md
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: measurements per card; the Gemma-4 and Inkling-2 recipes (drafters, context).
- Cited in: `engines/xe-serve/helpers/engine.py`.

### xe-serve-cli
xe-serve docs/CLI-REFERENCE.md — https://github.com/SergiioB/xe-serve/blob/main/docs/CLI-REFERENCE.md
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: serve flags (`--max-seq`, `--max-concurrent`, `--dspark`, `--device`, `--kv-dtype`).
- Cited in: `engines/xe-serve/helpers/engine.py`.

### exllamav3
exllamav3 1.7.4 (turboderp, MIT) — https://github.com/turboderp-org/exllamav3 at `4a6d9e2255f475bad2dee41a3e07c7e6783f3733`
- Referenced: 2026-12-23 · Checked: 2026-12-23
- Used for: the EXL3 method (calibrated LDLQ, trellis search, scale refit), its constants, the file layout, and the
  calibration texts, which are downloaded and not part of this repository.
- Cited in: `engines/xe-serve/helpers/exl3.py`, `engines/xe-serve/helpers/engine.py`, `docs/EXL3-CONVERSION.md`.

### neo-1032
Intel compute-runtime issue 1032 — https://github.com/intel/compute-runtime/issues/1032
- Referenced: 2026-12-23 · Checked: 2026-12-23
- Used for: `ForceWddmHugeChunkSizeMB`, the workaround for refused address reservations under WSL2. Intel calls it a
  debug key that may change or go away.
- Cited in: `engines/xe-serve/helpers/engine.py`.

### llama-cpp
llama.cpp — https://github.com/ggml-org/llama.cpp
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: the fallback engine (MIT).
- Cited in: `engines/llama-cpp/engine.toml`, `engines/llama-cpp/helpers/engine.py`, `README.md`.

### llama-cpp-sycl
llama.cpp SYCL backend docs — https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: SYCL build flags and environment variables (`ONEAPI_DEVICE_SELECTOR`, `ZES_ENABLE_SYSMAN`).
- Cited in: `engines/llama-cpp/helpers/engine.py`, `wsl-settings.MD`.

### llama-cpp-build
llama.cpp build docs — https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md
- Referenced: 2026-12-13 · Checked: 2026-12-16
- Used for: build flags per backend.
- Cited in: `engines/llama-cpp/helpers/engine.py`.

### llama-cpp-34375
llama.cpp issue #34375, SYCL vs Vulkan prefill — https://github.com/ggml-org/llama.cpp/issues/34375
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: choosing SYCL over Vulkan on Intel.
- Cited in: `engines/llama-cpp/helpers/engine.py`.

### b70-qwen4
SYCL recipe for Battlemage, kairo-local/b70-qwen4 — https://github.com/kairo-local/b70-qwen4
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: `GGML_SYCL_MMID_SCHED`, sparse flash attention, the `-fa` pitfall, UBATCH sizing.
- Cited in: `engines/llama-cpp/helpers/engine.py`, `wsl-settings.MD`.

### mtp-multi-gpu
MTP results on two Arc B60s (jaredgibb gist) — https://gist.github.com/jaredgibb/a4dffd517297c05236a90db4c9a911b0
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: MTP draft depth 2 as the default.
- Cited in: `engines/llama-cpp/helpers/engine.py`.

### strata
Strata (Niko1221) — https://github.com/Niko1221/Strata
- Referenced: 2026-12-13 · Checked: 2026-12-16
- Used for: the engine module (Terminal installer, `strata install` / `launch` flags, engine packages per vendor).
- Cited in: `engines/strata/engine.toml`, `README.md`.

### strata-docs
Strata docs: install.sh, docs/MODELS.md, docs/CAPABILITIES.md, release v0.2.33 — https://github.com/Niko1221/Strata/tree/main/docs
- Referenced: 2026-12-16 · Checked: 2026-12-16
- Used for: model sizes and RAM needs (Flash-Next IQ2_XS: 35.5 GB experts in RAM + ~10 GB), which families run on which
  vendor (Qwen3.6 and Inkling: NVIDIA/AMD only), engine packages (cuda12/13, hip-rx6000/rx7900/rx9070/halo, sycl),
  `/metrics/prometheus` in llama-server's names, the mock engine used in tests. Also a sandbox install of v0.2.33:
  the HIP engines hang under WSL (no `/dev/kfd`).
- Cited in: `engines/strata/engine.toml`, `engines/strata/models/*.toml`, `engines/strata/helpers/engine.py`.

### llama-cpp-releases
llama.cpp release builds — https://github.com/ggml-org/llama.cpp/releases
- Referenced: 2026-12-16 · Checked: 2026-12-30
- Used for: the prebuilt Ubuntu archives (`llama-<tag>-bin-ubuntu-{cuda-12.8,cuda-13.5,rocm-10.0,vulkan,sycl-fp16}-x64.tar.gz`,
  `cudart-*` with the CUDA runtime) installed for NVIDIA, AMD (native Linux) and Vulkan. b13401 checked.
  Since then: `sycl-fp16` is `sycl` from b13833, there is no `rocm` archive after b13468 (llama.cpp PR 35140), so AMD is built from source, and GitHub's
  "latest" is a `vX.Y.Z` release without Linux archives.
- Cited in: `engines/llama-cpp/helpers/engine.py`.

### llama-cpp-34167
llama.cpp issue 34167: HIP for gfx1100 doesn't compile with ROCm 7.2.0 — https://github.com/ggml-org/llama.cpp/issues/34167
- Referenced: 2026-12-30 · Checked: 2026-12-30
- Used for: ROCm 7.2.1 as the oldest one the app installs. The same file failed here with Ubuntu 26.04's ROCm 7.1.
- Cited in: `engines/llama-cpp/helpers/deps.sh`, `docs/INSTALLING-ENGINES.md`.

### pci-ids
The PCI ID Repository (pci.ids) — https://pci-ids.ucw.cz/
- Referenced: 2026-12-16 · Checked: 2026-12-16
- Used for: NVIDIA and AMD device ids per card and per chip family.
- Cited in: `gpu-db/known-gpus.tsv`, `gpu-db/pci-families.tsv`, `gpu-db/cards/*.toml`.

## Models

### unsloth-qwen4
Unsloth Qwen4 guide — https://unsloth.ai/docs/models/qwen4
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: quant choice (UD-IQ4_XS for 24 GB) and keeping the engram table in RAM.
- Cited in: `engines/llama-cpp/helpers/engine.py`, `wsl-settings.MD`.

### unsloth-qwen4-gguf
Unsloth Qwen4-35B-A3B-GGUF — https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: the llama.cpp weights; engram README at
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/engram/README.md (same dates).
- Cited in: `engines/llama-cpp/models/qwen4-35b-a3b-ud-iq4_xs.toml`, `engines/llama-cpp/helpers/engine.py`.

### mistral5-nano-exl3
turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3, branch `sc_3.12bpw` — https://huggingface.co/turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3
- Referenced: 2026-12-22 · Checked: 2026-12-22
- Used for: the Mistral 5 Nano weights (published by Mistral as NemoChonk-Nano-95B-A7B-Preview, Mistral 5 Ecosystem
  Open-Weight License: free unless you sell access to the model or your company makes over 1 billion USD a year).
- Cited in: `engines/xe-serve/models/mistral-5-nano-exl3-3.12.toml`.

### xebit-qwen4
Qwen4-35B-A3B-XeBit4.3 — https://huggingface.co/SergiioB/Qwen4-35B-A3B-XeBit4.3
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: the xe-serve Qwen4 checkpoint (upstream pick for 10–24 GB cards).
- Cited in: `engines/xe-serve/models/qwen4-35b-a3b-xebit4.3*.toml`.

### qwen4-ple
Qwen4-35B-A3B-PLE n-gram table + MTP head — https://huggingface.co/SergiioB/Qwen4-35B-A3B-PLE
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: the PLE table and MTP drafter files.
- Cited in: `engines/xe-serve/models/qwen4-35b-a3b-xebit4.3*.toml`.

### gemma4-int4
gemma-4-26B-A4B-it INT4 G16 GPTQ — https://huggingface.co/SergiioB/gemma-4-26B-A4B-it-HF-INT4-G16-GPTQ
- Referenced: 2026-12-15 · Checked: 2026-12-16
- Used for: the Gemma-4 weights for xe-serve (Gemma license).
- Cited in: `engines/xe-serve/models/gemma-4-26b-a4b-int4.toml`.

### inkling2-mini
Inkling-2-Mini (Thinking Machines) — https://huggingface.co/thinkingmachines/Inkling-2-Mini
- Referenced: 2026-12-15 · Checked: 2026-12-16
- Used for: the official NVFP4/MXFP8 checkpoint and DSpark drafter (Apache-2.0); its
  `chat_template.jinja` defines the tool-call syntax and reasoning-effort map.
- Cited in: `engines/xe-serve/models/inkling-2-mini-nvfp4.toml`.

## Platform and drivers

### wsl-config
WSL configuration (`.wslconfig`) — https://learn.microsoft.com/windows/wsl/wsl-config
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: the WSL memory setting.
- Cited in: `wsl-settings.MD`.

### wsl-12634
WSL issue #12634, Level Zero over `/dev/dxg`, no Intel Vulkan driver — https://github.com/microsoft/WSL/issues/12634
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: using Level Zero/SYCL instead of Vulkan on WSL.
- Cited in: `wsl-settings.MD`.

### wsl-compact
WSL 2.9.8 release notes, manual VHDX compaction (`wsl --manage <distro> --compact`) — https://github.com/microsoft/WSL/releases/tag/2.9.8
- Referenced: 2026-12-22 · Checked: 2026-12-22
- Used for: giving unused space in WSL's disk file back to Windows.
- Cited in: `wsl-settings.MD`, `cli/localai_cli/diskspace.py`.

### wsl-sparse
WSL issue #13075, "Sparse VHD support is currently disabled due to potential data corruption" — https://github.com/microsoft/WSL/issues/13075
- Referenced: 2026-12-22 · Checked: 2026-12-22
- Used for: advising against sparse mode.
- Cited in: `wsl-settings.MD`.

### compute-runtime-1078
intel/compute-runtime issue #1078 — https://github.com/intel/compute-runtime/issues/1078
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: the `SYCL_CACHE_PERSISTENT=0` workaround.
- Cited in: `engines/llama-cpp/helpers/engine.py`, `wsl-settings.MD`.

### intel-llvm-21972
intel/llvm issue #21972 — https://github.com/intel/llvm/issues/21972
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: `SYCL_CACHE_PERSISTENT=1` crashes on Battlemage.
- Cited in: `engines/llama-cpp/helpers/engine.py`, `wsl-settings.MD`.

### rocm-install
ROCm installation on Linux — https://rocm.docs.amd.com/projects/install-on-linux/en/latest/
- Referenced: 2026-12-13 · Checked: 2026-12-30
- Used for: the AMD dependency instructions.
- Cited in: `engines/llama-cpp/helpers/deps.sh`.

### rocm-wsl-install
ROCm on WSL installation guide — https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/howto_wsl.html
- Referenced: 2026-12-26 · Checked: 2026-12-26
- Used for: the current AMD WSL installation instructions.
- Cited in: `engines/llama-cpp/helpers/deps.sh`.

### rocm-wsl
ROCm on WSL (Radeon) — https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html
- Referenced: 2026-12-16 · Checked: 2026-12-16
- Used for: AMD under WSL is RDNA3/RDNA4 only, with AMD's own ROCm for WSL; llama.cpp's HIP backend is built
  against it there.
- Cited in: `lib/deps.sh`, `engines/llama-cpp/engine.toml`.

### nvidia-wsl-cuda
CUDA on WSL user guide — https://docs.nvidia.com/cuda/wsl-user-guide/
- Referenced: 2026-12-16 · Checked: 2026-12-16
- Used for: the Windows driver provides CUDA inside WSL (`/usr/lib/wsl/lib`); never install a Linux driver there.
- Cited in: `lib/deps.sh`, `engines/llama-cpp/deps.toml`.

### wsl-networking
Accessing network applications with WSL — https://learn.microsoft.com/en-us/windows/wsl/networking
- Referenced: 2026-12-18 · Checked: 2026-12-18
- Used for: in the default NAT mode a server in WSL is reachable from Windows apps on `localhost`
  (localhost forwarding), and LAN access needs a Windows port proxy (`netsh interface portproxy`)
  plus a firewall rule. Microsoft's example forwards to the WSL VM's address, which requires the
  server to listen on 0.0.0.0 in WSL; we forward to Windows' 127.0.0.1 instead, so the provider and
  its LAN gateway keep listening on 127.0.0.1 ([ref: m-lan-gateway]).
- Cited in: `cli/localai_cli/lanwin.py`, `cli/README.md`.

### netsh-portproxy
Netsh interface portproxy commands — https://learn.microsoft.com/en-us/windows-server/networking/technologies/netsh/netsh-interface-portproxy
- Referenced: 2026-12-18 · Checked: 2026-12-18
- Used for: `add v4tov4 listenaddress listenport connectaddress connectport`, `delete v4tov4`,
  `show v4tov4` (needs an administrator to add or delete).
- Cited in: `cli/localai_cli/lanwin.py`.

## Client APIs

### ollama-api
Ollama API — https://docs.ollama.com/api
- Referenced: 2026-12-14 · Checked: 2026-12-16
- Used for: the `/api/*` dialect of the provider.
- Cited in: `cli/localai_cli/api_ollama.py`.

### lmstudio-rest
LM Studio REST API — https://lmstudio.ai/docs/developer/rest
- Referenced: 2026-12-15 · Checked: 2026-12-16
- Used for: the `/api/v0` and `/api/v1` dialects of the provider.
- Cited in: `cli/localai_cli/api_lmstudio.py`.

## Tooling

### gitleaks
gitleaks — https://github.com/gitleaks/gitleaks
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: secret scanning in the pre-commit hook and CI.
- Cited in: `.pre-commit-config.yaml`, `.github/workflows/gitleaks.yml`, `README.md`.

### pre-commit
pre-commit — https://pre-commit.com
- Referenced: 2026-12-12 · Checked: 2026-12-16
- Used for: running the hooks.
- Cited in: `.pre-commit-config.yaml`, `README.md`.

## Benchmark prompts

### pelican-bicycle
Simon Willison, "Pelicans on a bicycle" — https://github.com/simonw/pelican-bicycle
(introduced at https://simonwillison.net/2024/Oct/25/pelicans-on-a-bicycle/)
- Referenced: 2026-12-16 · Checked: 2026-12-16
- Used for: the exact prompt "Generate an SVG of a pelican riding a bicycle", and judging drawings A/B.
- Cited in: `cli/localai_cli/bench/prompts.toml`.

### kcores-heptagon
KCORES LLM Arena, ball bouncing inside a spinning heptagon — https://github.com/KCORES/kcores-llm-arena/tree/main/benchmark-ball-bouncing-inside-spinning-heptagon
- Referenced: 2026-12-16 · Checked: 2026-12-16
- Used for: the 20-ball heptagon prompt, adapted from Python/tkinter to one HTML canvas file so it renders in the page.
- Cited in: `cli/localai_cli/bench/prompts.toml`.

### test-of-time
Fatemi et al., "Test of Time: A Benchmark for Evaluating LLMs on Temporal Reasoning" (arXiv:2406.09170) — https://arxiv.org/abs/2406.09170
- Referenced: 2026-12-16 · Checked: 2026-12-16
- Used for: splitting time questions into semantics and arithmetic; our time prompts test arithmetic across time zones and DST changes.
- Cited in: `cli/localai_cli/bench/prompts.toml`.

### proof-or-bluff
Petrov et al., "Proof or Bluff? Evaluating LLMs on 2025 USA Math Olympiad" (arXiv:2503.21934) — https://arxiv.org/abs/2503.21934
- Referenced: 2026-12-16 · Checked: 2026-12-16
- Used for: proofs need human judging (final answers can be right with a wrong proof), so proofs are judged by the user.
- Cited in: `cli/README.md` (Benchmarks).

## Our measurements

Measured on the owner's machine: Intel Arc Pro B60 24 GB (`8086:e211`), WSL2
Ubuntu. Cite these as `[ref: m-<id>]`. Re-measure after engine upgrades.

### m-inkling2-context
Inkling-2-Mini context ceiling, xe-serve 0.15.0 (commit 97d89f0) — 2026-12-16
- 128K (131072) is refused at load: it needs 0.01 GiB more than the 23.33 GiB card minus xe-serve's 1 GiB reserve, even without DSpark.
- 124K (126976) without DSpark: 21.72 GiB. A 118,303-token prompt took 872 s to read (~136 tok/s), then decoded at 17.2 tok/s.
- 108K (110592) with DSpark 5: 22.30 GiB. DSpark: ~70 vs ~43 tok/s on short replies; ~40 vs ~38 tok/s on long ones.
- `--kv-quant` and `--prefill-chunk` above 128 are rejected for this model.
- Used by: preset `xe-inkling2-long`.

### m-inkling2-behaviour
Inkling-2-Mini behaviour, xe-serve 0.14.1 — 2026-12-15
- Reasons on every request; effort and thinking switches have no effect.
- `response_format` JSON modes return whitespace and `{}` (hence `features_off`).
- xe-serve has no tool calling for this family. With the provider's prompt-based tool calling, 20 of 20 single-tool requests produced a correct call.
- Used by: `engines/xe-serve/models/inkling-2-mini-nvfp4.toml`, `cli/localai_cli/toolemu.py`.

### m-gemma4
Gemma-4-26B-A4B INT4, xe-serve 0.14.1 — 2026-12-15
- 256K context in 18.87 GiB; ~75 tok/s decode; prefill ~960 tok/s at 10K tokens and ~460 tok/s at 43K.
- Fails a 1.38 GiB allocation under the WSL 1 GiB default; fixed with `MAX_ALLOC_MB=2048`.
- `response_format` JSON modes emit whitespace until `max_tokens` (hence `features_off`).
- Used by: preset `xe-gemma4`, `engines/xe-serve/models/gemma-4-26b-a4b-int4.toml`.

### m-bench-first-run
Benchmark page, first live run, xe-serve 0.15.0 — 2026-12-16
- Qwen4-35B-A3B (`xe-agents`) and Gemma-4-26B-A4B (`xe-gemma4`): 5/5 math and time answers correct each (default thinking).
- Short prompts: ~170 tok/s decode on Qwen4 (MTP) and ~85 on Gemma-4. 13K-token prompt: prefill ~4,450 tok/s (Qwen4) and ~1,640 tok/s (Gemma-4).
- Gemma-4 at 256K with the GPU's other users: 87–88 % of the 24 GB in use (Windows counters); xe-single (Qwen4, 1 slot, 128K) ~83 %.

### m-fit-calibration
VRAM before context and KV cache per token, Intel Arc Pro B60 (WSL2) — 2026-12-16
- xe-serve 0.15, one sequence: Qwen4-35B-A3B XeBit4.3 weights 16.26 GiB + 0.61 arena + ~1.0 vision; KV 20 KiB/token (bf16, 10 full-attention layers).
- Gemma-4-26B-A4B INT4-G16: 14.50 GiB at 32K, 18.87 at 256K → 20 KiB/token, 13.88 GiB before context.
- Inkling-2-Mini: 19.85 GiB at 64K, 21.72 at 124K → 32 KiB/token, 17.85 GiB before context.
- llama.cpp (KV q8_0, MTP off) Qwen4 UD-IQ4_XS: 20.53 GiB at 16K, 20.81 at 64K, 20.99 at 96K (Windows GPU counters, 2.13 GiB in use by other apps at idle) → ~6 KiB/token. With `CPU_MOE=5` at 32K: 18.89 GiB instead of 20.82 (1.93 GiB of experts in host RAM).
- Used for: `[fit]` in the model manifests and the 88 % VRAM plan in `cli/localai_cli/recommend.py`.

### gguf-spec
GGUF file format — https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- Referenced: 2026-12-17 · Checked: 2026-12-17
- Used for: reading a GGUF header (magic, version, metadata key/value types) straight from Hugging Face, and the
  metadata keys behind the KV-cache estimate (`<arch>.block_count`, `attention.head_count_kv`, `key_length`,
  `sliding_window(_pattern)`, `shared_kv_layers`, `full_attention_interval`, `nextn_predict_layers`, `expert_count`).
- Cited in: cli/localai_cli/modelinfo.py, engines/README.md.

### hf-hub-api
Hugging Face Hub API — https://huggingface.co/docs/hub/api
- Referenced: 2026-12-17 · Checked: 2026-12-17
- Used for: model search (`/api/models?search=&filter=gguf&sort=downloads`), repo trees per revision
  (`/api/models/<repo>/tree/<rev>?recursive=1`), card data (licence, base model) and file downloads
  (`/<repo>/resolve/<rev>/<path>`).
- Cited in: cli/localai_cli/hf.py, cli/localai_cli/models.py.

### xe-serve-quant-tiers
xe-serve QUANTIZATION-TIERS.md and `xe-serve launcher` (v0.15.0) — https://github.com/SergiioB/xe-serve/blob/main/docs/QUANTIZATION-TIERS.md
- Referenced: 2026-12-17 · Checked: 2026-12-17
- Used for: the PLE n-gram table ladder (4-bit `ngram_lm4_row128.bin` 9.54 GiB next to the INT8 19.37 GiB one), which
  families batch requests and take `--kv-quant`, and the launcher's recipe catalog (`GET /api/state`) that
  `engines/xe-serve/helpers/catalog.py` converts.
- Cited in: engines/xe-serve/helpers/catalog.py, engines/xe-serve/catalog.json.

### hf-quant-sizes
Hugging Face model trees (file sizes) — https://huggingface.co/api/models/<repo>/tree/main
- Referenced: 2026-12-16 · Checked: 2026-12-16
- Repos: unsloth/Qwen4-35B-A3B-GGUF, SergiioB/Qwen4-35B-A3B-XeBit{3,3.6m,4,4.3,4.9,6.1,8.6}, SergiioB/Qwen4-35B-A3B-PLE,
  unsloth/gemma-4-26B-A4B-it-GGUF (+ config.json for the KV estimate), ggml-org/gpt-oss-20b-GGUF.
- Used for: `file_gib` of the quantizations listed in `[[fit.quant]]` and of the llama.cpp manifests for NVIDIA/AMD cards.

### m-llama-cpp-context
Qwen4-35B-A3B UD-IQ4_XS, llama.cpp b13209 (SYCL) — 2026-12-16
- 256K and 128K context (one slot, MTP 2, q8_0 KV) run out of VRAM while allocating compute buffers. 64K works (preset `llama-agent`).

### m-xe-capabilities
xe-serve 0.17.1 capabilities per model, Arc Pro B60 24 GB, WSL2 — 2026-12-19
- `GET /v1/capabilities` plus real requests (image, tool call, json_object/json_schema, reasoning on/off):
  | model | family | vision | native tools | reasoning | JSON |
  |---|---|---|---|---|---|
  | Qwen4-35B-A3B XeBit4.3 | qwen4_moe | yes ("Blue") | yes | default high | json_object ok |
  | Muse Glimmer 1.5 30B INT4 | muse_glimmer | yes ("Blue") | yes | default xhigh | json_object ok |
  | Gemma-4-26B-A4B INT4 | gemma4 | no (400 text only) | yes | off by default; off/high | json_object + json_schema ok |
  | Gemma-4 12B EXL3 | gemma4 | no (400 text only) | yes | off by default | device lost (Level Zero 0x70000001) on the 2nd request |
  | Inkling-2-Mini NVFP4 | inkling2_loop | no (400 text only) | no (400) | always (even effort off) | json_schema: whitespace loop |
- Source (src/main.cpp, src/tokenizer.cpp): vision encoders exist only for Qwen4 MoE and Muse Glimmer;
  native tools need the family list in `Tokenizer::supports_tool_calling` (Llama-3.1 is not in it).
- Inkling-2 VRAM: DSpark 64K needs 22.34 GiB, long 96K 22.38 GiB (+1 GiB reserve > 23.33): no start.
  DSpark 48K starts at 21.21 GiB, long 80K at 22.21 GiB.

### m-oneapi-apt-upgrade
oneAPI apt upgrades and the llama.cpp SYCL build, Arc Pro B60, WSL2 — 2026-12-21
- `apt upgrade` with the compiler installed as `intel-oneapi-compiler-dpcpp-cpp-2026.2`: oneDNN pulled in the
  2026.3 compiler *runtime*, `compiler/latest` moved to it, and icx/icpx were no longer on the PATH.
- The unversioned `intel-oneapi-compiler-dpcpp-cpp`, `-mkl-devel` and `-dnnl-devel` depend on the current
  release, so apt moves them together (simulated on that system: 30 new packages, none removed).
- llama.cpp b13594 built with 2026.3.0 (packages unpacked into a sandbox, starting from a 2026.2 build
  tree): 4 min. Gemma-4 E4B 97 tok/s, Qwen4 42, Qwen3.8-27B 26; all six `tune trial` tests pass.
- A binary built with 2026.2.1 also runs on the 2026.3 runtime and MKL alone (Gemma-4 E4B, 6/6 tests):
  both ship `libsycl.so.9`.
- Used in: `lib/deps.sh`, `lib/common.sh`, `engines/llama-cpp/helpers/engine.py`.

### m-wsl-compact
WSL disk file before and after compacting, WSL 3.0.5, Ubuntu, NVMe — 2026-12-22
- After deleting about 400 GiB of models: file 567 GiB, 157 GiB used in Linux. `wsl --manage Ubuntu --compact`
  took 2 min 56 s without administrator rights and left a 160 GiB file; the drive's free space went from 69 to 481 GiB.

### m-memory-speed
`bench memory` on an Arc Pro B60, Core Ultra 7 270K Plus with 4 x DDR5-6400, PCIe 4 NVMe SSD, WSL2 — 2026-12-22
- Three runs: VRAM 437-441 GB/s (456 listed), RAM 90-92 GB/s (102 in theory), disk 4.3-4.4 GB/s. A run takes 6 s.
- Check of the limit: Muse Glimmer 1.5 30B UD-Q4_K_XL (dense, 15.69 GB) on llama.cpp b13594, 16K context, no drafting:
  22.8 tok/s against a limit of 28. MoE presets on this card reach 18-43 % of theirs, with drafting.

### m-windows-b60
The app on Windows itself, without WSL2: Arc Pro B60, Core Ultra 7 270K Plus, Windows 11, driver 32.0.101.8976 — 2026-12-31
- Load test on test ports, 21 minutes: xe-serve v0.20.1 with Qwen4 XeBit4.3 (128K, 4 slots) and llama.cpp b13852 (SYCL) with SmolLM2
  135M in turn. 1,305 requests from 6 clients (chats, streams, clients that leave, broken requests), 51 loads, the engine killed twice while it
  wrote. Every request got the answer or the error it should; nothing was left running. The app went from 39 to 41 MiB of RAM.
- The same with the test suite's scripted engine, 60 loads and two killed engines: 3,900 requests on Windows, 6,200 under WSL2, no failure.
- Official benchmark, one run, 2026-12-30: Qwen4 on xe-serve v0.20.1 111.7 tok/s, 6/6 tests. The WSL2 run used v0.19.0, so they don't compare.
- llama.cpp with Muse Glimmer 1.5 30B UD-Q4_K_XL, 16K context, 2026-12-30: 25 tok/s with SYCL, 22 with Vulkan.
- llama.cpp's first start after an install: 15 s until the cards were listed and 36 s for the first prompt, because the driver compiles the
  GPU code. Later 7 s and less than 1 s.
- `xe-serve launcher` (v0.20.1) ends with 0xC0000409 after its first connection. Its source closes sockets with the C library's `close()`
  there, and asking for the model list opens one before it answers.
- Again with the final code, 5 minutes, 5 clients, Qwen4 on xe-serve v0.20.1: 934 requests, no failure.
- Background service: first answer 1.4 s after its start, back 16 s after its provider was killed (the pause is 10 s since), nothing left after
  its removal. Its sign-in command was run by hand; Windows itself wasn't restarted.
- `bench memory` read 736 GB/s of VRAM (456 listed) while its test data was one repeated value, which the Windows driver seems to keep
  compressed. With noise: 410-412 GB/s, and under WSL2 441 as before.

### m-strata-b60-windows
Strata 0.2.47 on Windows itself: Arc Pro B60, the PC and driver of m-windows-b60 — 2026-12-31
- Qwen4-35B-A3B Compact, 128K, one request at a time, `--mtp on`, single answers: writing 95-97 tok/s (code) and 82-91 (a story), reading 19,653
  tokens in 5.9 s. The WSL2 numbers are of 0.2.44 and the official benchmark, so they don't compare.
- First start 177 s, later 20 s. Tool calls work. 5 minutes, 5 clients (chats, streams, clients that leave, broken requests): 482 requests, no
  failure. It stops in 3-5 s. With the app killed, all of it was gone within 3 s; with the engine killed, the next request had its answer after 14 s.

### m-strata-intel-path
Strata 0.2.48 and 0.2.49 can't load a newly prepared Qwen4 on Intel cards: Arc Pro B60, driver 32.0.101.8976 — 2026-12-31 and 2027-01-01
- "cannot open .strata experts file ../../Qwen4-35B-A3B-Compact.strata". Seen with 0.2.48 on Windows, and with 0.2.49 on Windows and WSL2, each with
  a model prepared by that release. 0.2.47 works on Windows.
- From 0.2.48 on, the prepared model names that file relative to its own folder (its issue 12438). In the source of both releases the engine for
  other cards (`engine/src/core/expert_source.cpp`) looks from that folder, and the one for Intel (`engine/sycl/src/core/expert_source.cpp`) doesn't.
- Not tested: 0.2.48 on WSL2, native Linux, a model prepared by an older release, other makes of card.

### m-wsl-evict
A loaded model is damaged when Windows moves it out of VRAM: Arc Pro B60, WSL2, xe-serve 0.19.0 — 2026-12-22
- Test: a loaded model, then a separate Blender 5.3 render (EEVEE, 24 textures of 4096²) on the same card. Windows
  already used 3.7 GiB, 2.6 of it an open Blender.
- Mistral 5 Nano, 2.5 GiB reserved: right answers before, none after. Dedicated VRAM fell from 20.8 to 17.3 GiB. Every
  request then generated tokens without text, and JSON requests failed with "no valid token can continue the structured
  response", until a restart. Qwen4 (`xe-single`), without large mapped blocks: 200 tokens without an answer.
- Self-test (count to 20, two capitals and a word, copy a sentence): healthy Qwen4 and Nano all right, damaged ones all
  wrong, 3 loads. A 4th question, 17*24+132, was wrong on the healthy Nano without reasoning, so it isn't used. Shared GPU
  memory grew by 1.2 GiB and VRAM in use fell by 0.4 to 4.5 GiB. After a load the test takes 0.8 s (Qwen4), 3 s (Nano).
- Cost of the Live output view: 112.2 tok/s with and without it (Qwen4, 3 runs each), 6 % instead of 3 % of a CPU core.
- Nano with 7 GiB reserved: right answers after two renders. Speed with 2.5 / 5 / 7 GiB: 48.1 / 45.8 / 43.2 tok/s.

### m-xe-b60-nano
Mistral 5 Nano 95B-A7B EXL3 3.12 bpw on xe-serve 0.19.0 (with the WSL2 patch), one Arc Pro B60, WSL2 — 2026-12-22
- VRAM left free decides the speed. Windows and other programs used 1.7 GiB of the card, which xe-serve doesn't count.
  With 1 GiB reserved: 64 tok/s at first, then 6-11 tok/s after a 2.9K-token prompt, whose reading took 2-103 s; an
  11.4K prompt passed 240 s. With 2 GiB: 54-67 tok/s, 1.8 s and 5.2 s. With 3 GiB: 52-61 tok/s.
- Drafting (MTP), 512 tokens, 4 runs each, twice: depth 1 56.4 and 59.9 tok/s, depth 2 56.0 and 56.5; one trial without: 52.1.
- 128K and 256K windows are equally fast. Recall: 109K tokens in 71 s, 215K tokens in 192 s, both correct.
- Several chats don't add up: 40-47 tok/s in total with 1, 48 with 2, 43-45 with 4; a 17K-token prompt stalls the others
  for about 4 s at a time.
- The shipped presets (depth 1, 2.5 GiB free): 53 tok/s, prompts at 1,880-1,920 tok/s, 19.7 GiB VRAM; recall, tool calls,
  JSON, maths and images passed.
- Small quality check against Qwen4 (`xe-single`), 14 graded maths/date prompts of the benchmark page and 6 coding tasks run
  against tests, 2 rounds, default sampling: Nano 40/40 in 979 s (42.7K tokens), Qwen4 38/40 in 371 s (57.3K tokens). Too
  few and too easy to rank them.
- Without the WSL2 patch it doesn't load: "Single GPU allocation 7.65 GiB exceeds device maxMemAllocSize (3.50 GiB)".
- xe-serve 0.20.1 with both WSL2 patches, official benchmark, one run each, 2026-12-29 (0.19.0 in brackets): this model 38.7 tok/s
  (42.2), prefill 1,850 (1,718), 6/6 tests; Qwen4 XeBit4.3 105.7 (105.9), prefill 5,996 (5,866), 6/6; Gemma-4 26B 66.9 (70.8), prefill
  2,232 (2,343), 5/5. The patches apply to 0.17.1, 0.18.0, 0.19.0, 0.20.0 and 0.20.1.

### m-xe-b60-deepseek
DeepSeek-V4.1-Flash 1214 EXL3 2.5 bpw + FP8 Engram table, xe-serve 0.18.0 with patches/wsl-large-memory.patch, Arc Pro B60 24 GB, 64 GB RAM (52 GB for WSL2), PCIe NVMe — 2026-12-22
- Method: streamed chats at temperature 0 on a test port, 200-500 generated tokens; engine cache statistics.
- Speed with 36 GiB of experts in RAM: 3.4-8.7 tok/s (32K window, DSpark 5; one run reached 9.4); DSpark off 2.5-5.0. Time to
  first token with `--yoco-prefill-keep auto`: 4,150 tokens 27.7 s, 12,619 32.2 s, 29,880 40.5 s (off: 31.1, 39.6, 55.9 s).
- Limit: the SSD. 56-66% of the decode time was spent reading experts, at 3.5-4 GB/s (the disk gives 4.1-4.6 in WSL).
  `XE_DSV41_CPU_COLD=4` changed nothing. `--moe-cache-bias 0.25` gave 5.5-11.5 tok/s but changes the output
  (quality not measured), so no preset uses it.
- Tool calls: 6 of 6 (single, streamed, parallel, tool result, none needed, shell quoting).
- WSL2: a single device allocation of 4 GiB or more fails with 0x70000003 (1 GiB physical blocks mapped into one
  range work); importing more than about 16 MiB of host memory fails with 0x70000002, and without the patch the
  engine hung on the first request in 2 of 2 runs.
- xe-serve 0.19.0 has the same limits; the patch merges and the preset answers (4.7-5.7 tok/s on two short prompts, 33 GiB
  of experts) — 2026-12-22.

### m-xe-b60-presets
Qwen4-35B-A3B XeBit4.3 and Muse Glimmer 1.5 30B INT4 presets, xe-serve 0.17.1, Arc Pro B60 24 GB, WSL2 — 2026-12-19
- Method: `ik-local-ai-cli tune trial` on test ports (speed = 4K-token prompt, 256-512 generated tokens,
  2-4 runs median, engine timings; needle = code recall from a filled prompt; tools/json/math/vision);
  concurrency with `bench_concurrency.py` (N chats at once, 400 tokens each; a 63K-token prompt arriving
  while another chat decodes).
- Qwen4 MTP depth (single stream): 2 = 109-118 tok/s, 3 = 99-108, 4 = 100. With 4 slots (128K, INT8 KV):
  1/4/6 chats 111/171/169 tok/s total at depth 2 vs 101/155/153 at depth 3. 8 slots (64K): 4/8/10 chats
  174/219/215 vs 146/208/207.
- Qwen4 KV: one paged pool sized to the free VRAM (4.6 GiB with vision); MAX_SEQ only caps a request.
  bf16 vs INT8: same speed (4 slots: 158 vs 155 tok/s total). INT4 pool capacity with vision: 696,320
  tokens (a 1,002,925-token prompt is refused); MAX_SEQ 655360 + INT4: 588,556-token needle recalled,
  204 s (~2,880 tok/s), decode 104 tok/s, 22.0 GiB.
- Qwen4 4 slots: a 5th/6th chat waits ~9 s; during a 63K-token prefill (24.7 s) the decoding chat's
  token gaps go from ~15 ms median to ~20 ms (max ~130 ms) with PREFILL_SLICE 2.
- Muse Glimmer: `--max-concurrent > 1` refused ("batch 1"). DFlash-2 depth (128K, bf16 KV): 4 = 59.2,
  5 = 60.2, 7 = 66.0-68.2, 11 = 58.5-62.9, 15 = 53.8-58.0 tok/s; prefill ~1,700 tok/s at 4K. INT4 KV
  costs ~11% decode (51.9 vs 58.5 at depth 11). KV: 128K 1.89 GiB bf16 / 0.78 int4; 256K 3.52 bf16;
  512K 2.30 int4; 1M 4.33 int4 (loads, 22.6 GiB).
- Muse fills: 256K bf16: 209,208-token needle recalled in 278 s; 512K INT4: 416,232 tokens in 1,469 s;
  1M INT4: lost the device (Level Zero 0x70000001 in sync) after 2,230 s of prefill.
- With xhigh default reasoning Muse spent the whole 2,048-token budget thinking on a recall question
  (empty answer), so the tuning needle test now asks with `reasoning_effort: none`.
- `--thinking-token-budget 8192` makes xe-serve decode Muse serially: 24.3 tok/s vs 74.0 without it
  (`--default-max-tokens 16384` alone: 69.4). On Qwen4 it costs nothing (105.9 vs 104.9). Decode between
  runs of the same Muse preset varies ±10% (content-dependent drafting), e.g. 54-67 tok/s at 256K.
- Final validation (curated values, all six tests each): xe-agents 104 tok/s, xe-agents-64k 103,
  xe-single 104-111, xe-long 108, muse-single 61, muse-long 54-67, muse-max 65. Concurrency: xe-agents
  4/5 chats 172/157 tok/s total (5th waits ~8 s); xe-agents-64k 8/9 chats 222/219 (9th waits ~11 s).
- muse-long (256K bf16) aborted once in ~10 starts in Intel's compute runtime ("Abort was called at 85
  line in file: ./shared/source/command_stream/linear_stream.h", exit -6) during the first requests; the
  next start of the same preset worked.

### m-xe-lora
Qwen4-35B-A3B XeBit4.3 with a converted LoRA, xe-serve 0.19.0, Arc Pro B60 24 GB, WSL2 — 2026-12-23
- LoRA: `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`, `Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf` (rank 2). Converted by
  `engines/xe-serve/helpers/lora.py` to 52 edits: 26 of the MoE output, 26 of attention outputs. Largest relative
  deviation from the published edit 3.2e-4 (all 256 experts of a layer checked for the directions, two of them and
  the shared one against `Qwen/Qwen4-35B-A3B`).
- Strength 0 gave the same replies as no LoRA on five prompts at temperature 0; strength 1 gave others.
- One run each, 800 tokens, MTP depth 2, INT8 KV: 104.8 tok/s without the LoRA, 97.7 with it, 112.2 with it at
  strength 0. Runs of one preset vary by several percent, so this only shows that the cost is small.
- Tool call and a 12,194-token prompt worked. Not measured: how the edit behaves compared with the GGUF files.
- The saved 128K profile of the same model, three 800-token stories: 91-96 tok/s; a word was found in a 33,633-token prompt.
- `turboderp/Qwen4-35B-A3B-abliterated-exl3-3.65bpw`: with MTP from the checkpoint (depth 1 or 2, full or short draft
  vocabulary) the engine stops at the first request ("Abort was called at 534 line in file:
  ./shared/source/memory_manager/memory_manager.cpp"). Without MTP: works, 81-82 tok/s. With the drafter
  `SergiioB/Qwen4-35B-A3B-PLE/qwen4_mtp_1207_xebit4.safetensors`: works, 103-107 tok/s at depth 2, 97-102 at
  depth 3, the same replies on four short prompts (128K, INT8 KV, 800-token stories).
- `turboderp/gemma-4-12B-it-exl3` (4.00bpw_mul1) loaded and answered once, then every request failed with
  `Level Zero error 0x70000001 in sync`.
- Again on 2026-12-28 with `ForceWddmHugeChunkSizeMB=4096` [ref: neo-1032], 16K context: Gemma-4 12B EXL3 answered six
  prompts in a row (up to 300 tokens). Qwen4 EXL3 with MTP from the checkpoint still aborted at the first request.

### m-lan-gateway
Provider API keys and LAN gateway, WSL2 NAT mode on Windows 11 — 2026-12-18
- Gateway on WSL 127.0.0.1:28749 (test port): without a key 401, with `Authorization: Bearer` 200,
  revoked key 401; reached from Windows through localhost forwarding (`curl.exe
  http://127.0.0.1:28749/v1/models`: 200 with the key, 401 without). With LAN access off the port
  is closed (connection refused).
- Provider with the local key rule on: no key 401, Bearer 200, `x-api-key` 200, wrong key 401,
  Ollama `/api/tags` with a key 200, CORS preflight 204 without a key.
- The Windows step (administrator setup: port proxy 0.0.0.0:<lan> → 127.0.0.1:<lan+1> plus the
  firewall rule) was set up from the UI and tested by the owner on the LAN: works.

### bubblewrap
bubblewrap, unprivileged sandboxing (bwrap 0.11.1 used here) — https://github.com/containers/bubblewrap — accessed 2026-12-21
- `--ro-bind`, `--tmpfs`, `--unshare-pid`, `--die-with-parent`, `--new-session` build the build sandbox.

### systemd-run
systemd-run and MemoryMax/MemorySwapMax — https://www.freedesktop.org/software/systemd/man/latest/systemd-run.html — accessed 2026-12-21
- `--user --scope` runs the command itself inside a transient cgroup; past MemoryMax the kernel kills it.

### m-muse-noise
Muse Glimmer 1.5 on xe-serve 0.17.1, 256K preset, Arc Pro B60 — 2026-12-19
- After 8 minutes of normal use every reply was noise until the engine was restarted 2 hours later: 4,864 of
  16,354 characters were U+FFFD (30 %). `/health` stayed ok, nothing was logged, and a fresh 152-token
  request returned only U+FFFD. Cause unknown. The reply checks look for this pattern.

### osv
OSV vulnerability database and API — https://google.github.io/osv.dev/api/ — accessed 2026-12-21
- `POST /v1/querybatch` with package names and versions; used by `tools/deps.py`.

### python-eol
Python release and support dates — https://endoflife.date/python — accessed 2026-12-21
- 3.14 gets security fixes until 2030-10-31; 3.15 until 2031-10-31.

### vllm-docs
vLLM installation guides and releases, v0.36.0 — https://docs.vllm.ai/en/v0.36.0/getting_started/installation/ — accessed 2026-12-27
- One wheel index per make: PyPI with `--torch-backend=auto` (NVIDIA), `wheels.vllm.ai/<version>/xpu` plus PyTorch's XPU
  index (Intel), `wheels.vllm.ai/rocm/<version>/<variant>` (AMD). The Intel and AMD wheels need Python 3.14.
- Cited in: `engines/vllm/helpers/engine.py`.

### m-strata-b60-wsl
Qwen4-35B-A3B Compact on Strata 0.2.44 (engine q4_lite 0.1.94, SYCL), one Arc Pro B60, WSL2 — 2026-12-27
- Strata finds Intel cards only through `/sys/class/drm`, which has no entry for them under WSL2. With a described card
  shown there (bubblewrap) and `ZE_ENABLE_ALT_DRIVERS=libze_intel_gpu.so.1`, it installs and runs.
- `tune trial`, 3.8K-token prompt: 63.5 tok/s, 73.2 with the draft layer (`--mtp on`, off by default here). Prompts at
  1,070-1,140 tok/s. Through the API with the draft layer: code 101-104 tok/s, prose 80.
- 17.3 GiB VRAM at 128K, 17.6 at 256K. RAM: 1.9 GiB in the engine, about 3 GiB in all, plus 12 GiB of file cache.
- Recall right at 96K and 215K tokens. Tool call, JSON schema, arithmetic and an image right.
- Three requests at once were served one after another: 69 tok/s in total.

### igcl-card-energy
Intel graphics control library, issue 138: "vramEnergyCounter and totalCardEnergyCounter are broken on Arc B580 and always
return 0" — https://github.com/intel/drivers.gpu.control-library/issues/138 (open, read 2026-12-29)
- The structures and functions: `include/igcl_api.h` in the same repository.

### m-power-b60-wsl
Reading power from inside WSL2, Arc Pro B60 and Core Ultra 7 270K Plus, Windows driver 32.0.101.8976 — 2026-12-29
- Processor: the `Energy` counter of Windows' *Energy Meter* (`RAPL_Package0_PKG`). Over 8.5 s our meter gave 35.9 W, Windows' own
  `Power` counter 35.2 W. No administrator rights are needed.
- Graphics card: `ctlPowerTelemetryGet` of ControlLib.dll. `gpuEnergyCounter` works; the counters for the memory and the whole card
  return 0, as in [ref: igcl-card-energy], and there are no power domains.
- So it is the chip only. PyTorch, 8 s each: arithmetic 67 W, reading 4 GiB of its memory over and over 49 W, at rest 19-20 W. The memory's own
  power doesn't show up.

### m-wsl-vram-limit
How much of an Arc Pro B60 (24 GB) a program in WSL2 can use, PyTorch 2.15 (XPU), Windows driver 32.0.101.8976 — 2026-12-28
- Method: a program fills the card in steps and times a read of each block (on the card 380-393 GiB/s, in RAM 24). Windows'
  counters are read at the same time. Three runs, blocks of 0.5 GiB.
- The first block landed in RAM when the whole card had 22.3 GiB in use. Windows programs held 2.0 GiB: 20.0 GiB fit, 20.5 did not
  (two runs). With a Direct3D program holding 3 GiB more: 17.0 fit, 17.5 did not, as predicted from the first run.
- Windows itself reports 23.81 GiB for the card and a budget of 23.06 for one program. The sum over processes doesn't help: 4.6 GiB
  for `dwm` alone while the card had 2.0 in use.
- Block size, with 15 GiB held: 4 GiB in blocks of 0.25 GiB all on the card; in blocks of 1 GiB a quarter in RAM; of 2 GiB half; one
  block of 3 GiB completely in RAM; one of 2.5 GiB on the card.
- vLLM 0.36.0 with Gemma-4 26B W4A16 makes one block for all context. At 76 % of the card (3.34 GiB of context) and at 80 % (4.28) it went
  to RAM, with 17.8-18.1 GiB in use on the card. Skipping vLLM's own memory test (`--kv-cache-memory-bytes`) changed nothing.
- With `wsl-cache-pieces` (5 blocks, the largest 0.85 GiB) at 80 %: nothing in RAM, 125,140 tokens of context, a 44.8K-token prompt
  read in 14.1 s, then 57.4 tok/s. Before: 78 s and 7.8 tok/s at 76 %.
- vLLM uses about 1.5 GiB more than its share (`--gpu-memory-utilization`): 20.2 GiB at 80 % of the 23.33 it sees.
- The shipped profile, sized by the app with 0.5 GiB kept free: 78 %, 114,777 tokens, 57-59 tok/s after prompts of 35-45K tokens,
  72 after a short one; a code hidden in the prompt was found.
- Not tested: a card without displays, other cards, NVIDIA and AMD.

### m-strata-b60-crash
Strata 0.2.44 (engine q4_lite 0.1.94) losing the card, Qwen4-35B-A3B Compact, one Arc Pro B60, WSL2, Intel driver 26.05 — 2026-12-29
- Error: `UR_RESULT_ERROR_DEVICE_LOST`, then `prefill: no error`, while reading a new prompt. Test: different 3K-token prompts with
  16-token replies, up to 25 per start, each row on fresh starts.

  | Setting | Starts that crashed | Prompts before it |
  |---|---|---|
  | None | 5 of 5 | 7, 17, 0, 2, 0 |
  | `NEOReadDebugKeys=1 RebuildPrecompiledKernels=1` | 0 of 5 | – |
  | `STRATA_Q4S_XMX=0` (about 5 times slower) | 0 of 5 | – |

- With the first fix also 40 such prompts in one start, 12 replies of 1,024 tokens, and 8 prompts of 30K tokens. Same speed. With an empty
  compiler cache the first 12 prompts took 39 s instead of 13.
- Strata's package holds GPU code compiled ahead of time (`BUILD.json`: "AOT bmg-g31,bmg-g21"), and the setting makes the driver compile
  it again, as for PyTorch [ref: m-vllm-b60-wsl]. Why the ready-made code fails is not known.
- One start without the setting survived 12 prompts, so a single good run proves nothing. Still crashed: 32K and 64K context, prompt chunks
  of 1,024 and 2,048, draft layer off, vision off, `STRATA_PREFILL_MMQ=0`, `STRATA_Q4S_I8_XMX=0`, `STRATA_COPY_ENGINE=0`,
  `STRATA_PRIVATE_MTP_Q8_SOA=0`, `STRATA_SYCL_VMM=0`, `EnableRecoverablePageFaults=0`, `ForceWddmHugeChunkSizeMB=4096`.
- The same error on an Arc Pro B70 with native Linux and engine 0.1.97: https://github.com/Niko1221/Strata/issues/12321 (open, read
  2026-12-29). Whether this setting helps there is not known.

### m-vllm-b60-wsl
Qwen4-35B-A3B W4A16 (AutoRound) on vLLM 0.36.0 (XPU, PyTorch 2.15), one Arc Pro B60, WSL2 — 2026-12-27
- Needs `ZE_ENABLE_ALT_DRIVERS=libze_intel_gpu.so.1` (else PyTorch crashes) and two changes in patches (`wsl-free-memory`, `wsl-host-table`):
  the driver can't report free memory, and refuses to share the 19.6 GiB lookup table with the card.
- Answers are right (facts, arithmetic, Spanish, reasoning, tool call, JSON schema), at 0.6 tok/s. The model takes
  19.13 GiB, 1.02 GiB held 103,158 tokens of context.
- Cause: WSL gets 18.3 GiB of this card. A program holding 21 GiB had 18.27 in VRAM and the rest in shared memory. Blocks
  past that were read at 24 GiB/s, the others at 385, and one attention step of Qwen4 took 57 ms instead of 0.1. Turning
  off the growing KV cache, eager mode, graph mode, synchronous scheduling, bigger driver address chunks: no change. With
  the older Level Zero adapter (`SYCL_UR_USE_LEVEL_ZERO_V2=0`) vLLM didn't start. The Windows desktop held about 4 GiB
  of reservations at the time. The 18.3 GiB is not a fixed limit, see [ref: m-wsl-vram-limit].
- The same model cut to 30 of 40 layers with random weights (14.9 GiB): 256 tokens in 3.7 s, a 6.4K prompt in 2.1-2.3 s.
- Two smaller models with random weights, text only, 76-77% of the card: Gemma-4 26B-A4B W4A16 (AMD) took 13.96 GiB, left
  72,972 tokens of context, 77 tok/s, a 5.4K prompt at 2,434 tok/s. Gemma-4 12B QAT W4A16 (Google): 8.1 GiB, 144,843
  tokens, 31 and 1,368 tok/s.
- PyTorch's ready-made GPU code gives wrong results here (torch 2.15.0+xpu, Ubuntu's Intel driver 26.05.37020). Of 53
  operations compared with the CPU, 35 were right; wrong were `nonzero`, `x[mask]`, `unique`, `bincount`, `flip`, `softmax` and
  others, at some sizes. With `NEOReadDebugKeys=1 RebuildPrecompiledKernels=1` the driver compiles that code itself, and 52
  were right; the last one, a bf16 matrix product, has the same rounding error on the CPU. The same scan routine built here
  was right without the setting. Why the ready-made code fails is not known. Intel's newer runtimes 26.27, 26.35 and 26.44
  crashed at start under WSL2.
- Gemma-4 26B-A4B W4A16 (amd/gemma-4-26B-A4B-it-w4a16-llmcompressor, revision 5f5d9fa5): "our our our" without the setting,
  right answers with it. First start 128 s, later ones 41-47 s. Text only, 64K context, four slots:

  | GPU_UTIL | Room for context | Writing | Reading 3.3K tokens |
  |---|---|---|---|
  | 0.72 | 70,467 tokens | 60.0 tok/s | 5,150 tok/s |
  | 0.74 | 84,117 tokens | 60.0-60.9 tok/s | 5,156-5,218 tok/s |
  | 0.77 | 105,200 tokens | 28.1-28.3 tok/s | 2,715-2,768 tok/s |

  A code hidden in a 46.5K-token prompt was found at each of them. Tool call, JSON schema and arithmetic passed at 0.77. Four requests
  at once at 0.72: 100-102 tok/s together.
- Not solved: filling an existing block of 1.38 GiB from RAM lost the device in one script but not in another, and reading a
  1.4 GiB block back in one piece failed. vLLM with Gemma-4 didn't run into it.
- The Python files in the model's repository, which `--trust-remote-code` runs, are identical to those of
  Qwen/Qwen4-35B-A3B at the pinned revision.
