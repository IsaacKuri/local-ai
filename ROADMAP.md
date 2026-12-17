# Roadmap

Planned work that isn't started yet. When an item ships it moves to `CHANGELOG.md`.
Research as of 2026-12-16: versions and repos were checked then, and items marked
*unverified* still need a check before work starts.

## Engines to support next

| # | Engine | Vendors it adds | Effort | Why |
|---|---|---|---|---|
| 1 | **llama.cpp CUDA, Vulkan, HIP builds** (in the existing module) | NVIDIA RTX 30/40/50, AMD RDNA3/4, any Vulkan GPU | low | Same GGUF manifests and presets; official Ubuntu tarballs (`cuda-12.8/13.5`, `vulkan`, `rocm-10.0`). Add `BACKEND=sycl\|cuda\|vulkan\|hip` and per-vendor device selection from `GPU_PCI`. |
| 2 | **Strata** (finish the scaffold) | NVIDIA, AMD (RX 6000/7900/9070, Strix Halo), Intel Arc | medium | Prebuilt per-backend engines, scriptable `strata launch --no-tui`, OpenAI + Anthropic API, Prometheus `/metrics`. Niche: very large MoE models on 12–32 GB cards. |
| 3 | **vLLM** (CUDA, ROCm, XPU) | NVIDIA first; AMD RX 7900/9000 and Arc Pro B60/B70 | medium-high | The path for safetensors, FP8, NVFP4 and AWQ checkpoints; built-in tool parsers and `/metrics`. A separate Python venv per vendor. |
| 4 | **Embeddings endpoint** via `llama-server --embeddings` / `--rerank` | all llama.cpp backends | low | `/v1/embeddings` and rerank for RAG clients through the provider. TEI (Docker) as an NVIDIA extra. |
| 5 | **ExLlamaV3 + TabbyAPI** | NVIDIA (Turing+), AMD RDNA (ROCm) | medium | Best quality per GB on consumer cards (EXL3). xe-serve also loads EXL3, so the same checkpoints serve Intel. Server is AGPL. |

Considered, not planned: OpenVINO Model Server (Intel-only; maybe later for NPU and
embeddings), mistral.rs (NVIDIA-only on Linux), SGLang and TensorRT-LLM (datacenter
oriented, heavy), Ollama and LM Studio (duplicate llama.cpp; the provider already speaks
their APIs), IPEX-LLM (archived 2026-01), MLC-LLM (no releases), KTransformers (Strata
covers the use case).

## Model database: candidates

To sort. GGUF unless noted; Q4 size from the quant repo; *tier* = smallest VRAM that fits at 32K.
`xe` = a family xe-serve implements (Qwen3.8/3.5, Gemma-4, NemotronH 30B-A3B, Llama-3.x,
DeepSeek-V4.1-Flash, Qwen4, Inkling-2), so an Intel-native preset is possible too.

**Coding / agentic coding**
- North-Mini-Code-1.0 (Cohere, 30.5B-A3B MoE, Apache-2.0) · `unsloth/North-Mini-Code-1.0-GGUF` · 17.9 GiB · 24 GB
- Devstral-Small-2-24B-2512 (Mistral, vision) · `unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF` · 13.4 GiB · 16 GB
- GLM-4.7-Flash (Z.ai, 31B-A3B, MIT, reasoning) · `unsloth/GLM-4.7-Flash-GGUF` · 17.1 GiB · 24 GB
- Qwen3-Coder-Next (80B-A3B) · `Qwen/Qwen3-Coder-Next-GGUF` · 45 GiB · 32 GB + expert offload (`CPU_MOE`)

**General reasoning**
- Qwen3.8-27B (dense, vision, reasoning effort) `xe` · `unsloth/Qwen3.8-27B-GGUF` · 15.4 GiB · 24 GB
- gemma-4-31B-it (vision, MTP drafter) `xe` · `unsloth/gemma-4-31B-it-GGUF` · 17.1 GiB · 24 GB
- Nemotron-3.5-Lightning-30B-A3B (hybrid Mamba MoE, 1M ctx) `xe?` · `ggml-org/…-GGUF` Q4_0 17.6 GiB · 24 GB
- gpt-oss-20b (MXFP4, effort levels) · `ggml-org/gpt-oss-20b-GGUF` · 11.3 GiB · 16 GB
- EXAONE-4.5-33B (non-commercial license) · 18.7 GiB · 24 GB
- Nanbeige4.3-33B · 19.4 GiB · 24 GB *(capabilities unverified)*

**Small and fast (8–12 GB cards, drafting)**
- Qwen3.5-9B / 4B / 2B (vision, tools; drafters for Qwen) `xe` · 5.3 / 2.6 / 1.2 GiB
- gemma-4-E4B-it (text, image, audio in) `xe` · 4.6 GiB; gemma-4-12B-it · 6.6 GiB · 12 GB
- MiniCPM5-15B-A2.5B (MoE, 512K ctx, strong math) · 8.5 GiB · 12 GB
- Nanbeige4.3-3B (agentic, 512K) · 2.6 GiB
- LFM3-1.7B (tools, structured output; LFM license) · 1.0 GiB

**Vision and documents / OCR**
- MiniCPM-V-4.7-35B-A3B · `bartowski/MiniCPM-V-4.7-35B-A3B-GGUF` · 20.8 GiB · 24 GB
- MiniCPM-V-4.7-1B · 1.25 GiB
- GLM-OCR (1.3B, MIT) · `ggml-org/GLM-OCR-GGUF` · 0.9 GiB + mmproj
- PaddleOCR-VL-1.8 (tables, formulas) · official GGUF · 0.9 GiB + mmproj
- granite-vision-5.0-4b · official GGUF · 2.0 GiB
- *unverified engine support:* Unlimited-OCR-2, granite-docling-v2-2b

**Long context**
- Nemotron-3-Nano-30B-A3B (small KV) `xe` · `ggml-org/…-GGUF` · 20.9 GiB · 24 GB
- Kimi-Linear-48B-A3B (1M, linear attention) · 28 GiB · 32 GB
- AI21-Jamba2-Mini (52B-A12B) · 29 GiB · 32 GB; Jamba2-3B *(size unverified)*
- granite-4.2-30b (RAG, tools) · official GGUF · 16.5 GiB · 24 GB

**Multilingual / translation**
- Index-Translate-9B · official GGUF · 5.4 GiB
- translategemma-12b-it (gated) · 6.8 GiB
- plamo-3-translate-8b (JA↔EN) · 4.9 GiB
- tiny-aya-global (CC-BY-NC, gated) · 2.0 GiB
- Apertus-v1.5-8B *(community GGUF only)*

**Math / science**
- MiniCPM5-15B-A2.5B (above) · Ministral-3-14B-Reasoning-2512 (official GGUF, 7.7 GiB)
- MiMo-V2.6-Distill-Qwen-9B (MIT) · 5.4 GiB · OpenReasoning-Nemotron-14B · 8.4 GiB
- Goedel-Prover-V2-8B (Lean 4 proofs) · 4.7 GiB

**Embeddings and rerankers** (needs engine item 4)
- embeddinggemma-2 (multimodal, 0.3 GiB) · Qwen3-Embedding-4B / 0.6B (official GGUF)
- WeMM-Embedding-Omni-0.9B (official GGUF) · Qwen3-Reranker-4B · jina-reranker-v3 (CC-BY-NC)

**Speech** (needs a speech endpoint; mostly not llama-server today)
- Qwen3-ASR-1.7B (`ggml-org` GGUF + mmproj) · Voxtral-Mini-4B-Realtime-2602 (`ggml-org` GGUF)
- *unverified runtimes:* cohere-transcribe-2.0, Qwen3-TTS-1.7B, Kokoro-82M (ONNX)

**Tool-calling specialists / routers**
- functiongemma-270m-it (gated) · granite-4.2-8b · LFM3-1.7B · Nanbeige4.3-3B
- Nemotron-3.5-Decision-8B *(community GGUF, llama.cpp support unverified)*

**Safety / guard**
- granite-guardian-4.1-8b (official GGUF; also checks tool-call risk) · Qwen3Guard-Gen-8B/4B
- gpt-oss-safeguard-20b (bring your own policy) · Shieldstral-1.0-3B · Nemotron-3.5-Content-Safety

## Any Hugging Face model

Feasible for llama.cpp (any GGUF of an architecture the pinned build knows), possible
for vLLM, and allow-list only for xe-serve and Strata (they implement specific families
and formats).

**Read automatically from the HF API, before downloading:** gating and license
(`expand[]=gated,cardData`), architecture (`config.architectures`, GGUF
`general.architecture`), parameters, context length, chat template, file list with sizes
and sha256 (`/tree/main`, LFS `oid`), the commit to pin, quant variants and `mmproj`
(from file names), `base_model`, `trust_remote_code` (custom `.py` / `auto_map`).
Capabilities are guessed: vision from `mmproj`/`vision_config`, tools and reasoning from
the chat template.

**The user provides:** the repo id (and branch for EXL3), which quant (or a VRAM target
and we pick), an HF token and license acceptance on the website for gated repos (kept in
`HF_TOKEN`, never in a manifest), the engine when several fit, context and slots,
and confirmations where detection is unsure (capabilities, a chat-template override,
vLLM's tool parser, `trust_remote_code`).

**Steps**
- [ ] `models add <repo>`: inspect via the API, refuse pickles and unknown architectures, show the license, write `models/user/<id>.toml` with pinned `[[source]]` and sha256.
- [ ] Per-engine architecture allow-list generated from the pinned engine version (llama.cpp `llama-arch.cpp`, vLLM registry, xe-serve families).
- [ ] `[fit]` estimate from file size + `config.json`/GGUF header (KV = 2 × layers × kv_heads × head_dim × bytes), marked *estimated*; sliding-window, hybrid/Mamba and MLA models need their own formulas.
- [ ] Generated default + long-context presets from the estimate, then a `measure` run replaces the estimate.
- [ ] Tool-call smoke test after the first load; mark `tool_mode = "prompt"` if native calls fail.

## Strata

Done without a GPU (checked with Strata's mock engine through the CLI and the provider):

- [x] `engine.toml`: support matrix, `[provider]` (features, context/slots env, `served_model`), `metrics_path = "/metrics/prometheus"` (llama-server names), `[fit] adaptive`.
- [x] `helpers/engine.sh`: installs the Strata Terminal pinned to a release into our prefix, then the signed engine for the card; `serve` = `strata launch --no-tui` held in the foreground; `stop`, `status`, `plan`, `check`, `download`, `models verify`, `uninstall`; `STRATA_MOCK=1` for tests.
- [x] `deps.toml`: drivers only (the engines bundle CUDA/HIP/oneAPI).
- [x] Manifests: Qwen3.8-Flash-Next IQ2_XS, Flash-Next Coder IQ1_M, Qwen3.6-35B-A3B and Inkling-2-Mini (the last two NVIDIA/AMD only, `vendors`).
- [x] Presets for the NVIDIA and AMD memory classes; Recommended treats Strata as "adapts to the card" (VRAM minimum + host RAM).
- [ ] *Needs GPU:* first real run and measurements on NVIDIA (WSL2 and Linux). AMD on WSL is blocked (Strata's HIP engines hang without `/dev/kfd`); Intel needs native Linux.

## NVIDIA

- [x] Card headers for RTX 30/40/50 (12–32 GB) and chip families (`gpu-db/pci-families.tsv`) from pci.ids.
- [x] VRAM detection when an id is shared or unknown: Windows registry (WSL), `nvidia-smi`, sysfs.
- [x] Telemetry from `nvidia-smi -lms` (native and WSL), for the selected card.
- [x] `deps.toml`: driver check (Windows driver on WSL); CUDA toolkit only for `INSTALL_METHOD=source`.
- [x] llama.cpp `BACKEND=cuda`: prebuilt release (CUDA 13.5 with driver R580+, else 12.8 + cudart), `CUDA_VISIBLE_DEVICES` from `GPU_PCI`.
- [x] Presets per VRAM class (12/16/24/32 GB) as estimates: Qwen4 UD-IQ4_XS/UD-Q4_K_XL, Gemma-4 UD-Q4_K_XL/UD-IQ4_XS, gpt-oss-20b MXFP4.
- [ ] *Needs GPU:* run the test recipe in `engines/TESTING-GPUS.md`, then replace the estimates with measured `vram_gib` / `decode_tps` and set `verified = true`.
- [ ] Optional vLLM CUDA module.

## AMD

- [x] Card headers (RX 6800–9070, R9700) and Navi families; VRAM from sysfs when one id covers several cards (RX 7900 GRE/XT/XTX).
- [x] Telemetry from amdgpu sysfs natively; Windows counters under WSL.
- [x] `deps.toml`: `/dev/kfd` + render group natively; ROCm for WSL (manual, linked) for the WSL source build; Vulkan runtime for `BACKEND=vulkan`.
- [x] llama.cpp `BACKEND=hip`: prebuilt ROCm release natively, source build against ROCm under WSL; `HIP_VISIBLE_DEVICES` from the KFD topology; `BACKEND=vulkan` with `GGML_VK_VISIBLE_DEVICES`.
- [x] Presets per class (16–20 GB, 24 GB, 32 GB) as estimates.
- [ ] *Needs GPU:* measurements and WSL validation by Radeon testers.

## Shared work (no GPU needed)

- [ ] CI matrix: build every engine variant in containers (`nvidia/cuda` devel, `rocm/dev-ubuntu`) and run a CPU smoke test (llama.cpp CPU serving a tiny GGUF through `engine.sh`, then `/health` and `/v1/chat/completions`). The CPU smoke test works locally (`BACKEND=cpu`, prebuilt b13401).
- [ ] Detection and telemetry unit tests against recorded `nvidia-smi`, `rocminfo`, sysfs and Strata `/metrics` output.
- [ ] Schema checks for `engine.toml`, manifests and profiles.
- [ ] `measure` command: a standard prompt set, peak VRAM, KV per token (two context sizes), tok/s; writes a `[fit]` block and a report a tester can send as an issue or PR.
- [ ] Support tiers in the UI: *measured*, *estimated*, *untested on this vendor*.

**How far without the cards:** about 70–80 % of the work: modules, builds, detection,
telemetry, manifests, estimates and CPU smoke tests. Measured `[fit]` data, tuned presets
and the WSL paths need the hardware: NVIDIA is cheap to rent (native Linux only); AMD
Radeon and both vendors' WSL paths need community testers.
