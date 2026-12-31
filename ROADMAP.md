# Roadmap

Planned work. When an item ships it moves to `CHANGELOG.md`.

- [Engines to support next](#engines-to-support-next)
- [Model database: candidates](#model-database-candidates)
- [Hugging Face models: what is left](#hugging-face-models-what-is-left)
- [Testing on other GPUs](#testing-on-other-gpus)
- [Windows without WSL2](#windows-without-wsl2)
- [Several cards](#several-cards)
- [Power and energy](#power-and-energy)
- [Shared work (no GPU needed)](#shared-work-no-gpu-needed)

Research as of 2026-12-16: versions and repos were checked then, and items marked
*unverified* still need a check before work starts.

## Engines to support next

| # | Engine | Vendors it adds | Effort | Why |
|---|---|---|---|---|
| 1 | **Embeddings endpoint** via `llama-server --embeddings` / `--rerank` | all llama.cpp backends | low | `/v1/embeddings` and rerank for RAG clients through the provider. TEI (Docker) as an NVIDIA extra. |
| 2 | **ExLlamaV3 + TabbyAPI** | NVIDIA (Turing+), AMD RDNA (ROCm) | medium | Best quality per GB on consumer cards (EXL3). xe-serve also loads EXL3, so the same checkpoints serve Intel. Server is AGPL. |

Considered, not planned: OpenVINO Model Server (Intel-only; maybe later for NPU and
embeddings), mistral.rs (NVIDIA-only on Linux), SGLang and TensorRT-LLM (datacenter
oriented, heavy), Ollama and LM Studio (duplicate llama.cpp; the provider already speaks
their APIs), IPEX-LLM (archived 2026-01), MLC-LLM (no releases), KTransformers (Strata
covers the use case).

## Model database: candidates

Not curated yet; any GGUF can already be added with [Model setup](docs/MODEL-SETUP.md). GGUF unless noted; Q4
size from the quant repo; *tier* = smallest VRAM that fits at 32K. `xe` = a family xe-serve implements
(Qwen3.8/3.5, Gemma-4, NemotronH 30B-A3B, Llama-3.x, DeepSeek-V4.1-Flash, Qwen4, Inkling-2), so an
Intel-native preset is possible too.

**Coding / agentic coding**
- North-Mini-Code-1.0 (Cohere, 30.5B-A3B MoE, Apache-2.0) · `unsloth/North-Mini-Code-1.0-GGUF` · 17.9 GiB · 24 GB
- Devstral-Small-2-24B-2512 (Mistral, vision) · `unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF` · 13.4 GiB · 16 GB
- GLM-4.7-Flash (Z.ai, 31B-A3B, MIT, reasoning) · `unsloth/GLM-4.7-Flash-GGUF` · 17.1 GiB · 24 GB
- Qwen3-Coder-Next (80B-A3B) · `Qwen/Qwen3-Coder-Next-GGUF` · 45 GiB · 32 GB + expert offload (`CPU_MOE`)

**General reasoning**
- Qwen3.8-27B (dense, vision, reasoning effort) `xe` · `unsloth/Qwen3.8-27B-GGUF` · 15.4 GiB · 24 GB
- gemma-4-31B-it (vision, MTP drafter) `xe` · `unsloth/gemma-4-31B-it-GGUF` · 17.1 GiB · 24 GB
- Nemotron-3.5-Lightning-30B-A3B (hybrid Mamba MoE, 1M ctx) `xe?` · `ggml-org/…-GGUF` Q4_0 17.6 GiB · 24 GB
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

**Embeddings and rerankers** (needs engine item 2)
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

## Hugging Face models: what is left

Adding GGUF models (llama.cpp) and custom versions for xe-serve works: `model search`, `files` and `add` read the
license, sizes and headers before anything is downloaded, estimate the fit, and save a profile with safe
settings ([docs/MODEL-SETUP.md](docs/MODEL-SETUP.md)). Still missing:

- [ ] Gated repositories: a Hugging Face token from `HF_TOKEN` (never in a manifest), and a clear message about
      accepting the license on the website.
- [ ] A check that the installed llama.cpp build knows a GGUF's architecture, before the download.
- [ ] A tool-call test after the first load that sets `tool_mode = "prompt"` when native calls fail. `tune trial`
      has the test, but doesn't change the model.
- [ ] vLLM: any safetensors model from Hugging Face, checked before the download (architecture, size, tool parser).
      Today it runs curated manifests only.

## Testing on other GPUs

These need the hardware. The recipe is in [engines/TESTING-GPUS.md](engines/TESTING-GPUS.md).

- [ ] **NVIDIA:** llama.cpp runs on an RTX 4090 (WSL2); replace the estimates with measured `vram_gib` and `decode_tps`, then set `verified = true`.
- [ ] **AMD:** measurements, and validation under WSL.
- [ ] **Strata:** a first real run on NVIDIA (WSL2 and Linux). AMD under WSL is blocked, because Strata's HIP engines
      hang without `/dev/kfd`. Intel works under WSL2; native Linux is untested.
- [ ] **vLLM:** a first real run on NVIDIA and AMD, and on an Arc card under native Linux.

## Windows without WSL2

Works as an experiment with xe-serve and llama.cpp ([docs/WINDOWS.md](docs/WINDOWS.md)).

- [ ] Test on NVIDIA and AMD cards, and the administrator step of LAN access.
- [ ] Strata and vLLM. Strata publishes Windows programs, but says its Qwen4 package isn't measured there on Intel cards.
- [ ] Start with Windows, in the place of the systemd service.
- [ ] xe-serve's own model list, when `xe-serve launcher` no longer crashes there [ref: m-windows-b60].

## Several cards

- [ ] Run one model per card at the same time. Today the app uses the selected card only.
- [ ] Split a model over two cards of one make: llama.cpp (`--split-mode`) and vLLM (`--tensor-parallel-size`) can.
- [ ] Keep a build per card, not only the active one and the one before it.
- [ ] Under WSL2, build xe-serve's large blocks from pieces smaller than 1 GiB [ref: m-wsl-vram-limit].

## Power and energy

- [ ] Test the readings on NVIDIA, on AMD, and on native Linux.
- [ ] Read the whole card on Intel Battlemage once the driver reports it [ref: igcl-card-energy].
- [ ] AMD cards under WSL2.

## Shared work (no GPU needed)

- [ ] CI matrix: build every engine variant in containers (`nvidia/cuda` devel, `rocm/dev-ubuntu`) and run a
  CPU smoke test (llama.cpp CPU serving a tiny GGUF through `engine.py`, then `/health` and
  `/v1/chat/completions`). The CPU smoke test works locally (`BACKEND=cpu`, prebuilt b13401).
- [ ] Detection and telemetry unit tests against recorded `nvidia-smi`, `rocminfo`, sysfs and Strata `/metrics` output.
- [ ] Schema checks for `engine.toml`, manifests and profiles. The tests only check that they load without warnings.
- [ ] A report a tester can send as an issue or PR: `tune trial` measures speed and VRAM, but doesn't work out
      `[fit]` (KV per token from two context sizes).
- [ ] Support tiers in the UI: *measured*, *estimated*, *untested on this vendor*.
