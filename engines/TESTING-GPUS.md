# Testing on a new GPU (NVIDIA, AMD)

llama.cpp was tested on an RTX 4090 under WSL2. The rest of the NVIDIA and AMD paths was built and checked
without the cards: detection on recorded ids, presets and Recommended on simulated GPUs, Strata through its
mock engine. The presets' memory use and speeds are estimates. Everything below needs the real card. Each step says what
a good result looks like; send the output of the failed step, or the numbers of step 4, as an issue.

Use test ports so nothing you already run is touched: `IK_PROVIDER_PORT=28741 PORT=28742`.

## 0. Before

- **WSL2:** a current Windows driver (NVIDIA R580+ for CUDA 13; AMD Adrenalin with WSL support,
  RDNA3/RDNA4 only). Nothing GPU-related is installed inside WSL for NVIDIA.
- **Native Linux:** the distribution's NVIDIA driver, or amdgpu with your user in `render`.
- **Windows without WSL2:** only the card's driver. Install the app as in [WINDOWS.md](../docs/WINDOWS.md); the steps below are
  the same, without the dependencies and with [Windows' folders](../docs/WINDOWS.md#where-your-files-are).
- RAM: 32 GB or more for the Qwen4 and Strata presets (experts / engram table live in host RAM).

## 1. Install and detection

```bash
git clone <repo> && cd local-ai && ./install.sh
cat ~/.config/ik-local-ai/gpus.toml      # vendor, arch (sm_89, gfx1100 …), vram_gib, profile
nvidia-smi --query-gpu=name,pci.device_id,memory.total,compute_cap --format=csv   # NVIDIA
```

Good: the card's name, the right arch and VRAM, `profile` = a card in `gpu-db/cards/` (or empty
for a card that shares its memory class: presets are then matched by arch and VRAM).

## 2. Engine, dependencies, presets

```bash
ik-local-ai-cli --list engines           # llama.cpp "supported", Strata "experimental"
ik-local-ai-cli --list presets           # presets for the card's memory class
ik-local-ai-cli --list recommend         # what fits, with GPU / RAM per quant
```

In the UI: Engine settings → llama.cpp → Dependencies (driver check), then Install (downloads the
prebuilt CUDA release; on AMD it builds against ROCm, 10-25 min).

```bash
engines/llama-cpp/helpers/engine.py check   # nvidia-smi / rocminfo and the device index used
engines/llama-cpp/helpers/engine.py version # e.g. b13401
```

## 3. First model (small and quick): gpt-oss-20b

Models & storage → gpt-oss-20b · MXFP4 → Download (12 GB). Then:

```bash
IK_PROVIDER_PORT=28741 PORT=28742 ik-local-ai-cli --headless --preset llama-gptoss --force
# second terminal
curl -s http://127.0.0.1:28741/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"gpt-oss-20b-128k-mxfp4-2slots","messages":[{"role":"user","content":"Say hi"}]}'
```

(The model id is printed by the headless start, and `--list provider` shows them all.) Good: an
answer, the engine log line `backend=cuda CUDA_VISIBLE_DEVICES=<n>`, and `offloaded 25/25 layers
to GPU`. The dashboard (UI) shows VRAM and GPU % from `nvidia-smi`.

## 4. Measure the presets

For each preset of the card's class:

```bash
ik-local-ai-cli tune trial <preset> --json     # loads it on test ports, measures, tests, stops
```

It reports peak VRAM, decode and prefill speed, and whether tools, JSON and long context work
([AI-TUNING.md](../docs/AI-TUNING.md#a-trial)). A preset that runs out of memory at load needs a smaller
`CTX`: try `--set CTX=32768`.

Write the numbers into `engines/llama-cpp/gpu-profiles/<card>/_default.toml` as `vram_gib`,
`decode_tps`, `prefill_tps`, and set `verified = true` in `gpu-db/cards/<card>.toml` once a
preset runs. Give the manifest's `[fit]` the measured `gpu_gib` (VRAM at a small context) and
`kv_kib_per_token` (VRAM difference between two contexts, in KiB per token).

## 5. Strata (NVIDIA on WSL2 or Linux; AMD on native Linux only)

```bash
engines/strata/helpers/engine.py install        # the Terminal + the engine for the card
engines/strata/helpers/engine.py check          # strata doctor: engine installed and test-started
STRATA_FAMILY=inkling-2-mini STRATA_MODEL=GSQ-RCO-IQ3_S engines/strata/helpers/engine.py plan
```

Then download and start `strata-inkling` (12 GB) from the UI, or `strata-flash` (74 GB download,
48 GB of RAM) if the machine has the RAM. Good: `/health` answers, chat works through the
provider in all three dialects, the dashboard shows tok/s from `/metrics/prometheus`.

## 6. vLLM (NVIDIA on WSL2 or Linux; AMD on native Linux only)

```bash
ik-local-ai-cli engine install vllm --yes --force    # downloads several GB, compiles nothing
engines/vllm/helpers/engine.py check                 # the GPUs PyTorch sees
```

No preset exists for these cards yet. Write a manifest for a model that fits ([README](README.md#model-manifests)) with
`MODEL_DIR`, and `TOOL_PARSER` and `REASONING_PARSER` if vLLM has them for the model, then a preset, and run `tune trial`.

## 7. Clean up

```bash
ik-local-ai-cli --headless …   # Ctrl+C stops the engine
ss -ltn | grep -E ':2874[0-9]'  # nothing left on the test ports
```
