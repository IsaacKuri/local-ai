# Benchmark results

Results of the **official benchmark**: the same tests with the same settings for every model, sent in by users.

- [Results](#results)
- [Run it](#run-it)
- [Publish your result](#publish-your-result)
- [What is measured](#what-is-measured)
- [The file format](#the-file-format)

## Results

<!-- results: written by tools/benchmarks.py -->

### Intel Arc Pro B60

| Model | Engine | Context | Writing tok/s | Prefill tok/s | Tests | Tok/W, card | Tok/W, card + processor | System, driver | Date |
|---|---|--:|--:|--:|---|--:|--:|---|---|
| Qwen4-35B-A3B XeBit4.3 | xe-serve v0.19.0 | 128K | 105.9 | 5,866 | ✓ 6/6 | 1.66 (chip) | 0.86 (chip) | WSL2, 32.0.101.8976 | [2026-12-29](results/20261229-intel-arc-pro-b60-xe-serve-qwen4-35b-a3b-133836.json) |
| Qwen4-35B-A3B Compact | strata v0.2.44 | 128K | 71.2 | 3,732 | ✓ 6/6 | 1.07 (chip) | 0.54 (chip) | WSL2, 32.0.101.8976 | [2026-12-29](results/20261229-intel-arc-pro-b60-strata-qwen4-35b-a3b-173423.json) |
| Gemma-4-26B-A4B INT4-G16 | xe-serve v0.19.0 | 256K | 70.8 | 2,343 | ✓ 5/5 | 1.13 (chip) | 0.61 (chip) | WSL2, 32.0.101.8976 | [2026-12-29](results/20261229-intel-arc-pro-b60-xe-serve-gemma-4-26b-a4b-132929.json) |
| Gemma-4-26B-A4B W4A16 | vllm v0.36.0 | 64K | 66.3 | 4,899 | ✓ 5/5 | 1.08 (chip) | 0.56 (chip) | WSL2, 32.0.101.8976 | [2026-12-29](results/20261229-intel-arc-pro-b60-vllm-gemma-4-26b-a4b-133628.json) |
| Mistral-5-Nano EXL3 3.12 | xe-serve v0.19.0 | 128K | 42.2 | 1,718 | ✓ 6/6 | 0.66 (chip) | 0.31 (chip) | WSL2, 32.0.101.8976 | [2026-12-29](results/20261229-intel-arc-pro-b60-xe-serve-mistral-5-nano-133100.json) |

<!-- end of results -->

Results depend on the driver, other programs and the profile's settings. The date links to the file with all details.
Nobody has checked the numbers of other people's computers.

## Run it

In the app: **Benchmarks → Official benchmark**, then pick a profile. Or:

```bash
ik-local-ai-cli --list presets
ik-local-ai-cli bench official <profile>
```

- Any profile works whose model is downloaded and that has 8K of context or more.
- Stop running models first, and leave the computer alone while it runs.
- It takes about 2 to 10 minutes, and longer for slow models.

## Publish your result

You see everything that is shared before you send it: hardware, driver, engine, model, the profile's settings and the numbers.

**As an issue** (no Git needed): **Benchmarks → Publish a result**, or `ik-local-ai-cli bench publish <id>`. This opens a filled-in
form on GitHub, and you press *Submit*.

**As a pull request:** `ik-local-ai-cli bench publish <id> --pr` in a clone of this repository. It writes the file to
`benchmarks/results/` and updates the table. Commit both. The command prints the lines the description needs.

Maintainers add a result from an issue with
`gh issue view <number> --json body -q .body | tools/benchmarks.py add -`.

## What is measured

| | How |
|---|---|
| **Writing tok/s** | 3 replies of up to 1,024 tokens to a new prompt of about 4K tokens. Time from the first to the last token. The median counts. |
| **Prefill tok/s** | Tokens of that prompt ÷ time to the first token |
| **Tests** | Recall of a code from a 4K prompt, a tool call, valid JSON, a word problem and, if the model can see, the colour of an image |
| **Context** | What the profile offers per request. The speed is measured at 4K, not at the full context. |
| **Tok/W** | Tokens per second ÷ watts while writing, which is the same as tokens per joule |

About **tokens per watt**:

- *Card* counts the graphics card only.
- **(chip)** means that the driver reports only the GPU chip, without its memory and the rest of the card. These values look
  better than they are. Don't compare them with those of a whole card. Intel's Battlemage cards are affected
  [ref: igcl-card-energy].
- *Card + processor* also counts everything else the processor does at that time.
- RAM modules, disks, case fans and the power supply's losses are never included, so the wall socket shows more.
- A dash means that the computer doesn't report it. [What is supported](../cli/README.md#power-and-energy).

## The file format

One JSON file per result, named `<id>.json`. `ik-local-ai-cli bench official` writes it, and `tools/benchmarks.py check`
says what is wrong with one.

| Field | |
|---|---|
| `format` | `ik-local-ai-benchmark/1`. The number changes when the tests or their settings change. |
| `cards` | A list: `name`, `vram_gib`, `pci`, `driver` of each card used |
| `system`, `engine`, `model`, `profile` | Platform, processor and RAM; engine and version; name, quantization and source; title and settings |
| `context`, `slots` | Tokens per request, parallel requests |
| `decode_tps`, `prefill_tps`, `ttft_s` | Speed: writing, reading, time to the first token |
| `tests` | `passed`, `total`, `all_passed`, and the names under `failed` and `skipped` |
| `power` | `tokens_per_watt`, `tokens_per_watt_gpu`, watts, what was `measured`, and `gpu_scope`: `card` or `chip`. `null` when nothing is reported. |
