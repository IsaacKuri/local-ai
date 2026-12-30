# EXL3 conversion

How this repository turns a 16-bit Hugging Face model into an EXL3 model on an Intel GPU, why each step is there, and
which code does it. For the commands, see [MODEL-SETUP.md](MODEL-SETUP.md#converting-to-exl3-on-this-machine).

The method, its constants and the file format are exllamav3's, by turboderp, MIT license [ref: exllamav3]. Its own
converter needs an NVIDIA or AMD card. Ours is the same method on PyTorch XPU, with the slowest step written in OpenCL.

- [The short version](#the-short-version)
- [Where the code is](#where-the-code-is)
- [What an EXL3 file holds](#what-an-exl3-file-holds)
- [Converting one matrix](#converting-one-matrix)
- [Converting the model](#converting-the-model)
- [Stopping, resuming and driver failures](#stopping-resuming-and-driver-failures)
- [Checking the result](#checking-the-result)
- [What it costs](#what-it-costs)
- [Adding another model family](#adding-another-model-family)

## The short version

A language model is mostly large tables of numbers (matrices). Stored with 16 bits per number, Muse Glimmer 1.5 30B
takes 55 GiB. At 4 bits it fits on a 24 GB card. Rounding each number to the nearest of 16 values would do that, but it
damages the model. EXL3 loses less, for four reasons:

1. **It measures what matters.** Real text runs through the model first. An error in a direction the model rarely uses is
   nearly free, so errors are steered there.
2. **It mixes the numbers before rounding.** A few very large values would spoil the scale for all others. A reversible
   rotation spreads them out.
3. **It chooses codes together, not one by one.** Neighbouring numbers share bits, so 4 stored bits pick from far more than
   16 values.
4. **It corrects as it goes.** The error made in one row is compensated in the rows that are still to be done.

```text
16-bit weights ──┐
LoRA (optional) ─┴─> one layer at a time:  measure ─> rotate and scale ─> search codes ─> refit scales ─> save
sample texts ─────────────────^                                                                            │
                                                                                                           v
                          EXL3 model + conversion.json <── image part, input table <── output layer <── all layers
```

## Where the code is

| Step | Code |
|---|---|
| Decide what a repository offers (4, 5 or 3 bits; its size; its drafter) | `engines/xe-serve/helpers/repo.py`: `CONVERTS`, `convertible`, `conversions`, `edited_original` |
| Turn that into a model file with a `[convert]` section | `cli/localai_cli/modelsetup.py`: `add`, `manifest_text` |
| Download, then convert, then record checksums | `cli/localai_cli/models.py`: `download`, `_prepare`, `_hash_made` |
| Keep the GPU free for the conversion | `cli/localai_cli/gpulock.py`: `hold`, `holder` |
| Read the converter's `status` and `progress` lines | `cli/localai_cli/jobs.py`: `Job.report` |
| Offer to delete the originals | `models.py`: `source_files`, `delete_sources`; `setup_ui.py` and `setup_cli.py` ask |
| Install PyTorch and the sample texts, start the converter | `engines/xe-serve/helpers/engine.py`: `cmd_prepare`, `convert_model`, `convert_tools` |
| **The conversion itself** | `engines/xe-serve/helpers/exl3.py`, see below |
| GGUF and LoRA reading, tensor names, bits of the image part | `engines/xe-serve/helpers/lora.py`: `gguf_header`, `dense_name`, `vision_bits`, `fetch` |
| Pinned versions of the converter's own Python environment | `engines/xe-serve/helpers/exl3-requirements.txt` |
| Tests | `tests/test_convert.py` (no GPU), `tests/gpu/convert.py` (GPU, no model) |

The core only knows "this engine makes a model from its sources". Everything about EXL3 is in `engines/xe-serve/`.

Inside `exl3.py`:

| Part | What it does |
|---|---|
| `main`, `supervise` | Arguments; runs the work in one process after another |
| `convert` | The whole run, layer by layer |
| `Source`, `read_lora`, `measure_strength` | Read a 16-bit tensor, with the LoRA added |
| `calibration` | Rows of sample text, and separate rows for the final check |
| `Walker` (`start`, `layer`, `run`, `drop`) | Runs the model with only one layer in memory |
| `Capture`, `damped` | Measure what each matrix gets as input (the matrix *H*) |
| `Maths.quantize`, `pick_scale` | Rotate and scale a matrix, find the best overall scale |
| `Maths.feedback`, `_ldlq` | Pass each row's error on to the rows still to be done |
| `TRELLIS_CL`, `Encoder`, `codebook` | The search for the best codes, on the GPU |
| `Maths._finish` | Refit the stored scales, compute the final error |
| `pack`, `unpack`, `decode` | Write codes as bits, and read them back as an engine does |
| `compact_vision` | The image part, in 4 and 8 bits |
| `compare` | Original against converted, on text it wasn't tuned on |
| `publish` | Write the finished model folder |

## What an EXL3 file holds

Each converted matrix is stored as four tensors in place of `<name>.weight`:

| Tensor | Content |
|---|---|
| `<name>.trellis` | The codes, 16-bit integers, `[inputs / 16, outputs / 16, 16 × bits]` |
| `<name>.suh` | One scale with a sign per input |
| `<name>.svh` | One scale with a sign per output |
| `<name>.mul1` | Says which codebook was used (the number `0x83DCD12D`) |

The engine rebuilds the matrix (inputs × outputs) as

$$\hat W = \mathrm{diag}(suh)\; H_{128}\; C\; H_{128}\; \mathrm{diag}(svh)$$

*C* holds the values the codes stand for. *H₁₂₈* is a Hadamard matrix, a fixed table of +1 and −1 divided by √128,
applied to blocks of 128. It is its own inverse, so it costs no storage. This is why EXL3 needs matrix sizes that are
multiples of 128. `decode` does this step in our code.

### Tiles, codes and the trellis

*C* is cut into tiles of 16 × 16, so 256 numbers each. A tile's numbers are put in a fixed order (`_perm`) and written as
one stream with *K* bits per number, for a *K*-bit model.

To read number *i*, the engine doesn't look at its own *K* bits alone. It takes the **16 bits that end there**: its own
*K* and the 16 − *K* before them, which belong to its neighbours. At 4 bits:

```text
stream:   ....|b0|b1|b2|b3|b4|b5|...      each bN is 4 bits
number 3:      [b0 b1 b2 b3]              a 16-bit code
number 4:         [b1 b2 b3 b4]           shares 12 bits with number 3
```

So a number costs 4 bits but is chosen from a table of 65,536 entries. The stream is a ring: the first numbers borrow
bits from the end of their tile.

The table needs no memory. A code is multiplied by `0x83DCD12D`, the four bytes of the 32-bit result are added up, and the
sum is moved to be centred on zero (`codebook`). Four nearly random bytes add up to something close to a bell curve, the
shape the weights have after the rotation.

The price is that numbers can't be chosen one at a time, since every choice limits the next ones. The possible streams form
a *trellis*: at each step there are 2^(16 − *K*) states (4,096 at 4 bits), each reached from 2^*K* earlier ones. The Viterbi
algorithm finds the path with the smallest total squared error, without trying every stream.

`TRELLIS_CL` holds this search. For each number of a tile it keeps the best way into each state (`forward_pass`), then walks
back along the best path. Because the stream is a ring, it makes two passes: the first starts half way round to find a good
state for position 0, the second must start and end in that state. Each tile is one OpenCL work group. This was the step
that existed only for CUDA and ROCm.

## Converting one matrix

This is `Maths.quantize`. A PyTorch layer stores outputs × inputs; the maths below uses the transpose, *W* =
inputs × outputs.

### 1. Measure the inputs

`Capture` hooks every linear layer while the sample text runs through, and sums up

$$H = \frac{1}{n}\sum x^T x$$

over all inputs *x*. *H* tells which inputs are large and which move together. The damage an error *E* does to the output is
then trace(*Eᵀ H E*), and not simply the size of *E*. That is the number the whole conversion tries to make small.

Matrices that read the same input, such as those for queries, keys and values, share one *H* and are converted together.
`damped` adds 2.5% of the average diagonal to the diagonal, so directions the sample text never used aren't treated as
worthless.

### 2. Rotate and scale

Each output column is divided by its size, and every row and column gets a random sign (from a fixed seed, so a repeated
conversion gives the same file). Then `had_in` and `had_out` apply the Hadamard rotation on both sides. Afterwards the
numbers look like samples from one bell curve, which is what the codebook expects.

`pick_scale` finds the overall scale. It converts a sample of tiles, including the strongest and weakest, at ten coarse and
five fine scales, and takes the minimum of a parabola through the best three.

### 3. Pass errors on

This is LDLQ, block by block. `feedback` rotates *H* the same way as the weights and factors it (a Cholesky factorisation
turned into blocks of 16). The factor says: if these 16 rows ended up off by this much, change the other rows by that much
to make up for it.

`_ldlq` works from the last 16 rows to the first. For each group it adds the correction for all errors so far, searches the
codes, and records the new error. The corrections for far rows are applied in steps of 128 rows, which is much faster and
gives the same result.

### 4. Refit the scales

The codes are fixed now, but `suh` and `svh` are still free. `_finish` recomputes them twice for the codes that were
chosen: each output scale has a direct formula, and the input scales are the solution of one system of equations. This
costs no bits.

It then reports the relative error, trace(*Eᵀ H E*) / trace(*Wᵀ H W*). Above 0.5 something is broken and the conversion
stops without publishing anything. Normal values at 4 bits are below 0.002.

## Converting the model

### The LoRA, if there is one

Some repositories hold GGUF files, which xe-serve can't read, and the LoRA they were made with. The LoRA is added to the
16-bit original as each tensor is read (`Source.get`): *W* + strength × scale × *B A*. Converting the GGUF files instead
would compress weights that already lost precision.

The strength isn't in a LoRA file. `measure_strength` downloads one tensor of the publisher's 8-bit GGUF, subtracts the
original, and solves for the strength. If more than 0.1% of the tensor can't be explained by the LoRA, the published model
differs in other ways too, and it stops. A LoRA that edits something without a counterpart in the model is refused.

### Sample text

`calibration` makes 250 rows of 2,048 tokens from exllamav3's texts: encyclopedia articles, web pages, code, technical
text and other languages. About 15% are random tokens, so that rarely used parts are measured as well. Ten more rows are
held out for the final check. The texts are downloaded with a fixed checksum and are not part of this repository.

### One layer at a time

`Walker` builds the model without weights and loads one decoder layer at a time, so GPU memory never has to hold the model.
What passes between layers is kept in RAM, in three versions:

| Name | Text | Went through |
|---|---|---|
| `states` | sample text | converted layers |
| `plain` | held-out text | original layers |
| `quant` | held-out text | converted layers |

For each layer: load it, run `states` to measure *H*, run `plain` through the original, convert every matrix and put the
result into the layer, then run `states` and `quant` through the converted layer. So **each layer is tuned on what it will
really receive**, including the errors of the layers before it. The gap between `plain` and `quant` is logged after every
layer as `held-out state error`; a jump there points to the layer that went wrong.

### The rest

- **Output layer:** the same method at 6 bits, because its errors go straight into the choice of the next word. It is worked
  on in pieces of 32,768 columns (`COLUMNS`) and padded to a multiple of 128.
- **Image part:** 4 and 8 bits, in the format of Meta's INT4 release, not in EXL3. xe-serve turns images off when this part
  is EXL3, but it reads this format next to EXL3 text layers. `compact_vision` takes 32 numbers at a time with their own
  scale and tries eight ranges to find the one with the least error. No sample images are used. For Muse Glimmer this takes
  1.57 GiB of GPU memory instead of 3.58, with the same error as Meta's version (0.0056 and 0.0055 for the 4-bit matrices).
- **Input table and norms:** stay 16-bit. The table takes 2.5 GiB; `XE_EMBED_HOST=1` keeps it in RAM instead, with the same
  results.
- **Drafter:** Muse Glimmer 1.5 30B also gets Meta's drafter, downloaded with the model. It isn't converted.

`publish` puts the pieces into numbered files, writes `quantization_config.json` and the other configs, and
`conversion.json` last. That file marks a finished model: with it, `engine.py prepare` does nothing.

## Stopping, resuming and driver failures

Everything unfinished is in `<model>/.convert/`:

| File | Content |
|---|---|
| `recipe.json` | The settings. Other settings are refused until the folder is deleted |
| `layer-NNN.safetensors`, `head.safetensors` | Finished parts |
| `resume.safetensors` | `states`, `plain` and `quant`, and the next layer (about 7 GB) |

Files are written under another name and renamed when complete, so a crash never leaves half a file. After a stop, finished
layers are read back and only run, not converted again.

Under WSL2 with an Arc Pro B60, the driver refused memory after about 20 minutes of work although more than half of it was
free. We don't know why; a new process could always go on. So `supervise` starts a fresh process after 10 minutes of work
(`SHIFT`), and also when memory was refused. It gives up after three failures in a row without progress.

Three more things to know when changing this code:

- PyTorch's XPU build can be wrong without an error: in 2.16, `flip()` on a slice returned bad data on an Arc. That is why
  `tests/gpu/convert.py` also checks the PyTorch operations the converter relies on.
- Factorisations run on the CPU on purpose.
- `Walker.run` retries with smaller batches when memory is short, but never in the measuring pass. Repeating a batch there
  would count its rows twice.

## Checking the result

`compare` runs the held-out text through the original and the converted output layer. `conversion.json` has the result:

| Field | Meaning | Muse Glimmer 1.5 30B Uncensored, 4 bits |
|---|---|---|
| `same_top_word` | How often both choose the same next word | 0.961 |
| `kl` | Distance between their predictions, 0 = the same | 0.015 |
| `perplexity_original` → `perplexity_converted` | How well each predicts the text, lower is better | 5.60 → 5.64 |

Measured on 20,470 tokens on 2026-12-23. This doesn't cover the image part. For that, pictures with known
contents (two tables, a chart, shapes) were read with the image part at 16 bits and in the compact format, and
both got the same answers right.

Before a release, or after changing `exl3.py`:

```bash
./tests/run.sh                    # no GPU
./tests/gpu/run.sh convert        # random matrices through search, file format and back
```

Not tested yet (2026-12-27): one run from start to finish that includes the image part. The model above got its image part
in a separate step, with the same code.

## What it costs

On an Arc Pro B60, for Muse Glimmer 1.5 30B at 4 bits:

| | |
|---|---|
| Time | about 3 hours; 190-230 s per layer |
| GPU memory | up to 10 GiB, but nothing else should use the card |
| Disk | 55.5 GiB of originals (can be deleted afterwards), 16.7 GiB for the result, 7 GiB for the tools, 7 GB while it runs |
| Result | 128K context with images and the drafter fits on 24 GB |

## Adding another model family

Only families in `CONVERTS` (`repo.py`) are offered, because a wrong conversion can look fine until someone uses it.

1. **Check that it can work:** a dense model that `transformers` can build, matrix sizes in multiples of 128, and an engine
   that reads EXL3 for it.
2. **Try a few layers** with `exl3.py … --layers 2` and look at the errors in the log.
3. **Look at the exceptions:** which parts must stay 16-bit, how the image part may be stored (`vision_bits` knows Muse
   Glimmer only), and whether `compare` applies the model's own scaling of the output.
4. **Convert it completely**, load it, and test chat, tools, images and a long prompt.
5. **Then** add it to `CONVERTS`, with a test.

Mixture-of-experts models such as Qwen4 need more than that. Each expert sees only the few tokens sent to it, so 250 rows
are too little to measure some of them, and `Capture` finds only ordinary linear layers, not experts stored as one block.
