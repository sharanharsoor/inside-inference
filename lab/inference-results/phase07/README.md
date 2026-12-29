# Phase 7 evidence

These files accompany [Where does the work go?](../../inference-learning-workbook/phase-07-advanced-inference.md). The offline [verification replay](../../inference-learning-workbook/assets/phase-07/replay.html) uses decoded tokens from the two recorded CPU runs.

## Scope of the observations

We ran the local SmolLM2-135M-Instruct checkpoint on CPU in float32 with PyTorch 2.12.1 and Transformers 5.17.0. The model helper used two CPU threads. The prior Phase 3 tokenizer record reports revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`, and all 38 chat token IDs agreed. The Phase 4 model manifest identifies `mlx-community/Qwen2.5-0.5B-Instruct-4bit` at `a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3`. The local header audit read the Qwen configuration and Safetensors header. We did not independently check the downloaded content against the original repositories.

- [Model results](model-lab.json) contain the reference attention check, output projection split, three QKV rounding variants, ordinary greedy traces and draft verification traces. A second run added decoded token pieces. Every previously recorded numerical and token result agreed between runs.
- [Weight file](weight-file.json) accounts for the 278,064,920 bytes of one Qwen Safetensors file. The KV transfer section uses assumed two-byte elements and 10 GiB/s link throughput.
- [Verifier tests](tests.txt) cover nine cases including first disagreement, partial agreement, an extra token on success, output limits and stopping. The standalone [probability calculation](probabilities.json) checks one sampled position with exact rational arithmetic.
- [Quantization](quantization.json), [speculation](speculation.json) and [transfer](transfer.json) are deterministic teaching calculations with assumptions in each file. They contain no device timing measurements.

## Decision

For the copied text, five ordinary target calls were avoided. For the explanation, one was avoided. Both paths recomputed full prefixes and emitted identical token IDs for these prompts. This evidence supports checking the intended workload before deploying speculative decoding. It does not establish a wall-clock speedup.

The GPU extensions require other hardware. CUDA graph replay, packed-kernel speed, on-engine speculative performance, multi-device collectives and live KV transfer remain unmeasured. No production service or credential was needed.

## Stored KV precision and cached verification

The [precision trial](kv-precision.json) contains the 73-token shared prefix, complete prompt IDs, storage and file sizes, twelve quality checks and 72 timed CPU requests. The baseline produced four single-word instruction misses and only one factually correct color. Every stored representation reproduced these same outputs. Reported savings apply to stored bytes. All restores reconstructed a float32 working cache. Host activity was substantial.

The [cached verification trial](cached-draft.json) adds one unmeasured warm-up pair and six timed pairs per prompt. The [initial run](cached-draft-positive-crop.json) used a positive retained-length argument for cropping. The installed runtime reported that form deprecated. We updated the code to discard a negative count of unwanted positions and repeated the experiment. Both runs agreed on every generated ID and the direction of all paired latency comparisons. The chapter uses the updated run alone.

These are single-process CPU observations. They do not establish GPU memory consumption, packed execution speed, multi-device transport or server-level performance.
