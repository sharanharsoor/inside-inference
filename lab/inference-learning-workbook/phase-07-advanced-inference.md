# Phase 7. Where does the work go?

[Phase 5](phase-05-kv-cache.md) gave us a way to count KV blocks. [Phase 6](phase-06-sglang.md) asked which requests can reuse a prefix. Now imagine a fresh prompt arrives. Nothing matches. The model has to read every input token. What could we still save?

We will follow one familiar question through the machine. **Explain how a hash table handles collisions.** The first token in [Phase 3](phase-03-inference-foundations.md) was `A`. This time, see how much can change underneath that one letter.

```text
38 prompt tokens
       |
       v
Read model weights      Can fewer bits preserve the same predictions?       7.2
       |
       v
Run attention           Can the result survive a different order of work?   7.3
       |
       v
Choose the next token   Can one call commit several tokens?                 7.4
       |
       v
Continue on a worker    What must move if another device takes over?        7.5
```

The CPU path uses two checkpoints for two distinct questions. We can change the numbers inside [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and run real predictions. We can also open the [4-bit Qwen checkpoint](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit) from Phase 4 and account for every byte on disk. Comparing the two models' answer quality would tell us little about quantization because almost everything else differs.

**Reading path.** Start with 7.1 through 7.5. Each section contains the observed result, so you can follow the investigation without installing anything. Section 7.6 is a separate plan for a CUDA host. Then take the scheduling question into [Phase 8](phase-08-llm-d.md).

## 7.1 Set up a repeatable experiment

Open a terminal in the workbook directory, the one containing this chapter and `assets/`. Set `LEARN_ROOT` to your existing lab directory if you used another location. Each run gets its own output directory.

```bash
export WORKBOOK_DIR="$PWD"
export LEARN_ROOT="$HOME/Projects/learning/inference-lab"
export PHASE3="$LEARN_ROOT/inference-foundations"
export ENGINE_LAB="$LEARN_ROOT/engine-lab"
export LAB7="$WORKBOOK_DIR/assets/phase-07"
export PY3="$PHASE3/.venv/bin/python"
mkdir -p "$LEARN_ROOT/phase-07"
export RUN7="$(mktemp -d "$LEARN_ROOT/phase-07/run-XXXXXX")"
printf 'Saving this run under %s\n' "$RUN7"
python3 -B "$LAB7/test_verification.py" -v
```

The nine tests exercise the verifier before we let a model drive it. One deliberately puts a correct guess **after** an incorrect guess. We will see why the verifier must throw both away. The tests, the sample probability calculation and the file reader need only Python 3.9 or newer.

The following single invocation runs the numerical experiments for this chapter. The helper loads one local checkpoint with eager attention on CPU. It checks the 38 prompt IDs against the original tokenizer evidence and uses two CPU threads. QKV modifications live in this process only. After restoring the original weights it recomputes the next-token distribution and checks it against the baseline.

```bash
test -x "$PY3" && test -f "$PHASE3/evidence/tokenization.json" &&
  test -f "$PHASE3/model/model.safetensors" &&
  HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 "$PY3" -B "$LAB7/model_lab.py" \
    --phase3 "$PHASE3" --out "$RUN7/model-lab.json"
```

If the command produces no output, one of the prerequisite checks failed. Revisit the Phase 3 download and tokenization checkpoints. This lab needs neither an API key nor a listening server. The reference run used CPU float32, PyTorch 2.12.1 and Transformers 5.17.0. The local tokenizer record identifies revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`. The helper validates the token IDs. That check alone cannot authenticate the weight file.

**Testable predictions.** Rounding may leave the winning token unchanged while shifting its probability. Changing only the order of softmax accumulation should give nearly the same answer. A draft using phrases from the prompt should help repeated text more than a fresh explanation. To challenge those predictions, inspect the complete distribution difference, compare all 64 coordinates of one attention result, and count every proposal that survives verification.

## 7.2 A four-bit model still needs more than four bits per weight

### First, round eight numbers by hand

Imagine a row of eight weights ranging from −1 to 1. We give their magnitudes seven nonzero levels on either side of zero. The step size is 1/7 in this symmetric four-bit example. A weight of 0.08 rounds to code 1, which decodes to about 0.143. An eight-bit symmetric code uses 127 positive levels, so the same weight decodes to about 0.079.

```bash
python3 -B "$WORKBOOK_DIR/assets/distributed-labs/optimization_models.py" quantization \
  > "$RUN7/quantization.json"
python3 -m json.tool "$RUN7/quantization.json"
```

| Representation | Ideal packed bytes for 8 values | Mean squared error on these weights |
|---|---:|---:|
| Symmetric 8-bit | 8 | 0.00000282 |
| Symmetric 4-bit | 4 | 0.00121403 |

One outlier matters. If a row's largest magnitude becomes 100, the four-bit step rises to 100/7. Every other weight of magnitude at most 1 then rounds to zero. Giving smaller groups their own scales can confine the damage to one group, at the price of storing more scales.

### Then ask the actual model a question

Open the `precision` section of the model run. To keep the experiment controlled, only the query, key and value projections change. The 30 layers contain 16,588,800 such weights in total. The projection math is 30 × (576 + 192 + 192) × 576, using the grouped-query layout from Phase 3. Each combination begins with the same original values.

```bash
python3 - "$RUN7/model-lab.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
print(json.dumps(data["precision"], indent=2))
PY
```

| Rounding of Q, K, V | Number of scales | Winning token | P(A) | Total variation |
|---|---:|---|---:|---:|
| Original, loaded as float32 | 0 added | A | 55.53% | 0 |
| 8-bit, one scale per 576 weights | 28,800 | A | 52.12% | 0.0377 |
| 4-bit, one scale per 576 weights | 28,800 | A | 78.48% | 0.2671 |
| 4-bit, one scale per 64 weights | 259,200 | A | 46.81% | 0.1994 |

Total variation is half the sum of absolute probability differences across the whole vocabulary. It tells us how much mass must move to turn one distribution into the other. Reading the first letter alone hides the change. **The largest probability of A came from the distribution furthest from the reference.** Confidence in one token cannot tell us whether the explanation is accurate.

Reducing the group size from 576 to 64 required nine times as many scale values and reduced weight error on these tensors. We used *simulated quantization*. We round, rescale and run in float32. The program keeps original copies and reconstructs floating-point matrices. It measures prediction sensitivity. It supplies no evidence of lower runtime memory use or faster integer kernels.

### Open the actual four-bit file

The Phase 4 model supplies a different kind of evidence. Its [Safetensors header](https://github.com/safetensors/safetensors/blob/main/README.md#format) records each tensor's data type, shape and byte offsets. The reader checks contiguous offsets against the file length and validates shapes for the packed matrices and their group parameters.

```bash
python3 -B "$LAB7/weight_file.py" --model "$ENGINE_LAB/models/qwen05-mlx" \
  > "$RUN7/weight-file.json" && python3 -m json.tool "$RUN7/weight-file.json"
```

| Component in this one file | Bytes |
|---|---:|
| Packed integer weights | 246,980,608 |
| Group scales | 15,436,288 |
| Group biases | 15,436,288 |
| Other parameters | 143,104 |
| Header and length field | 68,632 |
| **Total** | **278,064,920** |

Follow just one projection. Its shape on disk is `[896, 112]` with unsigned 32-bit words. Each word carries eight four-bit codes, so the logical row has 112 × 8 = 896 values. Each group of 64 values has one 16-bit scale and one 16-bit bias. This layout matches [MLX affine quantization](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html).

```text
One group of 64 weights
[      32 bytes of packed codes      ][ scale, 2 B ][ bias, 2 B ]
                36 bytes × 8 bits / 64 values = 4.5 bits per value
```

Those 4.5 bits apply to the grouped weights with their scales and biases. The table also counts the remaining parameters and file header separately. A repository download includes other files such as the tokenizer. A running engine also reserves working memory and KV storage. In particular, changing the bits used for weights leaves the KV element size a separate deployment decision.

**Check yourself.** If two identical next tokens count as a pass, which differences did the test miss? What additional data would you need before choosing a four-bit checkpoint for serving? Try a task-specific evaluation set, full outputs, memory measurements and the supported hardware path in the [vLLM quantization guide](https://docs.vllm.ai/en/latest/features/quantization/).

### 7.2B. Can a smaller KV file make the answer arrive sooner?

Return to the [Phase 5 timing lab](assets/phase-05/transfer-timing.md). One stored prefix can answer several new questions. At 512 positions, reading and checking the saved bytes consumed a significant part of the restore time. Try reducing those bytes while leaving the model's weights alone.

Here the same four requests ask about the colors of objects in an inventory. Tokenize each entire chat, find the longest initial sequence of token IDs shared by all four, and export just that prefix. There are 73 shared positions and eight new positions per question in this run. The first token that differs names the object.

```text
Shared state in memory, float32
           |
           +--> float32 on disk --> read -----------------+
           +--> float16 on disk --> read and widen --------+--> same float32 model
           +--> INT8 on disk -----> read and rescale ------+    eight new input IDs
                                                               greedy response
```

We change only the representation of the stored prefix. For INT8 we divide each 64-coordinate K or V vector by its own scale, the largest absolute value divided by 127. Round and clamp to [−127, 127]. A zero vector uses scale 1. Store one four-byte float32 scale with the 64 one-byte codes. Multiplying by that scale reconstructs an approximation. This costs 68 bytes per vector against 256 bytes for the original, a 73.44% reduction in tensor payload. Float16 uses 128 bytes.

Use the section 7.1 environment variables. The [precision helper](assets/phase-07/kv_precision.py) calls the Phase 5 bundle utilities and removes the temporary files after measurement. Keep the two asset directories together.

```bash
HF_HUB_OFFLINE=1 "$PY3" -B "$LAB7/kv_precision.py" \
  --phase3 "$PHASE3" --out "$RUN7"
```

Each format gets a warm-up on every question. Then the runner tries all six orders of the three formats for each question. This gives 24 timed responses per format and 72 in all. The same SmolLM2 model stays loaded on CPU with two threads. Every request begins with a newly restored prefix. Timing includes manifest lookup, reading, digest verification, deserialization, conversion, cache reconstruction and greedy generation. It excludes model loading, the original prefill, export, tokenization and rendering text.

| Stored KV | Tensor payload | Safetensors file | Median restore | Median first ID | Median full run | IDs per timed second |
|---|---:|---:|---:|---:|---:|---:|
| Float32 | 3,363,840 B | 3,368,712 B | 2.14 ms | 23.94 ms | 83.64 ms | 66.87 |
| Float16 | 1,681,920 B | 1,686,752 B | 1.56 ms | 23.35 ms | 83.06 ms | 69.40 |
| Scaled INT8 | 893,520 B | 903,176 B | 1.45 ms | 23.72 ms | 82.54 ms | 69.00 |

The manifest adds about 1 KiB per file. The process spent 260.66 ms loading the model after tokenizer and identity setup. Its first prefix prefill took 139.56 ms. These are one-time observations in an existing environment. The file cache was warm, the machine was busy, and the run did not measure cold storage. The ID rate divides all emitted IDs, including EOS, by the sum of sequential measured request times.

**What did we save?** INT8 cut about 0.69 ms from median restoration, with roughly 83 ms per complete response. The full-run ranges overlapped widely, from 73.63 to 147.46 ms for float32 and 73.93 to 142.10 ms for INT8. The one-minute host load average was about 22 at the start and 20 at the end. The strongest result is the byte reduction. There is insufficient evidence to choose a serving configuration by speed.

All representations expand back to 3,363,840 bytes of logical float32 KV before the suffix is processed. Peak process memory can include temporary copies. These measurements give no reduction in the model's working cache or peak resident memory.

#### Check the answer before claiming success

```bash
python3 - "$RUN7/kv-precision.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
for name, rows in r["quality_warmups"].items():
    print(name)
    for row in rows:
        print(row["object"], row["expected"], repr(row["generated_text"]),
              "same IDs", row["same_ids_as_fp32"], "exact", row["exact_color"],
              "first-step TV", round(row["first_distribution_tv"], 6))
PY
```

Every timed run reproduced its format's warm-up token IDs. Across the four questions, all three formats produced the same answers. They also reproduced the same errors.

| Object | Required single word | Actual response in all three formats |
|---|---|---|
| Cube | blue | The cube is blue. |
| Chair | white | The chair is blue. |
| Jacket | orange | The jacket is purple. |
| Ball | red | The ball is blue. |

All four responses missed the exact single-word instruction. Only the cube had the correct color even if we ignore sentence formatting. The baseline already exhibited these errors. Compressing the stored tensors preserved the behavior on this small test. It cannot tell us whether the model would reliably answer other questions. Even with identical token IDs, the largest first-step total variation from float32 was about 0.000117 for float16 and 0.003505 for scaled INT8.

This is a teaching implementation for stored state. [Transformers cache strategies](https://huggingface.co/docs/transformers/en/kv_cache) and [vLLM's quantized KV cache](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/) have distinct execution paths and supported formats. [KIVI](https://arxiv.org/abs/2402.02750) studies how keys and values respond to different grouping choices. We used the same simple per-vector scheme for both here.

## 7.3 Attention in pieces

Our prompt has 38 positions. Take the final query in head 0 of layer 0. All 38 positions are visible to this query because it sits at the end of the causal prefix. Both K and V for its KV head have shape `[38, 64]`. Each score is a dot product of the query with a key divided by √64. Softmax gives 38 weights, and a weighted sum of the values returns one 64-coordinate vector.

What if we could only hold eight scores at once? A tempting shortcut is to normalize each group of eight and average the five answers. That gives a group of tiny scores as much influence as a group of high scores and mishandles the six-position tail.

```text
Keys and values for one final query
[0...7]  [8...15]  [16...23]  [24...31]  [32...37]
   |         |          |          |           |
   v         v          v          v           v
  (m,d,u) -> update -> update -> update -> update -> u / d
                                new maximum
```

The state is the largest score so far `m`, the sum of exponentials `d`, and the unnormalized weighted value vector `u`. Subtracting the maximum before exponentiating keeps the numbers manageable. If a later tile raises the maximum, the previous contributions must be expressed on the new scale.

```text
m_new = max(m, maximum score in this tile)
r     = exp(m - m_new)
d_new = r × d + sum(exp(score - m_new))
u_new = r × u + sum(exp(score - m_new) × value)
```

The two sums cover only the current tile. Start with a maximum of negative infinity, a zero denominator and a zero vector. Divide just once after the final update.

```bash
python3 - "$RUN7/model-lab.json" <<'PY'
import json, sys
attention = json.load(open(sys.argv[1]))["attention"]
for row in attention["tile_checks"]:
    print("tile", row["tile"], "steps", row["steps"], "max error", row["max_error_vs_eager"])
    for piece in row["trace"] or []:
        print("   ", piece)
PY
```

| Tile width | Updates for 38 positions | Largest absolute difference from eager output |
|---:|---:|---:|
| 1 | 38 | 1.49 × 10⁻⁸ |
| 8 | 5 | 1.49 × 10⁻⁸ |
| 16 | 3 | 1.49 × 10⁻⁸ |
| 38 | 1 | 2.98 × 10⁻⁸ |

On the fourth eight-position tile the maximum rose from 3.19737 to 3.34513. The older denominator and numerator were multiplied by about 0.863 before adding the new terms. This is why the pieces could be joined. The measured reference was the input to the model's attention output projection, captured through a PyTorch hook. The script also checks a dense calculation against that reference.

This CPU exercise reproduces the online normalization idea in [FlashAttention](https://arxiv.org/abs/2205.14135). Python still holds the underlying tensors in memory. We have checked arithmetic for one row. Measuring memory traffic, GPU kernel selection or throughput would require a separate profiler run.

| Question | Relevant mechanism |
|---|---|
| Can we reduce intermediate attention reads and writes? | Tiling and online normalization in FlashAttention |
| Where are the KV positions stored as a sequence grows? | Block mappings in [PagedAttention](https://arxiv.org/abs/2309.06180) |
| Which prefixes already have usable KV state? | Prefix indexing such as [RadixAttention](https://arxiv.org/abs/2312.07104) |
| Can multiple future positions be checked at once? | Speculative decoding in the next section |

The word *attention* also appears in Flash Linear Attention. Its [project](https://github.com/fla-org/flash-linear-attention) covers linear and recurrent architectures. The calculation above specifically uses conventional softmax attention. It cannot explain a Gated DeltaNet kernel's speed or validate a fallback library on another architecture.

## 7.4 When can one call produce several tokens?

In Phase 3 we predicted `A`, appended it, and called the model again to get ` hash`. That dependency remains. But if we can guess the next few tokens cheaply, the target model can score the entire proposed continuation in a single causal forward pass. Each position may see earlier guesses. That fact both enables the trick and explains its limit.

[Step through the actual verification traces](assets/phase-07/replay.html). Select the copying prompt first, then the explanation. Each step is one target call. The bundled replay starts on call 4, the first proposal in both runs. To build another copy from your own run, use the command below and open the resulting file in a browser.

```bash
python3 -B "$LAB7/build_replay.py" "$RUN7/model-lab.json" "$RUN7/replay.html"
```

### How the draft works

The helper searches the existing token IDs for an earlier occurrence of the most recent two to five tokens. It proposes up to four tokens that followed that occurrence. This is a simple n-gram lookup. It uses no second neural model. A shared phrase can give a useful guess even if the entire prompt has never been seen before.

The target scores the prefix plus the proposal in one pass. For a draft of length four the script reads five greedy predictions. The first is taken at the last position of the known prefix, the fifth at the last proposed position. A full match earns a bonus prediction. At the first disagreement, commit the verified prefix and the target's correction, then discard the remaining guesses. Their scores depended on a prefix we will never emit.

```text
Copying, verification call 4
known prefix       The red fox
proposed                       jumps    over    the    brown
target                         jumps    over    the    brown    dog
action                         keep     keep    keep   keep     bonus

Explanation, verification call 4
known prefix       A hash table
proposed                       handles    collisions    .
target                         ,          ...           ...
action                         correct    discard       discard
```

The final line is instructive. The word `collisions` even matched at a later position in this run, but its target score assumed `handles` had been accepted. Once the model chooses a comma, that continuation loses its justification.

```bash
python3 - "$RUN7/model-lab.json" <<'PY'
import json, sys
for example in json.load(open(sys.argv[1]))["greedy"]:
    print(example["prompt"])
    print("Answer", repr(example["answer"]))
    for index, step in enumerate(example["speculative"]["trace"], 1):
        print(index, repr(step["proposal_text"]), "=>", repr(step["committed_text"]),
              step["action"], "kept", step["matched"], "discarded", step["discarded"])
PY
```

| Observed CPU run | Copy a repeated sentence | Explain a hash table |
|---|---:|---:|
| Emitted tokens, including stop if reached | 10 | 16 |
| Ordinary target calls | 10 | 16 |
| Target calls with proposals | 5 | 15 |
| Accepted / proposed | 5 / 5 | 1 / 9 |
| Ordinary input positions processed | 555 | 728 |
| Input positions with proposals | 274 | 685 |
| Identical emitted token IDs | Yes | Yes |

The copying run ended with an end-of-message token. The explanation hit the 16-token cap. Its 14th verification call proposed `, also`, accepted the comma, and replaced ` also` with ` is`. One accepted token saved one target call. This is a useful mechanical success and a weak case for acceleration.

**Why we count calls without promising speed.** Both paths deliberately recompute full prefixes, with `use_cache=False`. A longer call can cost more. Real engines maintain KV state, schedule multiple requests, and may need to undo provisional positions. Fewer calls on two prompts give no timing measurement, serving guarantee or general quality estimate. Inspect [the verifier](assets/phase-07/verification.py) and [the model runner](assets/phase-07/model_lab.py) to see exactly what was counted.

### What changes with sampling?

Greedy decoding takes the highest-scoring token. To preserve a probability distribution while sampling, always taking that winner would be wrong. A one-position example makes the correction precise. In the [original speculative decoding algorithm](https://proceedings.mlr.press/v202/leviathan23a.html), let the target distribution be `p` and the proposal distribution be `q`. For a sampled proposal `x` with positive draft probability, accept with probability `min(1, p(x)/q(x))`. After rejection, sample from the normalized positive part of `p - q`.

```bash
python3 -B "$LAB7/verification.py" > "$RUN7/probabilities.json"
cat "$RUN7/probabilities.json"
```

| Mass | Token A | Token B | Token C |
|---|---:|---:|---:|
| Target p | 0.5 | 0.3 | 0.2 |
| Draft q | 0.2 | 0.7 | 0.1 |
| Accepted directly | 0.2 | 0.3 | 0.1 |
| Added after rejection | 0.3 | 0 | 0.1 |
| Final | 0.5 | 0.3 | 0.2 |

The draft overproduces B, so only 3/7 of proposed B tokens survive. The rejected probability mass is 0.4. Three quarters of it must go to A and one quarter to C. The program uses exact fractions to check the final distribution. This separate arithmetic example makes no claim about sampling support in a running engine.

### When does the extra work pay for itself?

```bash
python3 -B "$WORKBOOK_DIR/assets/distributed-labs/optimization_models.py" speculation \
  > "$RUN7/speculation.json"
python3 -m json.tool "$RUN7/speculation.json"
```

With four proposals and independent acceptance probability `a`, the expected number committed per pass in this toy is `1 + a + a² + a³ + a⁴`. The first unit is the correction or bonus token, assuming sufficient output budget. At `a = 0.4`, expect 1.6496 committed tokens. Assume verification costs 1.3 ordinary token steps. Four draft tokens at 0.05 steps each bring the total to 1.5. The modeled ratio is 1.10. Raise the draft cost to 0.20 each and the ratio drops to 0.79. The same acceptance assumption now loses. Real acceptance can vary sharply with position and workload.

### 7.4B. Can fewer target calls take longer?

The earlier test recomputed complete prefixes to make verification easy to inspect. A real decoder already saves previous positions. Repeat the same two prompts with a live Transformers `DynamicCache` on both paths. Now a wrong proposal leaves an actual problem behind. The target computed K and V for tokens the model will never say. What happens to their state?

Before each ordinary decode step, the cache contains all committed positions except the last selected token. That pending token is the next input. With speculation, append the guesses to the same input and score all those positions in one target call. Only the pending token and the accepted part of the guesses can stay in KV. Crop the rest. The correction or bonus becomes the next pending input.

```text
Explanation, call 4
40 positions already cached
   + 1 pending token (" table")
   + 3 guesses (" handles", " collisions", ".")
 = 44 provisional positions

The target wanted a comma immediately after " table".
Remove the 3 guessed positions. Retain 41. Carry "," to the next call.
```

Run 7.1 first so the uncached reference file exists. The [cached decoder](assets/phase-07/cached_draft.py) checks the reference token IDs after every run and checks the cache length after every correction.

```bash
HF_HUB_OFFLINE=1 "$PY3" -B "$LAB7/cached_draft.py" \
  --phase3 "$PHASE3" --reference "$RUN7/model-lab.json" --out "$RUN7"
python3 - "$RUN7/cached-draft.json" <<'PY'
import json, sys
for case in json.load(open(sys.argv[1]))["cases"]:
    print(case["prompt"])
    for index, row in enumerate(case["trials"][0]["draft"]["trace"], 1):
        if row["draft"]:
            print("call", index, "before", row["before"], "fresh", row["fresh"],
                  "temporary", row["tentative"], "discarded", row["discarded"],
                  "remaining", row["after"])
    print("paired savings in ms", [round(t["paired_savings_ms"], 2) for t in case["trials"]])
PY
```

The benchmark warmed both paths once per prompt, then ran six pairs, alternating which went first. Each run started with an empty cache. The same model instance, two CPU threads, 16-token cap, greedy policy and stopping rule were used throughout. Each timer starts before creating the cache and ends after the last selection. Prompt tokenization and model loading occur outside the timer. Each path emits ten IDs on the copy prompt and sixteen on the explanation. We include the stop token when present.

| Workload and path | Calls | Fresh positions | Discarded KV positions | Median first ID | Median full time | IDs per timed second |
|---|---:|---:|---:|---:|---:|---:|
| Copy, ordinary | 10 | 60 | 0 | 25.93 ms | 114.78 ms | 88.05 |
| Copy, draft | 5 | 60 | 0 | 26.87 ms | 84.76 ms | 117.94 |
| Explain, ordinary | 16 | 53 | 0 | 25.49 ms | 164.94 ms | 97.91 |
| Explain, draft | 15 | 61 | 8 | 25.60 ms | 189.76 ms | 85.36 |

**Copying won all six pairs.** All five guesses survived. The two paths each processed 60 positions. The speculative path grouped some of the work into larger calls and used half as many target calls. The median paired saving was 28.08 ms. The first ID arrived at a similar time because the first useful proposal appeared on call four.

**Explaining lost all six pairs.** Only one of nine guesses survived. Calls 4, 10 and 14 discarded three, four and one positions respectively. The speculative path processed eight extra positions to save just one target call. The median paired penalty was 21.88 ms. Within the speculative loop the median total time for lookup was 0.19 ms, and verification plus cropping took 0.35 ms. The target and argmax region, including input tensor setup, took 189.11 ms versus 164.67 ms ordinarily. The dominant measured difference lay in target execution.

**What about memory?** On call four of the explanation, three extra temporary positions corresponded to 138,240 logical bytes at 46,080 bytes per position. The maximum sequence length over the entire answer still reached 53 KV positions in both paths. The copy case reached 60 positions in both. A cropped tensor may retain underlying storage, so these are logical extents. They cannot establish physical allocator usage.

These were sequential, instrumented CPU loops on a machine with other activity. Both matched the complete uncached reference IDs. The ID rates exclude time between calls to the benchmark and do not measure concurrent service capacity. The directional result on these two prompts suggests testing separately on workloads with different acceptance patterns. A production implementation has a different scheduler, kernels and cost of verification.

## 7.5 What must move between workers?

Consider the next operation after attention. Nine query heads produce 576 features per position. The output projection mixes those features into another 576. If we distribute the input features over three workers, does each one produce a smaller complete answer?

### A real projection with three local parts

```text
38 positions × 576 features                  W is stored [output, input]

first 192 features    × first 192 columns of W, transposed  -> partial 1
middle 192 features   × next  192 columns of W, transposed  -> partial 2
last 192 features     × last  192 columns of W, transposed  -> partial 3
                                                                 |
                              complete [38,576] result = sum of all three
```

```bash
python3 - "$RUN7/model-lab.json" <<'PY'
import json, sys
print(json.dumps(json.load(open(sys.argv[1]))["attention"]["output_projection"], indent=2))
PY
```

Each partial has the full output shape `[38, 576]` and occupies 87,552 bytes in float32. The first partial alone differed from the reference by up to 2.509. Adding all three brought the maximum absolute error down to about 0.000000715. This split works because matrix multiplication is linear in the input. A bias, if present, would need to appear only once in the sum.

This is a local demonstration of one tensor-parallel decomposition. If every device needs the sum, a collective such as [sum all-reduce](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) can deliver it. The 87,552 bytes describe each array's contents. Network traffic depends on topology and collective algorithm. No distributed collective ran in this exercise.

| Parallel strategy | What is divided | What may have to move |
|---|---|---|
| Tensor | A matrix operation across workers | Partial results or activations |
| Pipeline | Groups of layers | Activations between stages |
| Data | Independent requests among replicas | Work assignments and responses |
| Expert | Experts inside a mixture-of-experts layer | Token representations to and from selected experts |
| Prefill / decode | Prompt processing and generation | KV state and request metadata |

The [vLLM parallelism guide](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/) describes supported layouts. [Megatron-LM](https://arxiv.org/abs/1909.08053) is a useful introduction to splitting matrix operations. The rows above can coexist in one deployment.

### Moving a prompt's state

Suppose a worker already holds a 2,048-position prefill. A second worker has the same model loaded. Can it continue immediately? It needs the corresponding attention state or must reconstruct it. Assuming dense, uncompressed two-byte KV elements for the Phase 4 architecture, count the data once.

```text
2 arrays × 24 layers × 2 KV heads × 64 values × 2 bytes = 12,288 bytes per position
2,048 positions × 12,288 bytes = 24 MiB
24 MiB / (10 × 1,024 MiB/s) = 2.344 ms for the payload alone
```

The 2,048 positions illustrate capacity at the earlier lab limit. A request at that limit needs additional context allowance before generating more tokens. The assumed link rate is in **GiB/s**, which differs from network specifications in gigabits per second.

```bash
python3 -B "$WORKBOOK_DIR/assets/distributed-labs/optimization_models.py" transfer \
  > "$RUN7/transfer.json"
cat "$RUN7/transfer.json"
python3 - "$RUN7/weight-file.json" <<'PY'
import json, sys
for row in json.load(open(sys.argv[1]))["ideal_transfer"]:
    print(row)
PY
```

| Geometry | Positions | Dense KV | Ideal payload time at 10 GiB/s |
|---|---:|---:|---:|
| Phase 4 Qwen, 24 layers, 2 KV heads, width 64 | 1,024 | 12 MiB | 1.172 ms |
| Same | 2,048 | 24 MiB | 2.344 ms |
| Larger illustrative case, 24 layers, 8 KV heads, width 128 | 8,192 | 768 MiB | 75 ms |

All three assume two bytes per element. The last case grows by a factor of 32 relative to the middle one. Four times as many positions, four times as many KV heads, twice the width. The values are arithmetic estimates. A connector may transfer whole blocks, cached portions, or a compressed representation. Copies, setup, waiting, contention and overlap change the time visible to the user.

In Phase 5 the 65th position required a fifth 16-position block. Dense data for 65 positions is 780 KiB. Five full blocks reserve 960 KiB. A connector that ships all five blocks can move more bytes than one that ships occupied positions only. Ask which quantity a metric counts before using it.

**Decision exercise.** A remote decode worker saves an estimated 6 ms of waiting. Setup takes 2 ms, and 24 MiB of state must cross a 10 GiB/s link with no overlap. The predicted advantage is about 1.66 ms. At 2 GiB/s, transfer alone takes 11.72 ms and the choice reverses. The [DistServe paper](https://arxiv.org/abs/2401.09670) explains the motivation for independently provisioning these stages. The numbers here belong to our hypothetical queue.

## 7.6 Optional experiments on dedicated GPU hardware

These exercises are open. The CPU run above establishes neither CUDA graph replay nor production speculative performance nor multi-GPU scaling. On the Mac, go straight to 7.7 after reading the hypotheses.

### Compare eager execution with graph replay allowed

A CUDA graph can replay a captured sequence of device operations, potentially reducing repeated host launch overhead. Stable shapes and buffer addresses matter. A runtime can capture some parts of a computation and leave others eager. [vLLM's graph design](https://docs.vllm.ai/en/latest/design/cuda_graphs/) distinguishes capture and replay from compilation. An eager-versus-default comparison may change more than one setting.

On an isolated Linux CUDA machine with your Phase 4 installation, repeat 7.1's directory setup in Terminal A. In Terminal B point `RUN7` at the exact same directory that A printed. Both terminals need the following environment variables.

```bash
export CUDA_PYTHON="$ENGINE_LAB/.venv-cuda/bin/python"
export VLLM_BIN="$ENGINE_LAB/.venv-cuda/bin/vllm"
export MODEL_DIR="$ENGINE_LAB/models/qwen05-hf"
test -x "$VLLM_BIN" && test -f "$MODEL_DIR/config.json"
"$VLLM_BIN" --version
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
"$VLLM_BIN" serve --help=all > "$RUN7/serve-help.txt"
grep -Ei 'enforce-eager|speculative-config|tensor-parallel-size' "$RUN7/serve-help.txt"
```

Check that the pinned Hugging Face snapshot and launch options exist, that port 8010 is available and that the 70% memory budget is appropriate. Use only your own lab processes. The earlier MLX checkpoint requires a different backend.

In Terminal A define this helper and first launch the control.

```bash
start_phase7_engine() {
  local label="$1"
  shift
  "$VLLM_BIN" serve "$MODEL_DIR" \
    --served-model-name lab-engine --host 127.0.0.1 --port 8010 \
    --max-model-len 2048 --max-num-seqs 4 --gpu-memory-utilization 0.7 \
    "$@" 2>&1 | tee "$RUN7/$label-server.log"
}
start_phase7_engine eager --enforce-eager
```

In Terminal B warm up and run the same bounded workload for each case. The helper saves one row per request. A first-visible-text timestamp comes from the client. Repeated identical prompts can warm prefix caching. Keep its settings and the warm-up sequence identical.

```bash
measure_phase7() {
  local label="$1"
  local prompt="$2"
  local concurrency="$3"
  local tokens="$4"
  local base=http://127.0.0.1:8010
  local client="$WORKBOOK_DIR/assets/engine-labs/http_probe.py"
  curl -fsS --max-time 10 "$base/health" || return 1
  "$CUDA_PYTHON" "$client" --base-url "$base" --model lab-engine \
    --prompt "$prompt" --max-tokens "$tokens" --requests 1 --concurrency 1 \
    --output "$RUN7/$label-warmup.jsonl" || return 1
  curl -fsS --max-time 10 "$base/metrics" > "$RUN7/$label-before.prom" || return 1
  "$CUDA_PYTHON" "$client" --base-url "$base" --model lab-engine \
    --prompt "$prompt" --max-tokens "$tokens" --requests 6 --concurrency "$concurrency" \
    --output "$RUN7/$label-measured.jsonl" > "$RUN7/$label-summary.json" || return 1
  cat "$RUN7/$label-summary.json"
  curl -fsS --max-time 10 "$base/metrics" > "$RUN7/$label-after.prom" || return 1
  nvidia-smi --query-gpu=memory.used --format=csv > "$RUN7/$label-memory.csv"
}
measure_phase7 eager 'Explain what a port is in one sentence.' 1 32
```

Stop the control in Terminal A with Ctrl-C. Wait for exit, then launch the same model with default execution settings.

```bash
start_phase7_engine graph-allowed
```

When ready, repeat in Terminal B.

```bash
measure_phase7 graph-allowed 'Explain what a port is in one sentence.' 1 32
grep -inE 'graph|capture|compil|eager' "$RUN7/eager-server.log" "$RUN7/graph-allowed-server.log"
```

Check load and capture time separately from request time. Confirm actual replay for the test shapes through a trace before attributing a change to CUDA graphs. Record fallback if replay is absent. GPU memory in the CSV is a point-in-time device reading. Repeat in reverse order in a fresh directory before treating a difference as stable. Six requests are a debugging sample.

### Measure n-gram speculation under two workloads

First run this matrix against the graph-allowed baseline in Terminal B.

```bash
measure_phase7_pairs() {
  local tag="$1"
  local c
  for c in 1 4; do
    measure_phase7 "$tag-copy-$c" 'Repeat exactly: The red fox jumps over the brown dog. The red fox jumps over the brown dog.' "$c" 64 || return 1
    measure_phase7 "$tag-explain-$c" 'Explain how a hash table handles collisions.' "$c" 64 || return 1
  done
}
measure_phase7_pairs baseline
```

Check the [vLLM speculative decoding guide](https://docs.vllm.ai/en/latest/features/speculative_decoding/) and the installed help. If supported, stop the baseline in Terminal A, wait for exit and relaunch with n-gram lookup.

```bash
start_phase7_engine ngram \
  --speculative-config '{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5}'
```

After readiness, run these lines in Terminal B.

```bash
measure_phase7_pairs ngram
grep -iE 'spec|draft|accept' "$RUN7"/ngram-*.prom
```

Check successful responses, output consistency, completion lengths and deltas of actual proposal and acceptance counters. Compare client first text, total latency and throughput separately. If counters are absent, state which evidence is missing. A second learned draft model has a different cost and memory budget. It requires another controlled run.

### Compare two replicas with a two-device shard

On a dedicated two-GPU host, inspect `nvidia-smi topo -m`. Establish two single-device replicas on different ports. Distribute the same bounded request set evenly across both, record the common wall-clock interval and stop both. Next use one replica across both devices with `--tensor-parallel-size 2` if the checkpoint and runtime support that layout. Preserve the model revision, prompt distribution, memory policy, output limit and total offered load. Record combined throughput, single-request latency, interconnect activity and memory per device. A tiny model may spend more time coordinating than it saves in computation.

Stop only the engines you started. Retain evidence and model snapshots. A capacity error or unsupported flag is an incomplete run. Record the first failure before changing a second variable.

## 7.7 What we can take to the next phase

| Claim | Evidence available | Still open |
|---|---|---|
| Precision can alter a prediction even if its winning token stays the same | One real next-token distribution before and after three rounding choices | Quality on a representative task set and speed of packed kernels |
| Smaller stored KV can preserve the same output while the output is wrong | Three storage formats and 72 CPU responses over four questions | Live compressed cache memory and quality across tasks |
| The order of attention work can change while preserving the answer within a tolerance | One eager head and four tile widths | GPU memory traffic and latency |
| Fewer target calls can help or hurt latency | Two cached CPU workloads, six measured pairs each, nine verifier tests and one probability calculation | End-to-end serving gains under concurrency and accelerator workloads |
| Partial projections can be combined | Three CPU tensor slices and an independent dense reference | Multi-device communication time |
| Moving attention state costs bytes | File geometry plus explicit representation assumptions | Real connector bytes and transfer overlap |

One more decision awaits. Suppose the first worker already has a matching prefix but has a queue, and the second worker is idle with an empty cache. Where would you send the request? In [Phase 8](phase-08-llm-d.md) we move that question outside a single engine.

