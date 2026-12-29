# Phase 5: Make KV caching concrete

Prepared on 1 December 2026. Previous: [Phase 4](phase-04-vllm-engine.md). Next: [Phase 6](phase-06-sglang.md).

## From cancellation to capacity

In [the interrupted stream](phase-04-vllm-engine.md#what-the-cancellation-trace-showed),
one request held five KV blocks. By the next check the pool was free.
Why would a 38-position prompt ever need five blocks? Start by picturing
the moment the engine processes one more position.

Each attention layer computes a key and a value for each KV head at that
position. A later query compares itself with the earlier keys and uses
the resulting attention weights to combine values. A query has done its
job once that position's attention is computed. Future positions can
reuse the keys and values. This is the state that grew one position at
a time in Phase 3.

## The four meanings of saved work

Keep four mechanisms separate throughout this phase.

- **Retained response object:** retrieve a specific past operation by its response ID, continue its conversation, inspect its status, or delete the object. Its lookup identifies a historical object.
- **Final-answer cache:** decide that an incoming request can reuse an earlier answer, subject to context, identity, policy, and freshness rules. Its lookup identifies reusable content.
- **KV prefix reuse:** reuse compatible attention state for an exact token prefix and still execute generation for the new suffix. Its lookup identifies reusable computation.
- **KV transfer or offload:** move those tensor states between memory tiers or workers. Its lookup and transport must preserve the model/cache identity.

The data store's brand does not define the mechanism. Redis can store many kinds of application data. Our earlier Redis was a Responses API object store. That observation proves nothing about this engine's KV cache.

```mermaid
flowchart TD
  P[Incoming token prefix] --> I[Identity and prefix lookup]
  I -->|compatible hit| K[Existing K and V tensors]
  I -->|miss| F[Compute prefix state]
  F --> K
  K --> D[Compute new suffix and decode tokens]
  D --> A[New answer]
  K -.-> H[Optional external KV tier]
  R[Retained response ID] --> O[Past response object]
```

Paging describes allocation into blocks. Prefix caching describes when existing state is reusable. Radix organization describes how prefixes are indexed. Attention kernels describe how tensor operations are executed. These mechanisms can coexist.

vLLM manages blocks locally. External tiers such as LMCache come later.

## Before starting

The pure-Python model below runs on the Mac without engine installation. Real KV measurements require your working Phase 4 engine. LMCache is a separate, optional Linux GPU extension; no Mac connector compatibility is assumed.

```bash
export LEARN_ROOT="$HOME/Projects/learning/inference-lab"
export ENGINE_LAB="$LEARN_ROOT/engine-lab"
export WORKBOOK=$HOME/inference-learning-workbook
mkdir -p "$ENGINE_LAB/evidence/kv"
export VLLM_PYTHON="$ENGINE_LAB/.venv-metal313/bin/python"
export MODEL_DIR="$ENGINE_LAB/models/qwen05-mlx"
```

For the Linux CUDA lane, use its actual interpreter and the unconverted HF model directory from Phase 4 instead. Do not mix those with the MLX model. Record the selected lane at the top of your notes.

## 5.1 Calculate a dense model's KV footprint

### Predict when the fifth block becomes necessary

Use the saved Phase 4.9 Qwen run for this first exercise. A block ID
selects the corresponding storage across the 24 attention layers. The
server reserved a pool at startup. When the scheduler asks for space,
the manager assigns enough blocks for the scheduled positions, keeping
the mapping in request order. Physical block IDs can be far apart.
The Metal worker maps each position to the correct slot and writes K
and V there. This lets short and long requests share a pool even when
the final length of each answer is unknown.

In this model, 14 query heads share two KV heads. In one layer, one
position stores two 64-element keys and two 64-element values. A block's
logical K and V shapes per layer are each `[16, 2, 64]` in the order
positions, KV heads and elements. Each element occupies two bytes under
the BF16 assumption supported by the saved Metal run. This gives 512
bytes per layer per position, 12 KiB across 24 layers and 192 KiB per
grouped block. Weight quantization is a separate setting.

Predict the number of blocks at 38, 48, 49, 64 and 65 positions.
Run these commands after the environment setup above. Set `RUN49`
to the directory from the completed cancellation exercise.

```bash
export RUN49="$ENGINE_LAB/evidence/phase49-QlmPHi"
grep -E 'Setting kv cache block size|Shared attention cache|Iteration\(2848\)' \
  "$ENGINE_LAB/evidence/phase48-512.log"
"$VLLM_PYTHON" "$WORKBOOK/assets/engine-labs/kv_footprint.py" \
  --lab "$ENGINE_LAB" --run "$RUN49" --positions 38 48 49 64 65 80
```

This [offline calculator](assets/engine-labs/kv_footprint.py) reads the
downloaded model config, the saved pool configuration and the live-use
fraction recorded during cancellation. It writes a new timestamped JSON
under `evidence/kv`. It makes no API calls. The following occupancy
examples are calculated, including the partly filled fifth block.

```text
Positions    Block 1            Block 2            Block 3            Block 4            Block 5
       38    ################   ################   ######..........
       48    ################   ################   ################
       49    ################   ################   ################   #...............
       64    ################   ################   ################   ################
       65    ################   ################   ################   ################   #...............
```

Each # represents stored KV for one position. Each dot is a slot still
available to that request. At position 65 the data grows by 12 KiB,
while the capacity assigned to the request grows by 192 KiB. The
remaining 15 slots can fill during later decode steps. Count positions
processed by the model. A newly sampled token enters the KV cache only
when the model processes it.

### How the measured run reached five blocks

The 256 MiB budget divided by 192 KiB per block gives 1,365 whole
blocks with 64 KiB left over. The Metal startup log reported the same
1,365 blocks across 24 regions and 21,840 total positions. The usage
gauge excludes one reserved null block, leaving 1,364 usable blocks.
Rounding down answers how many whole blocks fit in a fixed budget.
Rounding up answers how many blocks a growing request needs.

The prompt occupied 38 positions, so three blocks had ten slots left.
The next ten decode positions filled those slots. The next sixteen
filled block four. The 27th decode position therefore required the
fifth block. In the saved log, iteration 2848 prefills the prompt and
iterations 2849 through 2879 add 31 scheduled decode positions before
the metrics request appears. That puts the logged work at 69 positions.
The interrupted run ultimately logged 35 decode positions.

The full-precision usage fraction provides a separate check. With one
request running, 0.003665689149560114 times 1,364 gives five active
blocks, or 960 KiB of assigned capacity. A log line and a metrics scrape
can sample different stages of execution. The gauge cannot reveal exact
occupancy, physical block IDs or the contents of each tensor. In particular,
the 32 text fragments received by the client do not count KV writes.
Usage returned to zero by the first post-close check at 265.4 ms.

**Checkpoint.** Explain why the fifth block can hold just one position
and how the remaining 15 slots in that block can be used
without drawing another block from the pool. Continue to 5.2 to learn
when a different request can reuse previously computed state.

### Optional manual calculation

For a conventional full-attention decoder with the same KV layout at each layer:

`KV bytes = 2 × layers × KV heads × head dimension × bytes per KV element × sequence tokens × simultaneous sequences`

The factor 2 counts K and V. GQA lowers the number of KV heads relative to query heads. Four-bit weight quantization does not automatically mean four-bit KV. Reserved pool capacity, live tokens, and total process memory are three different measurements.

The formula excludes padding, allocator metadata, temporary activations, prefix sharing, tensor sharding, recurrent state, and hybrid/sliding-window details. Use it only for the explicitly checked dense full-attention model. The [PagedAttention paper](https://arxiv.org/abs/2309.06180) explains the allocation problem; it is not a universal memory formula for every later architecture.

Read the actual downloaded configuration and calculate both one-token and selected-context sizes:

```bash
"$VLLM_PYTHON" - <<'PY' | tee "$ENGINE_LAB/evidence/kv/memory-estimate.json"
import json
import os
from pathlib import Path
c = json.loads((Path(os.environ['MODEL_DIR']) / 'config.json').read_text())
c = c.get('text_config', c)
if c.get('use_sliding_window') or any('sliding' in x for x in c.get('layer_types', [])):
    raise SystemExit('STOP: this calculator assumes dense full attention at every layer.')
layers = c['num_hidden_layers']
q_heads = c['num_attention_heads']
kv_heads = c.get('num_key_value_heads', q_heads)
head_dim = c.get('head_dim', c['hidden_size'] // q_heads)
bytes_per_element = 2  # Assumption: FP16/BF16 KV. Verify the server log.
per_token = 2 * layers * kv_heads * head_dim * bytes_per_element
print(json.dumps({'layers': layers, 'query_heads': q_heads, 'kv_heads': kv_heads,
    'head_dim': head_dim, 'assumed_kv_bytes_per_element': bytes_per_element,
    'kv_bytes_per_token_per_sequence': per_token,
    'kv_MiB_2048_tokens_one_sequence': per_token * 2048 / 1024**2,
    'kv_MiB_2048_tokens_four_sequences_no_sharing': per_token * 2048 * 4 / 1024**2}, indent=2))
PY
```

Compare the assumed KV dtype with startup logs. If you selected compressed KV or a hybrid architecture, stop using the simple estimate and record why it no longer matches the layout.

## 5.2 See block reuse with a small conceptual model

The previous exercise counted the blocks one request needed. Now imagine
two readers asking different questions about the same long document.
If both prompts start with the same token IDs and compatible KV state
is still available, the engine can skip recomputing that part of prefill.
It still processes the new suffix and generates a fresh answer.
[vLLM explains the prefill benefit here](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/).

This offline exercise uses eight cache slots and four words per block.
The Phase 4 Metal server used 16 token positions per block and had prefix
caching disabled. Leave the server unchanged for this exercise.

```text
             Block 1                 Block 2             Block 3                Tail
Request A    alpha beta gamma delta  one two three four  red green blue white   question-A
Request B    alpha beta gamma delta  one two three four  red green blue white   question-B
```

The helper indexes complete blocks only. Its key for each block includes
the previous block's key. An earlier edit can affect how a later word is
represented by a causal transformer. Including the earlier context in the
key keeps identical words in different contexts from being treated as
interchangeable. The helper also gives each tenant a separate identity.
Real deployments must choose their own isolation policy.
[See the vLLM block identity design](https://docs.vllm.ai/en/latest/design/prefix_caching/).

Predict the number of reusable positions before running the helper.
It inserts four unrelated requests between the fourth and fifth printed
rows to create memory pressure. The eviction count on the last line
covers just that final request.

```bash
export PREFIX_DEMO="$WORKBOOK/assets/engine-labs/prefix_blocks.py"
export PREFIX_RESULTS="$ENGINE_LAB/evidence/kv/toy-prefix-blocks.jsonl"
cat "$PREFIX_DEMO"
"$VLLM_PYTHON" "$PREFIX_DEMO" > "$PREFIX_RESULTS" &&
"$VLLM_PYTHON" - "$PREFIX_RESULTS" <<'PY'
import json, sys
print(f"{'Case':26} {'Reused':>7} {'New':>4} {'Resident':>9} {'Evicted':>8}")
with open(sys.argv[1]) as rows:
    for row in rows:
        r = json.loads(row)
        print(f"{r['case']:26} {r['reused_prefix_tokens_in_toy']:7} "
              f"{r['unreused_tokens_in_toy']:4} {r['resident_blocks']:9} "
              f"{r['evicted_blocks_this_request']:8}")
PY
```

Reused and New count toy tokens. Resident and Evicted count whole blocks.
Each printed request contains 13 words. The last word leaves three unused slots
in a hypothetical fourth block. Only the first three complete blocks
can contribute entries to the toy cache.

### How a full cache lost a reusable prefix

These are the five saved rows of the simulation. The table converts
the reused token counts to blocks by dividing by four.

| Request | Blocks reused | Entries inserted | Blocks evicted | Resident after |
|---|---:|---:|---:|---:|
| Cold start | 0 | 3 | 0 | 3 |
| Same prefix, new suffix | 3 | 0 | 0 | 3 |
| First word changed | 0 | 3 | 0 | 6 |
| Other tenant | 0 | 3 | 1 | 8 |
| Original after pressure | 0 | 3 | 3 | 8 |

The original prefix fills three blocks, A1 through A3. A different
question changes only the incomplete tail, so all three blocks match.
Changing the first word changes the first key and every following key.
The edited request adds X1 through X3. The second tenant uses a different
initial key and adds B1 through B3 to the same eight-slot pool.

The identities below follow from the helper's least-recently-used order.
The saved rows record counts only. Read from oldest to newest.

```text
After original       A1 A2 A3
After new suffix     A1 A2 A3
After first edit     A1 A2 A3 X1 X2 X3
After other tenant   A2 A3 X1 X2 X3 B1 B2 B3
```

At this point A2 and A3 still occupy memory. If the original request
returned immediately, lookup would stop at the missing A1. This helper
requires a continuous match from the start. Isolating lookup keys also
leaves both tenants competing for the same capacity.

Four unprinted requests then insert twelve distinct blocks, P1 through
P12. Each insertion displaces the oldest entry. Before the last printed
request, only P5 through P12 remain. Restoring A1 through A3 displaces
P5 through P7. The final row counts those three evictions alone.
Across the entire simulation there were 1 + 12 + 3 = 16 evictions.
As a cross-check, 24 insertions minus 16 evictions leaves eight entries.

This helper stores hashes and uses whitespace-separated words as toy tokens. It does not run a transformer, store tensor values, reproduce an engine's exact eviction policy, or measure speed. Its block size and tenant key are teaching choices. Read its code and explain the parent hash, capacity, and unused tail space.

## 5.3 Prepare controlled real prefixes

### Will the second reader wait less?

Two readers have the same document. The first asks about the boxes, the second
about the tokens inside. Phase 5.2 predicted reuse. Now measure how many
positions vLLM actually reused and how long it took to produce a first token.
Start with [the interactive prediction](assets/visuals/prefix-timing.html)
or the [five-part visual gallery](assets/visuals/index.html).

With automatic prefix caching (APC) off, a request still uses the KV it
builds during its own generation. APC controls reuse across requests.
With APC on, a compatible prefix that is still available can save prefill
work. The changed question still needs processing and the engine generates
a fresh answer. [How prefix caching works](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)

Think of two separate kinds of repetition. During one answer, the next
decode step uses keys and values for earlier positions in that same
sequence. In the Phase 3 example, that reduced fresh input positions from
522 to 49 for the same 12 output tokens. This stays active in both runs.
Across answers, APC lets the second request start with matching blocks
from the first. It uses the engine's existing KV pool. Even a block with
no active users can still be found by its prefix until the engine recycles
it. This is why a gauge of zero active blocks is compatible with a future
prefix hit. [Block lifecycle](https://docs.vllm.ai/en/latest/design/prefix_caching/)

### Design

The [measurement client](assets/engine-labs/prefix_compare.py) calls
`/tokenize` on the local Qwen server and constructs explicit token ID lists
for `/v1/completions`. By sending IDs directly, the lab fixes the boundary
without chat-template overhead or another tokenization pass at the join.
Each shared document has exactly 1,024 positions, or 64 blocks of 16.
One unrelated warm-up on each fresh server is excluded from the results.

| Order in each trial | Change | Prediction for APC off | Prediction for APC on |
|---|---|---:|---:|
| Cold | First question on a fresh document ID | 0 hit tokens | 0 |
| Warm | Keep all 1,024 prefix IDs, change the question | 0 | 1,024 |
| Early change | Replace only token one of the cold input | 0 | 0 |
| Unrelated | Use a different document and question | 0 | 0 |

Five trials each start with a different first token so later cold rows
cannot reuse a previous trial's document. The first word of the two
questions differs. A changed first token also changes the identity of
every subsequent block. Compare the **warm row with itself across modes**
to keep even the question identical. One request runs at a time, with
temperature zero and a 16-token output limit. The client ignores EOS to
hold generation length constant. Any answer can be truncated.

### Terminal 1 and Terminal 2

If the previous lab server still owns port 8010, stop that foreground
process with Control-C. Leave unrelated listeners alone. Run the setup
in **both** zsh terminals. Use the same unused pair number in each.

```zsh
export WORKBOOK="$HOME/inference-learning-workbook"
export PHASE54_PAIR=01
source "$WORKBOOK/assets/engine-labs/phase54.zsh"
```

This loads [three shell functions](assets/engine-labs/phase54.zsh).
Both terminals should print the same evidence directory. Inspect the
server launch in Terminal 1, then start the off run.

```zsh
functions phase54_serve
phase54_serve off
```

The function starts the local MLX model on 127.0.0.1:8010. It keeps the
2,048 context limit, 512-position scheduling budget, chunked prefill,
four sequence slots and 256 MiB KV pool fixed. Both modes request prompt
token details, per-request metrics and iteration logs. The only engine
flag that changes between the two commands is the prefix caching flag.

## 5.4 Measure cache evidence before interpreting timing

### Run the pair

Wait for startup to finish each time. Avoid other requests to the server.
In Terminal 2 check health and run the first set.

```zsh
curl -fsS --max-time 10 -o /dev/null -w 'Health HTTP %{http_code}\n' http://127.0.0.1:8010/health &&
  phase54_measure off
```

Wait for `off/summary.json`. In Terminal 1 stop the off server with
Control-C. After the shell prompt returns, start a fresh server.

```zsh
phase54_serve on
```

After startup, run the second set and compare in Terminal 2.

```zsh
curl -fsS --max-time 10 -o /dev/null -w 'Health HTTP %{http_code}\n' http://127.0.0.1:8010/health &&
  phase54_measure on &&
  phase54_compare
```

The final table pairs OFF / ON. Positive milliseconds saved means the median
warm TTFT was lower with APC. Inspect any warnings before drawing conclusions.
Five trials demonstrate the mechanism. If results are noisy, use a new
pair number and reverse the order to test for heating or startup effects.
Stop the last server with Control-C when finished.

### Read one request in detail

The pair folder contains a server log per launch, the exact input IDs,
each response, metrics before and after every generation, both summaries
and `comparison.json`. The following commands only read saved files.

```zsh
cat "$PHASE54_DIR/on/01-warm.json"
cat "$PHASE54_DIR/off/01-warm.json"
cat "$PHASE54_DIR/comparison.json"
```

1. **Hit tokens.** Take the increase in `vllm:prefix_cache_hits_total`.
   Check against `vllm:prompt_tokens_cached_total` and, where available,
   `usage.prompt_tokens_details.cached_tokens`. Hits count token positions.
   Disabled caching can give both zero queries and zero hits, leaving the
   ratio undefined.
2. **Computed prefill.** The increase in
   `vllm:request_prefill_kv_computed_tokens_sum` reports prompt positions
   remaining after cached positions are subtracted. A warm request with
   1,024 hits should need only the question positions. This is token
   accounting. It does not directly measure FLOPs.
3. **Server TTFT.** The increase in `vllm:time_to_first_token_seconds_sum`
   multiplied by 1,000 gives milliseconds when the count increases by
   exactly one. This build starts timing at arrival. The optional response
   metric `metrics.time_to_first_token_ms` starts at scheduling and excludes
   earlier queue time. Keep these measurements separate.
4. **Client first text.** The client starts a timer before the HTTP request
   and stops it on the first nonempty text fragment. Transport, buffering
   and detokenization can affect this time. The response also records total
   elapsed time. [vLLM metrics reference](https://docs.vllm.ai/en/latest/design/metrics/)

Check that the enabled warm case has hits before explaining any timing
change as reuse. If it has hits but little latency improvement, examine
the other three controls, fixed request overhead and run-to-run spread.
Keep lower latency alone out of claims about reuse.

### Recovery

- HTTP 200 on `/health` only identifies a responding server. If an earlier
  experiment still owns 8010, the new server cannot bind. Use
  `lsof -nP -iTCP:8010 -sTCP:LISTEN` to identify the listener. Stop only
  the previous lab process with Control-C in its own terminal. The client
  checks the mode and prior request counts before creating a measurement
  directory. If it stopped there and the mode directory is absent, retry
  the same pair number after starting the fresh server.

- HTTP 000 during startup means the client could not reach the listener.
  Wait for startup and repeat the health check. The client validates the
  active mode and model before making any completion requests.
- If a measurement failed after generation started, preserve its directory.
  Pick an unused `PHASE54_PAIR` in both terminals, source the helper again
  and repeat with fresh servers. The comparison can be rerun offline for
  a finished pair using `phase54_compare`.
- A wrong mode, competing request or missing required metric stops the
  measurement. Save the error and the matching server log. An unexplained
  mismatch between hit counters appears as a warning in the comparison.

### The experiment we actually ran on Linux ARM64

One document, two readers. The first asks about the boxes, the second asks about the tokens inside them. The second answer needs new reasoning. The first thousand positions describe the very same document. Can the engine avoid reading it twice?

This is a second execution path for 5.3 and 5.4. Use **one** path. The earlier commands describe native Metal and the MLX weights. For the recorded comparison, a new Metal worker could not see a GPU in the automation session. The successful pair used the [official vLLM CPU image](https://docs.vllm.ai/en/latest/getting_started/installation/cpu/) inside a Linux ARM64 VM on the same Mac. The original server on 8010 stayed separate.

| Held fixed | Recorded setting |
|---|---|
| Engine | vLLM 0.35.0 CPU, six requested OpenMP threads, eager mode, BF16 |
| Model | Qwen2.5-0.5B-Instruct, revision `7ae557604adf67be50417f59c2c2f167def9a775` |
| KV | 256 MiB per engine, 32 positions per block |
| Work | 2,048 context, 512 batched positions, four sequences maximum, one client here |
| Trial | One excluded warm-up, five distinct documents, four cases each, 16 generated tokens per call |

First predict the units. The Metal example used 16 positions per block. The CPU attention backend rejected that size at startup and required a multiple of 32. Doubling positions per block doubles the bytes per block to 384 KiB here. Our shared 1,024 positions therefore span **32 CPU blocks**. The number of positions is unchanged.

Use an empty output folder. The server binds to localhost. This command downloads the public model with a pinned revision using the earlier lab environment. Check that Docker has enough memory for a 7 GiB container and that port 18010 is free. The image is specific to the supported Linux CPU platform. Record the digest after pulling.

```bash
export WORKBOOK="$HOME/inference-learning-workbook"
export ENGINE_LAB="$HOME/Projects/learning/inference-lab/engine-lab"
export CPU_MODEL="$ENGINE_LAB/models/qwen05-hf"
export PHASE54_MODEL_ROOT=/models/qwen05-hf PHASE54_PORT=18010 PHASE54_BLOCK=32
export PHASE54_BYTES=268435456
export PAIR="$ENGINE_LAB/evidence/kv/phase54-cpu-$(date +%Y%m%dT%H%M%S)"
export TOOLS="$WORKBOOK/assets/engine-labs"
export LAB_PY="$ENGINE_LAB/.venv-metal313/bin/python"
mkdir -p "$PAIR" "$CPU_MODEL"
"$LAB_PY" - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-0.5B-Instruct",
    revision="7ae557604adf67be50417f59c2c2f167def9a775",
    local_dir=os.environ["CPU_MODEL"],
    allow_patterns=["*.json","*.safetensors","*.txt","LICENSE"])
PY
docker pull --platform linux/arm64 vllm/vllm-openai-cpu:v0.35.0
docker image inspect vllm/vllm-openai-cpu:v0.35.0 --format '{{.RepoDigests}}'
```

The recorded image digest was `sha256:b7ab9181b53ef5c88629acc750b1a701658b92aa10c4d916cca53d7282308710`. In the measurement terminal keep the exports above. For the server terminal copy the same `CPU_MODEL`, `TOOLS` and `PHASE54_PORT`. Read [the launcher](assets/engine-labs/cpu_engine.sh) first.

```bash
sh "$TOOLS/cpu_engine.sh" off
```

After startup, run in the measurement terminal.

```bash
curl -fsS http://127.0.0.1:18010/health
"$LAB_PY" -B "$TOOLS/prefix_compare.py" --pair "$PAIR" off
```

Wait for the OFF summary. Stop only that foreground container with Control-C. Run `sh "$TOOLS/cpu_engine.sh" on` in the server terminal, wait for health, then measure. Do not send a test prompt before either series. The helper requires clean prompt counters.

```bash
"$LAB_PY" -B "$TOOLS/prefix_compare.py" --pair "$PAIR" on
"$LAB_PY" -B "$TOOLS/prefix_compare.py" --pair "$PAIR" compare
```

Each pair below gives **off / on**. Values are medians over five requests per cell. TTFT is the change in the server time-to-first-token sum for exactly one completed observation. The client clock stops at first nonempty streamed text.

| Prompt | Reused positions | Computed positions | TTFT, ms | First text, ms |
|---|---:|---:|---:|---:|
| First read | 0 / 0 | 1,033 / 1,033 | 2,542.3 / 2,445.2 | 2,544.2 / 2,447.3 |
| Same document, new question | 0 / 1,024 | 1,032 / 8 | 2,565.6 / 42.7 | 2,567.6 / 44.0 |
| Different first token | 0 / 0 | 1,033 / 1,033 | 2,546.0 / 2,520.2 | 2,548.1 / 2,521.7 |
| Unrelated | 0 / 0 | 1,032 / 1,032 | 2,574.9 / 2,423.2 | 2,576.8 / 2,424.6 |

Read the second row from left to right. Incoming length is 1,032. With reuse enabled, the prefix lookup finds 1,024 positions, so only eight fresh inputs go through prefill. The engine still produces 16 new outputs. There was no lookup of a saved answer. Both modes maintain KV state **inside** the ongoing generation. The switch controls whether a **later** request can use complete prefix blocks from earlier work.

Now look at the last row. It also got a little faster, yet the counters recorded zero hits. This is why the timing alone would be misleading. We ran OFF first, ON second, on one host, with five repetitions. This large change in the warm row is specific to this workload. It cannot predict a production speedup or the speed of an Apple GPU.

Open the [comparison](../inference-results/phase05/comparison.json), [OFF trials](../inference-results/phase05/off.json) and [ON trials](../inference-results/phase05/on.json). The decision rule and controls follow [vLLM's explanation of automatic prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) and its [prefix design](https://docs.vllm.ai/en/latest/design/prefix_caching/).


### Optional raw-text inputs for later exercises

The paired Mac lab above saves IDs directly. The pressure and Linux
extension exercises also use these independent text examples. Create
them only when continuing to those exercises.

```bash
python3 - <<'PY'
import os
from pathlib import Path
d = Path(os.environ['ENGINE_LAB']) / 'evidence' / 'kv'
prefix = ' '.join(f'Record {i}: a red box contains three blue tokens.' for i in range(65))
(d / 'cold.txt').write_text(prefix + '\nQuestion: summarize the records in six words.')
(d / 'warm.txt').write_text(prefix + '\nQuestion: describe the boxes in six words.')
(d / 'early-change.txt').write_text(prefix.replace('Record', 'Changed', 1) + '\nQuestion: summarize the records in six words.')
(d / 'unrelated.txt').write_text(' '.join(f'Topic {i}: green birds cross the quiet valley.' for i in range(65)) + '\nGive a six-word summary.')
PY
```

## 5.5 Apply bounded cache pressure

### What survived a 32 MiB pool?

For a repeat of the measured CPU run, stop the comparison server after both summaries. Keep its model, block size, and port. In the server terminal launch `sh "$TOOLS/cpu_engine.sh" pressure`. In the other terminal use the [pressure probe](assets/engine-labs/pressure_probe.py).

```bash
export PRESSURE_DIR="$PAIR/pressure"
PHASE54_BYTES=33554432 "$LAB_PY" -B "$TOOLS/pressure_probe.py"
```

The engine reported 2,720 physical positions. Dividing 32 MiB by 384 KiB also gives 85 complete blocks. A reserved null block leaves 84 for ordinary use under this allocator. We sent all requests sequentially, with eight output tokens each.

| Moment | Reused | Computed | Interpretation |
|---|---:|---:|---|
| First document | 0 | 1,033 | Fill the prefix once |
| Different question | 1,024 | 8 | Establish a known hit before pressure |
| 12 new documents | 0 | 8,528 total | Exceed the physical pool several times |
| Original question | 0 | 1,033 | No reusable prefix remained for this probe |
| Different question again | 1,024 | 8 | The chain was reusable again after reloading |

The [measured trace](../inference-results/phase05/pressure.json) shows that reuse was lost. It does not identify the exact instant each physical block was reassigned. Reusing a prefix requires a continuous compatible chain starting at the beginning. Losing the first block alone can be enough to lose the hit.

Stop the pressure server. The following manual variation uses different example documents. Follow it only for additional practice.


### Manual Metal variation

We want to stress a deliberately small cache, not make macOS swap. Stop only the foreground lab engine. Restart its same command with `--kv-cache-memory-bytes 33554432` (32 MiB), `--max-num-seqs 2`, and all other settings unchanged. Save the full command and a new log. If startup rejects that capacity for the model/context, retain the previous working budget and mark this variation unsupported.

First seed the original cold prefix once. Then prepare twelve unrelated prefixes:

```bash
python3 - <<'PY'
import os
from pathlib import Path
d = Path(os.environ['ENGINE_LAB']) / 'evidence' / 'kv'
for i in range(12):
    text = f'UNIQUE-{i}. ' + ' '.join(f'Case{i} record{j} holds a small object.' for j in range(70))
    (d / f'pressure-{i:02d}.txt').write_text(text + '\nSummarize in six words.')
PY
```

Run each file sequentially with the helper, keeping output at eight tokens:

```bash
for i in 00 01 02 03 04 05 06 07 08 09 10 11; do
  if ! python3 "$WORKBOOK/assets/engine-labs/http_probe.py" --mode completion \
    --prompt-file "$ENGINE_LAB/evidence/kv/pressure-$i.txt" --max-tokens 8 \
    --label "pressure-$i" --output "$ENGINE_LAB/evidence/kv/pressure-$i.jsonl"; then break; fi
done
```

Stop on an error. Sum the observed prompt-token usage and compare it with the capacity estimated from the actual KV layout. Then probe the original prefix again with fresh before/after metrics and a new output filename. Did its reusable prefix shrink? Did waiting or eviction indicators change? If the accumulated token footprint never exceeded capacity, the experiment did not establish cache pressure. Increase only the number of bounded sequential prompts after calculating the remaining budget, not context length or RAM consumption blindly.

Restore the Phase 4 256 MiB launch settings after this section. Do not carry an intentionally constrained cache into engine comparisons without labeling it.

### When two live sequences fill the pool

[Follow a real preemption](assets/phase-05/active-pressure.md) down to the iteration. Both prompts fit initially. Extending the answers made the smaller pool run out of room. Count exactly which positions had to be processed again.

## 5.6 Move state across processes

### Can a second process continue after the first one exits?

Imagine a reader has already processed a long document. Its worker exits. A replacement worker has the same model weights and receives the same prompt. Must it read the document again?

In the earlier [automatic prefix caching experiment](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/), a running engine looked up its own retained KV blocks. Those in-memory blocks disappear with the process that owns them. This experiment gives the replacement process a different source of state. We explicitly save the keys and values to a local file before the first process exits.

We return to the 38-token hash-table chat from Phase 3. SmolLM2 runs on CPU, so the experiment needs no server or accelerator. Keep one token in reserve.

```text
Writer                                 Reader
prompt positions 0 through 36          same model, fresh Python process
       |                                            |
       v                                            |
prefill 37 positions                                |
       |                                            |
       +--> 30 K tensors + 30 V tensors             |
                  |                                 |
                  v                                 v
           Safetensors file -----------------> rebuild DynamicCache
           + identity manifest                 supply position 37
                                                    |
writer exits before reader starts                   v
                                               predict A, then hash, ...
```

**Why leave out position 37?** The cache contains the attention state for earlier positions. It does not contain the final vocabulary scores. Holding back one prompt token gives the receiver an input whose forward pass produces the scores for the first answer token. No answer token crosses the boundary. This is one deliberate handoff design. Other protocols can send a sampled first token alongside a fully populated prompt cache.

#### Run the handoff

Open a terminal in the workbook root containing `assets/`. The script uses the local Phase 3 Python environment, checkpoint and tokenizer evidence. It checks the prompt against the original token IDs. A new directory on every run prevents mixing results.

```bash
export WORKBOOK="$PWD"
export LEARN_ROOT="$HOME/Projects/learning/inference-lab"
export PHASE3="$LEARN_ROOT/inference-foundations"
mkdir -p "$LEARN_ROOT/engine-lab/evidence/kv"
export HANDOFF="$(mktemp -d "$LEARN_ROOT/engine-lab/evidence/kv/transfer-XXXXXX")"
HF_HUB_OFFLINE=1 "$PHASE3/.venv/bin/python" -B "$WORKBOOK/assets/phase-05/transfer.py" \
  --phase3 "$PHASE3" --out "$HANDOFF"
```

The parent launches the writer and waits for a clean exit before launching the reader. The two child processes load the same local weights independently. The reader reconstructs a [Transformers cache](https://huggingface.co/docs/transformers/en/cache_explanation) from the [Safetensors file](https://huggingface.co/docs/safetensors/en/api/torch), consumes one fresh position at a time and checks each prediction against a separate full-prefix calculation. The script removes its temporary tensor bundle and keeps the report.

```bash
python3 - "$HANDOFF/roundtrip.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
writer, reader = report["writer"], report["reader"]
print("Writer and reader PIDs", writer["writer_pid"], reader["reader_pid"])
print("Writer exited first", report["writer_exited_before_reader_launch"])
print("Bytes in tensors and file", writer["tensor_payload_bytes"], writer["safetensors_file_bytes"])
print("Rejected controls", reader["rejected_controls"])
print("step  KV before  fresh  KV after  reference  selected token ID")
for row in reader["trace"]:
    print(row["step"], row["cached_before"], row["new_input_positions"],
          row["cached_after"], row["reference_positions"], row["selected_id"], sep="\t")
print("Identical token IDs", reader["restored_ids"] == reader["reference_ids"])
print("Largest logit gap", reader["max_abs_logit_difference"])
print("Text", reader["decoded_text"])
PY
```

#### Read the evidence in order

1. **Check the process boundary.** The recorded run used writer PID 869 and reader PID 898. Your IDs will differ. The launch order matters more than the numbers. The writer had already exited, so its Python objects were unavailable to the reader.
2. **Count the payload.** Each K or V tensor had shape `[1, 3, 37, 64]`. With 30 layers and four-byte float32 elements, the payload was `2 × 30 × 3 × 37 × 64 × 4 = 1,704,960` bytes. The file was 1,709,792 bytes, including 4,832 bytes for its header and length. The separate manifest was 1,358 bytes in this run. These are SmolLM2 tensors. The earlier Qwen experiment used a different architecture and element width.
3. **Inspect step one.** The restored path began with 37 positions. It supplied the withheld token, ID 198, reached 38 cached positions and selected ID 49, `A`. The reference recomputed all 38 prompt positions.
4. **Inspect step two.** The reader fed `A` into the cache, reached 39 positions and selected ` hash`. The independent reference took all 39 input positions.
5. **Check the entire continuation.** All 12 greedy token IDs matched. Every step's vocabulary scores passed a floating-point comparison with absolute and relative tolerances of 0.0001. The largest absolute difference was about 0.000083. The text ended at the 12-token cap.

| Step | Restored KV before | Fresh positions | KV after | Full-prefix reference |
|---|---:|---:|---:|---:|
| 1 | 37 | 1 | 38 | 38 |
| 2 | 38 | 1 | 39 | 39 |
| 12 | 48 | 1 | 49 | 49 |

**Where did the work go?** The reader's cached path processed 12 new input positions. The writer had already processed 37, giving 49 across the two stages. Ordinary cached decoding in one process also took 49 in Phase 3. A fresh worker without saved state could process 38 positions once and 11 more during decode. Restoring this prefix therefore spared the replacement worker 37 fresh positions compared with that ordinary cached path. The 522 positions belong to the deliberately uncached validation calculation. Comparing 12 with 522 as a speedup would count two different savings together and ignore file I/O and setup.

#### Prove that the reader can decline a bad handoff

The reader ran seven negative checks before generation. It rejected a missing file, a one-token prefix change, a different expected weight digest, an incorrect bundle digest, a missing V tensor, a shortened K tensor and a changed K data type. These are controlled test inputs. The comparisons use local files and a trusted local manifest. They do not authenticate an external sender.

A correct fallback on a cache miss would be to recompute from the input. Here the test records the rejection, then restores the valid bundle. Use the public practice prompt. The report contains token IDs, and the temporary tensors represent prompt-dependent state.

#### What LMCache adds

This helper knows the exact file to open and the exact 37 positions to restore. It has one writer, one reader and no need to choose what to retain. In a serving system, workers must find reusable chunks, decide where to store them, retrieve them into a compatible execution layout and handle misses while serving other users.

The [LMCache quickstart](https://docs.lmcache.ai/getting_started/quickstart.html) describes a standalone cache service and engine connector. Depending on deployment, [LMCache storage backends](https://docs.lmcache.ai/kv_cache/storage_backends/index.html) can extend storage beyond the model worker. Engine-local KV allocation still matters during inference. The external layer gives a worker another place to look for state.

The local result proves that compatible processes can reuse real KV tensors across a process exit. It leaves connector compatibility, accelerator-to-host transfer, network latency, concurrent eviction and any serving speedup open. The next experiment asks whether an actual connector performs that handoff.

### How much time does a local handoff save?

After verifying token identity, compare [32 paired trials of restore and recomputation](assets/phase-05/transfer-timing.md). Think about which costs would reappear if the file lived on another machine.

### External KV with LMCache on a Linux GPU

This section is hardware-gated. It has not been run in your Mac lab. The current LMCache installation documentation targets Linux and supported accelerator/runtime combinations. A package import does not prove model-layout and connector compatibility. Its current quickstart uses a standalone multiprocess service and `LMCacheMPConnector`; older articles describing only in-process `LMCacheConnectorV1` are a different versioned design. [Installation](https://docs.lmcache.ai/getting_started/installation.html), [compatibility layers](https://docs.lmcache.ai/getting_started/compatibility.html)

Use an authorized, otherwise idle Linux NVIDIA GPU host with Docker GPU support and the unconverted `qwen05-hf` snapshot from Phase 4. Copy the workbook there, set `WORKBOOK` to its actual Linux path, and prepare section 5.3's synthetic prompt files there. Reserve disk for a large CUDA image, at least 1 GiB of host cache RAM plus engine overhead, and confirm ports 5555, 8080, and 8010 are unused. This host should not simultaneously run our Semantic Router management listener on 8080. Do not run these Linux host-network commands in the Mac branch.

Select the official integrated image once, record its immutable digest, and inspect its actual runtime tuple:

```bash
docker pull lmcache/vllm-openai:latest
export LMCACHE_IMAGE="$(docker image inspect --format '{{index .RepoDigests 0}}' lmcache/vllm-openai:latest)"
printf '%s\n' "$LMCACHE_IMAGE" > "$ENGINE_LAB/evidence/kv/lmcache-image-digest.txt"
docker run --rm --entrypoint python "$LMCACHE_IMAGE" -c 'import importlib.metadata as m; print({n:m.version(n) for n in ["vllm","lmcache","torch"]})'
docker run --rm --entrypoint lmcache "$LMCACHE_IMAGE" server --help > "$ENGINE_LAB/evidence/kv/lmcache-server-help.txt"
```

Do not upgrade individual packages inside that image. This is a candidate integration tuple until you prove store and cross-process retrieval for this exact model. The explicit external connector below requires vLLM 0.20.0 or newer; stop if the recorded version is older. [Connector version boundary](https://docs.lmcache.ai/getting_started/compatibility.html)

In **Terminal C**, repeat the workspace exports from this chapter, load `LMCACHE_IMAGE` from its saved digest file, then start a small standalone cache service and leave it running:

```bash
export LMCACHE_IMAGE="$(cat "$ENGINE_LAB/evidence/kv/lmcache-image-digest.txt")"
docker run --rm --name inference-lab-kv-store --gpus all --network host --ipc host \
  --entrypoint lmcache "$LMCACHE_IMAGE" server \
  --host 127.0.0.1 --port 5555 --l1-size-gb 1 --eviction-policy LRU --chunk-size 16
```

In **Terminal A**, repeat those workspace exports and load the saved image digest, then start the engine with your local HF snapshot read-only:

```bash
export LMCACHE_IMAGE="$(cat "$ENGINE_LAB/evidence/kv/lmcache-image-digest.txt")"
docker run --rm --name inference-lab-kv-engine --gpus all --network host --ipc host \
  -v "$ENGINE_LAB/models/qwen05-hf:/models/lab-model:ro" \
  --entrypoint vllm "$LMCACHE_IMAGE" serve /models/lab-model \
  --host 127.0.0.1 --port 8010 --served-model-name lab-engine \
  --max-model-len 2048 --max-num-seqs 2 --kv-cache-memory-bytes 268435456 \
  --kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_connector_module_path":"lmcache.integration.vllm.lmcache_mp_connector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"127.0.0.1","lmcache.mp.port":5555}}'
```

These flags adapt the official MP quickstart to a small lab. Confirm the exact connector module in startup logs. [MP quickstart](https://docs.lmcache.ai/getting_started/quickstart.html)

After health and one real response succeed, run the cold prefix from 5.3 and observe server store events. Stop **only Terminal A**, leaving Terminal C alive, and restart A with the identical command. Run the warm prefix with a new suffix. Engine-local KV from the old process is now gone. Require nonzero retrieval evidence in the still-running external server, along with correct generated output. Otherwise you have not demonstrated external reuse.

Record transfer bytes/time and generated output in cold, in-process warm, and cross-process warm cases. Transferring a short prefix can cost more than recomputing it. A lower latency by itself cannot establish where the state came from. Test a different model or identity only in a separate explicitly configured cache namespace; do not manufacture a cache hit across incompatible tensors.

Stop the engine before the cache service using `Ctrl-C` in their own terminals. `--rm` removes only these named containers. Their memory cache does not survive stopping the standalone service; durable storage is another experiment.

## Troubleshooting and evidence

- **No cache hit:** verify exact model/tokenizer revision, input token prefix, enabled feature, alignment, enough reusable tokens, and a retained cache lifetime. Discover counters before changing flags.
- **Wrong answer after a cache hit:** preserve input/output and identity details. This is a correctness finding; do not celebrate the speedup.
- **Missing external retrieval after engine restart:** confirm the cache service stayed alive, stored the prefix, and the new engine selected the intended connector and endpoint.
- **Undefined symbol or ABI error:** stop. Keep the container digest or full Python/Torch/CUDA tuple. A matching package name is insufficient.
- **Mac LMCache uncertainty:** leave the external section deferred. The local toy and verified Linux CPU prefix tests still have independent educational value.

## Completion checkpoint

- [ ] I explained response-ID retrieval, answer caching, KV reuse, and KV transfer as separate mechanisms.
- [ ] I calculated memory from actual configuration and labeled the dtype/layout assumptions.
- [ ] I predicted the toy block results before reading them.
- [ ] I obtained explicit real cache-hit evidence or marked that measurement unavailable.
- [ ] I separated compiler/model warmup from cache identity and cache state.
- [ ] I tested bounded pressure or documented why the chosen capacity did not create it.
- [ ] I marked the LMCache extension executed with cross-process retrieval evidence, or deferred for hardware/compatibility.

Article seed: a saved answer is a document; KV state is reusable intermediate work. Show actual record IDs, token prefixes, and tensor accounting separately. Continue to [Phase 6](phase-06-sglang.md).
