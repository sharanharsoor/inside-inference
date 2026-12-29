# Phase 6. Follow a shared prompt through SGLang

[Phase 5. KV memory](phase-05-kv-cache.md) · [Phase 7. Advanced inference](phase-07-advanced-inference.md)

Imagine two people reading the same long set of inventory records. One asks what color the boxes are. The other asks what color the tokens inside them are. Their answers should be different. How much of the work to read the document can the second request borrow?

In Phase 5 we counted vLLM cache hits in blocks. Here we open a second runtime, SGLang, and look inside its **prefix index**. We will watch an existing path split, mark one branch in use, and ask the cache to reclaim a single position. Predict how many positions leave. Then we will send the inventory questions to a real model and check whether the measurements support the prediction.

You can [open the measured results](assets/phase-06/observations.json) while reading. They include individual request timings, scheduler counts, the CPU adaptation identity and separate simulations. Reproduction commands follow below.

**Keep three questions separate.**

| Question | Who answers it? | Evidence |
|---|---|---|
| Which earlier positions have exactly the same context? | Prefix index | Matched token count and path |
| Where can those states be read, and who still needs them? | Memory pools and references | Slot IDs, locks and evictions |
| Did the reader actually receive text sooner? | Client timing | First nonempty text and end of stream |

The [original SGLang paper](https://arxiv.org/abs/2312.07104) describes a programming interface and a serving runtime. We focus on the runtime. Its RadixAttention design uses a compressed prefix tree. One edge can represent many consecutive token IDs. That makes a long shared document easy to represent once, with separate branches where the questions diverge.

**Recheck the evidence offline.** The [rebuild script](rebuild_traces.py) matches 21 prefix probes per setting against the [enabled](../inference-results/phase06/mac3-online/server.log) and [disabled](../inference-results/phase06/mac3-control/server.log) prefill events. It separately reconciles 28 pressure probes against the [256](../inference-results/phase06/pressure/256/server.log) and [512](../inference-results/phase06/pressure/512/server.log) position logs. The included excerpts preserve event order, token counts, allocations and reset markers. Unrelated log lines, request IDs and trailing fields were omitted. Live tests should write to a new directory.

## 6.1 Follow one request

```text
Application
   │  POST /v1/completions, local port 18016
   ▼
HTTP handler → TokenizerManager ───────────┐
   ▲                                      ▼
   │                               Scheduler
   │                                  │   ↔ Prefix index → KV slots
   │                                  ▼
   │                             Worker and model runner
   │                                  │   next token IDs
   └─ TokenizerManager ← Detokenizer ←┘
```

The diagram shows data flow. The name TokenizerManager appears twice because it handles both ends of a request. In the ordinary single-engine Python deployment the HTTP handler shares a process with that manager. The scheduler and detokenizer run separately, exchanging messages over ZeroMQ. Offline Python calls enter through `Engine.generate` and omit the web server. Subprocesses and scheduling can still be involved. Check the [pinned Engine implementation](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/entrypoints/engine.py#L266-L285).

Start a fresh terminal **in the workbook directory**. The commands use a new folder beside your other learning labs. Keep an existing evidence folder intact by choosing a different `S6` if you repeat the setup.

```bash
export BOOK="$PWD"
export TOOLS6="$BOOK/assets/phase-06"
export S6="$HOME/Projects/learning/inference-lab/sglang-v101"
export REV6=48602b700b00aab999a28a1925c8012bec4c604a
mkdir -p "$S6/results"
export R6="$S6/results"
git clone --depth 1 --branch v1.0.1 --single-branch \
  https://github.com/sgl-project/sglang.git "$S6/src"
git -C "$S6/src" rev-parse HEAD
test "$(git -C "$S6/src" rev-parse HEAD)" = "$REV6"
```

Stop if the last command fails. These line references and the CPU adaptation apply to [this commit](https://github.com/sgl-project/sglang/commit/48602b700b00aab999a28a1925c8012bec4c604a).

```bash
export SRT="$S6/src/python/sglang/srt"
sed -n '1963,1986p' "$SRT/entrypoints/http_server.py"
sed -n '266,285p' "$SRT/entrypoints/engine.py"
grep -nE 'def (handle_generate_request|get_next_batch_to_run|run_batch)' "$SRT/managers/scheduler.py"
grep -nE 'def (match_prefix|insert|evict|inc_lock_ref|dec_lock_ref|_split_node)' "$SRT/mem_cache/radix_cache.py"
grep -nE 'class (TokenizerManager|DetokenizerManager|ModelRunner|MlxModelRunner|MlxTpModelWorker)' \
  "$SRT/managers/tokenizer_manager.py" "$SRT/managers/detokenizer_manager.py" \
  "$SRT/model_executor/model_runner.py" "$SRT/hardware_backend/mlx/"*.py
```

Start at [the two HTTP routes](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/entrypoints/http_server.py#L1963-L1986). Follow a text prompt into tokenization. For pretokenized completions, the client already supplies the IDs. In [the scheduler](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/scheduler.py#L5003) distinguish accepting a request, choosing the next batch, and running that batch. The first two actions organize work. The third takes us to model execution. On the MLX path, [the worker](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/hardware_backend/mlx/tp_worker.py#L70-L117) connects the scheduler to a native MLX runner. Its [prefill code](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/hardware_backend/mlx/model_runner.py#L888-L988) distinguishes existing prefix slots from newly supplied IDs. Some model architectures can require recomputation even on a logical hit. That is one reason we collect timings too.

### Who chooses what runs next?

A request can be waiting to run, and an old request's KV state can still be in memory. There are two separate decisions. **Scheduling** picks work from the queue. **Eviction** picks eligible stored state to discard when the next allocation requires space. The recorded SGLang CPU service used first-come, first-served for scheduling and least recently used for eviction.

```bash
sed -n '2453,2512p' "$SRT/managers/scheduler.py"
sed -n '197,240p' "$SRT/managers/schedule_policies/planner.py"
sed -n '16,21p' "$SRT/mem_cache/evict_policy.py"
```

In [the normal loop](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/scheduler.py#L2453-L2507), look for ingest, select, run, process, repeat. Its overlap variant can process a prior result while accelerator work is underway. In this CPU lab overlap scheduling was disabled. We still observed multiple requests in a batch. For example, one scheduler entry combined two requests with two new positions and 2,064 cached positions between them. Forming a batch and overlapping CPU planning with GPU execution are distinct techniques.

The vLLM engine in Phase 4 also scheduled batches and managed reusable prefixes. In SGLang, follow a match from the radix tree into a request's mapping of positions to slots. In the vLLM lab we followed hashes of complete blocks and their block IDs. Both can use pages for storage. A radix tree describes how we **find** the shared prefix. A page describes how much memory the allocator hands out together.

## 6.2 Set up the experiment without disturbing the first engine

The recorded environment was an Apple Silicon Mac running macOS 26.7.1, Python 3.12.15, SGLang 1.0.1, PyTorch 2.13.0 and Transformers 5.19.0. The process reported `torch.backends.mps.is_available() == False`. We therefore used a **locally adapted, single-rank CPU execution path**, with unquantized Qwen weights, BF16 arithmetic and PyTorch native attention. There is no SGLang Metal measurement from this run.

A separate environment matters. Two engines can require different Torch versions even when they can both load the same checkpoint. Here is the Apple Silicon setup for this checkout. Use the [tagged Apple guide](https://github.com/sgl-project/sglang/blob/v1.0.1/docs/docs/hardware-platforms/apple_metal.mdx) and [serving extra](https://github.com/sgl-project/sglang/blob/v1.0.1/python/pyproject_other.toml#L234-L242). The constraints file records packages installed in this particular Python 3.12 environment.

```bash
uv venv --python 3.12 "$S6/.venv"
export SG="$S6/.venv/bin/python"
cp "$S6/src/python/pyproject_other.toml" "$S6/src/python/pyproject.toml"
SGLANG_BUILD_RUST_EXTS=none uv pip install --python "$SG" \
  -c "$TOOLS6/apple-py312-constraints.txt" -e "$S6/src/python[srt_mps]"
uv pip check --python "$SG"
"$SG" - <<'PY'
import importlib.metadata as md
import torch
print({pkg: md.version(pkg) for pkg in ("sglang", "torch", "transformers", "mlx")})
print("Torch MPS available", torch.backends.mps.is_available())
print("CPU BF16", torch.ones(2, dtype=torch.bfloat16) @ torch.ones(2, dtype=torch.bfloat16))
PY
```

The build setting skips optional Rust extensions when Cargo is unavailable. [The build hook](https://github.com/sgl-project/sglang/blob/v1.0.1/python/setup.py) supports this choice. A successful dependency check says the installed packages satisfy their declared requirements. Model loading is a separate test.

### Reproduce the recorded CPU run

Apply the [small compatibility patch](assets/phase-06/darwin-single-cpu.patch) only inside this dedicated, pinned Apple Silicon checkout. The CPU path in this revision expects Linux CPU topology and native helper libraries. The patch uses the project's own Triton import compatibility code on a CPU-only Mac, defers optional kernel imports, and uses one CPU scheduling domain with PyTorch threads. It also limits process discovery to this engine's own workers because system-wide enumeration was unavailable. Speculative kernels and multi-rank execution are outside the patch's scope. The radix implementation, attention math and Qwen weights are unchanged. This adaptation is part of the experimental setup.

```bash
git -C "$S6/src" apply --check "$TOOLS6/darwin-single-cpu.patch"
git -C "$S6/src" apply "$TOOLS6/darwin-single-cpu.patch"
git -C "$S6/src" diff --stat
git -C "$S6/src" diff --exit-code HEAD -- python/sglang/srt/mem_cache/radix_cache.py
export SGLANG_USE_CPU_ENGINE=1 SGLANG_USE_MLX=0 GLOO_SOCKET_IFNAME=lo0
export PHASE6_MODEL="$S6/qwen05"
unset HF_HUB_OFFLINE
"$SG" "$BOOK/assets/engine-labs/model_snapshot.py" \
  --repo Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --output "$PHASE6_MODEL" --manifest "$R6/model.json"
shasum -a 256 "$PHASE6_MODEL/model.safetensors"
export HF_HUB_OFFLINE=1
```

If Phase 5 used the same CPU snapshot, reuse the existing folder by setting `PHASE6_MODEL` to it. The recorded weights SHA-256 was `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`. The pinned [model repository](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) is public. The 4-bit MLX snapshot from the earlier Mac experiment has a different representation.

### Optional native Metal branch

To study Apple's GPU backend, use a **separate, unpatched checkout** and the matching serving extra. Use the Phase 4 MLX snapshot, verify both MPS and MLX Metal report availability and check `sglang serve --help`. Use `--backend mlx` with the helper in section 6.4. It sets `SGLANG_USE_MLX=1`, disables CUDA graphs and requests `--mlx-enable-sampling` for grammar masks. A successful import alone gives no evidence of GPU generation. Keep these results in a separate folder. On Linux hardware, follow [the upstream CPU guide](https://docs.sglang.io/docs/hardware-platforms/cpu_server) or [the GPU installation guide](https://docs.sglang.io/docs/get-started/install) for that machine instead of the Darwin steps.

## 6.3 Open the tree before loading weights

The upstream [RadixCache](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/mem_cache/radix_cache.py#L406-L450) offers a simulation constructor. We exercise its actual match, split, lock and eviction methods on CPU. A recording allocator captures which synthetic slot IDs would be freed. No model runs during this exercise.

```bash
"$SG" -B "$TOOLS6/radix_walk.py" --output "$R6/radix.json"
"$SG" -B "$TOOLS6/radix_replay.py" --model "$PHASE6_MODEL" --out "$R6"
```

[Step through all nine recorded events](assets/phase-06/radix-lab.html) and try different page sizes. The interactive diagram works offline.

The first experiment uses tiny IDs so every number can fit on paper. Above each branch are the token IDs. Below them are the corresponding slot IDs. In a real pool each slot identifies stored K and V data across attention layers.

```text
                    shared prefix            private suffixes

                                         ┌── [40, 50]   A
                                         │   104  105
root ────────────── [10, 20, 30] ────────┤
                    101 102 103          │
                                         └── [60, 70]   B
                                             106  107
```

| Step | Indexed | Protected | Evictable | Why |
|---|---:|---:|---:|---|
| Insert A | 5 | 0 | 5 | One path represents five positions. |
| Look up B | 5 | 0 | 5 | The edge splits after ID 30. The first three slots still exist only once. |
| Add B's tail | 7 | 0 | 7 | Only two more slots enter the index. |
| Pin A | 7 | 5 | 2 | The live request protects its branch and shared ancestors. |
| Ask for one free slot | 5 | 5 | 0 | The sole eligible leaf holds slots 106 and 107. Both leave together. |
| Release A | 5 | 0 | 5 | The five slots become eligible for eviction. |
| Evict five | 0 | 0 | 0 | The last private tail leaves, then the shared path. |

The interesting number is **two**. [Eviction](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/mem_cache/radix_cache.py#L642-L691) removes eligible whole leaves until it reaches the requested budget or runs out. After reclaiming B's tail, looking up A still found five positions. B still matched its first three. Changing the very first token or switching the `extra_key` namespace produced zero hits.

**What if space is organized in pages?** A and B share three IDs. Our second pass inside `radix_walk.py` varied the simulated page size. One-position pages yielded 3 hits. Two-position pages yielded 2. Four-position pages yielded 0. There is no complete common page of four. This demonstrates why the tree data structure alone cannot predict how many positions a backend will reuse.

Then `radix_replay.py` supplies real token IDs from the Qwen tokenizer, reusing the [Phase 5 prompt generator](assets/engine-labs/prefix_compare.py). It checked 21 lookups per setting, including one warm-up, across page sizes 1 and 32 and a disabled-cache control. All 63 checks passed. Both enabled cases found 1,024 shared positions on each warm request because 1,024 is divisible by both page sizes. The disabled tree found zero. This is a test of indexing with unlimited synthetic slots. To find out what a live service does, we need actual generation.

## 6.4 Load one model and reach it two ways

A local batch job can call an engine directly. A web application can send the same kind of work to a long-lived service. We use both to check where model execution begins.

**First, run the offline job.** The [driver](assets/phase-06/engine_lab.py) builds a single `sglang.Engine`, sets temperature to zero, supplies a completion prompt and calls `shutdown` in a `finally` block. The Python main guard protects subprocess startup on macOS. See the [offline API guide](https://docs.sglang.io/docs/basic_usage/offline_engine_api).

```bash
"$SG" -B "$TOOLS6/engine_lab.py" --backend cpu --model "$PHASE6_MODEL" \
  --mode offline --out "$R6/offline"
cat "$R6/offline/offline.json"
```

The prompt `The capital of France is` consumed five tokens. The continuation began with `Paris.` and continued past the answer until the 16-token cap. The finish reason was `length`. It proves local generation. We still have to evaluate relevance and factual accuracy.

**Next, start the online experiment.** The same driver starts a fresh local service, waits for `/health`, checks `/v1/models` and `/server_info`, generates a chat answer, runs the prefix, workload and structured-output probes, then stops the server it created. It refuses to overwrite a results directory or launch on an occupied port. The default is `127.0.0.1:18016`. Our successful test used `18017`. All traffic stays on loopback. A full run can take several minutes.

```bash
"$SG" -B "$TOOLS6/engine_lab.py" --backend cpu --model "$PHASE6_MODEL" \
  --mode online --port 18017 --out "$R6/online"
cat "$R6/online/metadata.json" "$R6/online/first.json"
```

Our first chat asked for an explanation of a queue in two sentences. The service reported 37 input tokens and produced 29 output tokens. The answer missed the key first-in, first-out property. The HTTP call worked, and the content still needed review.

Then run a **fresh disabled-cache control**. This starts another server with `--disable-radix-cache` and repeats the same inventory questions. No past warm-up or model process carries over from the first server. The control checks the resolved flag in `/server_info` before making a measurement.

```bash
"$SG" -B "$TOOLS6/engine_lab.py" --backend cpu --model "$PHASE6_MODEL" \
  --mode control --port 18017 --out "$R6/control"
cat "$R6/control/metadata.json"
```

Our [server arguments](https://docs.sglang.io/docs/advanced_features/server_arguments) cap a sequence at 2,048 positions, the total token pool at 4,096 and running requests at four. Each prefill chunk can contain up to 512 positions. In the CPU experiment, PyTorch runs eagerly with six threads, overlap scheduling disabled and `torch_native` attention. A first attempt with compilation enabled reached HTTP health but hit a local C++ linker error when sampling. Eager execution avoided that dependency. Startup also logged stack-limit and shared-memory snapshot warnings. An offline shutdown reported cleanup of one semaphore. These are operational limitations of this local exercise.

## 6.5 Read the prefix evidence

Before looking at latency, predict the cache column. Each trial changes the first ID so previous trials cannot prime the next document. Every request still generates 16 tokens. We force this length to make work comparable, so some answers continue beyond a natural stopping point.

```text
cold          [A][       box records and question marker       ][box color?]
warm          [A][       box records and question marker       ][token color?]
early change  [F][       box records and question marker       ][box color?]
unrelated     [K][       bird records and question marker      ][where?]
              └────────────── 1,024 positions ──────────────────┘
```

The letters are single-token labels for trial one. The 1,024 positions include the label. The cold and warm questions diverge at the next ID. Changing the very first ID breaks the common prefix, even if the rest of the text matches exactly. Reusing later states with a changed earlier context could silently change the answer.

```bash
head -n 5 "$R6/online/prefix.jsonl"
grep 'Prefill batch' "$R6/online/server.log" | head -n 11
cat "$R6/online/prefix-summary.json" "$R6/control/prefix-summary.json"
```

For the first cold prompt, the scheduler processed 1,033 positions as 512 + 512 + 9. The next prompt had 1,032 positions. The scheduler reported **1,024 cached and eight new**, and the response usage and `sglang:cached_tokens_total` counter delta both reported 1,024. The first answer identified red boxes. The second identified blue tokens. We reused an earlier computation while still answering the new question.

In this chapter, **server TTFT** is the change in the sum of first-token times between [metrics readings](https://docs.sglang.io/docs/references/production_metrics) with exactly one new observation. **Client first text** includes the round trip and waits for a nonempty text fragment. **Total** waits for the stream to finish. The first text can arrive after the first generated token.


Each number below is a median across five trials, in milliseconds. The reused column comes from the returned usage object. One extra warm-up was excluded from each table.

| Radix cache | Case | Prompt | Reused | Server TTFT | Client first text | Client total |
|---|---|---:|---:|---:|---:|---:|
| On | Cold | 1,033 | 0 | 7,866 | 7,868 | 8,144 |
| On | Warm | 1,032 | 1,024 | 1,871 | 1,873 | 2,151 |
| On | Early change | 1,033 | 0 | 7,726 | 7,728 | 7,996 |
| On | Unrelated | 1,032 | 0 | 7,691 | 7,693 | 7,956 |
| Off | Cold | 1,033 | 0 | 8,043 | 8,046 | 8,332 |
| Off | Warm | 1,032 | 0 | 7,888 | 7,890 | 8,168 |
| Off | Early change | 1,033 | 0 | 7,972 | 7,974 | 8,251 |
| Off | Unrelated | 1,032 | 0 | 7,904 | 7,906 | 8,180 |

The warm prompt kept 99.2% of its input positions and cut median server TTFT by about 76% relative to the cold prompt. The more revealing comparison holds the prompt itself fixed and disables reuse. That control keeps the same checkpoint, local driver, client and sampling settings. With reuse disabled, the identical warm question took 7,888 ms to its first token. Enabling reuse saved about 6.02 seconds at the median. This is a difference of two medians from separate runs.

For a second check, line up the HTTP usage with the [scheduler trace checker](assets/phase-06/scheduler_trace.py). It finds the entire ordered sequence of prefill batches in each log, then saves just the counts. Keep the complete server logs local, since those can contain environment paths and configuration information.

```bash
"$SG" -B "$TOOLS6/scheduler_trace.py" --run "$R6/online"
"$SG" -B "$TOOLS6/scheduler_trace.py" --run "$R6/control"
```

The checker matched 53 prefill batches with reuse enabled and 63 with reuse disabled. This includes the initial warm-up. Each of the five warm questions used one batch instead of three. That accounts for all ten fewer batches.

There is a subtle monitoring trap here. The first cold result explicitly said zero in usage. The cache counter had yet to appear at all. The [metrics collector](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/observability/metrics_collector.py#L2247-L2270) increments it only when the cached count is positive. A missing counter by itself cannot prove a miss. The comparison script reports those missing observations separately.

## 6.6 Why eight fresh positions can still take so long

If only eight positions are fresh, why did the request still take nearly two seconds to the first token? Go back to the attention calculation from Phase 3. The last position may need information from every earlier position. Reuse saves building those earlier keys and values. It leaves the work to read and attend to them. The backend also chooses the shapes to send into an attention kernel.

```bash
sed -n '103,171p' "$SRT/layers/attention/torch_native_backend.py"
"$SG" -B "$TOOLS6/attention_shape.py" --output "$R6/attention-shape.json"
cat "$R6/attention-shape.json"
```

The [shape probe](assets/phase-06/attention_shape.py) calls the real `torch_native` extend routine on **synthetic float32 tensors** with two query heads and a head dimension of 16. It records what the function passes to PyTorch scaled dot product attention (SDPA), then checks the returned rows against a direct masked softmax calculation.

```text
Eight queries for positions 1024 to 1031

input Q        [8 fresh rows]
                        │
SDPA Q         [1,024 placeholder rows][8 fresh rows]
SDPA K and V   [1,024 earlier states  ][8 new states]
                        │
output         [discard leading rows  ][keep 8 rows ]
```

| Existing prefix | Fresh queries | Query rows seen by SDPA | Returned rows |
|---:|---:|---:|---:|
| 0 | 8 | 8 | 8 |
| 1,024 | 8 | 1,032 | 8 |
| 1,032 | 1 | 1,033 | 1 |

The [pinned implementation](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/layers/attention/torch_native_backend.py#L103-L171) puts fresh queries at the end of a full-length tensor. With a square causal mask, the first fresh query can then see its entire prefix plus itself. Earlier query outputs are discarded. All three examples agreed with our direct computation to within 0.000001 in maximum absolute error.

This is one plausible contributor to the observed delay. We measured shapes in a separate experiment. We did not profile how the online request divided its time among kernels. The routine used here handles a prompt extension. A decode step can use a different routine. Other attention backends can implement the same mathematical result with different intermediate shapes. **A cache hit tells us how many earlier positions were reusable. Timing tells us the savings on this execution path.**

## 6.7 Ask the two engines the same questions

The first test changed the last question. The second repeats the **entire** 1,033-token prompt. Predict whether all 1,033 positions will be reused.

The SGLang workload already ran in the online step. Repeat the identical [client probe](assets/phase-06/probes.py) against a fresh vLLM CPU service. This uses the [Phase 5 container launcher](assets/engine-labs/cpu_engine.sh) and the same unquantized Qwen snapshot. It needs Docker with enough memory for the 7 GiB container. Leave the service alone during measurements, since even a single earlier matching prompt could affect the results.

In terminal A, keep the setup variables from section 6.2 and run the following.

```bash
export CPU_MODEL="$PHASE6_MODEL"
export PHASE54_PORT=18010
sh "$BOOK/assets/engine-labs/cpu_engine.sh" on
```

In terminal B, start in the workbook directory. Update the model path if you reused an earlier snapshot. Wait for a successful health response before running the driver.

```bash
export BOOK="$PWD"
export TOOLS6="$BOOK/assets/phase-06"
export S6="$HOME/Projects/learning/inference-lab/sglang-v101"
export SG="$S6/.venv/bin/python"
export R6="$S6/results"
export PHASE6_MODEL="$S6/qwen05"
curl --fail --silent --show-error --max-time 10 http://127.0.0.1:18010/health
"$SG" -B "$TOOLS6/probes.py" --engine vllm --port 18010 --out "$R6/vllm"
"$SG" -B "$TOOLS6/review.py" --replay "$R6/radix-replay.json" \
  --online "$R6/online" --control "$R6/control" --vllm "$R6/vllm" \
  --output "$R6/comparison.json"
```

Stop only the vLLM lab server in terminal A with Control-C after the driver finishes. The [review script](assets/phase-06/review.py) checks that prompt plans and the tokenizer file have matching fingerprints, that the test rows are present and that the expected output lengths and cache counts were observed. If checks fail, keep the raw results. For a rerun, use fresh output paths. The helpers deliberately avoid overwriting existing evidence.

### Test 1. A shared document, different questions

Both services reported the same reuse pattern for all 20 measured prompts. This table gives the median **client first text** in milliseconds. It is the same client-side measurement in each row.

| CPU service | Cold | Warm | Early change | Unrelated |
|---|---:|---:|---:|---:|
| SGLang 1.0.1, adapted Darwin build | 7,868 | 1,873 | 7,728 | 7,693 |
| vLLM 0.35.0, Linux container | 2,609 | 45 | 2,822 | 2,669 |

The shared portion fits exactly into 32 blocks of 32 tokens. Both the one-position SGLang pages and the 32-position vLLM blocks can represent that boundary. Each runtime saved the same number of positions. Each delivered warm text sooner on this machine. The size of that improvement varied considerably.

### Test 2. Repeat an entire prompt, then add clients

The driver primes one 1,033-token question once before the timed trials. It then sends **eight requests per trial**, keeping at most 1, 2 or 4 in flight. Concurrency order rotates between trials. Each stream must finish with 16 generated tokens. Per engine we collected 72 timed streams and 1,152 output tokens.

Every SGLang stream reported **1,032 cached**. In [the request code](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/req.py#L1233-L1255), the initial upper limit is `input_len - 1`. A final position is processed to obtain the score distribution that begins the continuation. Every vLLM stream reported **1,024 cached**, consistent with 32 complete blocks and nine remaining positions. The last block would have been partial.

We compute aggregate output tokens per second as 128 divided by the wall time for each group of eight requests. For latency, we take the median of the individual client times in each group. Each table entry is the median across three trials.

| CPU service | In flight | First text (ms) | Full response (ms) | Output tokens/s |
|---|---:|---:|---:|---:|
| SGLang | 1 | 1,927 | 2,243 | 7.14 |
| SGLang | 2 | 3,718 | 4,211 | 7.57 |
| SGLang | 4 | 7,338 | 8,225 | 7.78 |
| vLLM | 1 | 59 | 567 | 23.78 |
| vLLM | 2 | 116 | 742 | 42.30 |
| vLLM | 4 | 177 | 981 | 63.75 |

With four people waiting, each person waited longer on both services. The vLLM configuration completed more output per second as concurrency increased. The SGLang configuration only grew from 7.14 to 7.78 tokens/s. Its extend routine loops over sequences, and the full-length SDPA input can remain even for a single new position. Seeing several requests in flight does not guarantee equally efficient batching at every layer.

**How far can we generalize?** The model, tokenizer, prompt IDs, six-thread target, BF16 setting, context length, output cap and client matched. The OS, packaging, CPU affinity, kernels and KV pools differed. The container had a 256 MiB cache budget. The Mac engine used 4,096 token slots. Some measurements overlapped other activity on the machine. Even temperature zero yielded different continuations. These timings describe two specific systems. A performance ranking would require matched hardware and runtimes, controlled background load, more trials and representative workloads.

## 6.8 When another program has to read the answer

Imagine an application waiting for an object with exactly two string fields, `city` and `country`. A person can read a short answer wrapped in Markdown. A strict JSON parser will reject the backticks.

Our online run tested one prompt three times with ordinary decoding and three times with a [JSON Schema constraint](https://docs.sglang.io/docs/advanced_features/structured_outputs). All six requests used temperature zero, the same model and the same question. Read the raw output first.

```bash
cat "$R6/online/structure.json"
sed -n '/^def structured(/,/^def counters(/p' "$TOOLS6/probes.py"
```

| Request | Raw JSON matching schema | Correct parsed values | Structured-request counter |
|---|---:|---:|---|
| Plain instruction | 0 of 3 | No parseable objects | No increase observed |
| Schema supplied | 3 of 3 | 3 of 3 | Increased by one per request |

All six answers contained Paris and France. Every plain answer added Markdown fences. Every constrained answer could be passed directly to `json.loads`. The configured grammar backend was `llguidance`. A grammar limits the possible next tokens to continuations allowed by the structure. The schema permitted any strings, so a perfectly formatted but wrong capital could still pass. We checked the values separately. Repeating a single deterministic task shows a concrete integration issue and says little about accuracy across other questions.

### Time the parser experiment and deliberately ask for a wrong value

For sections 6.8 and 6.9, restore `SG`, `TOOLS6`, `R6` and `PHASE6_MODEL` if you have changed terminals. Section 6.7 shows the paths. These isolated CPU probes use loopback for their internal process group. No existing inference server is needed.

The first six replies settled the integration question. They did not tell us what a constraint cost. To measure that, the [timed driver](assets/phase-06/schema_timing.py) launches a separate two-thread CPU instance on loopback port 18026, warms up each mode, then alternates their order across six pairs. It clears its own prefix cache before every request, outside the measured interval. Each request uses the same 47 input positions. This is a warmed service with a cold prompt cache. The grammar implementation can keep earlier compilation work.

```bash
export GLOO_SOCKET_IFNAME=lo0
"$SG" -B "$TOOLS6/schema_timing.py" --model "$PHASE6_MODEL" --out "$R6/schema-run"
cat "$R6/schema-run/512/summary.json"
tail -n 1 "$R6/schema-run/512/events.jsonl"
```

Read the [15 individual results](assets/phase-06/schema-timing.json), including the two excluded warm-ups and the final deliberately inconsistent case. In every row the API reported zero prompt reuse. Each metrics interval contained one first-token observation.

| Six measured requests per mode | Median server TTFT | Median client total | Output tokens each | Valid raw objects |
|---|---:|---:|---:|---:|
| Plain | 586 ms | 1,257 ms | 21 | 0 of 6 |
| Constrained | 598 ms | 1,214 ms | 17 | 6 of 6 |

The plain answers were human-readable. Removing the Markdown fences let all six parse with the expected values. With the schema, the client received four fewer tokens per answer. The median first token took about 12 ms longer while the median total fell by about 43 ms. Differences in output length, system activity and the small number of pairs prevent assigning a precise cost to the grammar.

Now read the last row. We asked for the capital of France and deliberately restricted the only allowed values to `Rome` and `Italy`. The model returned those exact strings. The object met the schema and failed the factual check. The application supplied the wrong contract. This experiment covers a flat object of strings and a pair of single-value enums. Other JSON Schema features remain untested.

## 6.9 Watch a real prefix leave memory

Return to the seven-slot example. That test exposed the index directly, with synthetic slot IDs. Can we force the same behavior through the model server? Our goal is to see an item survive pressure, see another disappear, and determine how it becomes reusable again.

Use three 96-token prompts, A, B and C. Only the first ID differs. Each prompt asks for exactly **one** generated token. The forward pass over the prompt produces that token. The new token never has to be fed back into the model, which keeps the accounting simple. Every repeated prompt can match at most 95 positions in this serving path.

The [pressure driver](assets/phase-06/radix_pressure.py) starts two dedicated, short-lived servers in sequence. It uses two threads, a maximum of one running request, 192 positions per sequence, one position per page and explicit LRU eviction. One server has 256 total slots and the other has 512. The model and prompt IDs stay fixed. A private model alias verifies ownership before the driver clears the test cache. Run only against the isolated instances it launches on loopback ports 18024 and 18025. The script stops each child before starting the next one.

```bash
export GLOO_SOCKET_IFNAME=lo0
"$SG" -B "$TOOLS6/radix_pressure.py" --model "$PHASE6_MODEL" --out "$R6/pressure"
"$SG" -B "$TOOLS6/check_pressure.py" --run "$R6/pressure"
cat "$R6/pressure/256/events.jsonl"
grep -E 'Schedule prefill:|Prefill batch' "$R6/pressure/256/server.log" | head -n 20
```

You can also [read the counts for all 28 calls](assets/phase-06/pressure-summary.json) without launching a server.

### Predict what should leave

The first requests read A, then B. We return to A immediately before C arrives. With a 256-slot pool these are the counts at the scheduling decision for C.

```text
Before C     [ A 96, touched again ][ B 96, older ][ free 64 ]
Need         [ C 96 ]
Shortfall    96 needed minus 64 free = 32

After C      [ A 96 remains ][ C 96 added ][ free 64 ]
```

This diagram shows logical occupancy. Physical addresses can be scattered. With Qwen's 24 layers, two KV heads, 64 features per head and two bytes per BF16 element, one logical position accounts for 2 × 24 × 2 × 64 × 2 = 12,288 bytes. The two token capacities correspond to **3 MiB and 6 MiB** of raw KV payload. This excludes allocator overhead, padding, model weights and temporary tensors. The full 4,096-position service from section 6.4 corresponds to 48 MiB by the same calculation.

### Read three independent measurements together

The [scheduler](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/scheduler.py#L5251-L5290) logs free and evictable slots when it picks the request. The prefill line reports fresh and cached positions. The HTTP usage and [eviction metrics](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/mem_cache/base_prefix_cache.py#L522-L528) tell us what happened during the call. The [checker](assets/phase-06/check_pressure.py) matches these in order after each confirmed reset.

| Request | Free at selection | Evictable at selection | Reused | Fresh | Positive eviction delta |
|---|---:|---:|---:|---:|---:|
| 1. A | 256 | 0 | 0 | 96 | None |
| 2. B | 160 | 96 | 0 | 96 | None |
| 3. A again | 64 | 97 | 95 | 1 | None |
| 4. C | 64 | 192 | 0 | 96 | 96 |
| 5. A again | 64 | 97 | 95 | 1 | None |
| 6. B again | 64 | 192 | 0 | 96 | 96 |
| 7. B once more | 64 | 97 | 95 | 1 | None |

**Why only 97 evictable at step 3?** The request is already using 95 positions. Subtract 64 free and 97 evictable from 256. The remaining 95 agree with both the prefill line and the client. When A finishes, its positions become eligible for eviction again. At step 4 the count returns to 192.

**Why evict 96 when the shortfall is only 32?** The [LRU policy](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/mem_cache/evict_policy.py#L17-L20) favors older leaves. B's prompt formed a single 96-position leaf. The eviction counter increased by 96 in one pass. The next calls supply evidence of *which* prompt survived. A still hit 95 while B hit zero. That identity is inferred from the probes. The aggregate counter alone cannot name B.

**How did B come back?** Step 6 processed 96 fresh positions. Step 7 reused 95 of them. B was recomputed and inserted again. This service had no second storage tier configured to recover a snapshot.

### Change recency, then capacity

We cleared the dedicated server and reversed the extra touch, sending A, B, B, C, B, A, A. The extra access now favored B. After C, B hit 95 while A hit zero, and the final A hit 95 again. Both directions were repeated on the larger pool. All three 96-position prompts then fit at once.

| Two sequences per pool | Reused positions | Fresh positions | Positive eviction passes | Positions reclaimed |
|---|---:|---:|---:|---:|
| 256 slots | 570 | 774 | 4 | 384 |
| 512 slots | 760 | 584 | None observed | None observed |

The larger pool saved another 190 positions, two additional 95-position hits. In the larger run the eviction counter never appeared. The extra capacity, intact repeated hits and scheduler counts agree that both original prompts survived. The smaller run gave direct evidence of four eviction passes. Reclaiming those slots made room inside the allocated pool. It does not imply the application returned memory to the operating system.

## 6.10 How many useful answers arrived on time?

Raw throughput tells us how many tokens emerged. Suppose a reader needs a usable answer within a deadline. For this exercise only, choose **first visible text within 2 seconds and completion within 4 seconds**. Require a complete 16-token stream and the correct box color. The deadline is a retrospective teaching choice. It was not a production target or a threshold chosen before measurement.

```bash
"$SG" -B "$TOOLS6/audit_streams.py" --sglang "$R6/online" --vllm "$R6/vllm" \
  --first 2000 --full 4000 --out "$R6/stream-audit.json"
```

The [audit](assets/phase-06/audit_streams.py) only reads the original section 6.7 files. It grades the first standalone mention of red or blue because the repeated question asks about the **box**, which is red. Its contents are blue. Read the [graded replies](assets/phase-06/stream-audit.json) to see why a check for the word red anywhere would be misleading. A few answers began with blue and mentioned the red box later. This rule is tailored to one question. It makes no general assessment of answer quality.

All 144 streams met the transport and length requirements. Each row pools 24 requests across three groups. The nearest-rank p95 here is the 23rd shortest time in 24. With a sample this small it is sensitive to individual slow responses. The tail is the time **from first text until completion**. It includes client and transport overhead, so it cannot identify the duration of one decode kernel.

| CPU service | In flight | p95 first / full (ms) | Median tail (ms) | On time | Correct color | Both | Useful requests/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| SGLang | 1 | 2,417 / 2,778 | 286 | 19 | 24 | 19 | 0.344 |
| SGLang | 2 | 3,872 / 4,370 | 451 | 0 | 24 | 0 | 0 |
| SGLang | 4 | 8,174 / 8,987 | 722 | 0 | 24 | 0 | 0 |
| vLLM | 1 | 131 / 1,070 | 524 | 24 | 24 | 24 | 1.555 |
| vLLM | 2 | 153 / 2,162 | 589 | 24 | 24 | 24 | 2.372 |
| vLLM | 4 | 387 / 1,327 | 783 | 24 | 17 | 17 | 2.864 |

To compute **goodput**, divide qualifying requests by the sum of group wall times. For example, 17 qualifying requests in 5.9357 seconds yield 2.864 useful requests/s. Adding individual request durations would count concurrent time more than once.

In the adapted CPU service, adding clients pushed the first text past this target even though all replies gave the expected first color. In the container run, all streams arrived within the deadlines, yet seven of the 24 at concurrency four answered blue. Those seven appeared across all three trials, in counts of 3, 2 and 2. We observed a change in output under this workload. These records do not isolate the cause. Investigating it would require comparing input IDs, backend outputs and the first divergent token scores under controlled scheduling.

If this single question required every reply to name the correct color, the four-client container run would fail that acceptance test even though it had the best goodput in its own series. Test a different deadline with a new output filename before choosing a configuration. The timings apply to the specific CPU setups in section 6.7.

## What to carry forward

1. Two prompts can share storage only while their token histories and relevant cache identities agree. A split can reuse earlier slots without copying them.
2. A running request can protect a shared path. Releasing the request makes the path eligible for eviction, and reclaiming a leaf can free more slots than requested.
3. An index hit, the shapes passed to attention and the time to the first visible text answer different questions. Use all three when diagnosing a slow warm request.
4. A constrained response can fix a parser failure. Validate its meaning independently.
5. Count which responses meet a stated deadline and pass a content check. A service can finish every stream while meeting neither goal consistently.

Now remove the common prefix entirely. Every input position is fresh. [Phase 7](phase-07-advanced-inference.md) asks what else we can save by changing how weights are stored, how attention is computed or how many tokens a step can propose.
