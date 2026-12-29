### 5.6B. When is reading saved KV worth it?

Suppose an engine has lost a prefix from its local cache. Another worker has saved that prefix to a file. Your next question adds just 12 tokens. Would you first read the saved keys and values, or send the entire prompt through the model again?

The previous experiment proved a process boundary could be crossed. Starting a new interpreter would obscure the cost of the next decision. Here we keep **one CPU process and one model** alive. We replace just the way the engine obtains state for the prefix.

#### Choose the timer before running anything

```text
                          Same model, same requested token IDs
                     ┌───────────────────┴────────────────────┐
Recompute            │                                        │   Restore
                     v                                        v
       Process prefix + 12 suffix tokens         Read and validate identity manifest
       with an empty KV cache                     Read complete tensor file
                     │                            Check its digest and load tensors
                     │                            Rebuild all 30 layers of state
                     │                            Process 12 fresh suffix tokens
                     v                                        v
              Select first ID                         Select first ID
                     └───────────────────┬────────────────────┘
                                         v
                     Compare both IDs and all vocabulary scores
```

The timer starts with token IDs already available. It stops after greedy selection of the first output ID. Both paths leave a working cache of the same length. An end-of-message token counts as a selection even when the reader would see no text. The result is a **local time to the first selected ID**. There is no network, queue, streaming client or rendering step.

We compare exact token prefixes of length 4, 32, 128 and 512. Each comes from the same repeated sentence about a blue cube and a red ball. The test appends the same 12-token suffix to each prefix. We deliberately join token IDs rather than asking a tokenizer to find the same text boundary again. The file contains the prefix only. It has never seen the question.

```text
Question: What color is the cube?
Answer:
```

This is a controlled token workload. Some lengths end mid-sentence. The shortest prefix ends before the color fact is complete. A plausible answer on that prefix would not demonstrate retrieval of a fact. We judge whether the two computational paths agree.

#### Run the experiment

Open a terminal in the workbook root, the folder containing `assets/`. The code requires the existing Phase 3 SmolLM2 checkpoint, tokenizer evidence and Python environment. It runs offline. It writes temporary tensors, removes them after measurement, and keeps the JSON in a fresh directory.

```bash
export WORKBOOK="$PWD"
export LEARN_ROOT="$HOME/Projects/learning/inference-lab"
export PHASE3="$LEARN_ROOT/inference-foundations"
mkdir -p "$LEARN_ROOT/engine-lab/evidence/kv"
export TIMING="$(mktemp -d "$LEARN_ROOT/engine-lab/evidence/kv/timed-XXXXXX")"
HF_HUB_OFFLINE=1 "$PHASE3/.venv/bin/python" -B \
  "$WORKBOOK/assets/phase-05/transfer_benchmark.py" \
  --phase3 "$PHASE3" --out "$TIMING" --pairs 8
```

The script first checks the model identity and loads the weights once. For each length it creates a bundle with just that prefix. It discards the original cache after export. The reader opens a new file handle, reads all the bytes and creates a fresh cache for every trial. Both paths receive two warm-ups per length. Across eight pairs at each length, each path goes first four times. A seeded shuffle varies the order of the four lengths in each round.

**Make a prediction.** A 512-position prefix has 128 times as many KV values as a four-position prefix. If the reads scale up that quickly, which of the two should be harder to justify restoring? Look at the time saved by avoiding the forward pass as well as the transfer cost.

#### What happened in 32 paired trials

The reference run used the same SmolLM2-135M-Instruct checkpoint and eager float32 execution as the handoff test. PyTorch used two threads on the arm64 Mac. Host load varied during the run. These are descriptive observations from a machine with other activity.

| Cached prefix | File + manifest bytes | Recompute median | Restore + suffix median | Paired saving | Restore faster |
|---:|---:|---:|---:|---:|---:|
| 4 | 189,646 | 21.09 ms | 22.31 ms | −0.47 ms | 4/8 |
| 32 | 1,480,206 | 28.40 ms | 20.39 ms | 7.12 ms | 8/8 |
| 128 | 5,904,556 | 60.96 ms | 26.21 ms | 34.75 ms | 8/8 |
| 512 | 23,601,529 | 197.43 ms | 40.10 ms | 156.56 ms | 8/8 |

For each trial, subtract the restore time from the corresponding recompute time. The paired saving is the median of those eight differences. Subtracting two separately calculated medians can produce a different result. Print all the differences before drawing a conclusion.

```bash
python3 - "$TIMING/transfer-benchmark.json" <<'PY'
import json, statistics, sys
data = json.load(open(sys.argv[1]))
for case in data["cases"]:
    n = case["prefix_length"]
    rows = [r for r in data["trials"] if r["prefix_length"] == n]
    savings = [r["recomputed"]["ready_ms"] - r["restored"]["ready_ms"] for r in rows]
    print(n, "paired savings in ms", [round(x, 2) for x in savings])
    print("median", round(statistics.median(savings), 2), "wins", sum(t > 0 for t in savings))
    print("control", case["identity_miss"]["lookup"])
    print("continuation", repr(case["six_token_check"]["decoded"]))
PY
```

Four observations explain the result.

1. **Short prefixes can lose.** At four positions the paired differences ranged from a 3.64 ms penalty to a 3.00 ms benefit. Finding, verifying and rebuilding 60 small tensors has a cost even for a tiny file. Four wins and four losses give no dependable advantage here.
2. **Longer prefixes can pay back that cost.** At 512 positions the direct path processed 524 fresh positions. The other path restored 512 and supplied 12 new positions. Its paired savings ranged from 137.52 to 188.37 ms. That result describes this implementation, prefix and warmed filesystem. It does not imply a universal break-even length.
3. **The suffix can still cost more with a longer prefix.** Its queries attend to more saved keys and values. Median suffix execution including selection increased from 19.06 ms at 32 positions to 27.75 ms at 512. The experiment isolates the entire suffix forward pass. It does not measure attention alone.
4. **Matching the target can still give an empty response.** At 128 positions both branches selected EOS immediately. At the other lengths both branches produced the same six-token continuation, including the line break. The reported latency for the 128-position case is meaningful for an engine step. A user-visible first-text timestamp would be undefined.

#### Separate reading from rebuilding

Each SmolLM2 position occupies `2 × 30 × 3 × 64 × 4 = 46,080` payload bytes. At 512 positions that is exactly 22.5 MiB. The tensor file adds 5,032 bytes for the header and length field. The identity manifest adds 3,537 bytes.

| Prefix length | Median read of tensor bytes | Median integrity check | Median deserialization + rebuild | Median total restore | Median suffix + selection |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.06 ms | 0.07 ms | 0.35 ms | 0.66 ms | 21.67 ms |
| 32 | 0.15 ms | 0.51 ms | 0.44 ms | 1.28 ms | 19.06 ms |
| 128 | 0.44 ms | 2.04 ms | 0.63 ms | 3.30 ms | 22.50 ms |
| 512 | 1.61 ms | 8.13 ms | 2.34 ms | 12.59 ms | 27.75 ms |

Total restore also includes reading and comparing the manifest. Component medians need not sum exactly. The files were recently written and warmed. We did not flush the operating system's file cache or observe physical device reads. These are bytes returned by file reads. Dividing them by the elapsed time would not establish SSD or network bandwidth.

On the longest prefix the integrity check took longer than reading the bytes. That identifies a cost in this helper's implementation. Skipping the check would change the experiment's correctness conditions.

#### Try to use the wrong prefix

Before warm-up the script changes only token index 1, keeps the length fixed and performs a lookup. All four test cases rejected that identity before touching the tensor file. The fallback recomputed the changed prompt with an empty cache. The longest control therefore processed all 524 positions. The matching path separately checked the whole score vector at every timed selection, then compared independently generated continuations for up to six tokens per length. All token IDs matched. The largest first-step absolute score difference was about 0.0000344.

The example accepts only the entire stored prefix or a complete miss. Other implementations can find a shorter shared prefix. Read [vLLM's prefix cache design](https://docs.vllm.ai/en/stable/design/prefix_caching/) and [LMCache identity tags](https://docs.lmcache.ai/developer_guide/cache_identity.html) before mapping this toy lookup policy to an engine.

#### Account for the first writer

A hit is useful only if someone already paid to create the state. In one setup observation for 512 positions, computing the prefix took 194.32 ms. Serializing, hashing and writing it took another 24.63 ms. A single request that first computes this state for itself and then retrieves it would pay both costs, plus the reader's work. A previous request that already needed the prefill has a different budget. Only the additional export work and retention costs need to be recovered by later hits.

```text
Expected benefit for later uses
  = hits × (recompute time − restore-and-continue time)
    − extra export cost
    − storage and miss-handling costs
```

The setup observation includes a buffered write with no durable flush. Use repeated service measurements for a capacity decision. The 512-position result leaves roughly 157 ms of paired median margin for extra transport or queueing in this local comparison. At 32 positions the corresponding margin is only about 7 ms. These are useful questions for an actual connector benchmark. No LMCache service, GPU copy, remote worker, or network transfer was measured.

**Takeaway.** A cache hit is a correctness event. A time saving is an experimental outcome. Verify them independently.
