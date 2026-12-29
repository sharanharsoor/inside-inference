### 5.5B. What if both customers are still typing?

First, separate two kinds of pressure. In the previous experiment a completed request left reusable blocks behind. The engine could discard those without interrupting a client. This time both requests still need their state. Losing a block here can interrupt work in progress.

**Predict the failure point.** Two prompts each start with 1,280 positions, or 40 blocks of 32. The first position differs across requests so they cannot share the first block. The CPU model uses 12 KiB per position, giving a 384 KiB block. Dividing 32 MiB by 384 KiB gives 85 whole blocks. [The installed code](../../../inference-results/phase05/installed-cpu-lines.txt) reserves a null block. The 84 remaining blocks explain why 82 in use gives 97.62%, even though the configuration reports 85.

| Per stream | Last forward has processed | Blocks per stream | Two streams near the end |
|---|---:|---:|---:|
| Prompt only | 1,280 | 40 | 80 |
| 16 outputs | 1,295 | 41 | 82 |
| 128 outputs | 1,407 | 44 | up to 88 |

The last output was selected but has yet to be fed back, as in Phase 3. The two requests start slightly apart. The table predicts demand if they progress together. A 48 MiB pool has 128 whole blocks and 127 usable. The prompts and sampling settings stay fixed across the two runs.

**Read a real interruption.** In the [32 MiB timeline](../../../inference-results/phase05/iterations32.json), each array holds iteration, context tokens processed, number of generating requests and active KV percentage. The first short pair ends at iteration 20. The first long pair then looks like this.

```text
 21 to 26    admit both prompts and start generating
 27 to 87    generate together, filling the pool
 87          two generating, 100% active KV
 88          one generating, 51.2% active KV
150          one finishes, 0% active KV
151          process 62 context positions, 50% active KV
152 to 216   finish the second response
```

A drop to zero could mean everything finished. Here the next iteration shows unfinished work returning. The preemption counter increased once for this pair. Both clients received all 128 requested tokens. We did not trace the identities of individual block slots, so we cannot tell which exact pages survived from these counts alone.

| Measured outcome | 32 MiB | 48 MiB |
|---|---:|---:|
| Short pairs, before and after | 0 preemptions | 0 preemptions |
| Three long pairs | 1, 1, 1 preemptions | 0, 0, 0 |
| Context positions in iteration logs | 12,986 | 12,800 |
| Engine iterations for the ten requests | 630 | 441 |
| Requests completed | 10/10 | 10/10 |

**Why the accounting differs.** Ten fresh prompts explain 12,800 positions. The extra 186 are three 62-position steps at 151, 347 and 543. The request-level prefill sum still reported 2,560 for each pair. A dashboard limited to original input sizes would miss the extra work. At 48 MiB the [iteration log](../../../inference-results/phase05/iterations48.json) contains no such steps. The smaller pool also spent more iterations generating one stream at a time.

**Read the source with the trace.** In the installed CPU package, `vllm/v1/core/sched/scheduler.py` handles an unsuccessful allocation and chooses a victim according to policy. Follow `_preempt_request` through freeing local state, resetting computed progress and returning work to the queue. Look at `vllm/v1/core/block_pool.py` for the reserved block and usage denominator. Re-admission can discover reusable prefixes, so resetting progress alone cannot tell us how much computation will actually repeat.

**Timings need a separate experiment.** The 48 MiB run used fewer iterations but did not consistently finish sooner on this shared Mac. The host ran other CPU labs, the two pools ran in a fixed order and we did not control thermal or system load. This test measures capacity, scheduling and recovery. An isolated counterbalanced trial would be needed for a speed claim.

#### Replay the experiment

Use the dedicated CPU model directory from 5.4. Set `BOOK` to the workbook root, `CPU_MODEL` to the full Hugging Face Qwen directory, and `RUN` to a fresh evidence directory. Start with `pressure` in Terminal A. Do not share this server with other clients. In Terminal B run the probe after startup. Both terminals need their own variables.

```bash
# A
export PHASE54_PORT=18010
sh "$BOOK/assets/engine-labs/cpu_engine.sh" pressure 2>&1 | tee "$RUN/32.log"
```

```bash
# B
curl -fsS http://127.0.0.1:18010/health &&
python3 "$BOOK/assets/engine-labs/active_pressure.py" "$RUN/preempt32.json"
```

Stop A with Control-C and wait for its container to exit. Repeat with `roomy`, `48.log` and `preempt48.json`. End that server as well. The [probe](../engine-labs/active_pressure.py) samples every 75 ms plus scrape overhead. It requires a fresh server. Each pair starts behind a two-thread barrier. Compare [raw small-pool samples](../../../inference-results/phase05/preempt32.json) and [raw large-pool samples](../../../inference-results/phase05/preempt48.json). Peak waiting alone is ambiguous because arrival and admission can also cause waiting. Use the counter, iteration log and completions together.

Now the next question has a reason. When local capacity runs out, could another process restore the state more cheaply than rebuilding it?
