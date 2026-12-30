# One benchmark, three winners

Give a reader 100 milliseconds to see the first text and one client wins. Allow 150 milliseconds and two clients win. At two seconds, four win. The model, machine and every answer stayed exactly the same. We changed one number while grading 72 saved replies.

## What should count as an answer?

A red box contains three blue tokens. What color is the box? The question is simple enough that we can read every answer ourselves, which turns out to be important. Here is the beginning of one [recorded reply](../lab/inference-results/phase06/vllm-cpu/workload.jsonl).

> The answer is "blue". Each record shows that a red box contains three blue

HTTP 200. Sixteen generated tokens. The word “red” appears. A health check, a length check and even a simple search for the correct color would all pass this response.

The [workload driver](../lab/inference-learning-workbook/assets/phase-06/probes.py) primed a 1,033-token prompt, then repeated it on a CPU server running vLLM 0.35.0 and Qwen2.5-0.5B-Instruct. Every timed reply reported 1,024 cached positions. We fixed the output at 16 tokens by suppressing early stopping and set temperature to zero. That keeps the amount of output comparable while allowing awkward endings. It also gives us a very specific workload, a short continuation of an almost entirely familiar document.

We used one, two and four concurrent client workers. Each group contained eight requests. We rotated the order across three rounds, giving 24 responses per setting. All 72 streams finished. All 48 answers with one or two workers named red first. With four workers, seven named blue first, distributed three, two and two across the rounds. The traces establish that association. To explain the divergence, we'd need the exact input IDs, scheduling decisions and model scores around the first different token.

## Put a price on missing the deadline

Define **goodput** for this exercise as the number of qualifying answers divided by elapsed wall time. Each answer must finish its 16-token stream, name red before blue, deliver some text by the chosen deadline and finish within four seconds. These are retrospective teaching criteria. A medical assistant or a coding tool would need a very different test of usefulness.

The [stream audit](../lab/inference-results/phase06/stream-audit.json) preserves each verdict and both times. The [grader](../lab/inference-learning-workbook/assets/phase-06/audit_streams.py) uses the first standalone occurrence of either color. We can change the timing rule without rerunning the model. From the archive's `lab` directory, run this with Python.

```python
import json
from pathlib import Path

path = Path("inference-results/phase06/stream-audit.json")
groups = json.loads(path.read_text())["vllm"]["by_concurrency"]
for limit in (100, 150, 2000):
    for workers, group in groups.items():
        hits = sum(
            r["success"] and r["label"] == "red"
            and r["first_ms"] <= limit and r["total_ms"] <= 4000
            for r in group["cases"]
        )
        print(limit, workers, hits, round(hits / group["sum_wall_seconds"], 2))
```

Each cell shows qualifying answers out of 24, followed by useful answers per second.

| First text due | One worker | Two workers | Four workers |
|---|---:|---:|---:|
| 100 ms | **21 at 1.36/s** | 7 at 0.69/s | 2 at 0.34/s |
| 150 ms | 24 at 1.56/s | **21 at 2.08/s** | 4 at 0.67/s |
| 2,000 ms | 24 at 1.56/s | 24 at 2.37/s | **17 at 2.86/s** |

How can 17 beat 24? The four-worker groups took a combined 5.9357 seconds. The two-worker groups took 10.1202. Divide by the [three group durations added together](../lab/inference-results/phase06/vllm-cpu/workload.json), including time spent on answers that failed. Adding individual request times would charge the same second several times when requests overlap.

At the most generous deadline, four workers deliver the highest useful rate and get almost 30% of the colors wrong. If the application requires at least 95% correct on this test, that setting is ineligible. **Apply minimum quality requirements before ranking eligible settings by speed.** For a deployment decision, set those requirements in advance and evaluate on fresh examples. A repeated question cannot estimate general accuracy.

## Which event started the clock?

A time to first token, or TTFT, means little without knowing who held the stopwatch. In a [separate, isolated cache probe](../lab/inference-results/phase05/on.json), the first warm request gives us three different readings.

| Observer | Start and stop | Elapsed |
|---|---|---:|
| vLLM server | Request arrival to first token measurement | 48.37 ms |
| Streaming client | Before sending to first nonempty text fragment | 50.52 ms |
| Streaming client | Before sending to stream terminator | 616.30 ms |

The [vLLM statistics code](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/metrics/stats.py) measures first-token latency from request arrival. To recover this observation, the [probe](../lab/inference-learning-workbook/assets/engine-labs/prefix_compare.py) sampled the server's cumulative TTFT sum before and after the request. It also required the observation count to increase by exactly one. If five requests completed, subtracting the sums and dividing by five could give a group mean. It couldn't identify the slowest caller.

On the client, a stream can begin with metadata or an empty string. The probe waited for nonempty text. [NVIDIA's account of GenAI-Perf](https://developer.nvidia.com/blog/llm-benchmarking-fundamental-concepts/) explains a similar choice. A fragment can carry several tokens, and whitespace alone can satisfy a nonempty-string check. Seeing the first useful word on screen is yet another event. The 2.15 millisecond difference between the first two rows includes differences in measurement boundaries, buffering and transport. Charging all of it to the network would be speculative.

## Listen to the reader already in the room

Averages can conceal an uncomfortable pause. The [vLLM benchmark implementation](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/serve.py) computes time per output token for a multi-token reply by subtracting time to first token from latency and dividing by the remaining token count. One two-second stall and twenty 100-millisecond stalls can contribute the same amount to that average over equal-length outputs.

To expose interference, our [paired client](../lab/inference-learning-workbook/assets/engine-labs/chunked_prefill.py) waited until reader A saw text, then submitted a 1,400-token prompt for B. The Linux ARM64 CPU runs used BF16 weights, disabled prefix caching and measured three pairs per setting with solo controls. [Chunked prefill](https://docs.vllm.ai/en/v0.35.0/configuration/optimization/) lets the server divide B's input processing across steps. Each mixed step kept one position for A to advance.

With a [512-position budget](../lab/inference-results/phase04/cpu-512.json), B got 511, 511 and 378 positions. A's longest pauses ranged from 1.30 to 1.36 seconds. With [1,024 positions](../lab/inference-results/phase04/cpu-1024.json), B needed only two chunks. A's longest pauses now ranged from 2.38 to 2.50 seconds. An illustrative two-second pause limit would separate all six trials. Meanwhile B's first-text times overlapped across settings. The client measured gaps between text fragments, so we cannot tie a particular pause to a kernel.

The two readers suggest two probes for a scheduler change. Measure how soon new work starts, and keep a stream running to see what happens to work already admitted.

## The load generator can hide a queue

The color test used a bounded thread pool. When a worker finishes, it can pick up the next job. If every response slows down, new requests start less often. This is a **closed-loop** workload. It models a fixed number of impatient clients who ask again immediately. The individual timer starts inside the worker, so time a pending job spends waiting for a free thread appears in the group duration and disappears from its own measured latency.

Now imagine a support service receiving ten new messages every second. A one-second stall still brings ten arrivals. An **open-loop** test schedules arrivals independently of previous completions. Keep both the scheduled and actual send times. If the generator itself falls behind, the difference reveals a queue on the client side.

[GuideLLM](https://vllm-project.github.io/guidellm/stable/getting-started/benchmark/) offers constant-rate and Poisson profiles. In the latter, arrivals are randomly spaced around a target rate. With [vLLM bench serve](https://docs.vllm.ai/en/stable/cli/bench/serve/), record both `--request-rate` and `--max-concurrency`. A binding concurrency cap can reduce the achieved arrival rate. Its `--goodput` option can enforce latency thresholds. The color check remains our application's job.

The [MLPerf Inference rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) use Poisson arrivals for Server and Interactive runs and impose workload-specific latency requirements. For example, [MLCommons describes two DeepSeek-R1 scenarios](https://mlcommons.org/2026/03/mlperf-inference-gpt-oss/) using the same dataset with different response-time limits. Changing the target can change the capacity a system can claim. Our groups of 24 are far too small for a comparable tail claim. Even their nearest-rank 95th percentile is just the second slowest observation.

## Did the queue get shorter or move?

The engine dashboard used to say **19.58 seconds** in the queue. Now it says **8.52**. Can we tell a customer we saved them eleven seconds?

Those numbers come from [the vLLM-Router team's replay of AgentX Full](https://vllm.ai/blog/2026-12-28-vllm-router-agent-aware-scheduling). They ran 128 concurrent sessions on 16 NVIDIA H20-3e GPUs, with prefill and decode on the same replicas. Both runs had a prefix cache hit rate near 95%. The experimental gateway could hold work at the door before admitting it to an engine.

![The original engine wait was 19.58 seconds. In the experimental run the gateway wait was 5.63 seconds and the engine wait was 8.52 seconds, with an estimated combined wait of 14.14 seconds.](../art/dist-admission.svg)

The engine saw 11.06 seconds less waiting on average. Now count the 5.63 seconds at the gateway. The authors estimate 14.14 seconds in both queues combined, an improvement of about **5.44 seconds**. If you got 14.15 by adding the two times in the lower bar, your arithmetic is fine. The authors summed the unrounded means. The two stages also measured slightly different sets of requests, which is why they call the sum an estimate.

Here is how to check it for one customer. Follow one request ID. Record its arrival at the gateway, its admission to the engine queue and the start of its first scheduled work on a common clock. Subtract adjacent times. Then keep going until the first text arrives. The customer waited through all those steps. For a 95th percentile, measure the complete interval for each request and sort those intervals. The slowest admissions and the slowest engine waits can belong to different people.

## Keep the bursts

Production arrivals can be more complicated than either a fixed pool or a single Poisson rate. [BurstGPT](https://arxiv.org/abs/2401.17644) studied 10.31 million traces from regional Azure OpenAI services and found differences in burstiness, conversation timing and response lengths. The [Azure public inference traces](https://github.com/Azure/AzurePublicDataset#azure-llmlmm-inference-traces) offer another starting point for constructing a workload. Token counts alone won't reproduce a shared prefix. Preserve that pattern separately with representative test prompts.

For the next run, replay a quiet stretch and a burst at the same average offered rate. Keep cold and warm requests identifiable. Report how many requests were scheduled, sent, rejected, timed out, completed and qualified, alongside first text and the longest pauses. Then look at a few failed answers. In this experiment, one sentence containing both “red” and “blue” changed what the benchmark was measuring.
