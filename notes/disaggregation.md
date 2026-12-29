# The price of moving a prompt

A decoder becomes available across the network 40 milliseconds before one nearby. Sending it an 8,192-token prompt sounds cheap. Sending it the work already done on that prompt can cost 768 MiB. Is the idle machine still worth using?

## Why split a request in two?

A model streams an explanation steadily until someone else submits a long report. Suddenly the next word takes much longer. Both requests may be healthy.

During **prefill**, the model processes many input positions together, keeping the accelerator's compute units busy. During **decode**, each active sequence ordinarily contributes one new position per step. At small batch sizes, reading weights and earlier attention state can dominate. A large prefill sharing a step with a decode can stretch that step for everyone.

One response is to divide the long prompt into chunks and admit some alongside the ongoing decodes. [Sarathi-Serve](https://arxiv.org/abs/2403.02310) develops this scheduling approach. It makes a strong baseline for any experiment that proposes buying more machines or moving more data.

Another response is **prefill and decode disaggregation**. Give each stage a pool of workers, then move the intermediate state between them. [DistServe](https://arxiv.org/abs/2401.09670) asks how to allocate GPUs, choose parallelism for each stage and place the groups given the bandwidth between them. The objective is goodput. A useful operational measure is the number of requests per second per GPU that finish successfully and meet both latency targets.

Time to first token measures the wait before an answer begins. Time per output token describes its subsequent pace. Track the longest inter-token gaps too. A conspicuous pause can disappear into a fine average.

## What crosses the boundary?

To skip prefill, the decoder needs the earlier keys and values at each relevant attention layer and the positions they represent. Block 17 in one process can occupy a different slot in another.

Consider a dense, full-attention model with the geometry in the [worked payload estimate](../lab/inference-results/phase07/transfer.json). It uses 24 layers, eight key/value heads per layer, 128 elements per head and two bytes per element. Count the heads that store keys and values. Several query heads may share a single KV head.

```python
layers, kv_heads, width, element_bytes = 24, 8, 128, 2
bytes_per_token = 2 * layers * kv_heads * width * element_bytes
state = 8192 * bytes_per_token
print(bytes_per_token, state / 2**20)  # 98304, 768.0
```

The leading two pays for both K and V. That gives 96 KiB per position and 0.75 GiB for this prompt. These are logical tensor bytes. Block rounding, sharding, quantization metadata and previously resident blocks can all change the traffic a link sees. A sliding attention window can also change which positions survive.

Now assume no overlap, identical service times beyond the transfer and 2 milliseconds of setup. The remote decoder's 40 millisecond head start leaves 38 milliseconds for data. Divide 0.75 GiB by 0.038 seconds. The break-even bandwidth is **about 19.74 GiB/s**.

| Effective bandwidth | Payload time | Time gained after setup |
|---|---:|---:|
| 10 GiB/s | 75 ms | 37 ms slower |
| 25 GiB/s | 30 ms | 8 ms faster |
| 50 GiB/s | 15 ms | 23 ms faster |

Suppose the remote decoder already has half the required blocks and can skip them. At 10 GiB/s the payload time falls to 37.5 milliseconds. The route now wins by half a millisecond, hardly a robust margin. These are calculated scenarios. A full deployment also changes the queues on both sides, so the 40 millisecond head start itself has to be measured under load.

## Follow one pull through NIXL

[llm-d's disaggregation architecture](https://llm-d.ai/docs/architecture/disaggregation) coordinates the two stages. In the pull path described in [its networking walkthrough](https://llm-d.ai/blog/networking-for-distributed-inference-llm-d), the decoder initiates a read of the prefiller's memory. The [NVIDIA Inference Xfer Library](https://github.com/ai-dynamo/nixl), or NIXL, gives applications common operations for registering memory, describing transfers and checking completion across different transports.

```mermaid
sequenceDiagram
    participant R as Request coordinator
    participant P as Prefill worker
    participant D as Decode worker
    R->>P: Process prompt
    P-->>R: Return handoff metadata and retain blocks
    R->>D: Continue request using metadata
    D->>D: Reserve local blocks and identify misses
    D->>P: Initiate reads for missing ranges
    P-->>D: Transfer KV into local slots
    D->>P: Signal completion
    D-->>R: Return generated output
```

With one-sided remote direct memory access, or RDMA, network hardware can serve the data read without the remote application packaging each block. New worker pairs may still need to exchange connection information and check layout compatibility on the first request.

Read vLLM's [connector interface](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py) alongside its [NIXL implementation](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py). Three transitions explain most of the engineering problem.

1. **Find the reusable range.** The scheduler asks `get_num_new_matched_tokens` how much more state is available beyond the locally computed prefix. A positive answer is a promise of work the connector can supply.
2. **Give the incoming bytes a home.** After allocating local blocks, the scheduler calls `update_state_after_alloc`. The transfer needs a mapping between the source positions and those local destinations. The worker can begin asynchronous loads with `start_load_kv`.
3. **Establish completion.** The worker reports finished operations through `get_finished`. Track failed loads separately. A decoder cannot safely consume a block still in flight, and a prefiller that recycles a source slot too early risks serving unrelated state.

The lifetimes matter most when a worker disappears. A lease bounds how long a producer retains blocks for a missing consumer. On the other side, the [vLLM NIXL guide](https://docs.vllm.ai/en/stable/features/nixl_connector_usage/) describes both failing a load and recomputing locally. Recompute may rescue the affected request while delaying every other decode sharing the worker. Count it explicitly. A successful answer alone could conceal a completely broken transfer path.

## Where LMCache fits

The first question about a report needs a handoff to a decoder. A follow-up minutes later would benefit from finding that state even after GPU eviction. Now we need retention and lookup across requests.

The [LMCache paper](https://arxiv.org/abs/2510.09665) describes both uses and techniques for batching data movement and overlapping it with computation. A concrete example is the [multiprocess disaggregated prefill guide](https://docs.lmcache.ai/mp/disaggregated_prefill.html). In that configuration, vLLM's `MultiConnector` combines a `NixlConnector` for the current handoff with an `LMCacheMPConnector` for each worker's local cache service. The prefiller first looks on its GPU, then in LMCache, then computes missing state. Sharing stored state between those separate services requires additional coordination.

[Mooncake](https://arxiv.org/abs/2407.00079) takes a broader view of the same resource problem. Its scheduler considers KV placement across a fleet and when to reject work under overload. That choice matters when the prefill pool can generate new blocks faster than the decoder pool can absorb them. Allowing more prefill work into the system can leave more memory tied up waiting for readers.

## Why DeepSeek counts different things in each pool

Two decoders can each serve eight requests while one attends to ten times as much history. The [DeepSeek-V3/R1 system overview](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md) gives a concrete answer. Its decode balancer watches both request counts and KV occupancy. Its prefill balancer watches input token counts and the work needed for attention. A scheduler that tracks requests alone would miss the discrepancy.

DeepSeek spreads specialized neural networks called experts across GPUs, a technique known as expert parallelism. Its overview describes 32-way expert parallelism across four nodes for prefill and 144-way across eighteen nodes for decode. Each unit has its own communication to schedule as tokens travel to and from experts. That traffic is separate from the KV handoff between pools.

Read the [published profiler notes](https://github.com/deepseek-ai/profile-data) alongside the overview. They show how computation on one small batch can occupy time while another exchanges data. The decode profile used 128-way expert parallelism and simulated perfectly balanced routing. Use that trace to study overlap. Predicting the tail latency of the 144-way service would require evidence about real load imbalances as well.

## What we could measure on a CPU

Our [two-process experiment](../lab/inference-results/phase05-transfer/roundtrip.json) used a different geometry. SmolLM2 stored 37 positions across 30 layers in 60 float32 tensors. The writer exited before the reader opened the file. The reader restored 1,704,960 payload bytes, processed the withheld next input and matched 12 greedy predictions from an independent calculation. It also rejected seven bad inputs, including a changed prefix and a shortened tensor.

A [second experiment](../lab/inference-learning-workbook/assets/phase-05/transfer_benchmark.py) kept one model loaded and varied the prefix. Each trial either read and checked a warm local file before processing 12 new positions, or processed the entire sequence from scratch. The timer stopped at the first selected output ID. Here is how to calculate the paired saving from the [recorded trials](../lab/inference-results/phase05-transfer/transfer-benchmark.json), starting in the archive's `lab` directory.

```python
import json
from pathlib import Path
from statistics import median

data = json.loads(Path("inference-results/phase05-transfer/transfer-benchmark.json").read_text())
for size in (4, 32, 128, 512):
    rows = [r for r in data["trials"] if r["prefix_length"] == size]
    gains = [r["recomputed"]["ready_ms"] - r["restored"]["ready_ms"] for r in rows]
    print(size, round(median(gains), 2), sum(g > 0 for g in gains))
```

| Saved positions | Median paired saving | Restore won |
|---:|---:|---:|
| 4 | −0.47 ms | 4 of 8 |
| 32 | 7.12 ms | 8 of 8 |
| 128 | 34.75 ms | 8 of 8 |
| 512 | 156.56 ms | 8 of 8 |

The four-position case is a useful warning. Correct state was available every time, and half the restores still lost. At 512 positions the [component timings](../lab/inference-learning-workbook/assets/phase-05/transfer-timing.md) put the median integrity check at 8.13 milliseconds, well above the 1.61 milliseconds spent reading the tensor bytes. The files were warm. These observations establish neither physical disk bandwidth nor remote transfer speed. At 128 positions the first selected token ended the answer immediately, so a client waiting for visible text would have no first-text timestamp.

## The experiment to run before buying capacity

Start with equal accelerator budgets and the same distribution of arrivals, prompt lengths, shared prefixes and output limits. Compare colocated chunked prefill against the split topology. Repeat with new worker pairs and warm ones. Record the first visible token, gaps between tokens, completion, failures and requests meeting both targets. Keep rejected work in the offered load.

For a sample of individual requests, join the producer's retained blocks, the consumer's local hits, connector bytes, completion notifications and any fallback to recomputation. Interrupt one transfer in an isolated test and check both the client outcome and eventual release of memory. Measure how much of the transfer actually delays the next user-visible token. Work that overlaps another necessary step need only be charged once.

NIXL, LMCache, RDMA and a split GPU fleet remain unmeasured here. Compare our idle decoder's 40 millisecond lead with the added delay the user actually experiences.
