# What shrank when the cache got smaller?

Two engineers walk into the same review. One has cut the memory for a prompt by almost ten times. The other has cut the time before the first token by sixty times. Which change will let the service accept more users tonight?

Probably the most useful thing either engineer could bring is a drawing of what remained in memory at the busiest instant.

## Put units back into the headline

A [research announcement](https://x.com/Zefan_Cai/status/2136583129792159988) reported a drop from 36 GiB to 3.75 GiB at 128K context. A [public response](https://x.com/hanwenjiang1/status/2136764247548055990) questioned how broadly to interpret it. By the time the story reached [a wider audience](https://www.linkedin.com/posts/sivasurend_a-phd-student-just-claimed-on-x-that-he-has-share-7542898272487796736-WOyD/), the word *performance* had acquired a more specific interpretation, accuracy. Which evaluation would support that reading?

Here is what we can recover from the [numbers in the announcement](https://digg.com/ai/4b26rkjq). Divide 36 by 3.75 to get 9.6. That is a 32.25 GiB saving on the stated quantity. We have no matched run of this method in our lab. The figures alone leave the model, baseline, memory tier, peak allocation and evaluation procedure unresolved. Keep those fields blank. We can still do something useful with the claim.

Suppose 128K means 131,072 positions in one sequence. Each position then accounts for 288 KiB before and 30 KiB afterward. Write a budget for ordinary full attention and see how many different ways you can get there.

```python
def payload(positions, layers, heads, width, byte_width):
    return positions * layers * 2 * heads * width * byte_width

gib = 1024**3
size = payload(2**17, 36, 16, 128, 2)
print(size / gib)                        # 36.0
print(payload(2**17, 72, 8, 128, 2) / gib)  # 36.0
print(36 / 3.75)                         # 9.6
```

Those two hypothetical models have different depths and the same KV footprint. Even a perfect reconstruction of the number cannot identify the architecture. Count **KV heads**, which supply keys and values. Counting query heads here would silently overcharge a grouped-query model.

## Four levers and a change of address

Take a single large tensor. Which dimension would you make smaller?

| Change | What gets smaller? | What to check |
|---|---|---|
| Share KV heads | Distinct key and value vectors at each layer | Query groups, quality after training |
| Share across layers | Layers holding independent state | Which layers read another layer’s states |
| Quantize | Bits per stored number | Scales, retained high-precision regions, kernel support |
| Retain selected positions | Amount of history still available | Which questions need the discarded part |
| Offload | State on the expensive device | Host memory, I/O and transfer delay |

The [GQA paper](https://arxiv.org/abs/2305.13245) studies grouping query heads around shared keys and values. [Cross-layer attention](https://arxiv.org/abs/2405.12981) asks a different question about sharing across depth. Look at the two middle factors of the formula. These two research directions can be understood before reading a line of kernel code.

Now try the precision lever alone. Starting with 16 bits, a 9.6-fold reduction at a fixed element count gives a budget of about **1.67 bits per original element**, including all the overhead you decide to count. Even perfectly packed two-bit numbers would take 4.5 GiB here. So a label such as “two-bit KV” needs more detail to explain 3.75 GiB. This is a constraint on a hypothetical explanation. It says nothing about which technique the authors chose.

Read [KIVI](https://arxiv.org/abs/2402.02750) for an example of why the arrays deserve different treatment. It groups keys per channel and values per token and keeps a recent high-precision region. [TurboQuant](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/) offers a different route through vector quantization. For an engineer, the next stop is the [vLLM quantized cache guide](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/). Check what precision your hardware actually reads, what scales it expects and whether the implementation spends time converting values before attention.

## Does a page make a number smaller?

Imagine a notebook with sixteen spaces per page. A writer occupies 65 spaces on five pages. Fifteen spaces are unused. The next writer can borrow an entirely free page from another part of the notebook. Nothing forces the two writers to have consecutive pages. That flexibility lets us pack more work into a fixed pool. Each of the 65 entries still costs the same number of bytes.

Our [recorded allocation](../lab/inference-results/phase05/geometry.json) used 24 layers, two KV heads, width 64 and a two-byte element assumption. One position cost 12 KiB. A sixteen-position block cost 192 KiB. A 256 MiB budget held 1,365 whole blocks with 64 KiB left. The allocator reserved one block. This is why a 4-bit **weight** download, the 2-byte **cache** element in our calculation and a percentage of an allocated **pool** can all appear in one perfectly consistent account.

There are also two quite different things people mean by eviction. Our [pressure experiment](../lab/inference-learning-workbook/assets/phase-05/active-pressure.md) shows an engine managing capacity. If the old prefix is gone, the engine can process the supplied input again. [StreamingLLM](https://arxiv.org/abs/2309.17453) deliberately limits the history available to attention while preserving some early positions. A later question about a discarded middle passage may be impossible to answer from that state alone. [Quest](https://arxiv.org/abs/2406.10774) gives us a third quantity to measure, the pages a given query actually needs to **read**.

## A sixtyfold improvement with the same numbers in memory

Return to the other engineer. On the [warm shared document](../lab/inference-results/phase05/comparison.json) in our CPU lab, median server time to first token went from 2,565.59 ms to 42.66 ms. That ratio is about 60.1. The second question reused 1,024 computed positions and only needed eight fresh ones. The model still used the old keys and values. We gained time by keeping them around.

![Only one case had a reusable prefix. The wait for first output fell most in that case.](../art/prefix.svg)

Try changing just the first token. The answer to the question might still be obvious to a human. The exact-prefix match disappears, and the server takes about 2.52 seconds again. The other two cold controls keep us honest about smaller timing differences.

The first engineer might free space while doing more work per token. The second might spend spare memory to avoid work. A service can benefit from both. You need the arrival pattern, the number of distinct live contexts and the time spent transferring state to decide.

## Make the result falsifiable

For a serious comparison, hold the model revision, token IDs, context lengths and output budget fixed. If the method requires a different model, give it its own comparison and report what changed. Run a single long sequence, a group of unrelated sequences and a burst sharing a prefix. Include three kinds of evidence in each report.

1. Logical KV payload, allocated device pool, peak memory for the whole process, host memory and any spill to disk. Include scales and the recent full-precision window.
2. Time to first token, gaps during generation, total throughput and answers that meet a fixed deadline. Record cold and warm runs separately.
3. Quality on the same prompts. Move a required fact from the beginning to the middle to the end. Add a question that needs two far-apart facts and a question whose answer is absent. Keep the outputs that failed.

The placement test follows the observation in [Lost in the Middle](https://arxiv.org/abs/2307.03172) that where the evidence appears can matter. [RULER](https://arxiv.org/abs/2404.06654) takes retrieval further with tasks such as tracing variables and aggregating information. A system can accept 128K tokens and still struggle to use them.

That leaves us with a better question for the review. At our busiest hour, how many independent conversations still meet the deadline and answer correctly, on the hardware we can actually afford?
