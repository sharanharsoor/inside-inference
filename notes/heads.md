# Nine readers, three sets of notes

The entire question is already in memory. The model has written its first letter, A. What can possibly be left to compute except the next letter? A single row of numbers in the first attention layer gives a surprisingly good answer.

## The smallest useful attention head

Imagine asking two librarians to recommend a passage from the same two books. They see identical index cards and have different questions. One may send you mostly to book one, the other mostly to book two. A third might give the books equal weight.

In attention, the query is the question a **head** brings. A head is one parallel computation inside a layer, with learned projections that create its vectors. The keys provide the features the query can compare. Values provide the information a position can contribute. Human labels such as “the grammar head” are hypotheses you would have to test.

Let's do the whole calculation for one position that can see two tokens. We'll use two dimensions so it fits on paper. Both keys have two components. Both values happen to have two components too. A query produces a score for each key, and dividing by the square root of the key width sets the scale. Softmax turns the two scores into positive weights summing to one. The weighted mixture of the values becomes the answer from this head.

```python
from math import exp, sqrt

keys = [(1, 0), (0, 1)]
values = [(10, 0), (0, 20)]
queries = [(sqrt(2), 0), (0, sqrt(2)), (0, 0)]

for q in queries:
    scores = [sum(x*y for x, y in zip(q, k)) / sqrt(2) for k in keys]
    mass = [exp(s - max(scores)) for s in scores]
    weights = [p / sum(mass) for p in mass]
    result = [sum(w*v for w, v in zip(weights, col)) for col in zip(*values)]
    print(' '.join(f'{n:.3f}' for n in weights + result))
```

| Query | Weight on token 1 | Weight on token 2 | Head output |
|---|---:|---:|---|
| Points along the first key | 0.731 | 0.269 | (7.311, 5.379) |
| Points along the second | 0.269 | 0.731 | (2.689, 14.621) |
| Zero | 0.500 | 0.500 | (5.000, 10.000) |

Change the 20 in the second value to 200. The weights stay the same. The second coordinate of every result grows tenfold. Change the second **key** instead, and the mix itself can shift. That is why saying “multiply KV” loses the main idea. K and V form a pair because a position has an address and a payload. The products are **Q times K transposed**, then **weights times V**.

## Find both products in a real model

The [configuration used in the experiment](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/config.json) has 576 hidden features, nine query heads and three KV heads. The query projection supplies 576 features per position. Splitting that into nine groups of 64 gives nine distinct questions. Each of the key and value projections supplies just 192 features per position.

```mermaid
flowchart TD
  X["One hidden vector · 576 numbers"] --> Q["Nine queries · 64 each"]
  X --> K["Three keys and three values · 64 each"]
  Q --> A["Queries 0, 1, 2"]
  Q --> B["Queries 3, 4, 5"]
  Q --> C["Queries 6, 7, 8"]
  K --> D["KV 0"]
  K --> E["KV 1"]
  K --> F["KV 2"]
  A --> G["Three mixtures"]
  D --> G
  B --> H["Three mixtures"]
  E --> H
  C --> I["Three mixtures"]
  F --> I
```

In Transformers 5.17.0, open [the attention module](https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/models/llama/modeling_llama.py#L217-L268). Follow the reshaping, then the rotation of queries and keys that encodes position, then the cache update. Now jump **up** the file to [the eager implementation](https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/models/llama/modeling_llama.py#L179-L213). Look for `repeat_kv`, `transpose` and the two matrix products. The expansion there gives every query a matching view of its group. A specialized kernel may organize the computation differently.

This order matters. Look again at [the actual tensors](../lab/inference-results/phase03/qkv-inspection.json). In the stored keys there are still only three heads. We can account for the 38-position prefill for one layer using 32-bit floats.

```text
Keys                 3 × 38 × 64 × 4 bytes = 29,184 bytes
Values               3 × 38 × 64 × 4 bytes = 29,184 bytes
One layer                                            57 KiB
Thirty layers                                     1,710 KiB
```

Nine independent KV heads at the same width and precision would triple these arrays. One shared KV head would cut them to a third. Those are layout calculations. They tell us nothing about a change in accuracy.

A checkpoint trained with grouped-query attention implements its learned architecture exactly when it shares these heads. A different architecture with independent projections has more freedom. Whether the extra freedom buys a better model depends on training, parameter allocation and the evaluation. [Ainslie and colleagues](https://arxiv.org/abs/2305.13245) trained and compared alternatives. You cannot infer a quality gain from an array shape.

## The two forward passes hiding in one line

Our [comparison loop](../lab/inference-learning-workbook/assets/phase-03/compare_kv_decode.py) executes two paths for the same question. Think of them as a calculator and a hand calculation kept beside it so we can catch a mistake.

| Call | Reference receives | Cached path receives | Positions now available | Next choice |
|---|---:|---:|---:|---|
| 1 | 38 | 38 | 38 | `A` |
| 2 | 39 | 1 | 39 | ` hash` |
| 3 | 40 | 1 | 40 | ` table` |
| 12 | 49 | 1 | 49 | ` hash` |

At step two, read the **one** in the middle alongside [the measured attention shape](../lab/inference-results/phase03/qkv-inspection.json), `[1, 9, 1, 39]`. One batch item. Nine queries at one new position. Each compares against 39 positions. Only one new token went into the cached forward call. The earlier 38 positions were available through `past_key_values`. During this exercise Transformers owns the cache object in the model process. No other service needs to start.

This is stronger evidence than getting the same text twice. We can see what went in, the shape of the computation that used the stored vectors, and what the reference produced. The [paired result](../lab/inference-results/phase03/kv-decode-comparison.json) reports close logits and identical greedy choices at every step. The two paths processed 522 and 49 fresh input positions respectively. Dividing those numbers does not give a speedup.

## Can a query choose which old positions to read?

In full causal attention the weights change with the query, while the visible history includes every earlier position. What people sometimes call *dynamic attention* can mean a second choice. Could a query also choose a smaller set of positions to score in detail?

Imagine a report with an invoice at the start, an error log in the middle and the question at the end. A fixed recent window can reach the log while missing the invoice. A content-dependent rule might choose the invoice for a question about the amount and the log for a question about an exception.

[Mixture of Block Attention, or MoBA](https://arxiv.org/html/2502.13189v1), gives one precise version of this idea. A query scores earlier blocks using the mean key of each block. The highest scoring blocks join the current block, which needs its own causal mask. Here is a deliberately tiny calculation of **just the routing step**. The two coordinates are invented for the example. They have no assigned meanings in a real model.

```python
blocks = {"invoice": [(4, 0), (2, 0)], "log": [(0, 1), (0, 3)]}
means = {name: [sum(col) / len(keys) for col in zip(*keys)]
         for name, keys in blocks.items()}
for q in [(1, 0), (0, 1)]:
    score = {name: sum(a*b for a, b in zip(q, key))
             for name, key in means.items()}
    print(q, score, max(score, key=score.get))
```

The first query gives the earlier blocks scores of 3 and 0. The second gives them 0 and 2. We kept the stored keys identical and changed which block won. Ordinary attention over the chosen positions would come next. We did not run a MoBA checkpoint.

Try one change. Replace the first block's keys with `[(4, 0), (-4, 0)]`. The mean hides a strong individual match. The first query now gives both blocks zero, and Python will break the tie by iteration order. What should a real evaluation measure before relying on that shortcut?

**Choosing a block to read and freeing its storage are separate decisions.** The next query may want a block the current query skipped. Compare this example with [the allocation experiment](../chapters/05.md), where the block identifies a place to store KV, and [the eviction trace](../chapters/06.md), where losing a branch forces a later request to redo work.

## Why one token can still take longer

Picture the last row of a very large spreadsheet. The model writes one new row. To compute it, full attention still reads across a growing range of previous positions. For a fixed architecture, much of the work on the current token, including applying the dense feed-forward layers, stays similar. The attention component grows with the visible context. Eventually memory traffic can dominate.

We timed [a CPU run with four threads](../lab/inference-results/phase03/prefill-decode-timing.json). It used repeated token IDs and disabled early stopping. Each row below summarizes three runs. We took the median of each quantity separately.

| Input | Selected outputs | First token ready | Mean decode step, median across runs | Entire loop |
|---:|---:|---:|---:|---:|
| 64 | 8 | 37.87 ms | 11.64 ms | 119.79 ms |
| 64 | 32 | 38.46 ms | 11.67 ms | 402.45 ms |
| 256 | 8 | 74.95 ms | 13.72 ms | 171.58 ms |
| 256 | 32 | 74.68 ms | 13.31 ms | 488.72 ms |

![Individual CPU decode steps after prefill. Read these as short sequences from one machine.](../lab/inference-learning-workbook/assets/phase-03/timing-results/decode-step-timings.svg)

Double-check the last row with the back of an envelope. The first token arrives from prefill, leaving 31 more selections. That gives roughly 74.68 + 31 × 13.31 = 487.29 milliseconds. The difference from 488.72 is small. It includes operations beyond forward time and the effect of separate medians.

A longer request can have a bigger first wait and fairly steady subsequent waits at the same time. Here the per-step numbers change modestly when we quadruple prompt length. Extrapolating the same slope to a 128K prompt would be a guess. If the question is how this feels to a person at a keyboard, add a second user. [That is where the scheduler comes in](../chapters/04.md).
