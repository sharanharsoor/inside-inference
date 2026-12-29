# The two warnings before a correct answer

D3.1 Nano warned that two optimized operations were unavailable, spent 8.644 seconds on its first decision, and correctly assigned a hash-table question to computer science. Before installing anything, trace the two warnings. They lead to different pieces of mathematics inside a single layer.

## What finished in those eight seconds?

The [CPU driver](../lab/inference-learning-workbook/assets/phase-02/decision-model/run_first_decision.py) asked [D3.1 Nano](https://huggingface.co/vllm-sr/d3.1-nano) to choose among three subjects. Model loading and verification had already taken 2.966 seconds on an Apple silicon Mac. The next timer wrapped the entire `system_one` call, including input preparation and scoring. The [first-run notes](../lab/inference-learning-workbook/phase-02-semantic-router-internals.md) record a probability of 0.997926 for computer science and a separate confidence of 0.985154.

You can find the same question and scores in the [nine-case replay](../lab/inference-results/phase02/d3.json). That row took 8.940 seconds. These are separate observations, and neither timer isolates a single numerical operation. The first run's warnings tell us something narrower. Transformers used PyTorch implementations for `causal_conv1d_fn` and `chunk_gated_delta_rule`.

A **kernel** implements a numerical operation on a particular device. A reference path may express the operation as several library calls. A specialized implementation might fuse those calls, change the order of evaluation, or arrange the data to avoid writing intermediate arrays to slower memory. Both can implement the same layer. A correct subject label tells us the reference path completed a useful task. How closely the two paths agree and how much time either spends inside that layer remain open questions.

## Follow the names through the backbone

The checkpoint uses a hybrid Qwen3.5 backbone. Some layers perform full attention. Others use Gated DeltaNet, which carries a recurrent state forward through the sequence. Open the [Transformers 5.17.0 implementation](https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/models/qwen3_5/modeling_qwen3_5.py) and find `Qwen3_5GatedDeltaNet.forward`. Both warnings belong to this second kind of layer.

Start with `in_proj_qkv`. At each position this learned projection produces the channels that will become queries, keys and values. Before splitting them apart, the layer performs a short convolution along the sequence. Then it reshapes the results into heads and runs a gated state update. Additional projections control decay, the strength of the update and the output gate.

```mermaid
flowchart TD
    X[Input features] --> P[Project channels]
    P --> C[Causal depthwise convolution]
    C --> Q[Split into queries keys and values]
    X --> G[Compute decay and update gates]
    Q --> D[Gated delta rule]
    G --> D
    D --> O[Normalize gate and project]
```

Read the branch that handles a new sequence beside the branch for one position with a previous state. The latter can update a short convolution buffer and apply a recurrent step. The former can process a whole stretch with the chunked rule. Benchmarking a cached, single-token update would tell us little about the original decision request.

## The first warning concerns a small window

For one feature channel, take three consecutive numbers and apply three learned coefficients. At position `t` the result before bias and activation might be

```text
y[t] = x[t-2] - 2 x[t-1] + 3 x[t]
```

The coefficients here are illustrative. The latest input in the expression is the current one, which makes the convolution **causal**. It is **depthwise** because each channel has its own filter and stays separate during this operation. The projections around it can mix channels.

In the Transformers fallback, look for `groups=hidden_size`. That tells PyTorch to give each channel its own group. The implementation pads by the filter width minus one and keeps only the first sequence-length outputs. The crop matters. Shift the crop by one and the output shape can stay perfect while every position starts reading a future input. The [causal-conv1d project](https://github.com/Dao-AILab/causal-conv1d) gives the corresponding grouped PyTorch calculation alongside its specialized operator.

Splitting a prompt introduces another boundary. A width-three filter needs the two inputs preceding the split. Padding the second piece with zeros quietly treats the middle of the prompt as a new beginning.

## The second warning concerns an evolving memory

A [Gated DeltaNet](https://arxiv.org/abs/2412.06464) head maintains a matrix of associations between keys and values. To see what changes at each position, read `torch_recurrent_gated_delta_rule` first. The equations below use a key-by-value matrix `S`, column vectors and the already prepared queries and keys. They omit the surrounding projections and normalization.

```text
R      = exp(g) * S
error  = v - transpose(R) @ k
S_next = R + beta * outer(k, error)
output = transpose(S_next) @ q
```

First let the old state decay. Read back what the decayed state would predict for the current key. Subtract that prediction from the incoming value. The resulting **delta** tells the head what still needs correcting. The update gate `beta` controls how much of that correction to write. Finally the query reads the updated state.

Consider a unit key and an update gate of one. Read the same key back immediately. The old prediction plus its full correction gives the supplied value. A different key can see part of the correction too, in proportion to its alignment with the first. That interaction helps explain how a fixed-size matrix can store associations and why they can interfere.

The [Flash Linear Attention implementation](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk.py) exposes a chunked operator. For fixed inputs, the update above is an affine transformation of the incoming state. Transformations can be composed. A chunked implementation exploits structure in those updates to expose parallel work within a stretch of tokens, then carries information across stretches. The state matrix has fixed dimensions for a given head. The full-attention layers elsewhere in the hybrid model still have their own memory requirements.

## A CPU exercise with two independent failure modes

Run this in ordinary Python 3. It needs no downloads, model, tensor library or GPU. We shrink the state to one number, set the key and query to one, retain half the state and apply one quarter of the correction. The direct update simplifies to `3 * state / 8 + value / 4`.

Each chunk can now describe its effect with two numbers, `a` and `b`, such that the outgoing state is `a * incoming + b`. The code compares this description with a token-by-token calculation at every possible split. It also makes the filter carry its two preceding inputs across that split.

```python
def conv(xs, history=(0, 0)):
    older, newer = history
    out = []
    for x in xs:
        out.append(older - 2 * newer + 3 * x)
        older, newer = newer, x
    return out, (older, newer)

def advance(values, state):
    for v in values:
        state = state / 2
        state += (v - state) / 4
    return state

def summary(values):
    a, b = 1, 0
    for v in values:
        a, b = 3 * a / 8, 3 * b / 8 + v / 4
    return a, b

xs = [2, 1, 4, 3, 5, 0, -1]
ys, tail = conv(xs)
assert ys == [6, -1, 12, 2, 13, -7, 2]
initial = 3
expected = advance(ys, initial)

for cut in range(len(xs) + 1):
    left, carry = conv(xs[:cut])
    right, end = conv(xs[cut:], carry)
    assert left + right == ys and end == tail
    a, b = summary(left)
    c, d = summary(right)
    assert c * (a * initial + b) + d == expected

assert conv(xs[3:])[0] != ys[3:]
assert conv(xs[:3] + [99])[0][:3] == ys[:3]
print(ys, expected)
```

The test prints a final state of `0.3919205665588379`. The first negative control deliberately drops the convolution history at the fourth input. The second changes a future value and checks that earlier outputs stay fixed. Try carrying the correct filter history while resetting the recurrent state at the split. The filtered values still agree. The final state generally changes.

This checks a scalar identity and filter boundaries. All the fractions in this short example have exact binary representations. A real comparison needs floating-point tolerances, multiple heads, masking and the actual learned gates. The scalar exercise executes neither production kernel.

## Where FlashAttention belongs

The similar names can send an investigation down the wrong branch. [FlashAttention](https://arxiv.org/abs/2205.14135) computes conventional softmax attention in tiles, reducing traffic between the GPU's main memory and faster on-chip storage. It maintains enough information to combine partial softmax calculations without materializing the entire score matrix in main memory. Dense attention still considers pairs of positions. The gated delta rule above maintains a different mathematical state.

The [CPU attention experiment](../lab/inference-results/phase07/model-lab.json) provides a useful contrast. A new tile raised the largest score from 3.19737 to 3.34513. Earlier exponential sums had to be multiplied by about 0.863 to express them relative to the new maximum. That scale change preserves the contribution of earlier keys to this query. It has a different purpose from learned decay in a recurrent layer.

[PyTorch's scaled dot product attention](https://docs.pytorch.org/docs/2.12/generated/torch.nn.functional.scaled_dot_product_attention.html) can select among implementations according to the inputs and backend. Enabling a fused softmax implementation would leave both original fallback sites untouched. A profiler should identify the operations actually dispatched in each layer.

## Choose a device before choosing a package

The D3 run explicitly requested the CPU. On the same Mac, [PyTorch MPS](https://docs.pytorch.org/docs/2.12/notes/mps.html) can map supported operations to Apple's Metal frameworks. The [vLLM Metal plugin](https://docs.vllm.ai/projects/vllm-metal/en/latest/) uses MLX as its primary compute backend. Running a model successfully through one route establishes no coverage for a custom operation on the others.

The [FLA installation table](https://github.com/fla-org/flash-linear-attention/blob/main/INSTALL.md) lists CUDA and several other accelerator targets. Its CPU entry marks Triton as import-only. Neither that table nor the causal-conv1d instructions establish a Metal implementation for these calls. NVIDIA CUDA kernels require a compatible execution environment.

There's a more immediate reason to keep the working CPU environment intact. The [D3 runtime](https://huggingface.co/vllm-sr/d3.1-nano/blob/main/d3_runtime.py) inspects the functions Transformers has bound. Its CPU guard rejects certain FLA and causal-conv1d bindings. The [lab's versioned source notes](../lab/inference-learning-workbook/phase-02-semantic-router-internals.md) record that guard for the tested revision. Installing an optional accelerator package can turn a warning into an initialization failure.

## What would justify a faster path?

Start with a correctness test on the intended device. Give both implementations identical inputs, weights, masks and nonzero initial states. Exercise sequences just below, at and above a chunk boundary. Compare every output and the final state. Resume from each final state with the same next input. A bad carry can leave the current answer intact and corrupt the next one. Record maximum absolute error, relative error away from zero and whether any values are nonfinite. Then compare candidate scores and decisions on examples near a decision boundary.

For timing, isolate the operation first. Hold shapes, precision and thread counts steady. Report compilation and cold initialization separately, warm up both paths, alternate trial order and confirm the selected kernels with a profiler. [PyTorch's benchmark timer](https://docs.pytorch.org/docs/2.12/benchmark_utils.html) handles warm-ups and synchronization. For manual wall-clock measurements, wait for queued work on the appropriate [CUDA](https://docs.pytorch.org/docs/2.12/generated/torch.cuda.synchronize.html) or [MPS](https://docs.pytorch.org/docs/2.12/generated/torch.mps.synchronize.html) device at both boundaries.

Finally rerun the complete decision. Suppose profiling showed that a kernel occupied 20% of request time. Making it four times faster would leave 80% unchanged and reduce the other 20% to 5%. The request would take 85% of its original time. That hypothetical 15% saving is the kind of prediction worth testing. The two warnings alone give us no estimate of the fraction.
