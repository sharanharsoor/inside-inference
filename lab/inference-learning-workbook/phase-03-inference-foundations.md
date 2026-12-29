# Phase 3: Build the inference mental model

[Index](README.md) | [Previous: Semantic Router internals](phase-02-semantic-router-internals.md) | [Next: vLLM](phase-04-vllm-engine.md)

The 17 December 2026 record follows one hash-table question from text to generated tokens. Use the [lab record](EXPERIMENTS.md) to find the original results. For each replay, predict the shape or count before running the helper and compare your measurement with the saved result.

## What this phase adds

The Router chooses a backend. An inference engine runs a model. A tokenizer converts structured input into the token sequence that the model consumes. The model produces a distribution over the next token; a decoding policy selects a token, appends it, and repeats.

We will inspect that work on CPU so GPU backend availability does not block understanding. This is a reference implementation experiment, not a claim that Transformers CPU throughput represents vLLM, SGLang, MLX, CUDA, or production serving.

```mermaid
flowchart LR
    Messages[Structured chat] --> Template[Chat template]
    Template --> IDs[Token IDs]
    IDs --> Prefill[Prompt forward pass]
    Prefill --> Logits[Next-token logits]
    Logits --> Select[Greedy or sampled token]
    Select --> Decode[Next forward pass with prior K and V]
    Decode --> Logits
```

Learn these distinctions before measuring:

- **Weights:** learned parameters, reused across requests while the model stays loaded.
- **Activations:** intermediate tensors computed for an input.
- **KV state:** attention keys and values from prior processed tokens, retained to avoid recalculating them during later decode steps.
- **Final answer:** generated token IDs decoded into text. A Redis record of that text cannot substitute for attention tensors.
- **Prefill:** process the prompt and create its KV state. It also produces the logits used to select the first output token.
- **Decode:** repeatedly process newly selected tokens while attending to existing K/V.

The first forward pass is not an entire answer. Sampling is not a second model. An API stream chunk is not necessarily one token. First visible text at a client includes work beyond the engine's own forward pass.

## The connection to the D3 experiment

In Phase 2, D3 made a subject decision on CPU. Its runtime warnings raised a question. Which operations ran beneath that API? Follow the same question through a smaller generative model, from text and token IDs to tensors, logits and repeated generation.

We use SmolLM2 for an inspectable, conventional decoder. This is a different model
from D3. Its token IDs, chat template, architecture and outputs are not D3's.
The general input-to-computation distinction transfers; its precise internals do
not describe every model. No Semantic Router, Envoy, Redis or Gemini is needed.

## Setup and resource budget

Create a separate environment, leaving the working D3 and Router environments
intact. The core versions below match the existing D3 environment whose imports
and tiny CPU BF16 operation were rechecked on 15 December. That check is useful
setup evidence, not proof that a fresh environment or SmolLM2 execution works.

The model is [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct),
pinned to revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`.
**Lab 3.1 downloads tokenizer assets only. It does not download model weights.**
Dependencies still take disk space. Before Lab 3.2 we separately download roughly
270 MB of BF16 weights, then load this teaching model as float32 on CPU.
Allow several GB for dependencies and runtime overhead, and several GiB of free
RAM before loading weights. This float32 choice does not change D3's BF16 runtime.

### Prepare the isolated Phase 3 environment

These commands install software only when you execute them. If this directory
already has an environment, inspect its saved package versions before changing
it. After a reboot, rerun the exports to restore shell variables. The environment
and downloaded files persist; there is no persistent model server to restart.

```bash
export SR_BOOK="$HOME/inference-learning-workbook"
export INFERENCE_LAB="$HOME/Projects/learning/inference-lab"
export PHASE3="$INFERENCE_LAB/inference-foundations"
export PHASE3_MODEL_ID=HuggingFaceTB/SmolLM2-135M-Instruct
export PHASE3_MODEL_REVISION=12fd25f77366fa6b3b4b768ec3050bf629380bac
mkdir -p "$PHASE3/evidence"
uv venv --python 3.12 "$PHASE3/.venv"
uv pip install --python "$PHASE3/.venv/bin/python" \
  -r "$SR_BOOK/assets/phase-03/requirements-macos-cpu.txt"
uv pip freeze --python "$PHASE3/.venv/bin/python" \
  > "$PHASE3/evidence/python-environment.txt"
```

A missing compatible macOS ARM64 wheel is a setup issue to resolve explicitly.
Do not substitute a CUDA wheel or upgrade the working D3 environment.

## Lab 3.1: Text becomes tokens

Our question is: **what exactly will enter the neural network when an application
sends chat messages?** A tokenizer maps text into numeric token IDs. A token is
not necessarily a word, a character, or a byte. Case, spaces, digits and language
can change the segmentation. Token IDs are meaningful within this tokenizer's
vocabulary, not universal identifiers shared by all models.

Before tokenization, a chat template serializes roles, message boundaries and the
assistant-generation cue. This pinned model's template adds a default system
message when one is absent. The user's visible question is therefore not the
whole formatted prompt. We will print it, rather than guess the overhead.

```mermaid
flowchart LR
    M[Chat messages] --> T[Chat template: roles and control tokens]
    T --> S[Formatted text]
    S --> I[Tokenizer produces token IDs]
    I -. Next checkpoint .-> F[Model forward pass]
```

First fetch just the pinned tokenizer and configuration files. The helper's
explicit file allowlist excludes weights and custom Python code. Its saved
identity labels this stage `tokenizer_assets_only`.

```bash
"$PHASE3/.venv/bin/python" \
  "$SR_BOOK/assets/phase-03/download_tokenizer.py" --lab "$PHASE3"
```

Next run locally. `HF_HUB_OFFLINE=1` and `local_files_only=True` prevent hidden
downloads during inspection; `trust_remote_code=False` disables loading custom
repository code. The helper loads a tokenizer, not a neural network model.

```bash
HF_HUB_OFFLINE=1 "$PHASE3/.venv/bin/python" \
  "$SR_BOOK/assets/phase-03/inspect_tokenization.py" --lab "$PHASE3"
```

Look at the five short examples, the rendered chat and the two token counts.
The counts compare the raw hash-table question with the complete formatted chat.
There is no generated answer yet. Some printed vocabulary pieces can look odd
because the tokenizer encodes text bytes in its internal token notation.

The helper also checks that directly tokenizing the chat gives the same IDs as
rendering it first and encoding with `add_special_tokens=False`. This guards
against accidentally inserting control tokens twice. In Transformers 5.17 we
explicitly set `return_dict=False` when we want a list of IDs rather than a
structured batch. [Versioned chat-template guide](https://huggingface.co/docs/transformers/v5.17.0/chat_templating).

Explain why the formatted chat can contain more tokens than the visible question and why spacing can change tokenization. Save the actual counts in `evidence/tokenization.json`. Use those IDs in Lab 3.2 to inspect the next-token scores.

### Observed tokenizer checkpoint

The [tokenizer result](../inference-results/phase03/tokenization.json) shows 2 tokens for `hello world`, 2 for `Hello world`
with a different first ID, and 3 for the double-space version. `invoice 12345`
has 13 characters but 8 tokens; `发票 12345` has 8 characters but 11 tokens.
The local tokenizer JSON confirms BPE with a ByteLevel pretokenizer/decoder and
an individual-digits pretokenizer. Thus the visible `Ġ` notation represents a
space in these vocabulary pieces, and the digit splitting is a configured rule
rather than a universal property of all tokenizers. The odd Chinese pieces are
internal byte-level notation, not a failed response or broken character input.

The hash-table question had 8 raw tokens and 38 formatted chat tokens. The
rendered chat showed an inserted SmolLM system message, role markers, boundaries
and an assistant header. The difference is 30 tokens for this exact example,
not a fixed overhead for every model, template or conversation. Direct-chat
and rendered-text tokenization matched. No forward pass or answer generation
was run in that checkpoint.

## Lab 3.2: One tiny forward pass

This next checkpoint loads model weights. It is separate from tokenizer-only Lab 3.1.

### Before the first forward pass: download the weights

Keep the same tokenizer and the same hash-table question. We now add the learned
parameters needed for numerical computation. This downloads one pinned weight
file; it does not start a model service or run inference.

```bash
export SR_BOOK="$HOME/inference-learning-workbook"
export PHASE3="$HOME/Projects/learning/inference-lab/inference-foundations"

"$PHASE3/.venv/bin/python" - <<'PY'
import os
from pathlib import Path
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    repo_id="HuggingFaceTB/SmolLM2-135M-Instruct",
    revision="12fd25f77366fa6b3b4b768ec3050bf629380bac",
    filename="model.safetensors",
    local_dir=Path(os.environ["PHASE3"]) / "model",
)
print("Downloaded weight file:", path)
print("Model execution has not been tested by this download.")
PY
```

### Guided checkpoint 3.2a: one forward, one next-token choice

```bash
HF_HUB_OFFLINE=1 "$PHASE3/.venv/bin/python" \
  "$SR_BOOK/assets/phase-03/first_forward.py" --lab "$PHASE3"
```

The helper reuses and checks the exact token IDs saved in Lab 3.1, loads the
model on CPU in float32, and calls it once with caching disabled. The model
computes next-token scores at every input position. We inspect the last
position because it predicts the token after the complete prompt.

Read `input_ids_shape` as `[batch, input_tokens]` and `logits_shape` as
`[batch, input_tokens, vocabulary_size]`. The logits are unnormalized scores;
softmax converts the last position's scores into a next-token distribution.
`top_next_tokens` shows five candidates, and `greedy_next_token` uses the
largest logit. A token's probability is not confidence that an answer is true.

This is one prompt forward pass. It does not repeatedly feed selected tokens
back into the model, so it does not generate a complete answer. The result is
saved in `evidence/first-forward.json`. Identify the position that predicts the next token before inspecting the output below.

### Observed first forward

The [15 December forward pass](../inference-results/phase03/first-forward.json) produced input shape [1, 38], logits shape
[1, 38, 49152], and last-position logits shape [49152]. Thus there is one batch
item, 38 input positions, and 49152 vocabulary scores per position. We inspect
the final position to select the next token after the complete chat prompt.
The 38 positions do not represent 38 generated tokens.

Greedy selection chose token ID 49, decoded as `A`, with next-token probability
0.5552660822868347. Other candidates were Hash (0.18612854182720184), In
(0.16527356207370758), When (0.022531941533088684), and H
(0.021495945751667023). These are local model distribution values, not factual
accuracy or confidence in a complete answer. One CPU float32 forward completed
with caching disabled. No complete answer was generated by that one selection.

### Guided checkpoint 3.2a2: from one token to a short answer

A selected token is appended to the sequence. The model then predicts the next
token conditioned on that expanded sequence. Repeating this is autoregressive
generation. The helper below uses greedy argmax at each step and deliberately
recomputes the entire prefix with caching disabled. This makes the repeated
work visible before we introduce the KV optimization.

```bash
HF_HUB_OFFLINE=1 "$PHASE3/.venv/bin/python" \
  "$SR_BOOK/assets/phase-03/greedy_decode.py" \
  --lab "$PHASE3" --max-new-tokens 12
```

Read each row: step, number of input tokens, selected ID and its decoded piece.
With the saved 38-token input, successive prefix lengths should be 38, 39, 40
and so on until stopping. The limit is 12 newly selected tokens, not 12 total
input-plus-output tokens. EOS can end the loop earlier. The resulting text can
be an unfinished sentence at this short limit. `evidence/greedy-decode.json`
records the steps and stop reason.

The next question is why the model must repeatedly recompute the growing prompt
in this version, and which prior work can instead be retained as KV state.

### Observed full-prefix generation

The [greedy decoder](../inference-results/phase03/greedy-decode.json) selected twelve tokens while input lengths grew from 38 to 49.
The decoded text was `A hash table, also known as a hash map or hash`, and the
reported stop reason was `max_new_tokens`. An unfinished sentence is consistent
with the deliberate twelve-token limit. This run did not report selecting EOS.
The first token was again ID 49, `A`, matching the earlier first-forward result.

Summing the input lengths gives 38 + 39 + ... + 49 = 522 input-position
computations across forwards. This is not a FLOP count or speed measurement.
After selecting the last output token, prompt plus output contains 50 tokens;
the final selected token has not yet been processed by another forward.

### Guided checkpoint 3.2b: retain KV and check the answer

The uncached loop repeats old work at every step. During prompt processing,
each attention layer computes keys and values for the prompt. A KV cache retains
those numerical tensors. Later forwards can process just the newest token and
attend to the retained K/V for earlier tokens. The model still uses the history;
it avoids recomputing the old tokens' layer states. In this CPU experiment the
attention tensors live in the Python process's RAM.

```mermaid
flowchart LR
    P[Full prompt] --> F[Prefill forward]
    F --> C[Retained keys and values]
    F --> T[Select next token]
    T --> D[Decode forward with one new token]
    C --> D
    D --> U[Updated keys and values]
    D --> N[Select another token]
```

The helper runs both paths on the same loaded model and current prompt. It
compares last-position logits within explicit float32 tolerances and requires
identical greedy token IDs at every step. The uncached reference never receives
a cache. Both paths execute for validation, so this is not a speed benchmark.

```bash
HF_HUB_OFFLINE=1 "$PHASE3/.venv/bin/python" \
  "$SR_BOOK/assets/phase-03/compare_kv_decode.py" \
  --lab "$PHASE3" --max-new-tokens 12
```

Predict before running: row one should show 38 uncached input tokens, 38 fresh
cached-path input tokens, and 38 retained KV positions. Row two should show
39, 1 and 39 respectively. If twelve steps complete, the separate path totals
should be 522 versus 49 fresh input positions, with 49 processed KV positions
and 50 tokens in prompt plus selected output. EOS can end the run earlier; the
helper derives counts from actual completed steps.

These numbers do not mean a measured 10x speedup or constant-cost decoding.
Each cached attention step still reads prior K/V, and retaining them uses memory.
Inspect `all_step_logits_close`, `all_step_greedy_tokens_match`, per-step cache
lengths, and first-layer K/V shapes. The result is saved in
`evidence/kv-decode-comparison.json`. Keep any failed numerical assertion and its
traceback; do not widen tolerances merely to get a pass.

The [paired run](../inference-results/phase03/kv-decode-comparison.json) was recorded on 15 December 2026 at 10:54:15.097536 UTC. The results were received on 16 December. Across twelve paired steps, all logits comparisons passed and all greedy token IDs matched. The
largest reported absolute logit difference was 0.00007343292236328125, so do
not describe the logits as bitwise identical.

The observed totals were 522 uncached input positions and 49 fresh cached
positions. At step 2, the cached path received just `A`, retained the prompt's
prior keys and values, extended its KV length to 39, and selected ` hash`.
The final first-layer K and V shapes were each [1,3,49,64]: batch 1, three
KV heads, 49 processed token positions, and 64 features per head. The three
KV heads should not be mistaken for the total number of query heads.

The output again ended `A hash table, also known as a hash map or hash` at
the requested twelve-token limit. There were 49 processed KV positions and
50 tokens in prompt plus selected output, because the final selected token
was not fed back into another forward. This verifies reuse during this
process's generation, not persistence or sharing across separate requests.
The initial review used the reported console output without a rerun or independent readback of the saved file.

### Why does a cached run still print uncached_input_tokens?

Each comparison row combines two separate forwards over the same loaded model.
At step 2, the uncached reference receives all 39 token IDs with use_cache=False.
The cached forward receives only the newly selected `A` token and the cache
returned by the previous step via past_key_values. Its output cache contains
39 processed positions: 38 retained positions plus the new one. Thus
uncached_input_tokens=39 describes the reference call, while
cached_fresh_input_tokens=1 describes the cached call. Both fields are derived
from the actual input tensor shapes; cache length and K/V shapes are read from
the returned cache object.

The source review on 16 December confirmed that `compare_kv_decode.py` calls the reference and cached paths separately, then retains `cached.past_key_values`.
In the installed Transformers 5.17 Llama attention implementation, cache.update
combines old K/V with the new K/V and returns the combined tensors used by
attention. DynamicLayer concatenates along the token dimension. This source
trace explains the observed one-token inputs, growing cache tensors and agreement within tolerance with full-prefix recomputation. The review used the existing measurements.

### Guided checkpoint 3.2c: what queries, keys and values are

We have observed that retaining K/V preserves the tested greedy result while
reducing repeated input processing. The next question is what these tensors
contain and how the first attention layer creates them. Keep the same model,
question, tokenizer and CPU environment so this is the next part of one story.

The representation entering attention is a learned numerical vector for each
token position. Three learned linear projections create different views:

- Query (Q): features used to score which available positions to attend to.
- Key (K): features against which a query is matched.
- Value (V): features combined according to the resulting attention weights.

These roles are an intuition for learned numerical operations. They are not
literal text questions, dictionary keys or copies of the original words.
Attention scores come from Q matched against K, with scaling and a causal mask.
Normalization produces attention weights, which mix V. Further layer operations
and the vocabulary projection are still needed to produce next-token logits.

```mermaid
flowchart LR
    H[Token representation entering attention] --> Q[Query projection]
    H --> K[Key projection]
    H --> V[Value projection]
    Q --> S[Q against K: scaled and causally masked scores]
    K --> S
    S --> W[Normalize into attention weights]
    W --> B[Weighted combination of values]
    V --> B
```

Source inspection of the local pinned SmolLM2 config shows hidden size 576,
nine query heads, three KV heads and thirty layers. Installed model code derives
head dimension as 576 / 9 = 64. K/V have fewer heads than Q: three query heads
share each KV head. This arrangement is grouped-query attention (GQA). Head
numbers identify separate learned subspaces, not fixed human labels such as
math, grammar or reasoning. We have not measured individual head functions.

An attention head is one learned route for computing a contextual mixture of
values. For each position, its query is compared against available keys to
produce attention weights. Those weights combine the corresponding values.
Different query heads can produce different weights and mixtures. Their outputs
are joined and passed through an output projection. Multiple heads therefore
provide several learned views of the same context within one attention layer.

In this model, a 576-feature representation is projected into nine 64-feature
queries and three 64-feature keys/values per token. These are learned
projections of the incoming representation. A head is not a separate answering
model, and we do not assign it a human role such as grammar or mathematics.
Each KV head covers all processed token positions. In [1,3,49,64], each of the
three KV heads contains representations for all 49 positions.

```mermaid
flowchart LR
    Q123[Query heads 1, 2, 3] --> KV1[Shared K/V head 1 across positions]
    Q456[Query heads 4, 5, 6] --> KV2[Shared K/V head 2 across positions]
    Q789[Query heads 7, 8, 9] --> KV3[Shared K/V head 3 across positions]
```

Within a group the queries differ, so sharing K/V does not force the query
heads to produce identical attention weights or outputs. Relative to nine KV
heads at matched batch size, sequence length, layers, head dimension and dtype,
three KV heads retain one third of the K/V tensor elements. This concerns KV
storage and its associated data traffic; it is not a claim of one-third total
model memory or a measured threefold speedup. GQA is an architectural tradeoff
between separate KV heads and broadly shared KV. [GQA paper](https://arxiv.org/abs/2305.13245).

GQA imposes a sharing constraint on the architecture's learned projections.
Our checkpoint is evaluated with the shared K/V heads defined by that
architecture. The runtime does not guess outputs for six missing independent
KV heads. Changing a query changes its attention weights and weighted mixture
of V; it does not rewrite the cached earlier K/V vectors.

Giving each query head independent K/V projections would permit more independent
parameters, but would not guarantee higher task accuracy. Training, data and the
rest of the architecture matter. The GQA paper reports quality close to MHA in
its uptraining experiments; it does not establish universal quality equivalence
or that more KV heads always improve answers. No trained nine-KV-head variant
of this checkpoint was evaluated in our lab.

Our cached/uncached comparison used the same GQA model on both paths. It checked
KV reuse within that model, not GQA quality against MHA. Keep architectural
sharing, cache reuse, and task accuracy as distinct questions in the narrative.

The name KV head denotes an associated key head and value head. There is no
direct K x V multiplication in this attention path. Their rows correspond to
the same token positions: a key participates in the query match, and the matching
value participates in the weighted mixture. For query head h assigned KV group g:

```text
scores_h  = Q_h @ K_g.T / sqrt(head_dimension) + causal_mask
weights_h = softmax(scores_h)
output_h  = weights_h @ V_g
```

All three query heads assigned to group g use its same K_g and V_g, but compute
their own attention weights. With one new query position and 39 cached positions,
[1,64] @ [64,39] gives 39 scores, then [1,39] @ [39,64] gives a 64-feature
output for that query head. These shapes omit batch/head axes for readability.
Afterward, this model joins the nine query-head outputs and applies o_proj.
That combines head outputs; it is separate from the K/V pairing terminology.

The exact counts 9 and 3 are fixed in this trained checkpoint's architecture.
They were not selected dynamically by our prompt or CPU. Configuration and
source establish how the grouping works, but do not establish the designers'
precise rationale for these exact counts. The forthcoming hook experiment
will inspect their tensor consequences, not choose new architectural counts.

The helper hooks only the first layer's q_proj, k_proj and v_proj modules.
Hooks record tensor shapes as the existing forward executes. It performs one
prompt prefill, then feeds the selected token into one cached decode forward.
It snapshots each phase before the cache is mutated by the next phase.

```bash
HF_HUB_OFFLINE=1 "$PHASE3/.venv/bin/python" \
  "$SR_BOOK/assets/phase-03/inspect_qkv.py" --lab "$PHASE3"
```

Before running, predict these shape relationships from the config:

- Prompt representation entering each projection: [1,38,576].
- Raw Q projection: [1,38,576], since 9 query heads x 64 features = 576.
- Raw K and V projections: [1,38,192], since 3 KV heads x 64 features = 192.
- Retained K and V after head reshaping: [1,3,38,64] during prefill.
- Cached decode computes Q/K/V projections for only one new position, then
  extends the retained K/V sequence to 39 positions.

The raw projection hooks run before head reshaping and rotary position encoding
(RoPE). Cached K has positional rotation applied, so raw projected K is an
earlier tensor stage. Do not call the raw projection and cached K identical
numerical arrays. Attention-weight axes are [batch, query_heads, query_positions,
key_positions], so expected prefill and decode shapes are [1,9,38,38] and
[1,9,1,39]. The cached representation retains three KV heads; this eager
implementation expands them across query-head groups when computing attention.

Read the config fields, prefill projection shapes, cached K/V shapes and
attention-weight shapes. The result is saved in evidence/qkv-inspection.json.
The existing environment and model files are sufficient. The [complete Q/K/V record](../inference-results/phase03/qkv-inspection.json) is timestamped 16 December 2026, 10:07:42.843539 UTC. The 17 December review used that file to check the partial console output without repeating inference.

The receipt confirms prompt Q [1,38,576], K/V [1,38,192], retained K/V
[1,3,38,64], and attention weights [1,9,38,38]. The cached decode uses one
fresh position: Q [1,1,576], K/V [1,1,192], retained K/V [1,3,39,64],
and attention weights [1,9,1,39]. The first dimension is batch; in attention
weights the other dimensions are query heads, query positions and key positions.
Thus each of nine query heads has one new query attending across 39 positions.
Two forwards completed and the prompt's selected token was again `A`.

This also explains why this decode cache retains K and V. A new token forms its
own query, which reads earlier keys and values. Earlier queries are not needed
for that new query's attention operation. Later checkpoints will connect the
KV head count and tensor sizes to memory, and then measure prefill/decode work.

### Optional consolidated tensor, cache and generation reference

The following reference combines the checks above in a single walkthrough. Use the smaller helper above to isolate Q/K/V inspection.


### Verify imports and downloaded-file identities

```bash
"$PHASE3/.venv/bin/python" - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import torch
import transformers
root = Path(os.environ["PHASE3"])
print("torch", torch.__version__, "transformers", transformers.__version__)
print("CPU teaching lane; MPS available:", torch.backends.mps.is_available())
print("Model config:", json.loads((root / "model" / "config.json").read_text()))
records = []
for path in sorted((root / "model").iterdir()):
    if path.is_file():
        digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
        records.append({"file": path.name, "bytes": path.stat().st_size, "sha256": digest})
(root / "evidence" / "artifact-manifest.json").write_text(json.dumps(records, indent=2))
print("Saved file identities. Import success does not yet prove model execution.")
PY
```

The attention operation uses Q to form scores against K, normalizes those scores, and combines V. The output then passes through the rest of the decoder layers and the vocabulary projection to produce logits. For MHA, each query head has its own K/V head; MQA shares one K/V head; GQA shares K/V heads across groups of query heads. We will read the actual model's head counts rather than guessing its variant.

The script uses eager attention, float32, CPU, one batch, and a short prompt. This favors inspectable tensors over speed. Q/K/V projection hooks show linear-projection outputs before head reshaping and positional transformations; the retained cache tensors show the state actually handed to subsequent steps.

```bash
cat > "$PHASE3/inspect_forward.py" <<'PY'
import json
import os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

root = Path(os.environ["PHASE3"])
torch.set_num_threads(4)
torch.manual_seed(7)
tokenizer = AutoTokenizer.from_pretrained(root / "model", local_files_only=True, trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(
    root / "model", local_files_only=True, trust_remote_code=False,
    dtype=torch.float32, attn_implementation="eager").to("cpu").eval()
messages = [{"role": "user", "content": "The capital of France is"}]
input_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          return_tensors="pt", return_dict=False)
projection_shapes = {}
def capture(name):
    def hook(module, inputs, output):
        projection_shapes[name] = list(output.shape)
    return hook
attention = model.model.layers[0].self_attn
hooks = [getattr(attention, name).register_forward_hook(capture(name))
         for name in ("q_proj", "k_proj", "v_proj")]
with torch.inference_mode():
    output = model(input_ids=input_ids, use_cache=True,
                   output_hidden_states=True, output_attentions=True)
for hook in hooks:
    hook.remove()
probabilities = output.logits[0, -1].softmax(dim=-1)
values, indices = probabilities.topk(5)
top = [{"id": int(index), "text": tokenizer.decode([int(index)]), "probability": float(value)}
       for index, value in zip(indices, values)]
cache = output.past_key_values
first_layer = cache.layers[0]
summary = {
    "input_ids_shape": list(input_ids.shape), "logits_shape": list(output.logits.shape),
    "hidden_state_shape": list(output.hidden_states[-1].shape),
    "projection_shapes_before_head_reshape": projection_shapes,
    "first_layer_attention_shape": list(output.attentions[0].shape),
    "first_layer_K_shape": list(first_layer.keys.shape),
    "first_layer_V_shape": list(first_layer.values.shape),
    "query_heads": model.config.num_attention_heads,
    "kv_heads": model.config.num_key_value_heads,
    "layers": model.config.num_hidden_layers,
    "cache_prompt_length": cache.get_seq_length(), "top_next_tokens": top,
}
next_id = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
extended_ids = torch.cat([input_ids, next_id], dim=-1)
with torch.inference_mode():
    incremental = model(input_ids=next_id, past_key_values=cache,
                        attention_mask=torch.ones_like(extended_ids), use_cache=True)
    recomputed = model(input_ids=extended_ids, use_cache=False)
torch.testing.assert_close(incremental.logits[:, -1], recomputed.logits[:, -1], atol=1e-4, rtol=1e-4)
summary["cache_after_one_decode_forward"] = cache.get_seq_length()
summary["greedy_first_token"] = tokenizer.decode(next_id[0])
summary["cached_vs_full_last_logits_close"] = True
summary["parameter_tensor_bytes"] = sum(p.numel() * p.element_size() for p in model.parameters())
summary["live_logical_kv_tensor_bytes"] = sum(
    layer.keys.numel() * layer.keys.element_size() + layer.values.numel() * layer.values.element_size()
    for layer in cache.layers)
print(json.dumps(summary, indent=2))
(root / "evidence" / "forward-pass.json").write_text(json.dumps(summary, indent=2))
with torch.inference_mode():
    greedy = model.generate(input_ids, max_new_tokens=24, do_sample=False,
                            pad_token_id=tokenizer.eos_token_id)
    sampled = model.generate(input_ids, max_new_tokens=24, do_sample=True,
                             temperature=0.8, top_p=0.9, pad_token_id=tokenizer.eos_token_id)
print("GREEDY:", tokenizer.decode(greedy[0, input_ids.shape[1]:], skip_special_tokens=True))
print("SAMPLED:", tokenizer.decode(sampled[0, input_ids.shape[1]:], skip_special_tokens=True))
PY
"$PHASE3/.venv/bin/python" -m py_compile "$PHASE3/inspect_forward.py"
"$PHASE3/.venv/bin/python" "$PHASE3/inspect_forward.py"
```

Expected relationships, rather than invented output numbers:

- Input IDs: `[batch, prompt_tokens]`.
- Logits: `[batch, prompt_tokens, vocabulary]` for this full forward call.
- Projected Q width follows query-head count; K/V widths follow KV-head count.
- First-layer retained K and V have sequence length equal to processed prompt tokens.
- Processing one extra token grows this dynamic cache's processed length by one.
- Cached incremental logits should closely match full recomputation for the same extended input under this controlled eager/float32 setup.

If the equality check fails, keep both versions, input IDs, and error. Do not simply widen the tolerance until it passes. Different kernels/precision may require a justified numerical tolerance, but those are not today's settings. A top-token probability measures this model's next-token distribution, not factual truth. Greedy and sampled answers may occasionally coincide; the selection procedures are still different.

## Lab 3.3: Predict before timing

We now know how the support application's input becomes tokens, how a forward
selects an output token, and how cached decoding uses prior attention state.
The next operational question is what a user waits for: does a longer incoming
message delay the first token, and what extra work does a longer answer require?

We will measure two parts of one local request. Prefill processes the initial
prompt and supplies scores for selecting the first output token. Cached decode
then processes one newly selected token per forward to select another token.
The same model, CPU float32 mode, eager attention and four CPU threads are used
throughout. Model loading and tokenization occur outside the measured trials.

```mermaid
flowchart LR
    P[Prompt prefill] --> F[First token ready]
    F --> D[One-token cached decode]
    D --> N[Next token ready]
    N --> D
    N --> E[Requested output count reached]
```

We use four workload cases, with three measured repetitions of each:

- 64 input tokens, 8 selected output tokens.
- 256 input tokens, 8 selected output tokens.
- 64 input tokens, 32 selected output tokens.
- 256 input tokens, 32 selected output tokens.

Compare the first two cases to change prompt length while holding output count
fixed. Compare the first and third to change output count with fixed input.
The fourth shows the combined workload. Write predictions before execution:
which intervals should change, and which cache dimensions should grow?
Longer prompts can also affect later decoding because each new query reads
more cached K/V. Do not predict exact timing multipliers from token counts.

The helper repeats the fixed hash-table sentence's token IDs and truncates them
to exact lengths. These are controlled inputs to the real model, rather than
an answer-quality test. It deliberately keeps selecting a fixed number of
argmax tokens even if EOS occurs, so an early stop cannot change the workload.
This stopping choice is for this computation experiment.

```bash
HF_HUB_OFFLINE=1 "$PHASE3/.venv/bin/python" \
  "$SR_BOOK/assets/phase-03/time_prefill_decode.py" \
  --lab "$PHASE3" --repetitions 3
```

The helper first performs one unmeasured warm-up trial for each of the four
cases. Measured cases are interleaved across repetitions. Every trial begins
with a fresh request cache; previous trials' K/V are not reused. Loaded model
weights and the Python process remain warm.

Read the named intervals in milliseconds:

- prefill_forward_ms: the initial prompt model call.
- first_token_ready_ms: from that call's start through first-token argmax.
- mean_decode_forward_ms: the mean of later one-token model calls. Per-step
  mask allocation and token selection are outside those individual timers.
- total_local_ms: from initial model call through the final selected token,
  including Python loop, masks, selection and output cleanup.
- logical_kv_MiB: K/V tensors' logical bytes, excluding model weights, output
  logits, allocator overhead and other process memory.

The program preserves every raw trial, per-token ready timestamps, per-step
forward times, and median/min/max summaries in evidence/prefill-decode-timing.json.
The previous output object is released outside the next forward's timer so
cleanup does not accidentally inflate that forward measurement. This is a
controlled CPU learning experiment; no HTTP, network, Router or provider call
is measured, and it does not establish production engine throughput.

For N selected output tokens, there is one prefill and N-1 decode forwards.
The final processed KV length is prompt_tokens + output_tokens - 1. The final
selected token has not undergone another forward. This explains both the
logical-memory counts and the number of measured later-token intervals.

The helper passed source and syntax checks. Keep slow trials alongside fast ones. Reporting the median, minimum and maximum makes variability visible.

### Observed timing results and what they mean

The [CPU timing record](../inference-results/phase03/prefill-decode-timing.json) is timestamped 16 December 2026, 19:03:46.663251 UTC. It contains four warm-ups and twelve measured trials, three per case, using float32 on four threads. An independent standard-library analysis recomputed all metric medians, minima and maxima from the raw trials and checked cache lengths and logical bytes. That analysis used the original measurements without a new timing run.

![Observed first-token and total-local latency](assets/phase-03/timing-results/timing-overview.png)

The figure uses medians; whiskers are the observed minimum and maximum across
three trials, not confidence intervals. The two panels use separately labeled
millisecond scales. [Plot source](assets/phase-03/timing-results/plot_timing.py),
[vector figure](assets/phase-03/timing-results/timing-overview.svg), and the
[preserved raw receipt](assets/phase-03/timing-results/observed-timings.json)
are maintained beside the image for later articles.

Holding selected output at 8 tokens, increasing input from 64 to 256 changed
median first-token-ready time from 37.87 to 74.95 ms, and total-local time from
119.79 to 171.58 ms. The median of per-trial mean decode-forward times also
increased from 11.64 to 13.72 ms. Longer input affects both the initial prompt
work and the context available to later cached attention. Timing alone does not
identify the dominant hardware bottleneck or imply linear scaling.

Holding input at 64 tokens, increasing selected output from 8 to 32 left the
initial wait close to 38 ms: 37.87 versus 38.46 ms. Total-local time increased
from 119.79 to 402.45 ms. There were 7 later decode forwards for 8 outputs and
31 for 32 outputs. Later output tokens do not need to be known to process the
initial prompt, but each later token selection depends on previous selections.

For one actual 64-input/32-output trial (repetition 2), the prompt forward took
38.8 ms, the 31 decode forwards together took 361.7 ms, and other
local work accounted for 1.9 ms, totaling 402.4 ms. This decomposition
uses one actual trial rather than adding independently computed medians.

Input tokens are already available at request start. Selected output tokens
are new IDs chosen by argmax during this controlled loop. Prompt positions can
be evaluated together within each layer using batched operations and causal
masking. Generating new tokens introduces sequential dependencies between
forward calls. Autoregression is that conditional next-token process; our
previous uncached loop was autoregressive too. KV reuse avoids recalculating
prior attention state within that process.

Prefill uses computation and builds K/V. Each cached decode processes one fresh
token through all layers and still attends over earlier K/V, then extends the
cache. A selected token's own K/V is computed when it enters a subsequent
forward, not merely when its ID is chosen. The final selected token therefore
need not appear in the final processed cache.

Treat time and memory separately. The observed logical K/V sizes range from
3.12 to 12.61 MiB across these cases; these sizes exclude model weights and
other process allocations. A larger prompt is not automatically a huge cache,
and output also grows the cache. More output was expensive in these observed
workloads, but a sufficiently long prompt with a very short answer can instead
be dominated by prefill. The data does not establish that output always takes
longer than input, or a production serving throughput comparison.

### Does cached decoding take almost the same time per token?

Does prompt length still matter after the first token? Should later decode calls get faster? Compare the transition from prefill to decode separately from the trend within decode. Processing one fresh token can be much cheaper than processing the full prompt. It does not follow that each successive decode call should get cheaper.

A cached forward still runs one fresh token through the model and uses the
retained history. More context means more K/V vectors and positions to access,
not numerically larger floating-point values. In this DynamicCache implementation,
concatenation when extending cached tensors also involves the prior sequence.
The work associated with model weights, projections and feed-forward layers
is relatively stable at one fresh token; the history-dependent work grows.
This dataset is not a profile showing which component dominates elapsed time.

![Observed durations of individual cached decode passes](assets/phase-03/timing-results/decode-step-timings.png)

The plot uses the 32-output cases: 31 later decode forwards in each of three
trials. Lines are the median at each output position and bands are the observed
minimum and maximum, with all trials retained. Output position 1 came from
prefill and is outside this plot. [Plot source](assets/phase-03/timing-results/plot_decode_steps.py)
and [vector figure](assets/phase-03/timing-results/decode-step-timings.svg) are
preserved with the same raw timing receipt. The PNG was visually inspected.

Per-position medians range from 10.8865 to 12.9277 ms for the 64-token prompt,
and from 12.2090 to 14.2224 ms for the 256-token prompt. This supports roughly
steady latency over these short stretches, with the longer-context case
generally more expensive. It does not establish constant-time decoding or a
monotonic increase/decrease. Actual contexts after cached forwards cover 65-95
and 257-287 tokens, respectively. No 10-versus-1000 experiment was performed.

For statistical clarity, pooled individual decode medians are 11.4800 and
13.4016 ms, while the earlier median-of-trial-means summaries are 11.6677 and
13.3123 ms. These are distinct summaries of the same data. Across all individual
observations the ranges are 9.6425-13.7443 and 11.6690-17.4655 ms. Their causes
were not profiled and no inconvenient observations were discarded.

When per-step latency stays approximately stable over a limited range, total
decode time grows approximately in proportion to the number of decode steps.
This is different from claiming that attention cost is independent of context.
Longer histories can make individual steps slower; hardware, kernels, caching
and scheduling affect how that work appears in measured latency.

### Read the saved request timelines after completing the timing run

```bash
"$PHASE3/.venv/bin/python" - <<'PY'
import json
import os
from pathlib import Path
receipt = json.loads((Path(os.environ["PHASE3"]) / "evidence" / "prefill-decode-timing.json").read_text())
for row in receipt["trials"]:
    if row["repetition"] == 0:
        times = row["ready_times_ms"]
        print(f'Input {row["prompt_tokens"]}, output {row["output_tokens"]}')
        print("First token ready at", round(times[0], 3), "milliseconds")
        print("First five later intervals in ms:", [round(b-a, 3) for a, b in zip(times, times[1:])][:5])
        print("Total local milliseconds:", round(row["total_local_ms"], 3))
PY
```

These are local token-ready times. Client-visible first text includes other work
such as request transport, server queues, tokenization and delivery. Do not label
these measurements as an HTTP time-to-first-token benchmark. Hardware and the
implementation determine whether compute, memory traffic or overhead dominates;
this timing exercise alone is not a bottleneck profile.

## Lab 3.4: choose a token from the model's scores

### Checkpoint 3.4a: greedy selection, sampling and temperature

Our support application's model has produced a score for every vocabulary
entry. We have observed greedy argmax selecting `A`, then followed repeated
generation, retained K/V and timings. One remaining question is how a different
selection policy can choose another token from the same model scores.

This exercise uses the same saved hash-table question and one CPU float32
forward. It holds the returned final-position logits fixed while examining
three positive temperatures: 0.5, 1.0 and 1.5. This isolates the selection policy
from changes caused by feeding different generated tokens back into the model.

```text
Model forward -> fixed final vocabulary logits
             -> argmax -> greedy token
             -> softmax(logits / temperature) -> probability-weighted sample
```

At temperature 1.0, probabilities are the ordinary softmax of those logits.
A lower positive temperature sharpens the distribution; a higher one flattens
it. Positive scaling preserves the mathematical ranking, so greedy selection
still picks the largest score. The helper reports the scaled argmax rather
than treating small floating-point tie behavior as a separate model failure.
Temperature here acts on final vocabulary logits after the forward. Earlier
attention softmax over token positions is a different operation inside layers.

```bash
HF_HUB_OFFLINE=1 "$PHASE3/.venv/bin/python" \
  "$SR_BOOK/assets/phase-03/inspect_sampling.py" \
  --lab "$PHASE3" --draws 20 --seed 123
```

The helper prints the greedy choice and, for each temperature, the five largest
full-vocabulary probabilities plus counts from twenty independent draws. The
five displayed entries do not filter the sampling pool: no additional top-k
or top-p truncation is applied. Every draw is a fresh choice for the SAME first
output-token position. The twenty draws do not form a twenty-token answer,
are not appended to the prompt, and require no additional model forwards.

Read the result in order:

- Compare the highest token's probability across the three temperatures.
- Check whether the highest-scoring token's identity stays the same.
- Compare probability-weighted choices with always choosing the largest score.
- Explain why twenty observed counts need not exactly match probabilities,
  and why different temperatures need not produce different tokens every time.

A local CPU random generator resets to seed 123 for each temperature to make
this experiment repeatable in the pinned environment. It does not establish
identical samples across library versions or hardware. Temperature does not
retrain the weights or guarantee improved factual correctness.

The helper saves `evidence/sampling-inspection.json`. The [17 December 2026 result](../inference-results/phase03/sampling-inspection.json), recorded at 05:26:21.760893 UTC, shows one CPU float32 forward over 38 input tokens.
The highest-scoring token remained `A` (ID 49) at every temperature.

Observed probabilities and finite draw counts for `A` were:
- T=0.5: probability 0.8302695, selected 19 of 20 times.
- T=1.0: probability 0.5552661, selected 14 of 20 times.
- T=1.5: probability 0.2928015, selected 8 of 20 times.

A standard-library check compared all saved frequencies with the sampled IDs in the [archived result](assets/phase-03/sampling-results/first-token-draws.json) without rerunning the model. The distribution became less concentrated as temperature rose. Twenty draws cannot establish accuracy or calibration.

### Checkpoint 3.4b: sampled tokens become new input

The previous experiment repeatedly chose one next token from fixed logits.
A real continuation instead appends each selected token, then asks the model
for the next position. Once two paths select different tokens, their subsequent
inputs differ, so their later logits can differ too. This connects sampling to
the autoregressive loop and retained KV we already studied.

The new helper loads the same model once and runs five independent short
continuations from the same prompt:

- Greedy argmax selection.
- Sampling at T=1.0, seed 123.
- Sampling at T=1.0, seed 456.
- Sampling at T=0.5, seed 123.
- Sampling at T=1.5, seed 123.

Each continuation starts with fresh K/V and its own local random generator
where applicable. After prefill, each selected token is fed into the next
cached forward. No additional top-k or top-p filtering is used. The output
limit is 24 newly selected tokens, with earlier EOS stopping enabled.

```bash
HF_HUB_OFFLINE=1 "$PHASE3/.venv/bin/python" \
  "$SR_BOOK/assets/phase-03/generate_sampling.py" \
  --lab "$PHASE3" --max-new-tokens 24
```

The console shows the first six token pieces, decoded continuation, actual
selected count and stop reason for each case. The full per-step selection
probabilities, IDs and cache lengths are saved in evidence/sampled-generations.json.
Compare equal temperatures with different seeds to see the effect of selection
randomness; compare equal seeds with different temperatures to inspect the
changed distributions. Different seeds do not guarantee different text.

Do not interpret later-token differences as isolated temperature effects after
the contexts have diverged. That is why we first held logits fixed in 3.4a.
Reusing seed 123 also does not promise matching the previous twenty-draw
experiment, whose sampling call shape and draw count differ. Seed scope is the
pinned CPU stack, not universal cross-version or hardware reproducibility.

The [continuation record](../inference-results/phase03/sampled-generations.json) is timestamped 17 December 2026, 12:47:32.077503 UTC. The review checked token IDs, counts, one-token cached inputs and cache lengths. All five runs selected
24 tokens and stopped at the cap. Each final cache held 61 processed positions
for a 38-token prompt plus 24 selected outputs. The last selected token was
not processed again. [Raw receipt](assets/phase-03/sampling-results/full-generations.json).

Relative to greedy token IDs, T=1/seed123 first diverged at output position 4,
T=1/seed456 at position 8, T=0.5/seed123 at position 21, and T=1.5/seed123 at
position 4. Thus the low-temperature run shared the first twenty greedy tokens
in this sample, without establishing that lower temperature always follows
this path. The T=1/seed123 continuation included an incorrect hash-table
explanation involving heapsort. Fluent continuation and high selection
probability are not evidence of factual correctness. Five short continuations
are not an answer-quality benchmark.

The review used saved generations. The optional attention exercise and written explanation below are independent practice. One provenance check remains open. `tokenizer-identity.json` covers only the tokenizer and configuration files. The full current weight file hash has not been independently checked. Verify it before publication or strict model and engine comparisons. Preserve the working Phase 3 environment for later exercises.

## A small attention exercise, without model downloads

This optional exercise checks the formula with tiny tensors. It does not simulate an entire trained model or an optimized attention kernel.

```bash
"$PHASE3/.venv/bin/python" - <<'PY'
import torch
torch.manual_seed(7)
q, k, v = (torch.randn(1, 2, 4, 8) for _ in range(3))
scores = q @ k.transpose(-2, -1) / (q.shape[-1] ** 0.5)
future = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
scores = scores.masked_fill(future, float("-inf"))
weights = scores.softmax(dim=-1)
output = weights @ v
print("Q/K/V:", q.shape, k.shape, v.shape)
print("Scores and attention weights:", scores.shape, weights.shape)
print("Output:", output.shape)
print("Attention row sums:", weights.sum(dim=-1))
print("First query weights:", weights[0, 0, 0])
PY
```

Explain why the first causal query can attend only to itself, why the score matrix is square for this prefill example, and why a one-token decode query produces a different query-length dimension. Dropout, masking details, rotary positions, GQA head replication, and optimized kernels add implementation details that this toy omits.

## Troubleshooting, reset, and evidence

- **Import fails:** capture `python-environment.txt`, Python version, and the traceback. Keep the environment isolated. Do not repair it by upgrading the working Router environment.
- **Model file missing:** rerun the pinned download step. `local_files_only=True` intentionally avoids a hidden revision change.
- **Cache API attribute missing:** confirm Transformers is exactly 5.17.0. The script relies on that release's `cache.layers` interface. Do not assume all releases expose identical internals.
- **Memory pressure:** stop this Python process with Control-C, reduce prompt lengths to 32 and 64, and rerun. The model stays the same. Record that reduced workload.
- **Slow CPU:** start with one repetition and 8 output tokens, then expand. Preserve the original script and record the change.
- **Wrong or repetitive answer:** expected as a possibility for a small model. Shape correctness and computational equivalence are the lesson; fluent factual performance is a separate evaluation.
- **Timing noise:** close unrelated heavy work if appropriate, retain three repetitions, and report medians plus range. Do not delete inconvenient trials without documenting a reason.

All programs exit normally and release their process memory. They do not start persistent model servers or change the Router. Preserve model files and evidence for the next phase. No Redis or Docker deletion is needed.

## Completion checklist

- [ ] I recorded the environment lock, model revision, and downloaded-file hashes.
- [ ] I compared raw strings with chat-formatted tokens and explained special tokens.
- [ ] I observed actual Q/K/V projection shapes, head counts, logits, and retained-cache shapes.
- [ ] I explained one forward pass versus repeated generation and greedy versus sampled selection.
- [ ] I checked cached incremental computation against full recomputation.
- [ ] I predicted and measured prompt-length and output-length effects separately.
- [ ] I distinguished local first-token-ready time from client-visible TTFT.
- [ ] I can explain why weights, retained chat JSON, and KV tensors are different objects.

Write `evidence/my-explanation.md`: explain to another engineer where the first output token comes from and what work the next token still requires. Continue to [Phase 4](phase-04-vllm-engine.md).

## Primary references

- [Model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and [publisher model metadata](https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M-Instruct), consulted 1 December 2026. The pinned SHA above freezes artifacts even if the model's main branch later changes.
- [Transformers 5.17.0 generation reference](https://huggingface.co/docs/transformers/v5.17.0/en/main_classes/text_generation) for generation controls.
- [Transformers 5.17.0 cache implementation](https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/cache_utils.py) for cache-layer structure.
- [Published torch 2.12.1](https://pypi.org/project/torch/2.12.1/) and [Transformers 5.17.0](https://pypi.org/project/transformers/5.17.0/) package metadata. These package references alone cannot establish that a fresh installation works.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) for the attention formulation. Later engine phases study the implementation and allocation optimizations separately.

The saved runs cover tokenization, a first forward pass, twelve-token full-prefix generation, a twelve-step KV comparison, first-layer Q/K/V inspection, four timing cases and sampling. To connect these results to serving, distinguish the instant a token becomes available inside the model from the instant a client receives text in [Phase 4](phase-04-vllm-engine.md).
