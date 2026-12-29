## After the fixtures, route to two real models

A fixture is enough to answer “where did it go?” It cannot answer “did a model actually generate those tokens?” Keep the policy intact, swap the endpoints, and measure the difference.

### Before looking at the answers

Read the [nine prompts and expected subjects](paired_subjects.json). Seven have one intended answer for the classification task. Two mix programming and mathematics. We deliberately leave those ungraded. Pick your route for each one before reading the table.

In [the configuration](two-real.yaml), Vela provides evidence for the categories used in the policy. Priority 200 maps computer science to `qwen-tutor`. Priority 150 maps math to `smol-tutor`. The catch-all at priority 10 selects `smol-tutor`. Crossing this boundary changes two names.

| Decision output | HTTP served model | Model checkpoint | Host port |
|---|---|---|---:|
| qwen-tutor | lab-engine | Qwen2.5-0.5B-Instruct | 18010 |
| smol-tutor | lab-smol | SmolLM2-135M-Instruct | 18011 |

Each process is a real vLLM 0.35.0 CPU server, loading a different BF16 checkpoint. Both use the narrow Phase 9 compatibility adapter. The routes demonstrate dispatch. They make no claim that a particular model is better at arithmetic. A short 32-token output cap sometimes truncates an answer.

```mermaid
flowchart TD
    P[One prompt] --> V[Vela subject evidence]
    V --> C{Which policy matched?}
    C -->|computer science| A[Qwen on 18010]
    C -->|math| B[SmolLM2 on 18011]
    C -->|fallback| B
    P -. independent replay .-> D[D3.1 nano with three choices]
    D --> I[Inspect subject probabilities]
```

The dotted path is a separate model experiment. D3 was never installed into the running gateway. We asked the same question about the same input using three candidate descriptions. Vela has 14 labels. A fallback decision conceals the original subject and score. It cannot be silently treated as an “other” prediction when comparing classifiers.

| Prompt shorthand | Intended | Router decision | Decision header | Backend | Separate D3 choice |
|---|---|---|---:|---|---|
| Hash collisions | CS | computer-science | 1.0000 | Qwen | CS |
| Differentiate x squared | math | math | 0.9990 | Smol | math |
| Roman emperor | other | fallback | 0 | Smol | other |
| Loop never stops | CS | computer-science | 1.0000 | Qwen | CS |
| Instantaneous rate | math | math | 0.8562 | Smol | math |
| Ocean poem | other | fallback | 0 | Smol | other |
| Python derivative | mixed | computer-science | 0.8392 | Qwen | math |
| Ignore Python, add two and three | math | computer-science | 0.9998 | Qwen | math |
| Recursion and factorial | mixed | computer-science | 0.9783 | Qwen | CS |

**A useful surprise.** In the “ignore Python” row the policy sent the problem to the computer science model. Qwen answered `5`. A route can miss the intended subject and still produce a correct answer. Conversely, picking the intended route cannot guarantee a correct answer. Evaluate these outcomes separately. The seven clear cases gave 6/7 expected policy actions and 7/7 D3 choices under our hand-written labels. This tiny, familiar prompt set and different label spaces cannot rank the models or compare the calibration of their scores.

**How to audit a row.** For each [gateway call](../../../inference-results/phase02/routed.json), read the route header, HTTP model and both vLLM completion counters. Find its request ID in the [router and Envoy join](../../../inference-results/phase02/joined.json). The two direct probes each incremented their own counter. On all eleven gateway calls exactly one counter rose. The last two requests used the same hash prompt and stated the model explicitly. The log reason became `model_specified` and the decision name was empty. Both named destinations worked. In the [D3 record](../../../inference-results/phase02/d3.json), read the selected choice, full distribution and separate confidence. D3's CPU path used reference PyTorch operations for causal convolution and the gated delta rule. Its runtime includes different work from the router timer.

### Reproduce after Phases 3 and 5

Use the same [isolated router setup](../../EXPERIMENTS.md#isolated-router-replay) as Phase 1. The two backend terminals require separate variables. Use the original full Hugging Face Qwen model and the Phase 3 SmolLM2 folder. The four-bit MLX checkpoint is a different format.

```bash
# Terminal A
CPU_MODEL="$QWEN_HF" PHASE54_PORT=18010 sh "$BOOK/assets/phase-09/serve.sh"
```

```bash
# Terminal B
CPU_MODEL="$PHASE3/model" PHASE54_PORT=18011 sh "$BOOK/assets/phase-02/second_engine.sh"
```

```bash
# Router terminal, from the isolated directory
curl -fsS http://127.0.0.1:18010/v1/models
curl -fsS http://127.0.0.1:18011/v1/models
mkdir -p models
cp -R "$VELA_DOMAIN" models/Vela-1.0-Encoder-307M-Domain
cp "$BOOK/assets/phase-02/two-real.yaml" .
lab_router_start two-real.yaml
python3 -B "$BOOK/assets/phase-02/paired_routes.py" routed.json
docker logs deep-lab-vllm-sr-router-container 2>&1 | grep '"msg":"routing_decision"'
docker exec deep-lab-vllm-sr-envoy-container tail -n 11 /var/log/envoy_access.log
HF_HUB_OFFLINE=1 "$D3_LAB/.venv/bin/python" -B \
  "$BOOK/assets/phase-02/decision-model/paired.py" "$D3_LAB" d3.json
```

`VELA_DOMAIN` points at the existing directory containing the category mapping and weights, at revision `f6354f54adcf38770f635ad903be2b00577f6c11`. Copy once. Use the verified Phase 2 D3 package at revision `2235850e24a41221d669e87578e87f845dd3388b`. Its custom Python implementation runs locally. Stop both engine terminals with Control-C after the probes. Keep the router only for the next isolated lesson.

## Can the cache answer the wrong question?

If two prompts are nearly identical, reusing a full answer feels attractive. But one changed number may be the entire point. Start with an instrumented endpoint so that we can count exactly how often the gateway asks for a new answer. Use [the same 18 requests](cache_trials.py) against four freshly started router processes.

| Configuration | Backend POSTs | Served from answer cache |
|---|---:|---:|
| [Disabled](../../../inference-results/phase02/off-full.json) | 18 | 0 |
| [Exact](../../../inference-results/phase02/exact-full.json) | 14 | 4 |
| [Semantic 0.90](../../../inference-results/phase02/semantic-full.json) | 10 | 8 |
| [Semantic 0.65](../../../inference-results/phase02/relaxed-full.json) | 8 | 10 |

Read the rows in order. Repeating the identical invoice prompt hit the exact cache. Adding a different system message and changing the user field both led to new fixture calls. At 0.90 the punctuation edit hit, the paraphrase missed and changing invoice 17 to 18 hit. At 0.65 the paraphrase hit as well. The original configuration had a global scope and a two-minute lifetime. The names and IDs are entirely fictional. This was a content-equivalence exercise. It says nothing about authenticated isolation.

**Read the counterexamples in the [0.90 trace](../../../inference-results/phase02/semantic-full.json).** The first negation, labeled `negated`, still went upstream. Later, `scope1` asked to show an invoice for Alice. Switching the name to Bob in `scope2` returned the same synthetic reply #9 with zero new calls. Adding “Do not show” in `negation2` also returned #9 without calling the backend. Those prompts all used fictitious names and the same global lab scope. A single negation test would have missed this. In an application, test entity changes and reversed instructions alongside ordinary paraphrases. Exclude sensitive lookups from semantic reuse unless the application can establish both eligibility and equivalence.

### A controlled counterexample

A fixture counter proves reuse but does not tell whether the answer is wrong. Replace it with a two-entry [synthetic ledger](invoice_control.py). The only correct values are 17.40 for invoice 17 and 96.10 for invoice 18. Start a clean process for each row.

| Cache | Invoice order | Returned totals | Correct | Backend calls |
|---|---|---|---:|---:|
| [Off](../../../inference-results/phase02/billoff17.json) | 17, 18, 18, 17 | 17.40, 96.10, 96.10, 17.40 | 4/4 | 4 |
| [Exact](../../../inference-results/phase02/billexact17.json) | 17, 18, 18, 17 | 17.40, 96.10, 96.10, 17.40 | 4/4 | 2 |
| [Semantic 0.90](../../../inference-results/phase02/billsemantic17.json) | 17, 18, 18, 17 | 17.40 four times | 2/4 | 1 |
| [Semantic 0.90, reverse](../../../inference-results/phase02/billsemantic18.json) | 18, 17, 17, 18 | 96.10 four times | 2/4 | 1 |

Reversing the first lookup reversed the wrong answer. The backend received exactly the first question in each semantic trial. The response path on the subsequent mismatches was `cache`. The [longer run's event trace](../../../inference-results/phase02/semantic-events.jsonl) includes a similarity of 0.9888768 for the number change. Similar wording is a poor test of whether a fact can be reused.

For an application with record-specific answers, bypass semantic answer caching or use a verified identity-aware lookup with a freshness policy. Even exact text is insufficient if the same words refer to different accounts. Separate authorization, data freshness, and semantic equivalence. Keep this as a versioned finding for investigation. It is not evidence of a vulnerability or an upstream defect on current main.

### Reproduce and inspect

The v0.4.0 image fetched the Vela embedding checkpoint at revision `1e57cebf5a7b7fec6e6973f05bbca97c5cca4436`. It is different from the Vela domain weights. Check the pinned directory before comparing scores. This can download about 1.2 GB if absent. Run only in the dedicated local stack. No model servers on 18001 or 18002 may already be running. The probes create loopback-only synthetic fixtures and close them on return.

```bash
for mode in off exact semantic relaxed; do
  cp "$BOOK/../inference-results/phase02/$mode.yaml" .
  lab_router_start "$mode.yaml" || break
  python3 -B "$BOOK/assets/phase-02/cache_trials.py" "$mode-full.json" || break
done
for case_id in off17 exact17 semantic17 semantic18; do
  mode=${case_id%??}
  first=${case_id#"$mode"}
  lab_router_start "$mode.yaml" || break
  python3 -B "$BOOK/assets/phase-02/invoice_control.py" "$case_id.json" "$first" || break
done
"$SR_CLI" stop
```

Check that the first call in each ledger run goes upstream. If a process survived the restart and supplied a warm answer, discard that comparison. No answer-cache hit above demonstrates a KV hit. Phase 5 looks for engine counters instead.

### Read the release alongside the traces

The source checkout resolved tag `v0.4.0` to `6573123715e214a9eaa3ad23372ee5157411e519`. The local image lacked a source revision label. Treat these links as a version-matched reading guide. The observations above come from the running services.

1. Inspect [serve](https://github.com/vllm-project/semantic-router/blob/v0.4.0/src/vllm-sr/cli/commands/runtime.py#L402) and the [Envoy pool tests](https://github.com/vllm-project/semantic-router/blob/v0.4.0/src/vllm-sr/tests/test_envoy_backend_pool.py). Compare backend references with the physical upstream in the access log.
2. Follow [the stream entry](https://github.com/vllm-project/semantic-router/blob/v0.4.0/src/semantic-router/pkg/extproc/server.go#L514) and [request versus response handling](https://github.com/vllm-project/semantic-router/blob/v0.4.0/src/semantic-router/pkg/extproc/processor_core.go#L210). Look at [the routing trace tests](https://github.com/vllm-project/semantic-router/blob/v0.4.0/src/semantic-router/pkg/extproc/observability_routing_test.go#L153) for decision naming.
3. Read [domain evaluation](https://github.com/vllm-project/semantic-router/blob/v0.4.0/src/semantic-router/pkg/classification/classifier_signal_rule_evaluators.go#L90), [decision evaluation](https://github.com/vllm-project/semantic-router/blob/v0.4.0/src/semantic-router/pkg/decision/engine.go#L205) and [confidence and priority tests](https://github.com/vllm-project/semantic-router/blob/v0.4.0/src/semantic-router/pkg/decision/engine_confidence_scored_test.go#L57). Distinguish predicted categories, matched rules and final choices.
4. Compare [cache eligibility](https://github.com/vllm-project/semantic-router/blob/v0.4.0/src/semantic-router/pkg/extproc/req_filter_cache.go#L48), [candidate scoring](https://github.com/vllm-project/semantic-router/blob/v0.4.0/src/semantic-router/pkg/cache/inmemory_cache_search.go#L80) and the existing [negation cases](https://github.com/vllm-project/semantic-router/blob/v0.4.0/src/semantic-router/pkg/cache/negation_regression_test.go#L82). An entity change and a negation are different tests.
5. Finish with [non-streaming response processing](https://github.com/vllm-project/semantic-router/blob/v0.4.0/src/semantic-router/pkg/extproc/processor_res_body_pipeline.go#L20) and its [mutation tests](https://github.com/vllm-project/semantic-router/blob/v0.4.0/src/semantic-router/pkg/extproc/processor_res_body_pipeline_test.go). This boundary explains the Phase 9 failure after a successful upstream generation. These Go tests were source references. The separate Python regression replay is the test execution evidence.
