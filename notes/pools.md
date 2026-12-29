# Did either model get the question?

Two tutors sit behind one gateway. Ask about hash tables and the computer science tutor answers. Ask for that tutor by name and the same server answers again. The two replies look like evidence that the routing rule works. Only one request actually exercised the rule.

## Three copies of the same question

Take this prompt from the [tutor experiment](../lab/inference-learning-workbook/assets/phase-02/paired_subjects.json).

> Explain how a hash table handles collisions and why lookup is often O(1).

The application could send `auto`, `qwen-tutor` or `smol-tutor` in the request's model field. We tried all three against Semantic Router v0.4.0 with Envoy 1.35.3. Two vLLM CPU servers ran different checkpoints. Qwen listened on port 18010 and SmolLM2 on 18011. Each registered a shorter name on its own HTTP interface.

| Requested | Decision recorded | Model returned | Qwen completions | SmolLM2 completions |
|---|---|---|---:|---:|
| `auto` | `computer-science-route` | `lab-engine` | +1 | 0 |
| `smol-tutor` | Empty | `lab-smol` | 0 | +1 |
| `qwen-tutor` | Empty | `lab-engine` | +1 | 0 |

The first request entered a **routing recipe**, a set of signals and rules that can choose a model on the client's behalf. Here `auto` was its public entrypoint. It looks like a model name to the caller. There is no checkpoint named `auto` to load.

The other two requests named concrete models already configured in the gateway. Open the [request handler](https://github.com/vllm-project/semantic-router/blob/6573123715e214a9eaa3ad23372ee5157411e519/src/semantic-router/pkg/extproc/processor_req_body.go#L266-L312) and find `handleSpecifiedModelRouting`. That path still prepares a provider request and records the reason `model_specified`. It skips the recipe's local choices. The empty decision name makes sense once you know which path ran.

You can check the table offline. From the archive's `lab` directory, join the [client measurements](../lab/inference-results/phase02/routed.json) to the [correlated router and proxy records](../lab/inference-results/phase02/joined.json). Each experimental label occurs once in each set of gateway records.

```python
import json
from pathlib import Path

root = Path("inference-results/phase02")
calls = json.loads((root / "routed.json").read_text())["rows"]
traces = json.loads((root / "joined.json").read_text())
by_label = {t["label"]: t for t in traces}
assert len(by_label) == len(traces) == 11
for call in calls:
    if call["label"] not in {"hash", "explicit-smol-tutor", "explicit-qwen-tutor"}:
        continue
    trace = by_label[call["label"]]
    assert trace["request_id"] in trace["access"]
    assert call["backend_completion_delta"][call["served"]] == 1
    print(call["requested"], trace["reason"], trace["port"], call["served"])
```

The two direct engine checks in the client file have no gateway records. They establish what each server calls itself. During the isolated gateway trials exactly one completion counter advanced per request. On a shared server you'd need request-level evidence as well, since someone else's answer can increment the same counter.

## Could the same gateway call Ollama?

Imagine replacing one tutor. You can keep the syllabus and change the person teaching it. You still need to learn the new tutor's name, where to find them and which kinds of question they accept.

An application sees a model alias. The gateway binds that alias to a backend with an address, model name and API contract. The engine behind it could be vLLM, Ollama or a hosted service. [Ollama documents a subset of the OpenAI API](https://docs.ollama.com/api/openai-compatibility), including a local chat completions endpoint. That gives us a candidate for a substitution experiment.

Here is an optional probe for a **running local Ollama installation**. The recorded two-tutor experiment used vLLM for both tutors. This substitution remains an exercise. Pick an installed local model if you want the input to stay on your machine.

```sh
curl --fail --silent --show-error --max-time 5 \
  http://127.0.0.1:11434/v1/models
```

A connection failure means the client did not establish a session at that address. A list of model IDs answers the narrower question of what this endpoint advertises. Next, with an ID from that list, try a direct request.

```python
import json
from urllib.request import Request, urlopen

model = input("Local model ID from the list above: ").strip()
payload = {"model": model, "stream": False, "max_tokens": 32,
           "messages": [{"role": "user", "content": "What is a queue?"}]}
request = Request("http://127.0.0.1:11434/v1/chat/completions",
                  data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
with urlopen(request, timeout=120) as response:
    result = json.load(response)
print(result["model"], result["choices"][0]["message"]["content"])
```

The next check belongs at the proxy. Inside a separate container, loopback points back to that container. Verify the backend is reachable from the proxy's network before editing the [provider mapping](../lab/inference-learning-workbook/assets/phase-02/two-real.yaml). Keep management private. Change one alias in a copy, validate it, inspect the generated upstream destination and repeat the same short request through the gateway. Correlate the request ID and the access log. Repeat separately for streaming and tools if the client needs them. A successful plain-text reply leaves those features untested.

## Two models in the building, one on the shortlist

Read the [actual configuration](../lab/inference-learning-workbook/assets/phase-02/two-real.yaml). Near the top, `providers.models` lists two tutors. Farther down, each decision has a list called `modelRefs`. Every list has length **one**. A computer science match makes Qwen the sole candidate. A math match and the fallback each leave SmolLM2 alone.

So what would the gateway do if a single decision allowed either tutor? That experiment requires changing the list under the winning decision. Adding another address under one provider would answer a different question about where to send work for an already chosen model.

Here is a **design exercise**. Replace only the computer science decision's candidate list with this fragment. Keep its priority, subject condition and disabled answer cache. The published live trials used the original list.

```yaml
modelRefs:
  - model: qwen-tutor
    use_reasoning: false
  - model: smol-tutor
    use_reasoning: false
```

Predict the result before reading the code. Does an equal split seem plausible? Would the gateway ask both tutors and compare their answers? There is a simpler possibility. Follow three functions in the source tagged v0.4.0.

1. [Build the eligible list](https://github.com/vllm-project/semantic-router/blob/6573123715e214a9eaa3ad23372ee5157411e519/src/semantic-router/pkg/extproc/req_filter_classification_runtime.go#L400-L437). Start from the decision's candidates. Check which ones can handle the request. The [context check](https://github.com/vllm-project/semantic-router/blob/6573123715e214a9eaa3ad23372ee5157411e519/src/semantic-router/pkg/extproc/req_filter_model_eligibility.go#L15-L61) can exclude a model whose known context window is too small. In that check an unspecified window remains eligible, so the list alone cannot prove a prompt will fit.
2. [Choose the method](https://github.com/vllm-project/semantic-router/blob/6573123715e214a9eaa3ad23372ee5157411e519/src/semantic-router/pkg/extproc/req_filter_classification.go#L456-L466). In the absence of an explicit algorithm, this implementation uses static selection. For the exercise assume both tutors remain eligible and no category scores are configured.
3. [Read the tie rule](https://github.com/vllm-project/semantic-router/blob/6573123715e214a9eaa3ad23372ee5157411e519/src/semantic-router/pkg/selection/static.go#L101-L145). Each unscored model starts at 1.0. A later candidate needs a strictly greater score to replace the winner. With these defaults the first candidate wins.

The prediction is Qwen, the same destination as before. A single successful call would teach us almost nothing. **Reverse the list** and keep the prompt fixed. Under the assumptions above, SmolLM2 should now win while the computer science decision stays the same. Then name Qwen explicitly and look for the separate `model_specified` path.

There is a subtle control worth adding. An [unavailable selector can also choose the first candidate](https://github.com/vllm-project/semantic-router/blob/6573123715e214a9eaa3ad23372ee5157411e519/src/semantic-router/pkg/extproc/req_filter_classification_selector.go#L91-L117). Check for a fallback diagnostic. As a second test, give Qwen a [static subject score](https://github.com/vllm-project/semantic-router/blob/6573123715e214a9eaa3ad23372ee5157411e519/src/semantic-router/pkg/config/signal_config.go#L517) of 0.6 and SmolLM2 a score of 0.9. SmolLM2 should now win in either order. These invented scores test selection, with no claim about tutor quality.

## A policy that stops a selected request

Suppose the tutoring service grants one request per minute for a particular student and model. Keep submitting the hash question through `auto`. The classifier could identify computer science twice, and the selector could pick Qwen twice. The second question should still stop at the gateway.

This is a second design exercise based on the release's [local rate limiter test](https://github.com/vllm-project/semantic-router/blob/6573123715e214a9eaa3ad23372ee5157411e519/src/semantic-router/pkg/extproc/processor_req_body_rate_limit_test.go#L9-L44). The test gives the limiter the same user and model twice. It expects the first check to allow processing and the second to produce HTTP 429. The test calls a function directly. It cannot observe a network connection.

```mermaid
flowchart TD
    A[Ask through auto] --> D[Match computer science]
    D --> S[Select one eligible tutor]
    S --> L{Quota available?}
    L -->|Yes| F[Forward to tutor]
    L -->|No| R[Reply locally with 429]
    F --> B[Read provider response]
    B -->|Accepted| C[Return answer]
    B -->|Decode failure| E[Return 502]
```

In the [request pipeline](https://github.com/vllm-project/semantic-router/blob/6573123715e214a9eaa3ad23372ee5157411e519/src/semantic-router/pkg/extproc/processor_req_body_prepare.go#L92-L116), a limiting response returns early, even before the ordinary answer-cache check. The [limiter](https://github.com/vllm-project/semantic-router/blob/6573123715e214a9eaa3ad23372ee5157411e519/src/semantic-router/pkg/extproc/processor_req_body_rate_limit.go#L17-L45) can emit `rate_limit_rejected`. Envoy's [immediate response](https://www.envoyproxy.io/docs/envoy/v1.35.3/api-v3/service/ext_proc/v3/external_processor.proto) lets the processor finish the exchange before the generation request leaves the proxy. That outward trip to the tutor is the **egress** we're testing.

To test it end to end, use isolated fixtures that count incoming POSTs before doing any work. Disable retries, shadow requests and answer caching. Send two calls within the quota window, then a third once the allowance has recovered. Predict increments of one, zero and one. For the middle request, join the rejection event to [Envoy's access log](https://www.envoyproxy.io/docs/envoy/v1.35.3/configuration/observability/access_log/usage) by request ID and check for an absent model upstream. Verify that neither fixture received the POST.

A completion counter alone would miss a request that arrived and failed. A 429 alone could have come from the provider. And a policy that must cover named requests needs its own named-request tests. The automatic route supplies evidence for only one path.

## The 502 that came from the other direction

An earlier hosted experiment produced a missing answer for the opposite reason. A direct, non-streaming Gemini 3 Flash Preview chat succeeded. Through the legacy gateway, the client instead received HTTP 502. The important clue came from correlating two records for the failed request.

The Envoy access record identified Google's upstream on port 443 and the rewritten OpenAI-compatible chat path. Semantic Router logged `neutral_response_decode_failed` for that same request ID. The cause named an unknown member at `choices[0].message.extra_content`. The earlier direct response included a Google thought signature under that member. The routed error identified the field name. It didn't establish that the two replies contained identical values.

Look at the release's [chat message structure](https://github.com/vllm-project/semantic-router/blob/6573123715e214a9eaa3ad23372ee5157411e519/src/semantic-router/pkg/protocolcodec/codec_openai_chat.go#L87-L100). It has fields for content, tool calls and reasoning. It lacks that extension. The [buffered response handler](https://github.com/vllm-project/semantic-router/blob/6573123715e214a9eaa3ad23372ee5157411e519/src/semantic-router/pkg/extproc/processor_res_body_pipeline.go#L20-L41) records the decoder's cause and returns a generic 502. A reader seeing only the generic error would have no basis to blame token accounting.

Switching to Gemini 2.5 Flash-Lite with reasoning disabled produced a direct reply without that extension and a successful routed answer. The [retained hosted summary](../lab/inference-results/phase01/hosted-summary.json) records the working model and nine input plus four output tokens. The original failure is summarized in the [operating lab](../lab/inference-learning-workbook/phase-01-operate-semantic-router.md). The provider payload and full historical logs are outside the public archive. Changing models gave the experiment a working continuation while leaving the old reader in place.

By the time we saw this error on the older release, the upstream project had already [merged change 5847](https://github.com/vllm-project/semantic-router/pull/5847). Its [merge commit](https://github.com/vllm-project/semantic-router/commit/309d98a50045fa4553524d9c973b684b9eea45c6) addresses unknown response fields across backends. The stated behavior preserves ordinary unknown members on same-format replies while retaining validation of known fields. Translating between formats can lose those extensions. We did not replay the exact hosted reply on the revised build.

The [local capstone](../chapters/09.md) reached the same status through a different field. vLLM supplied `choices[0].weight_versions`, one level higher in the document. That case has a [six-input codec replay](../lab/inference-learning-workbook/assets/phase-09/codec.md) and a [separate upstream change](https://github.com/vllm-project/semantic-router/pull/6280) covering model-server metadata. Evidence for one field cannot certify the other.

The next time an answer disappears, ask which side of the gateway last saw it. A selected model tells you who might answer. A counted POST tells you who was asked. Only the returned body tells you what made it back to the reader.
