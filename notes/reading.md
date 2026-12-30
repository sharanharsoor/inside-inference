# Where to look when the diagram ends

You have a trace, a question and a source tree containing thousands of files. Pick the smallest observation you can explain on paper. Then look for the line of code that would have to change to make your prediction wrong.

## Which paper goes with each chapter?

Open the chapter in one tab and the source in another. Start with the question in the middle. Try answering it from the drawing before you read the authors' explanation.

| Chapter | What to look for | Open the source |
| --- | --- | --- |
| [0 · The gateway](../chapters/00.md#follow-the-question-with-your-finger) | Can the router act on a reply? | [vLLM Semantic Router, Figure 21](https://arxiv.org/html/2603.04444v4#S12.F21) |
| [1 · Conversation history](../chapters/01.md#ask-a-new-question-about-a) | Where does a short ID turn back into messages? | [Semantic Router, section 13.3](https://arxiv.org/html/2603.04444v4#S13.SS3) |
| [2 · Choosing a model](../chapters/02.md#give-the-mailroom-two-doors) | What sits between a signal and an endpoint? | [Semantic Router, section 12.2](https://arxiv.org/html/2603.04444v4#S12.SS2) |
| [3 · Attention](../chapters/03.md#what-the-model-writes-in-the-margin) | Where do the old keys and values enter the next step? | [Transformer, equation 1](https://arxiv.org/pdf/1706.03762#page=4) · [Incremental attention](https://arxiv.org/pdf/1911.02150#page=4) · [GQA](https://aclanthology.org/2023.emnlp-main.298/) |
| [4 · Serving requests](../chapters/04.md#leave-the-first-reader-at-the-counter) | When can a second reader join? What might keep them waiting? | [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) · [vLLM, section 3](https://arxiv.org/html/2309.06180v1#S3) |
| [5 · KV blocks](../chapters/05.md#where-is-block-five) | Where does the eighth token land? | [PagedAttention, Figure 6](https://arxiv.org/html/2309.06180v1#S4.F6) |
| [6 · Sharing a prefix](../chapters/06.md#a-lookup-that-changes-the-answer-to-a-later-question) | Which branch survives eviction? | [SGLang, Figure 3](https://arxiv.org/html/2312.07104v2#S3.F3) |
| [7 · Speculation](../chapters/07.md#what-if-the-reader-wants-variety) | What happens to the probability of a rejected guess? | [Leviathan et al.](https://proceedings.mlr.press/v202/leviathan23a.html) · [Chen et al.](https://arxiv.org/abs/2302.01318) |
| [8 · Replicas](../chapters/08.md#two-copies-of-the-same-tutor) | Which scheduler chooses a server? | [llm-d founding proposal](https://llm-d.ai/docs/0.7/proposals/llm-d) · [Current architecture](https://llm-d.ai/docs/architecture) |
| [9 · The complete path](../chapters/09.md#who-answered-blue) | Which two decisions sent the question to one engine? | [Workload, Router, Pool](https://arxiv.org/abs/2603.21354) |

The [Semantic Router project](https://vllm-sr.ai/publications/) also hosts a [PDF reader for its technical report](https://vllm-sr.ai/white-paper/). The section links above use revision 4 on arXiv. A paper explains a design. To see which parts ran in our experiments, follow the versioned code and the measurements beside each example.

## I have an HTTP response. Who produced it?

Begin with the [diagram of the application, proxy, router and storage](../lab/inference-learning-workbook/assets/images/architecture-with-storage.svg). Cover the bottom half. Can a health check travel through the picture without going anywhere near a model?

Open the [Envoy external processing manual](https://www.envoyproxy.io/docs/envoy/latest/configuration/http/http_filters/ext_proc_filter.html) beside [the request sequence](../lab/inference-learning-workbook/assets/images/request-sequence.svg). Mark callbacks where a processor can see the returning response. This extra walk back is the missing piece in [two apparently contradictory 502s](pools.md). A model can answer and the client can still get an error.

If you're setting up the lab, [which command opened the port?](ports.md) comes first. For a system that already works, go straight to [the seven-call storage test](../lab/inference-learning-workbook/assets/phase-01/receipts.md). Write down the number of backend visits you expect before you uncover the results.

## I want to understand model routing

Take a [routing recipe](https://recipes.vllm-sr.ai/). Circle the part that extracts a signal. Underline the rule that acts on it. Draw a box around the destinations. If you removed the model names, would the rule still describe something useful about the traffic? Compare the recipe with [the version used for the lab](https://github.com/vllm-project/semantic-router/tree/6573123715e214a9eaa3ad23372ee5157411e519). The project has evolved. Check the configuration schema before transplanting an example.

The [MOBIUS collection](https://huggingface.co/collections/vllm-sr/mobius-10) is a good way to discover newer decision models. Compare the interface on a model card with [D3.1 Nano](https://huggingface.co/vllm-sr/d3.1-nano). Take one ambiguous prompt, a short list of possible choices and a measurable downstream outcome. [Which confidence did you mean?](decisions.md) gives a nine-example exercise you can check without downloading either model.

## Follow another branch

Imagine two shops using one router. They have the same invoice question and different rules about who may see the answer. Can you just copy the first shop's rules, rename the destination and call it a day?

These are **source-reading exercises** in Semantic Router at `8494d7f`, the revision used for [the two receipts](../chapters/09.md#who-counted-the-last-five-tokens). Start with [one message through Envoy](../chapters/02.md#who-actually-sent-the-invoice-to-a). Take one detour at a time. A source path gives us a prediction to test. We didn't deploy these combinations.

**What if the shop didn't ask the classifier?** Open [the recipe's classifier graph](https://github.com/vllm-project/semantic-router/blob/8494d7fda50eeff07d4a28631399b945b6628f88/src/semantic-router/pkg/classification/recipe_classifiers.go#L13-L40). Write down which signals belong to each shop. Now compare “I checked and this isn't an invoice” with “I couldn't check.” [The decision engine](https://github.com/vllm-project/semantic-router/blob/8494d7fda50eeff07d4a28631399b945b6628f88/src/semantic-router/pkg/decision/engine.go#L105-L122) has room for true, false and unknown. Try negating the condition on paper. If you silently turn unknown into false, negation can make a missing measurement look like permission. Check [where the policy and original state are recorded](https://github.com/vllm-project/semantic-router/blob/8494d7fda50eeff07d4a28631399b945b6628f88/src/semantic-router/pkg/decision/engine.go#L231-L259) before attributing a route to the classifier.

**Which candidates even get a score?** Give one tutor the best quality and a cost above a hard ceiling. [Read the selector's inputs](https://github.com/vllm-project/semantic-router/blob/8494d7fda50eeff07d4a28631399b945b6628f88/src/semantic-router/pkg/selection/multi_factor.go#L33-L52). Cross out the ineligible tutor first. A weighted comparison can trade some latency for quality. An ordered comparison can give quality first refusal and consult latency only on a tie. For a learned alternative, follow [the benchmark output into the training request](https://github.com/vllm-project/semantic-router/blob/8494d7fda50eeff07d4a28631399b945b6628f88/src/training/model_selection/ml_model_selection/server.py#L67-L92). What outcome would your examples reward? A fast wrong invoice answer is still wrong.

**Does a second name buy more capacity?** Suppose both recipes name the same underlying resource. [The resource pool](https://github.com/vllm-project/semantic-router/blob/8494d7fda50eeff07d4a28631399b945b6628f88/src/semantic-router/pkg/modelruntime/binding/resource.go#L30-L53) associates admission settings with an identity. Draw two names leading to one gate. Now change the embedding weights behind one name. The question flips. Can we still compare a new vector to the old index? For the backends it handles, [the namespace preparation step](https://github.com/vllm-project/semantic-router/blob/8494d7fda50eeff07d4a28631399b945b6628f88/src/semantic-router/pkg/cache/embedding_identity.go#L53-L88) binds a working copy of the configuration to a representation before the persistent index opens. Two vectors of the same length can refer to different coordinate systems.

**What did the operator actually see?** [The dashboard's SQLite store](https://github.com/vllm-project/semantic-router/blob/8494d7fda50eeff07d4a28631399b945b6628f88/dashboard/backend/configprojection/store.go#L1-L42) keeps a derived view of deployed configuration. [The Kubernetes controller](https://github.com/vllm-project/semantic-router/blob/8494d7fda50eeff07d4a28631399b945b6628f88/deploy/operator/controllers/semanticrouter_controller.go#L61-L96) reconciles a resource. Compare both with a real request through the traffic port. A saved view, an attempted reconciliation and a reply to the customer answer three different questions.

**What if the next model is different?** In [Chapter 5](../chapters/05.md) we could count common token positions. Carry that idea to [the mapper's match calculation](https://github.com/vllm-project/semantic-router/blob/8494d7fda50eeff07d4a28631399b945b6628f88/src/kv_connector/vllm_connector.py#L273-L320), then follow [the load and error paths](https://github.com/vllm-project/semantic-router/blob/8494d7fda50eeff07d4a28631399b945b6628f88/src/kv_connector/vllm_connector.py#L396-L442). Which blocks would you trust if the load failed? Before promising cross-model reuse, check the mapping and compare generated results against a cold run on the destination model. A shared sentence alone proves very little about compatible keys and values.

## I need to see the numbers move

Jay Alammar's [Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) shows what a head contributes. The [original paper](https://arxiv.org/abs/1706.03762) includes an encoder and a decoder. Our small generative model concentrates attention on the decoder side. Follow the causal mask, then [calculate one mixture yourself](heads.md).

Try [Brendan Bycroft's visualization](https://bbycroft.net/llm) for a spatial sense of how much parallel work an array represents. Then strip the picture back to a loop in [Karpathy's C implementation](https://github.com/karpathy/llama2.c/blob/master/run.c). Search for `forward(`, `key_cache` and `softmax`. Watch the position index advance. What earlier values are still available when it reaches the next position?

For a different view of the same computation, [Arun Taneja's GPU walkthrough](https://medium.com/%40ar.taneja/llm-inference-on-a-gpu-explained-from-scratch-b8a478924687) starts from the hardware. Put it beside the [Transformer inference chapter of the scaling book](https://jax-ml.github.io/scaling-book/inference/). Keep separate columns for arithmetic, memory traffic and device-to-device communication. That turns “more tokens” into three different predictions.

## Can I use the same calculation for another model?

Look up a dense model and a mixture-of-experts model in [Sebastian Raschka's architecture gallery](https://sebastianraschka.com/llm-architecture-gallery/). Find the attention block and the feed-forward block in both. Which one changed? Now choose a model that mixes global and limited-context layers. The elegant KV formula in [chapter five](../chapters/05.md) assumed every layer kept the same number of positions. Try summing per-layer costs instead.

If a package advertises faster attention, ask whether it changes the work, reorders it or moves it somewhere else. [The two warnings before a correct answer](kernels.md) separates a causal convolution from a recurrent update. For a backend-level comparison read [vLLM's Triton implementation guide](https://vllm.ai/blog/2026-03-04-vllm-triton-backend-deep-dive). The [versioned paged-attention page](https://docs.vllm.ai/en/v0.35.0/design/paged_attention/) flags an important historical detail about where to look for today's kernels. A paper, a tutorial kernel and the backend executing your request can describe three different revisions.

## I want to follow a running engine

[Inside vLLM](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm) explains the relationship between the engine, scheduler and model runner. Our [line-by-line walk](engine.md) follows one release and one device. At each arrow ask which object owns the next decision, then ask whether the call crosses a process boundary. You should get different answers to those two questions.

[Continuous batching from first principles](https://huggingface.co/blog/continuous_batching) explains why a batch can change between steps. [The follow-up on asynchronicity](https://huggingface.co/blog/continuous_async) asks which CPU work can overlap the device. Go back to [the step at which a request joined](../chapters/04.md). A mixed batch proves co-scheduling. To establish hardware overlap you would need a timeline with host and device events.

Take the [three gaps in a long prompt](../chapters/04.md#measure-the-silence-between-words) into the literature. [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) gives us the iteration as a scheduling boundary. [Sarathi-Serve](https://arxiv.org/abs/2403.02310) asks how much reading to let into an iteration. Follow that question into the 2026 preprints [P-PAS](https://arxiv.org/html/2608.15171v1) and [VelServe](https://arxiv.org/html/2611.18392v1). Try drawing an arrival pattern where a large budget helps the newcomer and hurts the reader already watching an answer. Which paper's measurement would reveal the pause?

For a second implementation, read the [SGLang authors’ introduction](https://www.lmsys.org/blog/2024-01-17-sglang/) before opening [the radix tree implementation](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/mem_cache/radix_cache.py#L406-L450). Sketch an edge holding five IDs. Change the fourth ID and predict where the split goes. [Try the local tree exercise](../lab/inference-learning-workbook/assets/phase-06/radix-lab.html) and then [read the measured result](../chapters/06.md).

## Which branch would you keep?

Start with [the unified tree](https://www.sglang.io/blog/unified-radix-cache). Which components must be ready before a hybrid model can use a match? Then look at [the measured 65 and 66 cases](../chapters/06.md#change-a-question-in-the-past). A lookup changes where the tree divides. What does that mean for [a page lifetime counter](https://github.com/sgl-project/sglang/issues/58150)?

Read [When Fancy Eviction Fails](https://arxiv.org/html/2609.28870v3) alongside [RR-Evict](https://arxiv.org/html/2609.32278v2). One way to compare the preprints is to draw two histories. Can you keep the same total number of slots while changing which reader has to recompute the longest suffix?

For a check beyond latency, [OrderBench](https://arxiv.org/html/2607.18261v1) separates an order that parses from an order that matches what the customer asked for. Compare [the Rome experiment](../chapters/06.md#when-the-next-reader-is-a-program), where our own constraint ruled out the right answer.

## Can I reuse the first half of this page?

Draw two boxes on [Chip Huyen's platform diagram](https://huyenchip.com/2024/07/25/genai-platform.html) in the section on caching. In one, the application can hand back a completed reply. In the other, the model service can skip reading some of the prompt. Send [the corrected invoice](../chapters/02.md#correct-the-ledger-while-the-cache-is-warm) through each. Which box could return yesterday's total without a new prediction?

Now look at the three parts of a prompt in [Simon Willison's description of his caching experiment](https://simonwillison.net/2025/Oct/16/prompt-caching/). Keep the instructions and document fixed. Change just the question at the end, then change just the first instruction. Predict which edit leaves more work to reuse. You can check the principle with [the edit rows in our lab](../chapters/05.md#move-one-edit-by-one-place) without sending a prompt or entering a key.

After [the one-position edit](../chapters/05.md#move-one-edit-by-one-place), follow [the hash builder](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_utils.py#L747-L777) into [the block lookup](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/single_type_kv_cache_manager.py#L904-L957). How much of a 96-position prompt can the second caller skip? Read [the limit for the last position](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_manager.py#L340-L356) before making your prediction.

[Strata, Figure 2](https://www.usenix.org/system/files/osdi26-xie-zhiqiang.pdf#page=4) measures what a larger page costs in reuse. Follow [the vLLM offloading connector](https://vllm.ai/blog/2026-01-08-kv-offloading-connector) to see what it costs to move many small pages. Compare those systems with [the two-process file experiment](../chapters/05.md#can-the-work-outlive-the-process). Which costs did our timer leave out?

Two preprints change the question again. [Penelope](https://arxiv.org/html/2611.00391v1) asks which piece would be cheapest to reconstruct. [CoRE](https://arxiv.org/html/2612.16206v1) asks which surviving pieces are still reachable. Try drawing a three-block sequence with a hole in the middle before reading either paper.

## My decoder is getting faster. What stayed the same?

Before comparing generation speeds, read [assisted generation](https://huggingface.co/blog/assisted-generation). Write two sentences that share an opening but differ immediately after a comma. Now look at the [actual speculative replay](../lab/inference-learning-workbook/assets/phase-07/replay.html). Which draft tokens were scored against a history that ended up being rejected?

When the two models use different tokenizers, [universal assisted generation](https://huggingface.co/blog/universal_assisted_generation) adds another conversion step. Keep proposed tokens, accepted tokens and target forward calls in separate columns. This makes it much easier to spot a fast proposal that still costs more than the saved work.

Take the [two timed prompts](../chapters/07.md#put-the-clock-where-the-reader-is-waiting) and imagine the service batches them together. Would you draft the same number of words on each? Compare [CurveK, Figure 2](https://arxiv.org/html/2612.05252v1) with [SGLang's account of DSpark](https://www.lmsys.org/blog/2026-07-06-dspark-sglang/). Mark the point where each method has to make a decision, and the evidence it has by then.

If the verifier has to reject a guess, [the original sampling argument](https://proceedings.mlr.press/v202/leviathan23a.html) tells us what a replacement should look like. Try [the ten tickets](../chapters/07.md#what-if-the-reader-wants-variety) first. What would happen if we drew a new token straight from the target on every rejection?

## Should we buy another replica?

Start with [the Gateway API Inference Extension introduction](https://kubernetes.io/blog/2025/06/05/introducing-gateway-api-inference-extension/) and follow the [InferencePool specification](https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/main/site-src/api-types/inferencepool.md). Draw two identical servers and give only one a warm prefix. Can a routing decision know that the prefix survived since the last request? Compare your answer with the [live endpoint picker observation](../lab/inference-results/phase08/live-prefix.json).

For a larger deployment, read [DeepSeek's inference system account](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md). Look carefully at which prefill tokens were counted in throughput. Then [follow a prompt between workers](disaggregation.md) and estimate the transfer size before estimating the time.

Try specifying the traffic with [inference-perf's conversation replay](https://github.com/kubernetes-sigs/inference-perf/blob/main/docs/conversation_replay.md). For a cluster-level benchmark see the [llm-d tooling](https://github.com/llm-d/llm-d-benchmark). Before interpreting a winner, set an explicit deadline for an individual answer and see [how three winners can emerge from the same dataset](benchmarks.md).

Look at Table II of the [ServiceDebt preprint](https://arxiv.org/html/2612.15521v2). Both rows have the same 8,208 cached tokens. The new arrival waits much longer in one row. Compare this with [the third server in our experiment](../chapters/08.md#the-replica-that-changes-the-winner). In one case the work on a server changed. In the other, the way we scored two unchanged servers changed.

## I found a difference. Does it deserve a pull request?

Reproduce it with a tiny input on the release you actually deployed. Check a recent source revision with the same input. In [the protocol example](../lab/inference-learning-workbook/assets/phase-09/codec.md), an old release rejected a particular response and later code accepted it. One more test preserved the rejection of a malformed response. Those two observations saved us from proposing a duplicate fix.

When the answer could have come from either engine, try [joining the two logs](../chapters/09.md#eight-tokens-on-the-wrong-server). What would you add to detect a delay inside an engine? Compare your list with [StriaTrace](https://www.usenix.org/conference/osdi26/presentation/wu-haonan). To decide which experiments to keep after a fix, [Gretz and colleagues](https://arxiv.org/abs/2611.25905) compare which parts of the code run for different kinds of traffic.

For a useful first contribution, pick a claim here and try to disprove it with a smaller example. Include the input, what you expected, what happened and the first component that behaved differently. The [contribution guide](https://github.com/sharanharsoor/inside-inference/blob/main/CONTRIBUTING.md) explains where to put that evidence.
