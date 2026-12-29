# A visual index of one request

A drawing can answer one question beautifully and mislead you about the next one. Here are the drawings in the order the questions arose, with the original experiments and editable sources beside them.

## Is there a service behind that port?

![The chapters begin with a machine inventory, an operating request and the policy that selects a destination.](../lab/inference-learning-workbook/assets/story/learning-story.svg)

Begin with a URL. What could you prove if all you could do was list containers? What additional claim becomes possible after a POST that actually returns generated text?

![From package installation to a successful generation, each observation establishes something different.](../lab/inference-learning-workbook/assets/story/evidence-ladder.svg)

The [editable story drawings](../lab/inference-learning-workbook/assets/story/README.md) include SVG exports, PNG copies, Mermaid and the drawing code. [The first chapter](../chapters/00.md) uses one example to separate these levels of evidence.

## Where did the message go?

![The management, generation and retention questions take different paths.](../lab/inference-learning-workbook/assets/story/three-question-paths.svg)

Read these paths one at a time. On the generation path, mark who connects to the model. On the retrieval path, find the last service that needs to be called.

![Application traffic enters Envoy. Management calls reach the router separately. The router has a connection to storage.](../lab/inference-learning-workbook/assets/images/architecture-with-storage.svg)

The storage connection was established at startup. To prove which calls actually used it, [inspect the retention tests](../lab/inference-learning-workbook/assets/phase-01/receipts.md). Use [the sequence diagram](../lab/inference-learning-workbook/assets/images/request-sequence.svg) to follow the returning message. The [source descriptions](../lab/inference-learning-workbook/assets/images/architecture-with-storage.mmd) and [Python drawing code](../lab/inference-learning-workbook/assets/images/build_diagrams.py) are included.

## Did the new setting go live?

The [first sketch](../lab/inference-learning-workbook/assets/images/configuration-lifecycle.svg) and [more detailed plan](../lab/inference-learning-workbook/assets/images/configuration-lifecycle-detailed.svg) freeze the moment before a proposed change was activated. Notice the dashed line. A valid plan can coexist with the previous listener. This later view records the changed management port.

![The observed management listener moved to 9080. The client continued using 8899 for chat.](../lab/inference-learning-workbook/assets/story/current-port-map.svg)

The [next run](../lab/inference-learning-workbook/assets/phase-01/staging.md) follows a change through staging and restart. To make a new drawing, copy the [observed port map source](../lab/inference-learning-workbook/assets/story/current-port-map.mmd) and update the destinations that your own test proved.

## What did the engine do?

Follow the [learned domain rule](../chapters/02.md) into [one forward pass](../chapters/03.md). The former decides where the prompt goes. The latter scores the next token.

![At the end of call 12 the cache covers 49 positions and the text contains 50. A further call moves the boundary by one.](../art/token-pending.svg)

Follow [the missing position](../chapters/03.md#find-the-missing-position), [three queries sharing one KV head](../art/token-heads.svg) and [the invoice experiment](../art/token-fork.svg). The [drawing program](../tools/token_figures.py) generates all eight illustrations, including the first-token probabilities and the timing chart, from the chapter's geometry and recorded runs.

![A CPU timing experiment separates prefill from the time to generate subsequent tokens.](../lab/inference-learning-workbook/assets/phase-03/timing-results/timing-overview.svg)

[Inspect individual steps](../lab/inference-learning-workbook/assets/phase-03/timing-results/decode-step-timings.svg) or [regenerate the chart](../lab/inference-learning-workbook/assets/phase-03/timing-results/plot_decode_steps.py). The [nine-head example](heads.md) explains why a step with one fresh input still reads many earlier positions.

## What happens when someone else arrives?

[Chapter 4](../chapters/04.md) starts with [a late arrival](../art/engine-join.svg). Follow the [two ways into vLLM](../art/engine-processes.svg), [find step five](../art/engine-steps.svg) and [separate the two attention histories](../art/engine-pack.svg). Now [change the slot limit](../art/engine-slots.svg) and [compare two stopwatches](../art/engine-clocks.svg).

[Divide a long prompt](../art/engine-chunks.svg), [measure the pauses](../art/engine-gaps.svg) and [close the connection](../art/engine-cancel.svg). The [repeated question](../art/engine-prefix.svg) leads into Chapter 5. The [drawing program](../tools/engine_figures.py) regenerates the ten illustrations.

## What stays in memory when the reader leaves?

[Chapter 5](../chapters/05.md) opens with [a block going idle](../art/kv-idle.svg). Look inside [one position](../art/kv-position.svg), [fill a fifth block](../art/kv-fifth.svg) and [follow the block table](../art/kv-pages.svg). The [original block sketch](../art/sketches/kv-pages.mmd) uses the same three addresses.

[Change one word](../art/kv-chain.svg), [move the edit](../art/kv-edit.svg) and [save the last position for the prediction](../art/kv-last.svg). Then give [the same inventory](../art/kv-inventory.svg) to two people. Compare [the server clock](../art/prefix.svg) with [the wait at the client](../art/kv-wait.svg). The two plots use different runs. The [bird question](../art/kv-birds.svg) shows why the direction of a timing change can fool us.

What happens if we [fill the pool](../art/kv-room.svg) while both readers are still there? Follow [the pause](../art/kv-interruption.svg), [move a prefix across processes](../art/kv-handoff.svg) and [time the restore](../art/kv-cost.svg). The [figure source](../tools/kv_figures.py) reads the original measurements and the repeat runs.

## Try a change yourself

Five small diagrams let you change a single assumption. Each opens on its own page. The measurements are saved, so the diagrams need no running model.

| Open the figure | What to try | Kind of evidence |
|---|---|---|
| [One engine or several](../lab/inference-learning-workbook/assets/visuals/vllm-request-path.html) | Compare full replicas with splitting one model | Observed local path and alternative designs |
| [Two streams on one clock](../lab/inference-learning-workbook/assets/visuals/prefill-512-client-timing.html) | Find the three long gaps after B arrives | Recorded client timings |
| [Fill five blocks](../lab/inference-learning-workbook/assets/visuals/qwen-kv-blocks.html) | Move from 64 to 65 occupied positions | Calculated geometry |
| [Eight cache slots](../lab/inference-learning-workbook/assets/visuals/prefix-reuse-order.html) | Trace which block becomes the oldest | Teaching simulation |
| [Time to first token](../lab/inference-learning-workbook/assets/visuals/prefix-timing.html) | Compare an exact prefix with an early change | Measured medians |

The [figure gallery](../lab/inference-learning-workbook/assets/visuals/index.html) includes the original editable fragments. For the lab with four-token blocks, [the five-case trace](../lab/inference-results/phase05/toy-prefix-blocks.jsonl) is a separate exercise. Keep each toy's block size with its drawing.

![The individual trials make it possible to spot a timing change without a cache hit.](../art/individual-trials.svg)

[Chapter five](../chapters/05.md) explains that comparison. The [plotting script](../tools/trials.py) reads both JSON files. Follow with [the radix tree](../lab/inference-learning-workbook/assets/phase-06/radix-lab.html) and [the speculative verifier](../lab/inference-learning-workbook/assets/phase-07/replay.html). The first remembers earlier computation. The second checks a guess about the future.

## Can a single position change the next eviction?

![The first two releases total 32 in one run and 31 in the next. Being one position short brings another 65 into play.](../art/sg-cliff.svg)

Start with [the five-slot split](../art/sg-split.svg) and the [original tree sketch](../art/sketches/sg-radix.mmd). In [Chapter 6](../chapters/06.md#change-a-question-in-the-past), draw the rightmost segment first. Stop as soon as 32 positions have been released. Then [check both investigators](../art/sg-fork.svg) and see why each of two identical totals can hide different events. The [drawing program](../tools/sglang_figures.py) reads the [paired runs](../examples/sglang/cuts.json) and the original lab data. [The causal mask](../art/sg-mask.svg) and [the 144 replies](../art/sg-deadlines.svg) follow the reader's wait all the way to an answer.

## Which server answered?

![Changing only the assignment of ten requests changes how many times a replica can reuse work.](../lab/inference-learning-workbook/assets/phase-08/routes.svg)

A picker may be right about where the request went and wrong about what survived there.

![The destination is still familiar after eviction, even when the work has to be repeated.](../lab/inference-learning-workbook/assets/phase-08/prefix.svg)

![Scaling, readiness and a client reply appear on different clocks.](../lab/inference-learning-workbook/assets/phase-08/scaling.svg)

Trace the [routing results](../chapters/08.md) before using the [two-engine test](../lab/inference-learning-workbook/assets/phase-09/real-pool.md) to see where an identical answer actually came from. Every rendered flowchart in the chapters has a **Diagram source** disclosure underneath. You can open the SVG on its own to read the labels at full size.
