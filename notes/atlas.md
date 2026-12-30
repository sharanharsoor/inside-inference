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

## What survives the verifier?

[Chapter 7](../chapters/07.md#why-one-comma-erases-three-guesses) starts at the edge of the page. [Write four guesses in pencil](../art/draft-pencil.svg) and [cover the future](../art/draft-mask.svg). Now try the hash table instead. Stop after the word “table”. Where do the keys for “handles” go when the model chooses a comma?

![Two caches with the same number of positions predict different words after the same next input.](../art/draft-stale.svg)

Follow [the rejected branch](../art/draft-fork.svg), [the crop](../art/draft-crop.svg) and [the wrong answer at the right length](../chapters/07.md#can-a-cache-be-the-right-length-and-still-be-wrong). The [original sketch](../art/sketches/draft-repair.mmd) fits on a sheet of paper. Compare [the call counts](../art/draft-calls.svg) with [the clock](../art/draft-times.svg) before [changing the number of guesses](../art/draft-depth.svg).

If you're after the arithmetic, start with [sampling from ten tickets](../art/draft-sampling.svg). Then [pack the weights](../art/draft-group.svg), [check the first prediction](../art/draft-winner.svg) and [shrink a key](../art/draft-store.svg). [Attention in tiles](../art/draft-tile.svg), [a projection split three ways](../art/draft-sum.svg) and [a transfer budget](../art/draft-move.svg) share a [drawing program](../tools/draft_figures.py).

## Which server answered?

Give the [two tutors](../art/dist-tutors.svg) ten students. [Keep score by hand](../art/dist-ledger.svg) and [switch books halfway](../art/dist-partial.svg). Then compare [the picker's map](../art/dist-path.svg) with [the original sketch](../art/sketches/dist-picker.mmd). Which calls can slip past the picker?

![On call four the score suggests the book is there. The server counts no hits.](../art/dist-memory.svg)

Read [the records for one student](../chapters/08.md#when-the-score-stays-high-and-the-hits-disappear) beside [the three records that identify B](../art/dist-join.svg). Now [withdraw B](../art/dist-membership.svg), [give A a queue](../art/dist-queue.svg) or [add a third server](../art/dist-third.svg). Why would the [third server change the winner](../chapters/08.md#the-replica-that-changes-the-winner) even when nobody chooses it?

Follow [the selector](../art/dist-selector.svg) and [the traffic after scaling](../art/dist-traffic.svg). Put a ruler through [the first reply from B](../art/dist-cut.svg). Decide which students to count before comparing waits. [Break the measurement path](../art/dist-scale.svg) and [find the missing part of the curve](../art/dist-silence.svg). The [drawing program](../tools/distributed_figures.py) reads the experiment files.

## Did the answer get back?

Start with [three checks](../art/end-answers.svg), [three names for one model](../art/end-names.svg) and [a reply on its way back](../art/end-return.svg). Try to predict which of [three representations](../art/end-field.svg) a reader will accept. Check that prediction against [the sequence of nine calls](../art/end-switch.svg).

![Two proxies ask different questions. Only the lower proxy can tell us which engine it contacted.](../art/end-pool.svg)

Trace [one small reply](../chapters/09.md#who-answered-blue) through [the original sketch](../art/sketches/end-pool.mmd). Which engine was busier [while we waited](../art/end-window.svg)? Which one finished a request? [Match the IDs](../art/end-join.svg) and [repeat with a fresh start](../art/end-repeat.svg).

Work back from [three failures](../art/end-fault.svg) to [two checkouts](../art/end-fixtures.svg). Read [the field that came back](../chapters/09.md#the-field-that-came-back) alongside [the two letters](../art/end-envelope.svg). The [last picture](../art/end-close.svg) asks the same question as [the first page](../chapters/00.md). The [drawing program](../tools/capstone_figures.py) and the [original two-engine experiment](../lab/inference-learning-workbook/assets/phase-09/real-pool.md) let you check how we got there.

## Which drawing belongs beside the experiment?

Use the first column to find the explanation. Use the second when you want the diagram on its own. The last column opens the drawing program. The programs share the small drawing helpers in [the opening chapter](../tools/opening_figures.py).

| Question | Open a drawing | Drawing program |
| --- | --- | --- |
| [How many Pods do I need?](../chapters/00.md#so-how-many-pods-would-we-need) | [Separate services or shared Pod](../art/first-pods.svg) | [Opening](../tools/opening_figures.py) |
| [Which port changed?](../chapters/01.md#the-next-assertion-failed) | [From plan to restart](../art/order-staging.svg) | [Opening](../tools/opening_figures.py) |
| [Who sent the invoice?](../chapters/02.md#who-actually-sent-the-invoice-to-a) | [Four exchanges](../art/billing-stream.svg) | [Routing](../tools/routing_figures.py) |
| [Which edits fooled the cache?](../chapters/02.md#was-the-word-not-enough) | [Three stamps](../art/billing-stamps.svg) | [Routing](../tools/routing_figures.py) |
| [Do later tokens arrive faster?](../chapters/03.md#does-the-thirtieth-token-come-any-faster) | [Two windows of five](../art/token-edges.svg) | [Tokens](../tools/token_figures.py) |
| [What did the median hide?](../chapters/04.md#the-student-the-median-missed) | [Eight waits](../art/engine-waits.svg) | [Engine](../tools/engine_figures.py) |
| [Where should a reviewer save the prefix?](../chapters/05.md#what-changed-between-two-code-reviews) | [Move the breakpoint](../art/kv-breakpoint.svg) | [KV memory](../tools/kv_figures.py) |
| [Can a block be present and unusable?](../chapters/05.md) | [Two stranded blocks](../art/kv-shelf.svg) | [KV memory](../tools/kv_figures.py) |
| [Is batching the same as overlap?](../chapters/06.md#can-two-readers-share-a-step-with-overlap-turned-off) | [Two timelines](../art/sg-batching.svg) | [SGLang](../tools/sglang_figures.py) |
| [Who gets the question?](../chapters/07.md#who-gets-a-token-and-who-gets-the-question) | [Tokens and experts](../art/draft-experts.svg) | [Execution](../tools/draft_figures.py) |
| [Where did the wait go?](benchmarks.md#did-the-queue-get-shorter-or-move) | [Two queues on one clock](../art/dist-admission.svg) | [Distribution](../tools/distributed_figures.py) |
| [Did discovery reach the picker?](../chapters/08.md#did-the-picker-see-the-new-pod) | [Two separate runs](../art/dist-proof.svg) | [Distribution](../tools/distributed_figures.py) |
| [Where did five tokens go?](../chapters/09.md#who-counted-the-last-five-tokens) | [Two readers](../art/end-event.svg) and [two totals](../art/end-totals.svg) | [Return path](../tools/capstone_figures.py) |

## The original sketches

I still use the small sketches to quiz myself. Cover the arrow leaving the router. Where should it point? In the first sketch the host ports include an offset. Keep the port numbers with that run.

| Follow the arrows | Editable Mermaid |
| --- | --- |
| [Who calls 9199, 8380 and 50051?](../docs/figures/773cad4bd5f4e4.svg) | [two-networks](../art/sketches/two-networks.mmd) |
| [Read a saved turn or ask a new question](../docs/figures/44f579fbb2bfa8.svg) | [retrieve-and-continue](../art/sketches/retrieve-and-continue.mmd) |
| [Subject labels and two tutors](../docs/figures/c8f23c56a58493.svg) | [two-tutors](../art/sketches/two-tutors.mmd) |
| [Ordered positions in scattered blocks](../docs/figures/82ac1aa74d82fb.svg) | [kv-pages](../art/sketches/kv-pages.mmd) |
| [One common path and two branches](../docs/figures/69e2d53fcc2ef9.svg) | [sg-radix](../art/sketches/sg-radix.mmd) |
| [Keep a position and release the guesses](../docs/figures/7af1d46500f962.svg) | [draft-repair](../art/sketches/draft-repair.mmd) |
| [Ask the picker and forward to B](../docs/figures/b83945d1e69fa9.svg) | [dist-picker](../art/sketches/dist-picker.mmd) |
| [Which model, which replica, which request?](../docs/figures/2304acf3e19340.svg) | [end-pool](../art/sketches/end-pool.mmd) |

The four original full-page drawings also have print copies. The [drawing program](../lab/inference-learning-workbook/assets/images/build_diagrams.py) and [story builder](../lab/inference-learning-workbook/assets/story/build_story_figures.py) are available alongside the files.

| Drawing | Print | Source |
| --- | --- | --- |
| [Follow a request](../lab/inference-learning-workbook/assets/images/request-sequence.svg) | [PNG](../lab/inference-learning-workbook/assets/images/request-sequence.png) | [Mermaid](../lab/inference-learning-workbook/assets/images/request-sequence.mmd) |
| [Find Redis](../lab/inference-learning-workbook/assets/images/architecture-with-storage.svg) | [PNG](../lab/inference-learning-workbook/assets/images/architecture-with-storage.png) | [Mermaid](../lab/inference-learning-workbook/assets/images/architecture-with-storage.mmd) |
| [Change a port](../lab/inference-learning-workbook/assets/images/configuration-lifecycle.svg) | [PNG](../lab/inference-learning-workbook/assets/images/configuration-lifecycle.png) | [Mermaid](../lab/inference-learning-workbook/assets/images/configuration-lifecycle.mmd) |
| [Follow the restart](../lab/inference-learning-workbook/assets/images/configuration-lifecycle-detailed.svg) | [PNG](../lab/inference-learning-workbook/assets/images/configuration-lifecycle-detailed.png) | [Mermaid](../lab/inference-learning-workbook/assets/images/configuration-lifecycle-detailed.mmd) |

For the overview drawings, edit [the learning path](../lab/inference-learning-workbook/assets/story/learning-story.mmd), [the evidence ladder](../lab/inference-learning-workbook/assets/story/evidence-ladder.mmd), [the three paths](../lab/inference-learning-workbook/assets/story/three-question-paths.mmd) or [the learned domain route](../lab/inference-learning-workbook/assets/phase-02/learned-domain-routing.mmd).
