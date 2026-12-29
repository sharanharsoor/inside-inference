# Follow a chat call through vLLM

A Python program asked for a two-sentence explanation of a queue. The model loader reported 0.08 seconds. The application waited more than a minute before it could ask the question. What occupied the other seventy-one seconds?

## Start with two stopwatches

Our [offline program](../lab/inference-learning-workbook/assets/engine-labs/offline_chat.py) creates an `LLM` object and later calls `chat` on it. Construction took 71.2188 seconds. The chat call took 0.2848 seconds. A tiny checkpoint can make application startup look surprisingly expensive because the weight loader times only its own part of the operation.

Read [the separate server startup](../lab/inference-learning-workbook/assets/phase-04/first-startup.txt) from the top. Mark when the process selects a device, establishes its rank, loads the model, sizes the cache, warms up the kernels and finally begins serving. Those events sit inside a much larger window than the reported model load. In both tests there was a conspicuous pause after a hostname warning. An adjacent warning is a lead. Establishing causation would require a controlled change and a new timing trace.

For an application evaluating a thousand questions in a batch, the design consequence is immediate. Construct the engine once. Give it a collection of requests. Preserve the startup measurement separately. Then ask how much work the running engine can accept.

## Two front doors

An application written in Go can submit JSON to a vLLM server. It needs an HTTP client, a reachable address, the right model name and compatible request fields. It can leave tokenization and the engine's Python object model to the server. In our local test the API server listened at `127.0.0.1:8010`. A different machine would resolve that address to itself.

The Python program can instead invoke the offline API directly. Both entry points use vLLM. There is one important twist. **Offline describes the application interface. It says very little about the number of processes.**

```mermaid
flowchart TD
  A["Online client · any language"] -->|HTTP| B["API process · FastAPI and AsyncLLM"]
  C["Offline Python program"] -->|method call| D["LLM and LLMEngine"]
  B --> E["Async engine client"]
  D --> F["SyncMPClient in the lab"]
  E -->|local IPC| G["EngineCore in each launch"]
  F -->|local IPC| G
  G --> H["Scheduler and KV manager"]
  H --> I["Executor, Metal worker, model runner"]
  I --> J["MLX and native operations"]
```

Read the two branches as alternative launches. We stopped the server before the offline run. The picture shares the bottom half to show the common mechanism. The two programs did not join the same live engine.

## Choose the client before following the message

Open [LLMEngine in version 0.35.0](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/llm_engine.py#L110-L132). Its `engine_core` field can hold a client representing a core in a separate process. Follow the [client factory](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core_client.py#L112-L151).

| Multiprocessing | Async frontend | Branch at that factory |
|---|---|---|
| Off | Off | In-process call |
| On | Off | Synchronous multiprocessing client |
| On | On | Async multiprocessing client factory |
| Off | On | Unsupported combination at this revision |

The offline lab used the second row. **Synchronous** means the caller has a blocking way to wait for the result. It can still have a background thread receiving messages while the other process computes.

In the online run, an [inspection of file descriptors](../lab/inference-learning-workbook/assets/phase-04/first-chat-and-ipc.md) showed the public-facing listener in one process and two pairs of local sockets between the two processes. The socket numbers differed on each side. That is natural because a descriptor is an index in one process's own table. [ZeroMQ’s IPC transport](https://libzmq.readthedocs.io/en/latest/zmq_ipc.html) supplies a message interface over local operating-system sockets. There is no separate message broker to provision here. The listing establishes connected endpoints. The source tells us what the endpoints are for.

## A source walk with one question in hand

Open these links side by side with the [full source tracing exercise](../lab/inference-learning-workbook/phase-04-vllm-engine.md#46-trace-the-exact-runtime-python-package). Use a single ordinary completion. Multiple candidates, multimodal inputs and distributed execution add branches.

1. **Who converts the conversation?** [`LLM.chat`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/llm.py#L712-L741) checks the runner and supplies default sampling parameters if needed. The inherited [offline helper](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/common/offline.py#L365-L410) handles the collection of conversations. Follow the [render call](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/common/offline.py#L208-L232) to see where the input acquires the model's chat format.
2. **Where does control leave the frontend?** [Adding a request](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/llm_engine.py#L300-L333) leads to [the message sender](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core_client.py#L1082-L1110). It packages a request with an operation such as `ADD`. The receiver needs token IDs and generation settings. It has no use for HTTP headers from a web server that never ran.
3. **Who decides when it runs?** The core [drains its input queue](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core.py#L1886-L1938). [Admission into the scheduler](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L3203-L3239) makes the request a candidate for a future step. Just being in the queue consumes no forward pass.
4. **Which work is already available?** The [KV manager](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_manager.py#L315-L361) checks for a usable prefix. Even a fully repeated input normally needs scores at the last position. Notice the limit on a usable hit, and the discussion of losing a block to alignment. The scheduler then asks for [space for the new positions](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_manager.py#L428-L484).
5. **Who does the arithmetic?** The [step function](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/core.py#L710-L756) passes a scheduling result to an executor. In this setup, the [Metal worker](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/vllm_metal/v1/worker.py#L346-L360) calls [the model runner](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/vllm_metal/v1/model_runner.py#L3141-L3190). The worker and runner are separate pieces of code. This particular method call needs no socket.
6. **Who decides to stop?** A scheduling step comes back through [`update_from_output`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L2397-L2460). On the frontend, [`LLMEngine.step`](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/engine/llm_engine.py#L337-L378) gets output, processes it and can request cancellation. Trace the [offline loop](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/entrypoints/common/offline.py#L603-L628) until nothing remains unfinished.

One chat call can keep that loop busy for many iterations. In the recorded offline call it produced 57 tokens from a 37-token prompt. A batch can also return work for several conversations at once. You cannot derive the count of IPC messages from the number of generated tokens.

## Is the scheduler just a long set of rules?

```mermaid
flowchart LR
    I[Input IDs] --> W[Waiting requests]
    W --> S[Scheduler]
    S --> P[Positions and cache slots]
    P --> M[Model worker]
    M --> U[Update each request]
    U --> S
    U --> O[Stream results]
```

Trace the loop twice for [the late arrival in Chapter 4](../chapters/04.md#the-line-i-nearly-missed). At step 5 the work order includes one position for A and twenty for B. At step 6 it includes one for each. Those two work orders come from the same scheduler, running the same code. What changed was where the two readers had got to.

In the [scheduling code](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/scheduler.py#L735-L826), find the available token budget and follow one subtraction. A decision depends on changing state. How many positions does this request still need? How much capacity is left for this iteration? Are the required blocks available? A configuration sets the limits. Every iteration has to apply them to the requests that actually exist.

There is no need for a second language model to vote on which prompt gets the next 512 positions. The difficult work is keeping the bookkeeping cheap and correct as arrivals, interruptions, cache hits and completions alter the answer. That is why [one mixed step in a trace](../chapters/04.md) teaches more about continuous batching than an attractive average throughput number.

## What changes when the second machine arrives?

A second machine could give the service another copy of the model. Or it could hold the half that no longer fits on the first. A request takes quite different trips in those two designs.

Consider two independent replicas. A client opens one HTTP stream. A gateway selects a serving endpoint. The API process there prepares the request and passes it to its engine. The scheduler assigns work to the worker. Output travels back through that endpoint to the waiting client. The second replica can serve someone else. If the client sends a follow-up to the other replica, that process may have no local KV for the original prefix. [The replica experiment](../chapters/08.md) measures this effect.

Now suppose the operator uses both devices to hold **one** replica. In this example we split the layers into two successive pipeline stages.

```mermaid
flowchart TD
  C["Client"] -->|HTTP| S["One serving endpoint"]
  S --> E["Engine schedules a step"]
  E --> P["Stage 1 · earlier layers and their KV"]
  P -->|hidden activations| Q["Stage 2 · later layers and their KV"]
  Q --> R["Produce the next token"]
  R -->|stream output| S
  R -->|continue the same request| E
```

**Pipeline parallelism** sends the hidden activations across the stage boundary. Each stage can keep the KV for its own layers. **Tensor parallelism** partitions operations inside a layer. For one example, split a matrix product into partial contributions and sum them across devices. [The local split experiment](../chapters/07.md) shows what the sum must recover. Actual interconnect costs need a multi-device run.

The diagram shows dependencies, with worker placement and sampling simplified. A pipeline stage can work on another microbatch while a later stage processes the previous one. One sequence still needs its next token before it can advance through the ordinary autoregressive loop. Compare the [vLLM deployment guide](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/) with [prefill and decode disaggregation](disaggregation.md). They split work at different boundaries.

A practical debugging question follows. If one link slows down, will the symptom be a longer wait to reach a free replica, a pause between groups of layers, repeated stalls inside a layer or a delay handing off the prompt state? Draw the boundary and decide which two timestamps would bracket it before collecting a trace.

## The missing kernel that did not stop the server

On this Mac the [installed distributions](../lab/inference-learning-workbook/assets/phase-04/installed-runtime.json) included a core wheel marked `+cpu`, the Metal plugin and MLX. [Apple develops MLX](https://developer.apple.com/videos/play/wwdc2025/298/). The [vLLM Metal project](https://github.com/vllm-project/vllm-metal) integrates this hardware path. The core scheduler can manage the logical blocks while the platform supplies [cache specifications](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/vllm_metal/v1/cache_policy.py#L488-L527) and a physical layout.

Read three observations separately.

- A [dependency check](../lab/inference-learning-workbook/assets/phase-04/dependency-check.txt) saw a Darwin constraint of Torch 2.14.0 alongside a nightly build selected by the plugin. That finding belongs to the recorded package set.
- A [device check](../lab/inference-learning-workbook/assets/phase-04/metal-device-check.json) selected Metal and completed a tiny matrix product. That exercise did not load the model.
- The later launch logged a missing Triton implementation, loaded native Metal kernels, warmed up and returned an actual response. The particular tested request succeeded. Other operations might use different kernels.

It is tempting to read a stack of Python frames as an instruction to rewrite everything in another language. Measure first. Python orchestration can dispatch whole operations into native code. It also has real costs if the frontend, message handling or scheduling can't feed a fast accelerator. A device timeline showing idle periods and a CPU profile showing where those periods originate would make a stronger case for a rewrite than the filename extension.

For the next question, put the frontend and engine on different hosts, or keep a whole copy of the engine on each machine. [One URL, many machines](../lab/inference-learning-workbook/assets/phase-04/distributed-request.md) draws both deployments and explains why the distinction matters.
