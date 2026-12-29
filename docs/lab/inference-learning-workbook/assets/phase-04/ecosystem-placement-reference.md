# Optional ecosystem-placement reference

The main lab introduces vLLM on its own. Here we place it next to the other services in a deployment.

## 4.1a: What vLLM does in our application

The inventory showed an arm64 MacBook Pro,
Apple M4 Pro, macOS 26.7.1, 48 GB RAM and 318 GiB free at the reported check.
The two repository checkouts were at core vLLM
57fde4f96e41f5f6139b168a713f55d8b842bb1a and Metal plugin
a83db87d6868f71cd8db1282f0856088c62f3781. These establish source snapshots,
not an installed runtime or working engine generation.

### Connect the layers before installing anything

Our application accepts a question and needs an answer. A trained model supplies
the learned parameters. An inference runtime executes those parameters to make
next-token predictions. vLLM is an inference and serving engine that supplies
that execution system, including request handling, scheduling, KV management
and output generation. It is one runtime option; Phase 3 already demonstrated
real inference directly through Transformers.

In the Envoy-based Semantic Router deployment studied earlier, the conceptual
path is shown below. This is a responsibility map, not today's running-container
inventory or a requirement for every Semantic Router deployment.

```mermaid
flowchart TD
    A[Application] <-->|request and response| E[Envoy proxy]
    E -. routing request .-> S[Semantic Router]
    S -. model and endpoint choice .-> E
    E <-->|generation request and tokens| V[vLLM API]
    subgraph Backend[Model-serving endpoint]
        V <--> Q[Engine scheduling and KV management]
        Q <--> M[Model workers: loaded weights and hardware execution]
    end
```

Semantic Router chooses which answering destination fits the routing policy.
Envoy forwards the actual generation request to that destination. Inside a
vLLM destination, the engine runs the selected model and returns generated
output. The model's weights live in its managed worker processes; the diagram
is not adding another mandatory model HTTP service behind the engine.
A deployment may have multiple worker processes or devices.

The application can also call vLLM directly when it does not need semantic
routing. Semantic Router is an optional layer above the inference endpoint.
An answering destination can be another compatible runtime or a hosted model
API. In Phase 1 we used Gemini's hosted API, so the provider operated the serving
system. We did not host Gemini weights in a local vLLM instance. In Phase 3 our
own Transformers scripts performed the model calls. Phase 4 studies the engine
that can take responsibility for those operations in a serving application.

### Why add an inference engine after our working Python loop?

Our loop made the computation visible for one request. A service must manage
requests that arrive at different times, have different lengths, and finish at
different times. Some wait, some need prompt processing, and some need another
decode token. Loaded weights can serve those requests while the system tracks
their logical state and memory budgets. An engine saves us from implementing
all that request orchestration around a basic model call ourselves.

vLLM provides several relevant mechanisms:

- A serving API and output handling, including streaming.
- Iteration scheduling and continuous batching: selecting work from eligible
  requests as requests arrive and finish, within configured token/memory limits.
- KV memory allocation and block management, with caching features depending
  on the selected backend and configuration.
- Model workers, model loading, hardware-specific execution and optimized kernels.
- Token selection and stopping behaviour integrated with request output.

The scheduler's decision is different from Semantic Router's decision. Semantic
Router chooses an answering backend/model according to policy. The engine
scheduler chooses which admitted requests' token work and KV allocations to
execute next inside that serving system. Multiple engines can be destinations
behind one router. Continuous batching concerns concurrent request execution;
it does not require another learned semantic classifier.

These responsibilities are supported by the [vLLM overview](https://docs.vllm.ai/en/latest/)
and the pinned source checked below. vLLM also has an offline Python interface;
its HTTP server is one way to expose the engine, not the only way to use it.
Model weights supply learned behaviour; the serving engine supplies execution
and resource management. Switching engines alone does not train new knowledge
into a model or establish an accuracy improvement.

### Why did we clone vllm-metal too?

The core project supplies the serving system and scheduling abstractions. For
our Mac lane, the community Metal plugin supplies an Apple execution path,
using MLX as its primary compute backend. Its worker/runner load and execute
the configured model while core engine components still handle serving and
request scheduling. Here hardware backend means execution software such as
MLX/Metal; a Semantic Router backend means the answering endpoint. Keep those
two uses of the word backend clear. [Metal architecture](https://github.com/vllm-project/vllm-metal#architecture).

We will first run one engine directly and trace one request, then add competing
requests to observe scheduling and memory behaviour. Reconnecting Semantic
Router can follow after that backend is understood. CUDA-specific implementation
and performance claims require their own hardware evidence; Mac success does
not establish them.

### Source anchors for the next code walk

At the recorded core SHA:
- vllm/entrypoints/launchers/api_server/entry.py, line 94: constructs AsyncLLM.
- vllm/entrypoints/openai/chat_completion/api_router.py, line 41: chat route.
- vllm/v1/engine/core.py, line 706: iteration scheduling, execution, sampling and update.
- vllm/v1/core/kv_cache_manager.py, line 504: request KV slot allocation.

At the recorded Metal SHA:
- vllm_metal/platform.py, line 694: default worker selection.
- vllm_metal/v1/worker.py, line 211: runner selection and model loading.

The old vllm/entrypoints/openai/api_server.py is a compatibility shim at this
snapshot. Source paths identify mechanisms to inspect, not proof that a future
installed wheel will use precisely that revision or execution path. No model,
engine, installer or benchmark was executed while preparing this explanation.

