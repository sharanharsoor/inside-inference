# When one chat URL serves many machines

Phase 4.5 follow-up, 25 December 2026. Start with [the local queue request](first-chat-and-ipc.md).
The Mac measurements came from the recorded run. The cluster examples are
architecture diagrams. We have not deployed them or measured their latency.

## What the Mac already taught us

The application asked “Explain a queue in two sentences.” The API process
held the TCP listener on `127.0.0.1:8010`. We matched API descriptors
42 and 44 to engine descriptors 95 and 107 in the Unix socket listing.
Those numbers belong to that run. The two connections link long-lived
processes and can carry work for many users. The listing does not disclose
individual requests or the direction of either channel.

Imagine another user asking the same service to explain a stack. The two
questions can share an API server and even a GPU batch. They still have
separate request IDs, generated sequences and logical KV state. There is
no requirement to start a new EngineCore per user.

## The same model on two machines

Start with a model small enough to fit on one GPU, like the Qwen model in
the lab. Deploy two independent vLLM instances, each with a full copy of
the weights. A gateway can offer one URL and forward each request to a
ready instance. These ports illustrate one possible setup.

```mermaid
flowchart TB
    U["User 1 asks about a queue"] -->|HTTPS 443| G["HTTP gateway"]
    V["User 2 asks about a stack"] -->|HTTPS 443| G
    G -->|Queue question over HTTP| A
    G -->|Stack question over HTTP| B
    subgraph One["Machine A"]
      A["vLLM API at 10.0.0.11 port 8010"] <-->|ZeroMQ over Unix sockets| CA["EngineCore A"]
      CA <--> WA["GPU A · full model · local KV"]
    end
    subgraph Two["Machine B"]
      B["vLLM API at 10.0.0.12 port 8010"] <-->|ZeroMQ over Unix sockets| CB["EngineCore B"]
      CB <--> WB["GPU B · full model · local KV"]
    end
```

The different IP addresses allow both replicas to use port 8010. A remote
gateway needs a reachable private endpoint. The Mac listener bound only to
loopback would be unreachable from another host.

### Follow the queue question

1. **Before traffic arrives**, each replica loads its weights and prepares
   KV storage. With Kubernetes readiness checks, a warming replica can stay
   out of the ready endpoint pool. Recall the delay before your Mac served
   its first successful request.
2. **The client** resolves the service hostname and sends its chat JSON to
   the gateway. In this example the gateway terminates TLS, checks access
   and selects A. Routing could be round-robin or account for queued work
   and prefix reuse if the gateway has that information.
3. **The API process on A** validates the request, applies the chat template,
   tokenizes the prompt and tracks the request ID. It passes model inputs
   and sampling parameters to its local EngineCore through ZeroMQ.
4. **EngineCore A** decides when this request runs alongside other requests.
   It manages logical KV blocks. The worker executes the model and writes
   the actual keys and values into the allocated memory.
5. **The worker** performs prefill for the prompt positions that need
   computation. The prompt's last position can produce the first output
   token. During ordinary autoregressive decode the next step uses the
   latest token and earlier KV state. The scheduler can change the batch
   between steps. The request remains assigned to A.
6. **The API process** receives generated token IDs and completion metadata,
   matches them to the request and converts the IDs to text. With
   `stream: false` it returns one JSON response through the gateway. With
   streaming it can send server-sent events over the same HTTP response.
   One event can contain more than one token.
7. **At completion** the request releases its references to KV blocks.
   Eligible blocks can remain available locally for prefix reuse until
   eviction. A later HTTP turn may land on B. Conversation history can
   travel with the application request even if B has no cached prefix.

If A fails during generation, B can still take new requests. A normal
load balancer cannot resume A's partially generated answer on B. The
client might have received some text already. Retrying can repeat that
text or produce a different continuation.

## What if the API and EngineCore are on different hosts?

A shared vLLM frontend can select among engines in an internally balanced
data-parallel deployment. Here the API prepares the input before the
engine is selected. A remote engine cannot open a Unix socket on the API
host. In the installed vLLM 0.35.0 code, the frontend can use ZeroMQ over
TCP for this link. The public chat endpoint remains HTTP.

```mermaid
sequenceDiagram
    participant C as Client
    participant A as vLLM frontend
    participant E as Remote EngineCore B
    participant W as Worker on B
    C->>A: Chat JSON over HTTP
    A->>A: Format, tokenize and select an engine
    A->>E: ZeroMQ over TCP with request ID, token IDs and settings
    loop Until a stopping condition
        E->>W: Scheduled work
        W-->>E: Execution and sampling results
        E-->>A: Available output for the request
    end
    A-->>C: One JSON response for the nonstreaming case
```

Read `v1/engine/utils.py` in the installed package. In
`get_engine_zmq_bind_addresses`, follow `client_local_only` to
`get_open_zmq_ipc_path()` or `get_tcp_uri(host, 0)`. The latter is a
placeholder for a port assigned at bind time. These internal sockets
serve a different purpose from the client-facing port. The two independent
servers in the first example do not need to enable a vLLM data-parallel flag.

## What if one copy needs both machines?

Suppose a larger model has 32 transformer layers. A possible pipeline
places layers 1 to 16 on node A and layers 17 to 32 on node B. Each stage
keeps the KV state for its own layers. The diagram follows one ordinary
decode step after prefill.

```mermaid
flowchart LR
   E["One EngineCore"] -->|Schedule| A["Node A · layers 1 to 16"]
   E -->|Schedule| B["Node B · layers 17 to 32"]
   A -->|Intermediate activations| B
   B -->|Output via executor| E
   E -->|Generated IDs| F["API frontend"]
```

The next token depends on all layers. A and B therefore work on the
same question during each forward pass. The boundary carries intermediate
tensors. With **tensor parallelism**, workers instead split operations
within layers and exchange partial results. These worker exchanges are
separate from the frontend's ZeroMQ messages. A production replica can
itself be a group of cooperating GPUs.

One further design assigns prefill and decode to different instances.
It needs a connector to make the prompt KV state available to the decode
instance. This differs from pipeline stages exchanging hidden states.
We will return to KV ownership in [Phase 5](../../phase-05-kv-cache.md)
and replica placement in [Phase 8](../../phase-08-llm-d.md).

## Check your understanding

If machine B fails, can machine A finish the request it started processing?
With two independent replicas, A can finish
its own work. With the illustrated two-stage pipeline, A needs B to run
the later layers. Count complete model copies before counting machines.

## Further reading

- [vLLM process architecture](https://docs.vllm.ai/en/latest/design/arch_overview/)
- [vLLM data parallel deployment](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/)
- [vLLM tensor and pipeline parallelism](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/)
- [ZeroMQ TCP transport](https://libzmq.readthedocs.io/en/latest/zmq_tcp.html)
- [Kubernetes readiness probes](https://kubernetes.io/docs/concepts/workloads/pods/probes/)
- [vLLM disaggregated prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/)
