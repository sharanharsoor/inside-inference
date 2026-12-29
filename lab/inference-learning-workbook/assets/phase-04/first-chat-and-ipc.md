# One command, two vLLM processes

Phase 4.5, 24 December 2026. [Back to the lab](../../phase-04-vllm-engine.md#45-start-one-model-with-bounded-memory).

## Where did the queue question go?

The lab used `vllm serve` once. In this Mac setup, vLLM started its own
HTTP frontend and a separate EngineCore. The lab directory holds the virtual
environment and model files. It has no role in serving a request.

```mermaid
sequenceDiagram
    participant C as curl
    participant A as vLLM API server (66221)
    participant E as vLLM EngineCore (66278)
    C->>A: HTTP POST to port 8010 with chat JSON
    A->>A: Prepare the chat template and tokenize
    A->>E: ZeroMQ request with ID, prompt token IDs and sampling settings
    E->>E: Schedule work, manage KV blocks and run Qwen via the Metal worker
    E-->>A: ZeroMQ results with generated token IDs and finish information
    A->>A: Convert token IDs to text and assemble the response
    A-->>C: HTTP 200 with one JSON response
```

This diagram combines the [startup log](first-startup.txt), the recorded
terminal output and the installed vLLM 0.35.0 source. It summarizes the
exchange. A response with 57 generated tokens does not tell us how many
messages crossed the process boundary.

The frontend runs a FastAPI application served by Uvicorn. vLLM supplies
the endpoint logic. The split lets the frontend accept another request
while the engine schedules ongoing generation. In this single-device setup
the engine calls the Metal worker through its executor. The model weights
and KV blocks stay on the execution side of this exchange.

## What succeeded?

We observed health HTTP 200 and a model list containing
`lab-engine` with a 2,048-token context limit. The stronger test was a
nonstreaming POST to `/v1/chat/completions` with the question
“Explain a queue in two sentences.” The answer began “A queue is a data
structure that stores and organizes items in a specific order”.

| Evidence | Observation |
| --- | --- |
| Chat response shown in the terminal | `chatcmpl-a892a07ddab34aca`, HTTP 200, finish reason `stop` |
| Usage | 37 prompt tokens, 57 generated, 94 total |
| curl total | 0.205030 seconds for this one call, including HTTP |
| Separate saved response in `evidence/vllm-first.response.json` | `chatcmpl-9f6f31afecf2bc8a`, also 37 + 57 tokens |

The two IDs distinguish the calls. The timing belongs to the terminal
example only. It cannot establish throughput, time to first token or the
effect of prefix caching.

## Connect ZeroMQ to Unix file descriptors

IPC means inter-process communication. The launch command already used
one form of IPC when the shell connected vLLM's log output to `tee` with
a pipe. A pipe carries a byte stream. For inference vLLM uses ZeroMQ, a
messaging library in each process. It preserves message boundaries and
queues messages. Here its `ipc://` transport uses Unix domain sockets on
the same machine. Linux supports this too. No separate broker is required.

The following read-only commands use the PIDs from this launch. After a
restart, take the new PIDs from the startup log.

```bash
lsof -nP -a -p 66221,66278 -iTCP:8010 -sTCP:LISTEN
lsof -nP -a -p 66221,66278 -U
```

The API process held the TCP listener on file descriptor 10. In the Unix
socket listing, the peer address after `->` on an engine row matched the
`DEVICE` value on an API row. The observed pairs were as follows.

| API file descriptor | Engine file descriptor |
| --- | --- |
| 42 | 95 |
| 44 | 107 |

A file descriptor is a number local to one process. Two peers can have
different numbers for their respective ends of one connection. These
pairs establish connectivity. The listing alone cannot identify the message
contents or assign a particular pair to requests versus results.

Follow the same question into a cluster in [When one chat URL serves many machines](distributed-request.md).

## Read the installed implementation

Paths below are relative to the installed `vllm` package in the lab environment.

- `entrypoints/launchers/app.py` and `entrypoints/launchers/launcher.py` create the FastAPI application and run Uvicorn.
- `v1/engine/async_llm.py` connects frontend input and output handling to the engine client.
- `v1/engine/utils.py` and `utils/network_utils.py` select local IPC addresses.
- `v1/engine/core_client.py` and `v1/engine/core.py` connect the two sides. The request path uses ROUTER and DEALER. The result path uses PUSH and PULL.
- `v1/engine/__init__.py` defines the request and output records.

See the [vLLM architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview/),
[FastAPI deployment guide](https://fastapi.tiangolo.com/deployment/manually/)
and [ZeroMQ IPC transport](https://libzmq.readthedocs.io/en/latest/zmq_ipc.html).
