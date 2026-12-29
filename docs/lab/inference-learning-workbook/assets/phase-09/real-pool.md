## One model, two replicas and two routing decisions

Suppose the app always asks for `auto`. It receives exactly the same answer six times. Did the same server generate every answer? The response body alone cannot tell us. To make this measurable, we deliberately put work on alternating replicas, then followed a request across both gateways.

### Trace a single live request

```mermaid
flowchart TD
    User[Client] -->|9199 on the host| Front[First Envoy]
    Front <-->|ext_proc to 50051| Policy[Semantic Router]
    Front -->|host 18010 to 18899| Second[Pool Envoy]
    Second <-->|ext_proc to 9002| EPP[llm-d Endpoint Picker]
    EPP -. reads queue metrics .-> A[Qwen A on 18001]
    EPP -. reads queue metrics .-> B[Qwen B on 18002]
    Second -->|selected destination| B
    Load[Two direct requests] --> A
```

Here is the first loaded row in [the measured trace](../../../inference-results/phase09/pool-real.json), using the same request ID across the logs.

1. The application asks for `auto` and requests a single word. The first proxy passes the request to Semantic Router's external processor. The policy chooses `local-default` and the logical model `local-engine-lab`. The router uses one static model decision for this experiment.
2. The provider maps that logical name to `lab-engine`. The first proxy's upstream is `host.docker.internal:18010`. That address now reaches a second Envoy. Both model processes serve the same checkpoint and ID.
3. The pool proxy consults llm-d EPP v1.0.0. The independent client snapshot shows one running and one queued request on A. No requests are running or waiting on B. We allow only one sequence per engine, so two background calls are sufficient.
4. Read the picker metadata. A scored 0 and B scored 1. The target and actual upstream both read `127.0.0.3:18002`. B completed the foreground call while A still had work. A then finished the two direct requests, each generating 96 tokens.
5. Both engines used real CPU inference. The narrow compatibility adapter described earlier removed one null response extension. The returned chat contained 36 prompt tokens and three generated tokens. The client saw `Blue.` Every timed request reached a real engine.

| Trial | Artificial load | Scores A / B | Served by | Client elapsed ms |
|---:|---|---|---|---:|
| 1 | none | 1 / 1 | A | 291.631 |
| 2 | A | 0 / 1 | B | 250.201 |
| 3 | B | 1 / 0 | A | 128.701 |
| 4 | A | 0 / 1 | B | 131.091 |
| 5 | B | 1 / 0 | A | 163.178 |
| 6 | none | 1 / 1 | A | 129.427 |

**Check the arithmetic.** Six pool requests plus eight deliberate background completions give 14 successful requests in the measured window. The first four loaded conditions all sent the query to the idle replica. The two ties tell us which server happened to answer those calls. They are too few to infer a tie-breaking rule. Prefix warmup, shared compute and sampling order make these isolated elapsed times unsuitable for measuring a performance benefit.

### Repeat from a clean start

We removed the services and ran the [same six requests](../../../inference-results/phase09/pool-repeat.json) on freshly launched processes. Serving replicas in order were A, B, A, B, A, B. The last tie changed from A to B. All eight loaded probes across both runs reached the idle replica. Each run counted 14 completions including the eight background requests. The first and [repeat interruption and recovery traces](../../../inference-results/phase09/picker-repeat.json) also agreed on HTTP 200, 500, 200 with one, zero and one model completions. Compare the two request IDs for each call across the gateway and pool logs. They must agree within a call and will differ across runs.

### Take away the picker

We interrupted only the picker with `failure_mode_allow: false` in the pool proxy. Both model processes and their metrics remained available. Compare [the outage trace](../../../inference-results/phase09/picker-fault.json) with the 502 and 503 incidents earlier in this phase.

| State | Management health | Policy choice | Actual upstream | Engine completions | Client |
|---|---:|---|---|---:|---|
| Ready | 200 | local-default | A | 1 | 200, Blue. |
| Picker stopped | 200 | local-default | absent | 0 | 500 |
| Picker restarted | 200 | local-default | A | 1 | 200, Blue. |

The unsuccessful request had a policy choice and no endpoint. Restarting model servers would have targeted the wrong layer. A useful operational probe checks generation and traces the last successful hop. A generic HTTP status alone cannot assign blame.

**A measurement mistake worth keeping.** An initial check slept 1.5 seconds then read the last log line. Envoy had buffered the new event. The request ID disagreed and the checker failed. The revised experiment waited for a fresh matching ID and verified the picker, the two proxy records and the engine counters before interpreting the run.

### Replay on a dedicated CPU lab

Use a Mac with Docker, native Linux ARM64 support, the [shared setup](../../EXPERIMENTS.md#isolated-router-replay), at least 8 CPU IDs accessible to Docker, and room for two Qwen replicas. The measured Docker VM had 14 CPU cores visible and approximately 15.66 GiB RAM. These helpers assume the same loopback mapping and `host.docker.internal` access. Start from a new folder and make sure `pool9-*` and `deep-lab-*` are unused. This phase reuses the Phase 5 full Qwen checkpoint, the cached Phase 8 EPP image and Phase 9 adapter. No credentials or hosted LLM calls are needed.

```bash
export P9="$BOOK/assets/phase-09"
export CPU_MODEL="$QWEN_HF"
export POOL_STATE="$PWD/pool-state"
docker pull python:3.11-slim
docker pull envoyproxy/envoy:v1.35.3
docker pull ghcr.io/llm-d/llm-d-router-endpoint-picker:v1.0.0
docker pull vllm/vllm-openai-cpu:v0.35.0
bash "$P9/replica_pool.sh"
cp "$P9/pool-route.yaml" .
lab_router_start pool-route.yaml
python3 -B "$P9/pool_trial.py" pool-real.json
```

[The launcher](replica_pool.sh) gives the pool services a common Docker network namespace. Only the pool proxy publishes a loopback port. The engine listeners use separate internal loopback addresses. The host container is a temporary namespace holder with a 30-minute lifetime. Each service still needs explicit cleanup. The [load probe](pool_trial.py) sends requests directly only to create the backlog. The application calls enter at the first proxy. Look at `queued`, `trace`, `after_answer` and `completed` in that order.

On this dedicated disposable setup only, the [fault probe](picker_fault.py) verifies the created service ID, stops the picker and attempts restart in a cleanup block. It requires the entire setup to be healthy at the start. Recovery output and trace assertions must both succeed.

```bash
python3 -B "$P9/picker_fault.py" picker-fault.json
docker logs deep-lab-vllm-sr-router-container 2>&1 | grep '"msg":"routing_decision"'
"$SR_CLI" stop
bash "$P9/pool_stop.sh"
```

Use the last two cleanup commands even after an experiment failure. The cleanup helper checks the container IDs recorded in the state directory. Preserve the evidence outside any container.

**Scope.** This is a functioning composition of Semantic Router, two proxies, a stock llm-d Endpoint Picker using file discovery and two real vLLM servers on one CPU host. Phase 8 separately measured Kubernetes with simulated model servers. The combined experiment did not use Kubernetes InferencePool discovery, a GPU cluster, prefill/decode disaggregation or KV transfer between replicas. Each replica owns its own cache.
