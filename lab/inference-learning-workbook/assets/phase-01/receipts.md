## The same request after a restart

The question is deceptively simple. A customer tells the application an order number and expects it to remember. Does the model remember it, does the application supply it, or does a service reconstruct the conversation?

We need to observe what crosses the backend boundary. The first run in this chapter used a hosted model. For this control a tiny deterministic handler records every message it receives. It replies `ORD-42` only if it can see that exact string in its inputs. It has no conversation memory. All data here is synthetic.

See [the original hosted responses, reduced to the lab fields](../../../inference-results/phase01/hosted-summary.json). The input marker survived in storage, and the linked turn returned it. The deterministic control below adds an independent count of backend calls.

### Find the right process first

Start with [the original Phase 0 ledger](../../../inference-results/phase00/port-ledger.md). The repeat experiment uses a second stack with host offset 300 to avoid old resources. The same diagram covers both if you distinguish host publishing from communication inside Docker.

```mermaid
flowchart LR
    U[Application] -->|host 9199 to 8899| E[Envoy]
    E <-->|gRPC to 50051| R[Semantic Router]
    E -->|host.docker.internal 18002| B[Instrumented backend]
    R -->|Docker DNS to 6379| D[Redis]
    M[Operator] -->|8380 to 8080 then 8381 to 8081| R
    T[Metrics client] -->|9490 to 9190| R
```

The arrows show destination ports. The calling process generally uses a temporary source port. Envoy opens a connection to the router's `ext_proc` service. The same router process also serves management and metrics. Published ports 50351 and 6679 made the two internal services reachable on host loopback. Connections between these containers use 50051 and 6379. The fixture has no model weights. The dashboard was absent from this minimal stack.

| Checkpoint | GET on 8380 | GET on 8381 | Router line from CLI 0.4.0 | Traffic |
|---|---|---|---|---|
| [Baseline](../../../inference-results/phase01/base.json) | 200 | refused | Running | 9199 |
| [After plan](../../../inference-results/phase01/planned.json) | 200 | refused | Running | 9199 |
| [After activation](../../../inference-results/phase01/changed.json) | refused | 200 | Status unknown | 9199 |
| [After restore](../../../inference-results/phase01/restored.json) | 200 | refused | Running | 9199 |

The [merge plan](../../../inference-results/phase01/merge-plan.json) said a valid change was available. It left the old listener active. We explicitly started each candidate with `serve --replace-active-config`. The CLI's status was wrong on the custom port. The HTTP probe, Docker binding and working chat path let us localize the error. Metrics returned 200 throughout. Counting metric families does not measure inference quality.

### Seven calls, four trips to the backend

| Call through Envoy | Actual backend visits | Response | What changed |
|---|---:|---|---|
| POST the order with `store: true` | 1 | Noted. | Redis TTL 86,400 seconds |
| GET the saved ID | 0 | Noted. | Reads the stored object |
| Ask again with no history, `store: false` | 1 | UNKNOWN | Backend saw only the follow-up |
| Ask with the saved ID, `store: false` | 1 | ORD-42 | Backend saw user, assistant, user |
| GET the new unsaved ID | 0 | HTTP 404 | No record to retrieve |
| Supply those three messages manually, `store: false` | 1 | ORD-42 | Application supplied the history |
| GET the first ID again | 0 | Noted. | The first record still exists |

The negative TTL value `-2` means the specified key did not exist when queried. It is not a remaining lifetime. See the exact messages for the [first run](../../../inference-results/phase01/retention.json), [custom port](../../../inference-results/phase01/retention-changed.json) and [restored port](../../../inference-results/phase01/retention-restored.json). We also [retrieved the original ID](../../../inference-results/phase01/post-restart.json) after both router restarts. The Redis service remained available across those changes. This says nothing about survival across loss of the Redis volume or expiry.

Compare the two arrays in `messages_seen`. Roles and content match in order. The linked call also carries item IDs on the two restored turns, while the manual call omits them. A test for byte-for-byte equality would obscure that distinction.

**Design choice.** For durable history with edits, search, audit and access controls, an application can manage the record in its own database and submit selected context. For a short-lived chain, the gateway can perform that assembly using previous IDs. A request can borrow prior history and still decline storage of the new turn. Keep the application's retention requirements independent from answer-cache and model-KV experiments.

### Repeat without any hosted account

Use [the shared setup](../../EXPERIMENTS.md#isolated-router-replay). Start the stack with `retention-8080.yaml` copied from `assets/phase-01`. The files for [8080](retention-8080.yaml) and [8081](retention-8081.yaml) differ in the management port. Run from the isolated working directory. The read-only Redis helper uses the managed configuration, so keep it private.

```bash
export SR_REDIS_CONFIG_FILE="$PWD/.vllm-sr/storage-secrets/redis.deep-lab.conf"
python3 -B "$BOOK/assets/phase-01/stack_probe.py" base.json
python3 -B "$BOOK/assets/phase-01/retention_control.py" retention.json
"$SR_CLI" config plan --config retention-8081.yaml --endpoint http://127.0.0.1:8380 --mode merge
python3 -B "$BOOK/assets/phase-01/stack_probe.py" planned.json
```

Activate 8081 using the same launcher. Repeat the probes with fresh output names, then restore 8080 and repeat once more. The fixture starts and stops within the control script. A rerun creates new IDs. Compare the sequence and fields before comparing strings.

Keep the original file untouched. The last GET below reads the ID created before either restart. If Redis was replaced or the TTL expired, stop and record the difference.

```bash
lab_router_start retention-8081.yaml
python3 -B "$BOOK/assets/phase-01/stack_probe.py" changed.json
python3 -B "$BOOK/assets/phase-01/retention_control.py" retention-changed.json
lab_router_start retention-8080.yaml
python3 -B "$BOOK/assets/phase-01/stack_probe.py" restored.json
python3 -B "$BOOK/assets/phase-01/retention_control.py" retention-restored.json
python3 -B - <<'PY'
import json
from pathlib import Path
from urllib.request import urlopen
first = json.loads(Path("retention.json").read_text())["rows"][0]
with urlopen("http://127.0.0.1:9199/v1/responses/" + first["id"], timeout=15) as r:
    obj = json.load(r)
    result = dict(status=r.status, original=first["id"], id=obj["id"], answer=obj["output_text"])
print(result)
assert result["status"] == 200 and result["id"] == result["original"]
assert result["answer"] == first["answer"]
with open("post-restart.json", "x") as out:
    json.dump(result, out, indent=2)
PY
"$SR_CLI" stop
```

### Two fixes, two different questions

1. **Which listener is live?** The `status` regression simulates active configuration with a source file edited to another port. The baseline passed the two default cases and failed the custom 9095 case. The fixed version passed all three.
2. **Is this explicit endpoint our own stack?** The `config apply` regression models a restart-required reply while the source now asks for 8082 and the active management port is 8081. The test covers a plain URL and a port offset including a path suffix. Before the change all three invocations failed to stage the candidate. After the change all three passed, checking the pending receipt and saved port on repeated applies.

[Read the exact revisions and failure messages](../../../inference-results/phase01/regression.json). These are isolated CLI tests with controlled dependencies. The release experiment above tested activation separately. Then the [live staging experiment](staging.md) compared both CLI revisions against a real router and checked activation. For the test replay, [this script](../phase-02/regression_replay.py) exports both revisions to temporary directories, includes the matching schema and uses an identical test file within each pair. Compatibility changes allow stubs for symbols that were absent in older code. No checkout is switched.

```bash
"$TEST_PYTHON" "$BOOK/assets/phase-02/regression_replay.py" \
  "$STATUS_REPOSITORY" "$APPLY_REPOSITORY" "$PWD/regression.json"
```

The two local repositories must contain the exact commits in the report. Use a CLI test environment with its dependencies and pytest. If a checkout cannot resolve a historical object, keep this as a reading exercise. A dependency error during collection is not a reproduced regression.
