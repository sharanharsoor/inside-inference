# Phase 8. Which replica should answer?

A class of students opens the same long textbook. One student asks about hash tables. Another asks about collision handling. Their prompts share a long beginning. In [Phase 5](phase-05-kv-cache.md), one engine could reuse the matching attention state. [Phase 6](phase-06-sglang.md) asked how another engine handles shared prefixes. In [Phase 7](phase-07-advanced-inference.md), we asked what it costs to move state between workers.

Now put two copies of that engine behind one address. Replica A has already seen the chapter. B has never seen it, but B is idle. **Would the next student get an answer sooner from A or B?**

The answer depends on what each engine has cached, how long a new request would wait and whether our information about the engines is still accurate. We will test those three questions separately. [Read the recorded results](../inference-results/phase08/summary.json) or follow the commands to repeat the experiments.

## 8.0 Follow one request

Three decisions happen at different times.

1. The application chooses the model it needs. A model policy such as the one in [Phase 2](phase-02-semantic-router-internals.md) can help.
2. A router chooses **which replica** of the model can serve this request.
3. Inside the selected engine, the scheduler from [Phase 4](phase-04-vllm-engine.md) decides when to process which tokens.

In the [llm-d router architecture](https://llm-d.ai/docs/architecture/router), a proxy consults an **Endpoint Picker**, also called the EPP. Its answer is a destination. The proxy forwards the request and carries the generated tokens back to the client.

```text
Client asks for a model
           |
           v
         Proxy <---------> Endpoint Picker
           |                  |       |
           |                  |       +--- queue and cache signals
           |                  +----------- eligible pool members
           |
           +--- chosen address ---> A   engine scheduler, KV state A
           |
           +--- alternative ------> B   engine scheduler, KV state B
```

Only one route carries this ordinary request. The two copies may share model weights on disk while maintaining completely different live KV state. Sending a request to the warm replica can avoid a transfer altogether.

### What was exercised

| Question | What actually ran | Evidence |
|---|---|---|
| How does Kubernetes find backends? | Two disposable, single-node Kind clusters on Linux ARM64, a Service and actual HTTP clients | [First cluster](../inference-results/phase08/kind.json) and [second cluster](../inference-results/phase08/kind-2.json) |
| Can we tell which replica handled a request? | Upstream [llm-d-inference-sim v0.8.2](https://github.com/llm-d/llm-d-inference-sim/tree/v0.8.2) built from Go source and deployed as Pods | Response headers and per-Pod metrics in the second run |
| Can placement change prefix reuse? | Two local processes running the same upstream simulator packages, deterministic placement rules written for the lab | [Trial 1](../inference-results/phase08/replicas.json), [trial 2](../inference-results/phase08/replicas-2.json), [trial 3](../inference-results/phase08/replicas-3.json) |
| What does the actual EPP calculate? | Individual [llm-d-router v1.0.0](https://github.com/llm-d/llm-d-router/tree/v1.0.0) plugin tests plus a live picker, Envoy and two simulator processes | [Queue choice](../inference-results/phase08/live-epp.json) and [stale prefix estimate](../inference-results/phase08/live-prefix.json) |
| Will the picker notice a healthy replica being withdrawn? | A running picker reloads a changing file, then Envoy forwards three probes | [Live membership trace](../inference-results/phase08/live-membership.json) |
| Who adds or retires replicas? | A third Kind cluster with a Kubernetes Horizontal Pod Autoscaler reacting to live simulator queues | [Burst, telemetry failure and recovery](../inference-results/phase08/autoscale.json) |

The [version record](../inference-results/phase08/versions.json) includes the module commits and checksums. The simulator returns synthetic text. Cache-enabled tests model occupancy with block identifiers. No GPU tensors or model weights were needed. The cluster tests used plain Kubernetes Services. The third cluster added the native Kubernetes HPA and a lab adapter. Separate tests used Envoy and a live EPP with both fixed and changing address lists. A Kubernetes Gateway API deployment with InferencePool, the KEDA path and accelerator workloads remain separate extensions.

### Prepare a scratch directory

Run these commands from the directory containing this chapter. The local tests use Python's standard library and Go. The recorded machine used Python 3.9.6 and Go 1.27.2. The module tests use an isolated Go cache, which can take several GiB.

```bash
export WORKBOOK_DIR="$PWD"
export P8="$WORKBOOK_DIR/assets/phase-08"
export PHASE8="$HOME/Projects/learning/inference-lab/phase-08"
export E8="$PHASE8/evidence"
mkdir -p "$E8"
test -f "$P8/sim_bridge.go"
python3 --version
go version
df -h "$PHASE8"
sh "$P8/build-bridge.sh" "$PHASE8"
```

[The build script](assets/phase-08/build-bridge.sh) checks the simulator module checksum and compiles [a small transport adapter](assets/phase-08/sim_bridge.go). The adapter selects the upstream simple tokenizer and runs the upstream HTTP server against an in-memory listener. Each child process has separate state. No local TCP port opens. You can run the local placement experiment in section 8.3 without Docker or Kubernetes.

## 8.1 How can two healthy Pods be unreachable?

A [Deployment](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/) keeps the desired number of Pods alive through a ReplicaSet. A [Service](https://kubernetes.io/docs/concepts/services-networking/service/) provides an address. In this example, a controller looks for Pods whose labels match the Service selector. An EndpointSlice records the matching endpoints and their readiness.

Open [the bridge manifest](assets/phase-08/base/bridge.yaml). Each server reads its own Pod name from the Kubernetes downward API and returns it in a tiny JSON object.

```text
A test with a tunnel     laptop -> one port-forward -> one chosen Pod
A test inside the lab    client -> Service :80 -> eligible Pod :8080
                                                -> eligible Pod :8080
```

A [Service port-forward](https://kubernetes.io/docs/reference/kubectl/generated/kubectl_port-forward/) selects one Pod for the tunnel. Three requests through one tunnel returned the same Pod three times. The in-cluster request can use a different Pod because it goes through the Service network path.

### Predict the failure before creating a cluster

The [broken overlay](assets/phase-08/broken/kustomization.yaml) changes just the Service selector. On an Apple Silicon Mac the following command prepares the checksummed [Kind release](https://github.com/kubernetes-sigs/kind/releases/tag/v0.33.0), a matching kubectl, and the Linux simulator binary in your scratch directory. It leaves your global tools untouched.

```bash
sh "$P8/prepare-kind.sh" "$PHASE8"
export LAB_KUBECTL="$PHASE8/bin/kubectl"
KUBECONFIG=/dev/null "$LAB_KUBECTL" kustomize "$P8/base" > "$E8/base.yaml"
KUBECONFIG=/dev/null "$LAB_KUBECTL" kustomize "$P8/broken" > "$E8/broken.yaml"
diff -u "$E8/base.yaml" "$E8/broken.yaml"
```

A `diff` result of 1 here means the two files differ. The [rendered base](../inference-results/phase08/base.yaml) and [rendered fault](../inference-results/phase08/broken.yaml) differed by exactly one value.

```diff
   selector:
-    app: inference-bridge
+    app: deliberately-no-match
```

The Pod labels still say `inference-bridge`. Predict the endpoint count before looking at the next table.

### Run the isolated cluster experiment

This block performs the real Kubernetes work in sections 8.1, 8.2 and 8.4. It requires a local ARM64 Docker engine at `/var/run/docker.sock`. The script checks the two images before creating a cluster. The recorded lab already had these images. On a fresh machine the first commands can download them.

```bash
export NODE_IMAGE='kindest/node@sha256:a1ed56cfb0e7b93589bdf97c8cd566405a265939e3620fc4f5de89adff580ae5'
docker --host unix:///var/run/docker.sock image inspect "$NODE_IMAGE" >/dev/null 2>&1 ||
  docker --host unix:///var/run/docker.sock pull --platform linux/arm64 "$NODE_IMAGE"
docker --host unix:///var/run/docker.sock image inspect python:3.11-slim >/dev/null 2>&1 ||
  docker --host unix:///var/run/docker.sock pull --platform linux/arm64 python:3.11-slim
python3 -u "$P8/kind_lab.py" "$PHASE8/bin" "$E8/kind.json"
```

[Read the driver](assets/phase-08/kind_lab.py) alongside the output. It creates a random lab name, an independent temporary kubeconfig, a local image containing the simulator and a temporary cluster. It binds all cluster operations to that context, including the failure drill. It records results before deleting the cluster and its temporary image. Look for `cleaned_up true` and the earlier test results. Cleanup can also succeed after a failed test.

| Stage | Ready endpoints | In-cluster request | What changed? |
|---|---:|---|---|
| Baseline | 2 | HTTP 200 | The selector matches both Pods |
| Broken | 0 | Client URL error | Same two Pod UIDs, selector matches neither |
| Repaired | 2 | HTTP 200 | Original selector restored |

The recorder uses `status: 0` for a request with no HTTP response. That zero is a local marker. If the Deployment looks healthy but requests fail, compare the Service selector and Pod labels before restarting anything.

## 8.2 Did the second replica receive traffic?

The driver next creates [the simulator Deployment and Service](assets/phase-08/sim.yaml). Each simulator listens on port 8000. The request includes an ID. The client checks the echoed text, matches the returned request ID, and saves the upstream [`x-inference-pod` header](https://github.com/llm-d/llm-d-inference-sim/blob/v0.8.2/pkg/communication/http.go). Identical output from two servers would otherwise tell us little about placement.

The first cluster showed an unexpected result. After scaling from one replica to two, Kubernetes listed both endpoints as ready. **All ten requests still went to the original replica.** We created a second cluster to repeat this and added a second burst after a five-second pause. Every request opened a new connection.

```text
                        1  2  3  4  5  6  7  8  9 10
First run, immediate    A  A  A  A  A  A  A  A  A  A
Repeat, immediate       A  A  A  A  A  A  A  A  A  A
Repeat, after pause     A  B  A  B  A  A  A  A  B  B
```

A is the original Pod. B is the additional Pod. The traces establish which backend replied. Asynchronous network updates could explain the first burst, but we did not capture proxy rules or packet traces to establish the cause. Five seconds is a control in this experiment, never a recommended readiness delay.

### Verify the headers against independent counters

Each request in this cluster experiment had **the same first 16 words**, then one unique word. The simulator used its [simple tokenizer](https://github.com/llm-d/llm-d-inference-sim/blob/v0.8.2/pkg/tokenizer/tokenizer.go), eight tokens per block and two blocks per replica. The metrics count tokens. We query the [counter implementation](https://github.com/llm-d/llm-d-inference-sim/blob/v0.8.2/pkg/llm-d-inference-sim/metrics.go) through each Pod's own `/metrics` path so the Service cannot silently switch the observed instance.

| Replica in run 2 | Before pause, hits / queried | After second burst | Increase | Interpretation |
|---|---:|---:|---:|---|
| A | 160 / 187 | 256 / 289 | 96 / 102 | 6 requests, each reused 16 tokens |
| B | No prefix series yet | 48 / 68 | 48 / 68 | 4 requests, first cold and 3 warm |
| Total change | | | **144 / 170** | 9 complete prefix matches across 10 calls |

Why 187 in the first sample? One initial smoke request plus ten calls equals 11 × 17. A was warm when the second burst began. B still had to compute the prefix once in the simulation. Its empty initial metric series is consistent with the initialization code and the independent destination trace. A missing metric on its own would be ambiguous.

```bash
python3 - "$E8/kind.json" <<'PY'
import json, sys
run = json.load(open(sys.argv[1]))
first = run['solo'][0]['pod']
for key in ['pair', 'settled']:
    print(key, ''.join('A' if r['pod'] == first else 'B' for r in run[key]))
for key in ['metrics_after_pair', 'metrics_after_settled']:
    print(key, run[key])
PY
```

A fresh run can produce a different distribution. The next experiment deliberately controls placement to isolate its effect.

## 8.3 Why choose a busy replica?

Imagine two different textbooks, X and Y. Each replica has enough room for the first 16 tokens of one textbook. The last word is a different student question each time. The only thing we change between trials is which replica receives each request.

```bash
python3 "$P8/replica_lab.py" "$PHASE8/bin/sim-bridge" "$E8/replicas.json"
python3 "$P8/replica_lab.py" "$PHASE8/bin/sim-bridge" "$E8/replicas-2.json"
python3 "$P8/replica_lab.py" "$PHASE8/bin/sim-bridge" "$E8/replicas-3.json"
python3 "$P8/draw_reuse.py" "$E8/replicas.json" "$E8/routes.svg"
```

[The test driver](assets/phase-08/replica_lab.py) verifies the returned ID, replica header, echoed text and prompt size. It reads the hit and query counters before and after each sequential request. For overlapping requests, it uses group totals because a counter can move for another caller.

![Ten requests routed by round robin and by prefix affinity, showing the replica and number of reused tokens per request.](assets/phase-08/routes.svg)

The [drawing code](assets/phase-08/draw_reuse.py) takes the labels and counts directly from the first trial.

| Routing rule | Observed destinations | Reused tokens | Fraction of all queried tokens |
|---|---|---:|---:|
| Alternate replicas | `ABABABABAB` | 16 / 170 | 9.4% |
| Prefer an earlier destination for that textbook | `AABBAABBAB` | 128 / 170 | 75.3% |

**Read the first four columns.** Round robin sends X to A and then B, warming both. Y then arrives at A and B, displacing X on both. Under affinity, X goes to A twice and Y goes to B twice. Each replica keeps one useful prefix. With both books now warm, the rest of the requests can reuse their first 16 tokens.

The two policies each sent five requests to each replica. Equal traffic counts concealed very different amounts of repeated work. These proportions depend on this deliberately small cache and prompt order. A production speedup would require separate timing measurements.

### What happens when A has a queue?

Now X is warm only on A. Each simulator can handle one active request. The driver starts two requests on A, then polls its counters until it observes **one running and one waiting**. B has zero of each. Each synthetic request is configured with a 300 ms delay. The probe carries X again.

The teaching rule gives 12 cost units per outstanding request plus one unit per missed prefix token. A pays 2 × 12 = 24. B pays 16. Removing the load input changes A's score to zero. The implementation observes the metrics in both cases, so we can verify that the same precondition held.

| Inputs visible to the picker | Destination | Probe elapsed times in ms | Median |
|---|---|---|---:|
| Queue and remembered prefix | B | 302.41, 301.75, 301.85 | 301.85 ms |
| Remembered prefix alone | A | 905.01, 903.35, 903.80 | 903.80 ms |

A's probe had to wait behind two requests and then complete its own simulated service. B could start immediately. The delay is intentionally fixed, even on a cache hit. The result demonstrates how queueing can dominate response time. It supplies no estimate of actual GPU prefill cost. Elapsed time here covers the non-streaming probe through the local adapter, including the whole response.

The [earlier arithmetic exercise](assets/distributed-labs/routing_model.py) supplies a second way to reason about the tradeoff. Its invented inputs produced A, B, B. You can vary them to find the break-even point before changing a running system.

```bash
python3 "$WORKBOOK_DIR/assets/distributed-labs/routing_model.py"
```

### Check the actual Endpoint Picker code

How close is that cost exercise to a real implementation? Run the [upstream queue scorer](https://github.com/llm-d/llm-d-router/blob/v1.0.0/pkg/epp/framework/plugins/scheduling/scorer/queuedepth/queue.go) and [prefix scorer](https://github.com/llm-d/llm-d-router/blob/v1.0.0/pkg/epp/framework/plugins/scheduling/scorer/prefix/plugin.go) separately. Go 1.27.2 satisfies the pinned router module. The [test script](assets/phase-08/test-scorers.sh) downloads dependencies and runs targeted unit tests in the module cache. The [small Go program](assets/phase-08/score.go) calls both plugins on [three controlled examples](assets/phase-08/scores.json).

```bash
sh "$P8/test-scorers.sh" "$PHASE8"
grep -E '^PASS|^ok' "$PHASE8/scorer-tests.txt"
"$PHASE8/bin/score" < "$P8/scores.json" > "$E8/scores.json"
python3 -m json.tool "$E8/scores.json"
```

Both [targeted upstream test packages passed](../inference-results/phase08/scorer-tests.txt). Each [observed pair of scores](../inference-results/phase08/scores.json) below lists A first, B second. Higher scores are more favorable.

| Case | Waiting requests | Matching blocks out of 2 | Queue scores | Prefix scores |
|---|---|---|---|---|
| A warm, B idle | 1, 0 | 2, 0 | 0, 1 | 1, 0 |
| Both idle | 0, 0 | 1, 0 | 1, 1 | 0.5, 0 |
| Incomplete telemetry | 1, unknown | unknown, 2 | 1, unscored | 0, 1 |

The first row shows why two people can make different placement decisions using the same data. A has the better prefix score. B has the better queue score. A policy that weights locality more heavily can prefer A. Giving the queue more weight can reverse that preference.

The queue scorer considers **waiting** requests. It compares the endpoints with observed metrics, giving shorter queues higher scores and equal queues a common score of 1. In the last row it omits B from its score map. The adapter renders that absence as `null`. The prefix scorer in this configuration returns the fraction of matched blocks and assigns zero when match data is missing. We supplied the match data explicitly. These tests establish plugin behavior for this release. The full [plugin pipeline](https://llm-d.ai/docs/architecture/router/epp) includes filters, data producers and a picker that can change the final result.

### Send a request using the actual scores

Can we wire those upstream plugins to the two local simulator processes and verify the destination? [The integration harness](assets/phase-08/scored_route.py) does this in six trials. It gives each trial a fresh pair of processes and alternates which weighting it tries first.

```bash
python3 -B "$P8/scored_route.py" "$PHASE8/bin" "$E8/scored-route.json"
```

```text
A has answered X twice        B has handled nothing
16 reused on the repeat       no prior matching prefix
one active, one waiting       zero active, zero waiting
                |               |
                v               v
            Upstream plugin scores
              A                   B
Queue         0                   1
Prefix        1                   0
                |               |
                v               v
       Lab combines the two scores
           and calls one process
                       |
                       v
         Match ID, echo and replica header
```

The harness reads actual waiting counts from both simulators. It estimates two matching blocks on A from the preceding 16-token hit and zero on B from its empty request history. The new requests on A keep the same prefix. We check A's queue again after scoring so we can reject a run in which the queue drained too early.

Each [recorded trial](../inference-results/phase08/scored-route.json) used the same two upstream scorers. Our harness multiplied each score by the chosen weight, summed the results and sent the probe to the higher total. These weights and the final selection rule are teaching choices.

| Queue weight | Prefix weight | Totals for A, B | Observed destination | Median from dispatch to complete echo |
|---:|---:|---|---|---:|
| 2 | 1 | 1, 2 | B in 3 of 3 | 402.38 ms |
| 1 | 2 | 2, 1 | A in 3 of 3 | 1,184.07 ms |

All six calls returned HTTP 200 with the expected request ID, exact echo and selected replica header. This follow-up used a **400 ms synthetic delay** per request. The timer started after the scorer subprocess returned, while A's first request was already in progress. That explains why a total slightly under three full delays is plausible. The trace also records the wider interval starting before scoring.

This connects the upstream plugins to the upstream simulators through our adapter. The prefix estimate, weighted choice and dispatch run in the workbook code. A deployed gateway, live EPP service, cache-event producer and actual model execution remain outside this experiment.

### Send a real request through Envoy and the Endpoint Picker

We can now remove the workbook's dispatch code from the request path. The next test uses a stock **llm-d router v1.0.0** container, a stock **Envoy v1.35.3** container and two upstream **llm-d-inference-sim v0.8.2** processes. The three containers share an isolated loopback network. They have no published ports. The [Endpoint Picker reads a file](https://github.com/llm-d/llm-d-router/blob/v1.0.0/pkg/epp/framework/plugins/datalayer/discovery/file/README.md) listing the two IP addresses. This keeps discovery constant while we vary load.

```text
                                Queue metrics from A and B
                                            |
                                            v
Client --> Envoy :18899 -- ext_proc --> EPP :9002
              |         <-- destination and candidate scores
              |
              +----> A  127.0.0.2:18001
              |
              +----> B  127.0.0.3:18002

One request takes one of the last two arrows.
```

Read [the two addresses](assets/phase-08/endpoints.json), [the queue policy](assets/phase-08/epp.yaml) and [the Envoy route](assets/phase-08/proxy.yaml). The EPP scrapes the simulator metrics every 50 ms. The only scorer in this profile is the upstream queue scorer. The maximum-score picker chooses among the best candidates. Envoy uses the returned destination header to forward the request and records the candidate scores from the EPP's dynamic metadata.

To repeat this on Linux ARM64 Docker, use the simulator binary and Python image from section 8.1. The driver expects the recorded EPP image identity, runs all HTTP traffic inside its isolated namespace and removes its three temporary containers afterwards. The two image pulls can reuse local layers.

```bash
export EPP_IMAGE=ghcr.io/llm-d/llm-d-router-endpoint-picker:v1.0.0
docker --host unix:///var/run/docker.sock pull --platform linux/arm64 "$EPP_IMAGE"
docker --host unix:///var/run/docker.sock pull --platform linux/arm64 envoyproxy/envoy:v1.35.3
python3 -B -u "$P8/epp_lab.py" "$PHASE8/bin" "$E8/live-epp.json"
python3 -B "$P8/check_epp.py" "$E8/live-epp.json"
```

**How do we know the queue changed the destination?** [The test client](assets/phase-08/epp_clients.py) sends three requests directly to A so that the picker cannot move any of them. Each server accepts one active request with a simulated 650 ms delay. Once we see one running and two waiting, we allow several scrape periods and send an independent probe through Envoy. Then we put the backlog on B and repeat.

| Trial | Waiting on A / B | EPP scores A / B | Chosen destination | Full probe time |
|---|---|---|---|---:|
| 1 | 2 / 0 | 0 / 1 | B | 654.64 ms |
| 2 | 0 / 2 | 1 / 0 | A | 654.88 ms |
| 3 | 2 / 0 | 0 / 1 | B | 656.57 ms |
| 4 | 0 / 2 | 1 / 0 | A | 657.11 ms |

Follow trial 1 in the [joined trace](../inference-results/phase08/live-epp.json). Search for the ID beginning `25328c76`. The direct counters and the EPP candidate log both report two waiting on A. Envoy records the score of 1 for B, the selected destination and the actual upstream socket at `127.0.0.3:18002`. The response carries B's name, the expected request ID and the expected text. [The checker](assets/phase-08/check_epp.py) repeats that join across all four probes.

There were 17 verified responses in total. Twelve direct calls provided the background load, one proxy call checked startup and four proxy calls tested selection. The median probe took 655.73 ms. That timing is close to the configured delay. The important evidence is the match between queue readings, scores, actual destinations and returned IDs.

[The launcher](assets/phase-08/epp_lab.py) uses the real proxy protocol and picker. Kubernetes endpoint reconciliation, a Gateway API controller and an InferencePool resource are absent from this file-based test. A cluster deployment has an additional question to answer. How did the picker learn that an endpoint joined or left?

### What happens if the idle replica leaves the pool?

Keep the same queue scorer. Always put one active and two waiting requests on A and leave B idle. The only change between probes is which replicas appear in the picker's file. **If B remains healthy, will the next request still go there?**

[The live configuration](assets/phase-08/epp_live.yaml) enables `watchFile` on the [upstream file discovery plugin](https://github.com/llm-d/llm-d-router/blob/v1.0.0/pkg/epp/framework/plugins/datalayer/discovery/file/plugin.go). A client writes the lab addresses to a temporary Docker volume. EPP reads that volume through a read-only mount. The driver edits the same file twice and keeps both simulator processes running.

```bash
python3 -B -u "$P8/epp_lab.py" --watch "$PHASE8/bin" "$E8/live-membership.json"
python3 -B "$P8/check_epp.py" "$E8/live-membership.json"
```

| Change | Eligible according to EPP | Waiting A / B, measured directly | EPP scores | Envoy sent to | Full reply |
|---|---|---|---|---|---:|
| Start | A and B | 2 / 0 | A 0, B 1 | B | 660.21 ms |
| Withdraw B | A | 2 / 0 | A 1 | A | 2,356.82 ms |
| Restore B | A and B | 2 / 0 | A 0, B 1 | B | 654.49 ms |

At withdrawal the client sent a separate request straight to B. It returned HTTP 200, the correct ID and the expected text in 659.98 ms. B could still answer. Removing it from discovery made it ineligible for the proxied request, which had to wait behind A's other work.

Why did A's score rise to 1 with two requests still waiting? The [queue scorer](https://github.com/llm-d/llm-d-router/tree/v1.0.0/pkg/epp/framework/plugins/scheduling/scorer/queuedepth) compares the eligible queues. When the shortest and longest are equal, it returns 1 for each measured candidate. With one candidate those lengths must be equal. A high score here tells you nothing about the absolute wait.

Follow the ID beginning `d1b46435` in the [membership trace](../inference-results/phase08/live-membership.json). Only A appears in the picker's candidate log and Envoy's score map. Envoy's selected target and upstream socket both match A, and A answered. After restoration the log again includes B and the next probe reached B. The picker logged two reloads. Its container retained the same start time with zero restarts. The checker verified 14 responses, including nine background requests, the direct check on B, a startup call and three routed probes.

This establishes **live membership changes with file discovery**. The client paused briefly after each edit and then created the backlog before probing. These completion times describe the requests. They do not measure reload latency. The driver removed the three containers and disposable volume. Kubernetes controller reconciliation remains a separate experiment.

## 8.4 What survives a change?

### Remembered placement can go stale

A router that saw X go to A can remember the association cheaply. Memory pressure inside A can invalidate that association. The [llm-d prefix routing guide](https://llm-d.ai/docs/architecture/kv-management/prefix-cache-aware-routing) describes both approximate routing history and indexing informed by cache events. They have different information costs and failure modes. For example, an event may arrive after the routing decision that needed it.

The local experiment in section 8.3 also ran the following sequence on one simulator. X and Z share exactly the first eight tokens. Y starts with a different token.

| Order | Prefix | Reused tokens | What just happened? |
|---:|:---:|---:|---|
| 1 | X | 0 | Cold replica |
| 2 | X | 16 | Both blocks matched |
| 3 | Z | 8 | First block matched, second changed |
| 4 | Z | 16 | Both Z blocks now matched |
| 5 | Y | 0 | Both slots needed for an unrelated prefix |
| 6 | X | 0 | A handled X earlier but no usable X prefix remained |

We inferred eviction from the two-slot capacity, the input sequence, the measured hit deltas and the [simulator block-cache implementation](https://github.com/llm-d/llm-d-inference-sim/blob/v0.8.2/pkg/kv-cache/block_cache.go). The test disabled event publishing and never inspected GPU memory.

### Can a perfect routing score coexist with zero reuse?

The same stock EPP can test a second explanation. Suppose it remembers sending chapter X to B. If the simulator on B has since replaced those blocks, what happens at the next request for X?

We switch to [a prefix-only policy](assets/phase-08/epp_prefix.yaml). The upstream [approximate prefix producer](https://github.com/llm-d/llm-d-router/blob/v1.0.0/pkg/epp/framework/plugins/requestcontrol/dataproducer/approximateprefix/README.md) keeps a history of placements. Its estimated token blocks are an input to the [prefix scorer](https://github.com/llm-d/llm-d-router/blob/v1.0.0/pkg/epp/framework/plugins/scheduling/scorer/prefix/README.md). The simulator separately counts hits using its own tokenizer and its own cache. We set the simulator capacity to **two blocks of 64 tokens**. This test uses no live cache-event feed.

```bash
python3 -B -u "$P8/epp_lab.py" --prefix "$PHASE8/bin" "$E8/live-prefix.json"
python3 -B "$P8/check_epp.py" "$E8/live-prefix.json"
python3 -B "$P8/draw_prefix.py" "$E8/live-prefix.json" "$E8/prefix.svg"
```

[The second client](assets/phase-08/epp_prefix_clients.py) generates two different passages of 129 words each. Both produce 129 queried tokens on our simulator. The first request had equal scores. B won that tie in the recorded run. A fresh run can start on A instead.

| Step | Request | EPP scores A / B | Actual server | Simulator hits / queried |
|---:|---|---|---|---:|
| 1 | X through Envoy | 0 / 0 | B | 0 / 129 |
| 2 | X through Envoy | 0 / 1 | B | 128 / 129 |
| 3 | Y directly to the warm server | Picker bypassed | B | 0 / 129 |
| 4 | X through Envoy | 0 / 1 | B | **0 / 129** |
| 5 | X through Envoy | 0 / 1 | B | 128 / 129 |

![Picker score and reported reuse at the selected simulator across five calls. A score of 1 coincided with zero hits on call 4.](assets/phase-08/prefix.svg)

The [diagram source](assets/phase-08/draw_prefix.py) reads the live experiment. The informative comparison is **step 2 versus step 4**. Both have the same query, scores and destination. Between them the direct Y request used the same two slots. The picker never saw Y. It still favored B at step 4. The simulator had no usable X blocks left. Processing X again restored the usable prefix for step 5.

Open the [second trace](../inference-results/phase08/live-prefix.json). At step 4 the cumulative `queries` counter on B rose from 387 to 516 while `hits` stayed at 128. At step 5, `hits` rose to 256. These increments measure simulated reuse independently of the routing decision. A score of 1 means the producer estimated a full match for the blocks it examined. It cannot certify the contents of an engine's memory.

All five responses matched the expected input and request ID. The four proxied requests have matching picker and Envoy records. Our first instrumentation attempt collected only one of four proxy log records before teardown. The launcher now waits for a complete set, and the table uses the repeated run. An incomplete log would leave a gap in the proof even with five successful client responses.

### Sleep, restart and recovery

The local adapter enabled the simulator's development sleep operation. The response to `/is_sleeping` was true while `/ready` still returned HTTP 200. That is consistent with the [v0.8.2 handlers](https://github.com/llm-d/llm-d-inference-sim/blob/v0.8.2/pkg/communication/http.go). This probe alone would miss the transition.

```text
A awake      X is warm
A sleeps     send X to B               B reuses 0
A wakes      send X to A               A reuses 0
A exits      send X to surviving B     B reuses 16
A2 starts    send X twice to A2        A2 reuses 0 then 16
```

A process can be ready to answer while its prefix cache is cold. A replacement shares the old role without inheriting that process's memory.

In both replacement drills the driver deleted one simulator Pod. The Deployment restored the replica count with a new UID. It then rolled the whole Deployment with the same image and confirmed that both UIDs changed.

| Probe | First cluster | Second cluster |
|---|---|---|
| During single-Pod replacement | One [client timeout](../inference-results/phase08/replacement-window.txt) | HTTP 200 |
| After replacement | HTTP 200 | HTTP 200 |
| After rolling restart | HTTP 200 | HTTP 200 |
| Temporary cluster and imported image | Removed | Removed |

The first run deleted the original replica. The second deleted the newer replica. The harness selected the first name in sorted order each time. With only one probe during each transition, neither seamless failover nor a failure rate can be inferred. To investigate the timeout, capture per-request timing, EndpointSlice changes and proxy rule updates on a common timeline. Keep failed requests in the denominator.

### The queue grows. Who adds another worker?

In the first two clusters we changed the replica count by hand. Imagine someone is watching a stream of incoming questions while the original engine is busy. A traffic router can decide where those questions go. **Who changes the number of destinations?**

In a third isolated cluster we gave that job to the Kubernetes [Horizontal Pod Autoscaler](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/), or HPA. We deliberately gave it its own way to discover the metrics it needed, independent of the Service carrying the questions.

```text
Six clients -> traffic Service :8000 -> simulator A
                                    -> simulator B when ready

                     each simulator exposes /metrics
                                       |
                             metric discovery only
                                       |
                              lab adapter :9443
                                       |
                     Kubernetes external metrics API
                                       |
                         HPA changes desired count
                                       |
                      Deployment creates or retires Pods
```

[The load generator](assets/phase-08/queue_clients.py) keeps six clients active for 46 seconds. Each sends a new request after receiving the preceding reply. Each simulator handles one active request and waits a configured 450 ms per request. The clients verify the echoed text, request ID and replica name. This is a bounded test of capacity changes with simulated service times.

Our [small metrics adapter](assets/phase-08/queue_adapter.go) reads the upstream simulator's `vllm:num_requests_running` and `vllm:num_requests_waiting` on each discovered backend. It sums both counts and returns a single [external metric](https://kubernetes.io/docs/reference/external-api/external-metrics.v1beta1/) called `sim_outstanding`. [The HPA manifest](assets/phase-08/hpa.yaml) targets an average of two outstanding requests per replica. We limited the cluster to one or two simulator Pods.

If there are six outstanding requests, dividing by two gives three desired replicas before the limit. The upper bound caps the recommendation at two. If there are zero outstanding requests, the lower bound keeps one replica. The controller samples periodically and we configured a 15-second scale-down stabilization window. Neither direction takes effect instantaneously.

### Repeat the scaling and telemetry drill

Use the same isolated binaries and Docker images prepared in section 8.1. [The adapter build](assets/phase-08/build-adapter.sh) uses Go's standard library. [The controller test](assets/phase-08/queue_lab.py) works only inside the new Kind cluster created by the driver. It registers a temporary cluster-wide APIService for the single lab signal. The adapter generates an ephemeral TLS key in memory. Use this teaching adapter in the disposable lab only. It has no tenant access controls.

```bash
sh "$P8/build-adapter.sh" "$PHASE8"
python3 -B -u "$P8/kind_lab.py" --autoscale "$PHASE8/bin" "$E8/autoscale.json"
python3 "$P8/check_scaling.py" "$E8/autoscale.json"
python3 "$P8/draw_scaling.py" "$E8/autoscale.json" "$E8/scaling.svg"
```

Watch three different events. The HPA changes the desired count. A second Pod becomes ready. A client finally receives an echo from it. Recording only the first event would overstate the capacity available to users.

For the failure drill we change just the selector of the [headless metrics Service](assets/phase-08/queue.yaml). Compare this with the selector mistake in section 8.1. This time the application Service still knows where both Pods live. The adapter reports the missing data as unavailable. A missing sample and an observed count of zero lead to different scaling decisions.


### What the clients and controller saw

![Six outstanding requests drove desired capacity to two. Both Pods stayed ready through the gap in telemetry. Capacity returned to one after a measured zero.](assets/phase-08/scaling.svg)

Read from left to right. The first row has a gap during the outage. The other two rows remain measurable because we can still ask the Deployment how many replicas it wants and how many are ready. [Regenerate this diagram](assets/phase-08/draw_scaling.py) from the [raw observations](../inference-results/phase08/autoscale.json).

| Seconds since launch | First observed milestone | What that tells us |
|---:|---|---|
| 0 | One ready Pod, zero outstanding requests | The HPA has a working baseline |
| 2.10 | Six outstanding requests | The adapter sees the burst. The controller still reports its earlier sample |
| 15.21 | HPA and Deployment both request two replicas | Desired capacity has changed |
| 17.28 | Two ready Pods and two traffic endpoints | Kubernetes now offers two destinations |
| 17.55 | The driver observes a reply from the added Pod | The second replica has served a request |
| 19.76 | Metrics lookup unavailable | The metrics selector now matches no Pods |
| 30.93 | HPA reports `FailedGetExternalMetric` | Its own reconciliation has encountered the outage |
| 49.45 | Clients finished draining | Direct checks on both Pods then found zero running and zero waiting |
| 69.29 | Metrics lookup returns zero again | We repaired discovery. The HPA still shows its previous error |
| 75.25 | One ready endpoint confirmed | Kubernetes reduced the target to one and the surviving Pod answered the final probe |

These times mark observations by a polling driver. One poll reads several objects in succession. We can establish the order in which the driver saw events, with only approximate timing for the underlying transitions. The 15-second scale-down window concerns recent recommendations. It does not impose a fresh 15-second wait after every restored metric. In this run we observed the return to one ready endpoint **5.96 seconds after measuring zero again**.

### Did the new replica help?

During the burst, a direct sample found one running and one waiting on A, plus one running and three waiting on B. The arithmetic explains why scaling up can help even if the chart still shows six outstanding requests. With one replica the other five clients can wait while one gets service. With two replicas the front of each queue can make progress at once. A client that finishes promptly submits more work, keeping the count high.

Of **170 burst requests**, all 170 returned HTTP 200 with the expected ID and text. A served 102 and B served 68. For the timing comparison we split the requests at the first reply from B on the in-cluster client's own clock, 17.184 seconds after its process started. The host's clock also covers launching that process and receiving the log line.

| Client window | Requests | Median time from send to full reply |
|---|---:|---:|
| Finished before the first reply from B | 38 | 2,711.74 ms |
| Started after that reply | 125 | 1,355.90 ms |

Seven requests crossed or touched the boundary at the recorded time resolution. They count toward successful replies and stay out of both medians. As a rough check, six clients cycling through one 450 ms server would take about 2,700 ms per turn under steady load. Three clients per server would take about 1,350 ms. Actual placement varied. This comparison covers a single run with synthetic delays and measures complete replies. It cannot estimate a GPU model's time to first token.

**The telemetry outage had a different effect from the selector failure in section 8.1.** The driver observed 74 verified burst replies from across both Pods after the HPA reported its error and before we repaired discovery. Even after the burst drained, the desired and ready counts stayed at two throughout the next 19.45 seconds of observation with no metric. A separate probe also succeeded during that interval. In this single-metric configuration the HPA lacked a basis to reduce capacity. The restored metric supplied one. Kubernetes recorded both resize events and the metric errors. The driver then removed its cluster and temporary image.

Check the [recalculated numbers](../inference-results/phase08/autoscale-summary.json) against [the assertions](assets/phase-08/check_scaling.py). If a repeat differs, inspect the latest external reading, the HPA's own sampled value, desired versus ready capacity and finally the identity on actual replies. This sequence tells you where progress stopped.

### Recompute the checks

Use the bundled evidence to retrace the exact chapter observations. Replace the directory with `"$E8"` for your own run. The checker verifies the recorder’s identity checks, recomputes counter totals, accepts a different Service distribution and includes cluster and plugin results only when present.

```bash
python3 "$P8/check_evidence.py" "$WORKBOOK_DIR/../inference-results/phase08"
python3 "$P8/check_evidence.py" "$E8"
```

[Open the checker](assets/phase-08/check_evidence.py) to see exactly which conditions were verified. A median over three configured delays is enough to demonstrate queueing in this lab. A production decision would also need tail latency, timeouts, workload variation and a target for goodput.

## 8.5 From these experiments to a complete deployment

We have followed requests through Envoy and an Endpoint Picker with a file that changed while the picker was running. In a separate experiment Kubernetes scaled a pool under load. The remaining integration question is **whether a live picker discovers each change in cluster membership in time to serve the next request**. A Kubernetes Gateway API deployment with an InferencePool can test that relationship.

### Optional upstream simulator stack

The [benchmark Kind workflow](https://github.com/llm-d/llm-d-benchmark/blob/main/docs/quickstart.md) is a separate exercise. The [scenario reviewed](https://github.com/llm-d/llm-d-benchmark/blob/main/config/scenarios/cicd/kind.yaml) specified simulator v0.8.2, a prefill role, a decode role, a model download and a harness. Its documented minimum is four container-runtime CPUs, 8 GiB of memory and Python 3.14+. It provisions tools such as Helm that the three small clusters did not need. The benchmark CLI and chart stack were not executed here.

Use a dedicated development environment for the installer. Retain the checkout revision and read its quickstart, since the scenario and flags can change. The script can install client tools and write to the current user's home directory. The previous disposable driver has already removed its clusters.

```bash
export BENCH="$PHASE8/llm-d-benchmark"
git clone --depth 1 https://github.com/llm-d/llm-d-benchmark.git "$BENCH"
git -C "$BENCH" rev-parse HEAD > "$E8/benchmark-revision.txt"
cd "$BENCH"
sed -n '1,209p' docs/quickstart.md
sed -n '1,220p' config/scenarios/cicd/kind.yaml
sed -n '1,245p' install.sh
```

After reviewing the matching installer, create a new Kind context scoped to a private scratch directory. Install the dependencies according to that revision. Keep the context guard on the operations. Execute the remaining commands in the same shell.

```bash
umask 077
export CLUSTER="pool-$(date +%s)"
export CTX="kind-$CLUSTER"
export KUBECONFIG="$(mktemp -d "$PHASE8/bench-XXXXXX")/config"
export NS="demo-pool"
export LLMDBENCH_WORKSPACE="$PHASE8/bench-results-$CLUSTER"
"$PHASE8/bin/kind" create cluster --name "$CLUSTER" --kubeconfig "$KUBECONFIG" --wait 180s
"$LAB_KUBECTL" --context "$CTX" get nodes -L kubernetes.io/arch
./install.sh
source .venv/bin/activate
llmdbenchmark --help
bench_lab() {
  test -n "$KUBECONFIG" && test -f "$KUBECONFIG" &&
    test "$("$LAB_KUBECTL" config current-context)" = "$CTX" &&
    llmdbenchmark --spec cicd/kind "$@"
}
bench_lab --dry-run standup -p "$NS"
```

Inspect the rendered plan in the workspace printed by the CLI. Confirm the namespace, PVC requests, CRDs, image references and resource limits. For every resolved image, inspect the published platform manifest with `docker buildx imagetools inspect` and the image reference. An ARM64 simulator cannot compensate for an incompatible gateway or workload image. The local source build in section 8.2 does not check the registry images.

```bash
bench_lab standup -p "$NS" --skip-smoketest
"$LAB_KUBECTL" --context "$CTX" -n "$NS" get pods,deployments,services,pvc
"$LAB_KUBECTL" --context "$CTX" api-resources | grep -Ei 'inferencepool|gateway|httproute|scaledobject'
bench_lab smoketest -p "$NS"
bench_lab run -p "$NS" -l inference-perf -w sanity_random.yaml
```

Follow one request from gateway to selected simulator. Match its ID to a routing trace and server log, then compare the requested and completed workload counts. Record any failures, incomplete Jobs or missing destination headers. In the rendered policy, identify the data producers, filters, score weights and final picker. Look for measured queue depth and matching-block estimates on each eligible endpoint. These details determine whether the example in section 8.3 applies.

#### Does the picker follow an InferencePool?

This is an **unrun extension**. The [scenario we read](https://github.com/llm-d/llm-d-benchmark/blob/main/config/scenarios/cicd/kind.yaml) asked for one prefill replica and one decode replica. A successful request through those two stages cannot test a choice between two equivalent destinations. Check your saved revision and the rendered resources before drawing a membership diagram.

Use the disposable context above. These reads assume that the cluster serves the [InferencePool API](https://github.com/kubernetes-sigs/gateway-api-inference-extension/blob/main/api/v1/inferencepool_types.go) and the Gateway API, and that the objects are in the test namespace. Check the rendered namespaces if the lists are empty. If the CRDs are absent, stop this extension.

```bash
pool_read() {
  test -n "$KUBECONFIG" && test -f "$KUBECONFIG" &&
    test "$("$LAB_KUBECTL" config current-context)" = "$CTX" &&
    "$LAB_KUBECTL" --context "$CTX" -n "$NS" get "$@"
}
pool_read httproutes.gateway.networking.k8s.io -o yaml
pool_read inferencepools.inference.networking.k8s.io -o yaml
pool_read pods -o wide --show-labels
```

Read the route's parent conditions for the current generation. Confirm acceptance and resolved references, follow its backend reference to the intended pool and match the pool's selector and target ports to the Pods. Identify its picker service and the discovery source that picker actually uses. If the picker follows a file, this is still the earlier file test.

In a separate disposable scenario, configure **two ready simulators with the same role and model** in the selected pool. Keep a dedicated eligibility label separate from the Deployment selector and Pod readiness. For example, include `lab-eligible=true` in the pool selector and both Pod templates, leaving that label out of any controller selector. If the controller would replace a Pod on a label change, fix the setup first.

| Change in the lab namespace | Evidence to save before the next change |
|---|---|
| Start with A and B eligible | Both Pod UIDs, addresses, picker candidate list and picker identity |
| Remove only B's eligibility label on the running Pod | A alone in discovery, B still ready with the same UID and reachable directly |
| Restore the label on that Pod | Both candidates again with the picker still running and no file edit |

At each stage send a fresh probe through the accepted route. Correlate its request ID in the gateway record, the picker decision and the simulator's received request and reply. Record the time you changed the label and the first time you observed the new candidates, including the polling interval. Bound the wait and report any timeout. A missing decision trace or an uncorrelated response leaves that step unverified. A healthy B can lose to A, so a series of replies from A alone cannot settle membership.

Before testing scaling, establish what the deployment actually installed. A list of API resources establishes which object types are available. Look for a configured autoscaler and its target in the workload namespace. An empty list of autoscalers cannot demonstrate scaling.

```bash
"$LAB_KUBECTL" --context "$CTX" -n "$NS" get hpa
"$LAB_KUBECTL" --context "$CTX" -n "$NS" get deployments \
  -o 'custom-columns=NAME:.metadata.name,DESIRED:.spec.replicas,READY:.status.readyReplicas'
"$LAB_KUBECTL" --context "$CTX" api-resources | grep -Ei 'inferencepool|scaledobject|scaledjob'
```

For scaling, [llm-d documents a KEDA path](https://llm-d.ai/docs/architecture/autoscaling) using Endpoint Picker metrics. Compare pending work, active concurrency and token backlog with available capacity. Record signal arrival, scaling decision, Pods pending, Pods ready, and the first request that the additional replica actually serves. Compare this with section 8.4, where the native HPA received simulator counters from our lab adapter. The KEDA integration uses a different signal path than our HPA adapter.

Collect bounded inventory before teardown. Avoid copying kubeconfigs and Secrets into the evidence directory.

```bash
"$LAB_KUBECTL" --context "$CTX" -n "$NS" get pods,deployments,services,pvc > "$E8/final-pool.txt"
bench_lab teardown -p "$NS"
test "$("$LAB_KUBECTL" config current-context)" = "$CTX" &&
  "$PHASE8/bin/kind" delete cluster --name "$CLUSTER" --kubeconfig "$KUBECONFIG"
```

### Real accelerators and prefill/decode separation

The [real-model quickstart](https://llm-d.ai/docs/getting-started/quickstart) reviewed for this chapter used the `release-1.1` guide and four NVIDIA GPUs across two replicas. This is a different deployment from the pinned plugin experiment. Check the release, model, hardware and image versions together before provisioning anything. We had no dedicated accelerator cluster for this extension.

1. Measure one real engine on the target hardware. Record model revision, quantization, prompt lengths, generation limits and concurrency.
2. Send the same workload through the pool. Check real model output, request identity, queue delay, TTFT, time per output token, failures and the fraction meeting the latency target.
3. Split prefill and decode only after that baseline works. Count KV payload bytes and transfer duration with connector telemetry. Compare them with [the Phase 7 estimate](phase-07-advanced-inference.md).
4. Include the cost of retries and of bringing capacity online. Retain a tested return path to the simpler topology.

## If the result surprises you

| Symptom | First useful check |
|---|---|
| The Go bridge reports a missing Pod IP | Use the supplied Python driver. Its isolated children supply a synthetic loopback identity required by the block-cache constructor. |
| The simulator shows no prefix counters | Check that a request reached that exact replica, KV simulation was enabled and the first metric update has arrived. |
| A second Pod is Ready but request headers show one Pod | Check several fresh connections, compare each Pod's counters and repeat after a bounded pause. |
| The HPA reports a missing metric | Inspect its condition and events, then check the adapter and the metrics discovery endpoints. A successful inference probe can coexist with missing telemetry. |
| Replies arrived but the proxy log has fewer entries | Check the log flush interval and join by request ID. Direct traffic to a simulator skips the proxy by design. |
| A Pod is Pending | Inspect CPU, memory, PVC and placement events before changing request policy. |
| The image does not start | Verify the resolved platform and executable permissions. A working Mac binary cannot run directly in a Linux Pod. |
| Pod names change during a test | Split counters by Pod UID. A new process can reset cumulative metrics. |
| One request fails during replacement | Keep the failure, identify the surviving endpoint and repeat a bounded probe after recovery. |

**Carry this into [Phase 9](phase-09-contribution-capstone.md).** When you say a model answered, identify the route, the endpoint, the evidence of generation and what happened when that endpoint disappeared. The strongest lesson from the first two clusters was how easily we could have counted ready replicas and missed where every request actually went.
