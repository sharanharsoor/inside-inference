# Inside inference | Lab record

**Local course, 29 December 2026.** Start here after a break. This is a record of experiments and their interpretation. The checkboxes in the chapters are personal comprehension checks. Executing a test does not certify anyone's understanding.

For a quick offline check run `python3 -B check_results.py` from this folder. The [checker](check_results.py) reads the adjacent saved evidence and runs no models or services. For an independent calculation, run `python3 -B rebuild_traces.py` with Python 3.10 or newer. It [rebuilds the reports](rebuild_traces.py) for SGLang scheduling, pressure and distributed routing using temporary copies. The [lab diagrams](assets/visuals/index.html) include source files for reuse.

## Follow a single question

An app asks a model for help. Sometimes the answer is wrong, sometimes it takes a second longer, and sometimes nothing comes back. Start at the last point where you have proof. Follow the links for the setup, predictions, commands, actual data and controls.

| Phase | Question | Evidence and next step |
|---|---|---|
| [0. Map the machine](phase-00-machine-and-request.md) | What is actually running? | [Host](../inference-results/phase00/host.json), [original ledger](../inference-results/phase00/port-ledger.md) and [repeat inventory](../inference-results/phase01/base.json). The original host was an Apple M4 Pro, 48 GiB, macOS 26.7.1. A listener lets us try a request. |
| [1. Operate the router](phase-01-operate-semantic-router.md) | Who remembers a conversation? | [Seven calls](assets/phase-01/receipts.md), repeated before, during and after changing the management listener. [Watch a staged CLI change become live](assets/phase-01/staging.md). Replaying a saved ID, supplying prior context and asking for new generation have different costs. |
| [2. Route a request](phase-02-semantic-router-internals.md) | Why did one model receive the question? | [Two real models, nine prompts, two explicit overrides](assets/phase-02/measured.md). Compare Vela with D3, then observe a wrong result from reusing a similar question. |
| [3. Generate tokens](phase-03-inference-foundations.md) | What work repeats? | [Tokenization](../inference-results/phase03/tokenization.json), [forward pass](../inference-results/phase03/first-forward.json), [QKV](../inference-results/phase03/qkv-inspection.json), [decode comparison](../inference-results/phase03/kv-decode-comparison.json), [timing](../inference-results/phase03/prefill-decode-timing.json) and [sampling](../inference-results/phase03/sampled-generations.json). The implementation has to schedule that work for many people. |
| [4. Serve concurrently](phase-04-vllm-engine.md) | Who waits when a prompt arrives? | [Two-request trace](../inference-results/phase04/batching.json), [1/2/4 concurrent users](../inference-results/phase04/concurrency.json), [512](../inference-results/phase04/cpu-512.json) and [1,024](../inference-results/phase04/cpu-1024.json) token budgets, [cancellation](../inference-results/phase04/cancel.json). What resource became available when the request ended? |
| [5. Manage KV state](phase-05-kv-cache.md) | Can we skip old work? | [Cache on/off](../inference-results/phase05/comparison.json), [active pressure](assets/phase-05/active-pressure.md), [process handoff](assets/phase-05/transfer.md) and [32 paired timing trials](assets/phase-05/transfer-timing.md). Now try the same question in another engine. |
| [6. Study SGLang](phase-06-sglang.md) | Which results survive a change of engine? | [Shared-prefix plan](../inference-results/phase06/comparison.json), [eviction](../inference-results/phase06/pressure/pressure-summary.json), [144 stream audit](../inference-results/phase06/stream-audit.json) and [constrained generation](../inference-results/phase06/schema/summary.json). Correct structure, answer quality and latency are separate outcomes. |
| [7. Change the computation](phase-07-advanced-inference.md) | Can less memory or fewer calls preserve useful output? | [KV precision](../inference-results/phase07/kv-precision.json), [draft verification](../inference-results/phase07/cached-draft.json) and [transfer estimates](../inference-results/phase07/transfer.json). Single-host measurements and analytical models have different scopes. |
| [8. Select a replica](phase-08-llm-d.md) | Where should the next request go? | [Stock Endpoint Picker](../inference-results/phase08/live-epp.json), [live membership change](../inference-results/phase08/live-membership.json), [stale prefix](../inference-results/phase08/live-prefix.json) and [autoscaling](../inference-results/phase08/autoscale.json). The picker and Kubernetes ran in separate experiments with simulated model servers. |
| [9. Diagnose the full path](phase-09-contribution-capstone.md) | Can we prove both routing decisions for a generated answer? | [Two real Qwen replicas, one model and a live picker](assets/phase-09/real-pool.md), plus [the original version compatibility incident](../inference-results/phase09/trace.json). The [six-case source replay](assets/phase-09/codec.md) explains why the old error did not warrant a new issue. |

## Four kinds of reuse

| Mechanism | Lookup identity | What a hit supplies | What still has to happen |
|---|---|---|---|
| Saved Responses object | Prior response ID | Exact prior record | A GET only reads. A linked POST still generates. |
| Answer cache | Configured namespace and exact or semantic lookup | Previously generated answer | Ensure the answer is still appropriate and current. |
| Active decoding KV | Same request and previously computed positions | Layer keys and values | Compute each new position, attend to the retained context, choose a token. |
| Reusable prefix KV | Compatible token prefix and engine cache identity | Previously computed prefix state | Process the suffix and generate an answer. A prediction of a hit can be stale. |

A file carrying compatible KV between processes is a transport and storage experiment. The live engine's own block manager is still responsible for its local allocation. The CPU transfer experiment used an explicit saved tensor bundle. It did not run an external LMCache service.

## Read these numbers together

- The same 38-position prompt and 12 generated tokens consumed 522 input positions with full recomputation and 49 newly processed positions with caching. The last emitted token had not yet gone back into the model. The totals count input positions, not measured FLOPs.
- In the 32-output-token CPU run, changing the prompt from 64 to 256 positions moved median prefill from 38.41 to 74.63 ms. The median of the trials' mean decode times moved from 11.67 to 13.31 ms. One new token still reads older keys and values. These two points do not identify an asymptotic curve.
- In the earlier Metal concurrency run, aggregate output increased from about 360 to 712 to 1,170 tokens per second while median full completion rose from 168 to 178 to 217 ms. Throughput and individual waiting time can both increase.
- In the paired CPU chunking test, the largest visible pause for the streaming request rose from a median 1,332 ms to 2,389 ms. The other request's median first text moved from 3,547 to 3,513 ms. Three trials per budget are too few to prefer the larger budget on that small difference.
- On the vLLM CPU warm-prefix case, 1,024 positions were reused and eight still needed computing. Median server TTFT moved from 2,566 to 43 ms. SGLang also reused 1,024 positions. The engine environments differed. Use each engine's own disabled control.
- In the SGLang pressure test, a 32-position shortage could evict a 96-position path. In vLLM a pool that held both prompts could still preempt one stream as answers grew. Different experiments expose different reasons to lose reusable work.
- In the two-replica prefix experiment the picker could report a perfect score even after a distractor displaced the simulator's cached state. That is why the engine's hit counter matters after the routing decision.

## Failure matrix

These are observations from specific test configurations. A status code alone is insufficient to diagnose another system.

| Symptom in this lab | Independent observation | Best next place to inspect |
|---|---|---|
| Second apply said unchanged | Pending receipt still present, old port healthy | Check the live endpoint again after activation |
| Router status unknown | Health and traffic still worked on the custom port | CLI probe and active endpoint |
| Saved-response GET returned 404 | The linked POST generated but storage was disabled for that turn | New response ID and retention policy |
| Chat returned a wrong invoice total with HTTP 200 | Changed number, no new backend call, reverse order reversed result | Answer-cache eligibility |
| HTTP 502 | Direct generation succeeded, response decoder named an unknown field | Wire contract at the router |
| HTTP 503 | Direct backend connection failed while management stayed healthy | Backend availability |
| HTTP 500 | Router chose the model, picker was stopped, no replica completed a call | Pool proxy and picker |
| No scale-down | Missing telemetry produced a failed metric condition | Metric source and discovery before assuming idle |

## Isolated router replay

Use this setup for the additional Phase 1, 2 and 9 experiments. Run one stack at a time. The workspace must be fresh. A stopped container can still own its name. Check ports before starting. These scripts target the tested Linux ARM64 Docker images on an Apple Silicon Mac with host loopback accessible to containers. The original isolated v0.4.0 CLI installation is covered in Phase 1.

```bash
export BOOK="$HOME/inference-learning-workbook"
export ROOT_LAB="$HOME/Projects/learning/inference-lab"
export SR_CLI="$ROOT_LAB/sr-from-scratch/.venv/bin/vllm-sr"
export PHASE3="$ROOT_LAB/inference-foundations"
export D3_LAB="$ROOT_LAB/decision-model-lab"
export VELA_DOMAIN="$ROOT_LAB/sr-routing-lab/models/Vela-1.0-Encoder-307M-Domain"
export QWEN_HF="$ROOT_LAB/engine-lab/models/qwen05-hf"
export VLLM_SR_STACK_NAME=deep-lab VLLM_SR_PORT_OFFSET=300
"$SR_CLI" --version
docker ps -a --filter name=deep-lab --filter name=pool9- --format '{{.Names}} {{.Status}}'
for port in 8380 8381 9199 9490 50351 6679 18001 18002 18010 18011; do
  lsof -nP -iTCP:"$port" -sTCP:LISTEN || true
done
```

If any names or ports are already in use, resolve the conflict before continuing. An empty listener check can return exit status 1. Leave unrelated services alone. Use an absolute path for `BOOK` if the archive was extracted elsewhere. Set `QWEN_HF` to the folder with the full BF16 Hugging Face model in your lab.

```bash
export RUN="$(mktemp -d "$ROOT_LAB/replay.XXXXXXXX")"
export XDG_STATE_HOME="$RUN/state" XDG_CACHE_HOME="$RUN/cache"
mkdir -p "$RUN/router" "$XDG_STATE_HOME" "$XDG_CACHE_HOME"
cd "$RUN/router" || exit 1
cp "$BOOK/assets/phase-01"/retention-808?.yaml .
lab_router_start() {
  "$SR_CLI" config validate --config "$PWD/$1" &&
  "$SR_CLI" serve --config "$PWD/$1" --replace-active-config \
    --target docker --runtime docker --minimal \
    --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
    --envoy-image envoyproxy/envoy:v1.35.3 --image-pull-policy never
}
```

For Phase 1 run `lab_router_start retention-8080.yaml` first. For the port change run `lab_router_start retention-8081.yaml`, then switch back with the first command. Run `"$SR_CLI" stop` in the same shell when finished. Normal shutdown can leave Docker volumes. The generated runtime folder can contain service credentials. Keep it separate from educational materials.

## Evidence boundaries

The early Mac traces are historical measurements. Additional tests ran locally on 29 December 2026. Apple GPU access was unavailable to the automated rerun. vLLM used its Linux ARM64 CPU image, SGLang used a pinned macOS CPU compatibility patch, and the SmolLM2 experiments used CPU PyTorch. Several processes shared the machine. These are controlled mechanism tests and illustrative timings, not a hardware leaderboard.

The hardware extensions remain open. GPU-specific kernels, real multi-GPU sharding, LMCache serving integration, GPU prefill/decode transfer, and an integrated Kubernetes InferencePool with a real GPU pool require their own environments. The HPA experiment used a small metrics adapter and simulated inference. The live CPU capstone used static file discovery. No paid cluster was provisioned and no upstream issue or pull request was filed.

For future writing, start with the wrong invoice, the 62 repeated positions or the picker outage. Show the expected observation first. Then show the trace that distinguishes two plausible explanations. Keep the machine, model, measurement boundary and negative control beside every result.

## Open the files behind a result

These are small places to start when your result differs. Read the program first, then compare the inputs and the saved observation. Some helpers expect to run inside a particular container or virtual environment.

- **Was a model involved?** Read the [single-backend fixture](assets/phase-01/fixture_backend.py) and the [offline Redis tests](assets/phase-01/test_redis_lab_offline.py). Compare them with the [live staging record](assets/phase-01/staging.md). An offline test can't tell you whether a local service is up.
- **Is the classifier ready?** The [container inspector](assets/phase-02/inspect_classifier_support.py) checks schema and files. Follow it with the model-ready event and the observed routing decision in [the routing lab](phase-02-semantic-router-internals.md).
- **Which Python environment am I using?** Compare [installed packages](assets/engine-labs/inspect_runtime.py) with [a small Metal operation](assets/engine-labs/check_metal_runtime.py). Neither requires a model download. Only the second exercises the device.
- **What did each server actually answer?** Look at the first exchange from [the Mac control](../inference-results/phase06/mac3-control/first.json) and [the CPU control](../inference-results/phase06/vllm-cpu/first.json). Check model identity and environment before comparing latency.
- **Is this a hardware measurement?** Read the [precision, speculation and transfer calculations](assets/distributed-labs/optimization_models.py) and [routing arithmetic](../inference-results/phase08/routing-arithmetic.json) as predictions. The live observations in the chapters state which equipment they used.
- **Did the worksheet survive an edit?** The [workbook validator](validate_workbook.py) checks the material on disk. The [manifest](../SHA256SUMS) lets you verify the lab copy before changing it.

### Which cache experiment did I open?

A reply that looks familiar might be a fresh call. Start at the launch record for your policy, read the reply IDs, then open the events. The file names distinguish the short controls from the longer invoice trials.

| Policy | Launch | Short control |
| --- | --- | --- |
| Off | [Startup](../inference-results/phase02/off-start.txt) | [Replies](../inference-results/phase02/off.json) and [events](../inference-results/phase02/off-events.jsonl) |
| Exact | [Startup](../inference-results/phase02/exact-start.txt) | [Replies](../inference-results/phase02/exact.json) and [events](../inference-results/phase02/exact-events.jsonl) |
| Semantic | [First startup](../inference-results/phase02/semantic-start.txt) and [relaxed startup](../inference-results/phase02/relaxed-start.txt) | [Name and negation trials](../inference-results/phase02/semantic-full.json) |

For the invoice series, compare [off](../inference-results/phase02/billoff17-start.txt), [exact](../inference-results/phase02/billexact17-start.txt), [semantic with 17 first](../inference-results/phase02/billsemantic17-start.txt) and [semantic with 18 first](../inference-results/phase02/billsemantic18-start.txt). Check the first prompt before interpreting which amount returned.
