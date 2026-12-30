# Phase 2: Understand and trace Semantic Router

[Index](README.md) | [Previous: operate the product](phase-01-operate-semantic-router.md) | [Next: inference fundamentals](phase-03-inference-foundations.md)

Follow one request from keyword to classifier to policy. The [worked comparison](assets/phase-02/measured.md) covers real generation, a shared Vela and D3 task and an answer-cache failure.

## Goal and boundaries

Predict the route and verify the actual backend. The first two backends are synthetic so we can count calls. The [second pair](assets/phase-02/measured.md) serves real Qwen and SmolLM2 models. See whether routing to the intended backend guarantees the right answer.

### Learning focus after the Phase 1 experiments

Phase 1 established the request path and configuration lifecycle. Our next focus is the routing decision itself. Start with Lab 2.1's deterministic policy as a baseline, then introduce a real learned routing signal or decision model supported by the pinned release and available hardware. Use the same labeled prompt set to compare correctness, ambiguous cases, thresholds and routing latency. A synthetic generation backend can identify which destination was selected while the routing model itself performs real inference.

First predict the destination. Next check whether the selected backend saw the request. Finally test the answer itself. These checks separate route correctness from answer correctness.

The [D3.1 Nano model card](https://huggingface.co/vllm-sr/d3.1-nano) specifies a newer Router integration. We used a separate CPU runtime for D3 and left the router on v0.4.0 for Vela. The comparison grades the policy result and the direct classification on seven clear cases. Two mixed cases remain open to interpretation.

Keep the layers distinct: a signal supplies evidence about a prompt; a decision applies policy; a selection algorithm chooses among eligible candidates. A learned model can supply routing evidence or selection depending on its implementation. The selected generation model produces the answer. vLLM is serving software for model inference, not itself a model or the Semantic Router policy.

### What is real in the first experiment?

Envoy and Semantic Router are the real services. The routing policy uses the handwritten `billing`/`invoice` keyword detector, not a learned classifier. Destinations A and B are Python HTTP responders whose fixed label reveals which endpoint received the request. Their `model` fields are aliases, and their token-usage fields are synthetic constants. Phase 1 used real Gemini generation; this first Phase 2 experiment deliberately isolates the routing boundary.

`model: auto` asks the Router to apply its configured policy. It does not imply a machine-learned choice or automatic model discovery. The configured keyword signal leads to a decision, the decision references a provider alias, and that alias maps to an explicit endpoint. Replacing A/B with real LLM servers would change answer generation while leaving the keyword rule unchanged. Introducing a learned signal changes the routing computation itself. These are separate experimental changes.

Keep the earlier `sr-learning` stack intact. This phase owns a different workspace and stack, `sr-routing`, using a host-port offset of `10000`. The existing CLI's offset implementation adds the offset to the configured **container port** for host publication. Keep listener `8899` in YAML; Docker should publish it as host `18899`. Management is host `18080` to container `8080`, metrics host `19190` to container `9190`, and external processing host `60051` to container `50051`. Verify bindings after launch. Do not add the offset twice.

```mermaid
flowchart LR
    Client[Client] --> Proxy[Envoy]
    Proxy <-->|Inspect and select| Router[Semantic Router]
    Proxy -->|Billing keyword| A[Fixture A]
    Proxy -->|Fallback| B[Fixture B]
    Router -.->|Optional answer lookup| Cache[Response cache]
```

An external-processing decision can change headers/model selection while Envoy remains the outgoing HTTP client. A signal detects a property, a decision chooses the matching policy, an algorithm chooses among eligible candidates, and a plugin performs configured work on the route. A keyword signal does not understand negation unless a rule explicitly models it.

## Entry checkpoint and workspace

Finish Phase 1's basic setup first. The following executable must exist and report `0.4.0`. If it differs, stop and record the difference instead of mixing latest documentation into this pinned configuration.

```bash
export SR_BOOK=$HOME/inference-learning-workbook
export INFERENCE_LAB=$HOME/Projects/learning/inference-lab
export SR_CLI="$INFERENCE_LAB/sr-from-scratch/.venv/bin/vllm-sr"
export SR_PY="$INFERENCE_LAB/sr-from-scratch/.venv/bin/python"
export PHASE2="$INFERENCE_LAB/sr-routing-lab"
export VLLM_SR_STATE_ROOT_DIR="$PHASE2"
export VLLM_SR_STACK_NAME=sr-routing
export VLLM_SR_PORT_OFFSET=10000
mkdir -p "$PHASE2/evidence"
cd "$PHASE2"
"$SR_CLI" --version
docker image inspect ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 envoyproxy/envoy:v1.35.3 \
  --format '{{json .RepoTags}} {{.Id}} {{.Os}}/{{.Architecture}}'
```

This inspection does not download images. If either is missing, use Phase 1's explicit image setup. Confirm our new ports are unoccupied:

```bash
"$SR_PY" - <<'PY'
import socket
for port in (18001, 18002, 18899, 18080, 19190, 60051):
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as error:
            raise SystemExit(f"STOP: port {port} unavailable: {error}")
        print(port, "available at this instant")
PY
```

Availability is a preflight observation, not a reservation. If `sr-routing` already exists from an earlier attempt, inspect its state and reuse its evidence directory deliberately. Do not kill whichever process happens to own a port.

## Lab 2.1: Two backends and one policy

### A. Start two identifiable backends

Our support assistant now needs a routing choice. We will initially assign billing/invoice prompts to A and other prompts to B. These responders stand in for generation backends and return their own label and POST count. This makes the actual destination visible before we add a learned routing model. Their token usage is synthetic protocol data, not measured tokenization.

The complete [fixture server source](assets/phase-02/fixture_backends.py) is retained with the workbook. Reading it does not start anything. Its runtime uses only Python's standard library; it starts two HTTP listeners and records backend identity, count, request hash and time in `fixture-calls.jsonl` under this phase's workspace. It does not call Gemini or another model.

Read it if you want to inspect the implementation, then start it in **Terminal A**:

```bash
less "$SR_BOOK/assets/phase-02/fixture_backends.py"
"$SR_PY" "$SR_BOOK/assets/phase-02/fixture_backends.py" --lab "$PHASE2"
```

Fixture A listens on 18001 and B on 18002. Confirm each listener and send requests. A bind failure reports the occupied port and closes constructed listeners without selecting a new port.

Keep Terminal A open. Binding on `0.0.0.0` lets the Docker VM reach the Mac fixture ports later; the temporary services listen on host interfaces while running. Use the synthetic prompts for this exercise and stop both with Control-C when finished. This first step does not start a new Router stack or change the Phase 1 stack.

### B. Create the Router configuration in Terminal B

Open a second terminal and repeat only the workspace `export` lines above, including `VLLM_SR_STATE_ROOT_DIR`, then change into the phase directory. Do not rerun the fixture-start block or the port-availability preflight: Terminal A now legitimately owns ports 18001 and 18002. Verify both fixture health endpoints before involving the Router:

```bash
curl --silent --show-error --max-time 5 http://127.0.0.1:18001/health
curl --silent --show-error --max-time 5 http://127.0.0.1:18002/health
```

Expected labels: A and B. Now write the complete policy. The larger priority gives the billing rule precedence; fallback matches every remaining request. Both routes initially disable answer caching.

The complete [routing configuration](assets/phase-02/config.routing.yaml) is preserved with the workbook. Its provider aliases connect `fixture-a` to port 18001 and `fixture-b` to 18002. The named `billing-marker` signal detects billing or invoice, and the billing decision selects A; the empty-condition fallback selects B. The `provider: vllm` binding uses the compatible HTTP API here; the actual endpoints are still our synthetic responders.

The two sides of a backend connection are configured separately. `fixture_backends.py` starts listeners on the Mac's ports 18001 and 18002. In the lab copy of `config.routing.yaml`, `providers.models[].backend_refs[].endpoint` tells the gateway those destination addresses. A decision references the alias in `modelRefs.model`, which matches a provider model's `name`; its backend reference supplies the address. Nothing discovers the port from the prompt. `host.docker.internal` addresses the Mac from inside the containers, where these Python responders are running.

The CLI generates Envoy upstream clusters from these provider definitions. To inspect the relevant address entries in the generated file mounted inside the running routing Envoy container:

```bash
docker exec sr-routing-vllm-sr-envoy-container \
  grep -nE -B 3 -A 3 'port_value:[[:space:]]*(18001|18002)' /etc/envoy/envoy.yaml
```

That inspects a file, not Envoy's in-memory state. The separately observed labeled A/B responses show actual delivery for the tested requests.

```bash
cp "$SR_BOOK/assets/phase-02/config.routing.yaml" "$PHASE2/config.routing.yaml"
"$SR_CLI" config validate --config "$PHASE2/config.routing.yaml"
```

This schema was reviewed against the installed v0.4.0 CLI's `KeywordSignal`, `Decision`, and `ResponseCachePluginConfig`. Current online main documentation may require different fields. If your pinned CLI rejects it, save the exact error and version; do not run a migration to another release just to silence validation.

The CLI accepted the configuration with one listener, one keyword signal, two models and two decisions. The CLI's `2 default` label counts top-level decisions outside Recipes. It does not mean two catch-all rules. Only our empty-condition fallback is the catch-all. The two response-cache plugin blocks are counted even though the supplied configuration sets both to disabled. Validation establishes accepted structure, not a routing result.

### C. Start and verify the isolated stack

```bash
export VLLM_SR_STACK_NAME=sr-routing
export VLLM_SR_PORT_OFFSET=10000
export VLLM_SR_STATE_ROOT_DIR="$PHASE2"
cd "$PHASE2"
"$SR_CLI" serve --config "$PHASE2/config.routing.yaml" \
  --replace-active-config --target docker --runtime docker --minimal \
  --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --envoy-image envoyproxy/envoy:v1.35.3 --image-pull-policy never
curl --include --silent --show-error --max-time 10 http://127.0.0.1:18080/health
docker inspect --format '{{.Name}} {{json .HostConfig.PortBindings}}' \
  sr-routing-vllm-sr-router-container sr-routing-vllm-sr-envoy-container
```

Expected: management HTTP 200 and the host/container mappings stated above. A source configuration is not proof of service readiness. If an image or model asset is missing, stop and record what the CLI requests. Do not repeatedly retry a large download without checking its size and destination.

Confirm that a process inside the Router container can reach each host fixture. This probe transfers only a health response:

```bash
docker exec -i sr-routing-vllm-sr-router-container python3 - <<'PY'
from urllib.request import urlopen
for port in (18001, 18002):
    with urlopen(f"http://host.docker.internal:{port}/health", timeout=5) as response:
        print(port, response.status, response.read().decode())
PY
```

If host health works but this fails, the failing boundary is VM-to-host networking. Check `host.docker.internal` support and fixture binding/firewall rules on the runtime in use. Altering the routing keyword cannot repair that network hop.

### D. Predict first, then send a labelled prompt set

Write predictions: “billing question” should choose A; “hello” should choose B; “this is not about billing” still contains the marker and should choose A. This is literal rule behavior, not semantic understanding.

```bash
cat > "$PHASE2/probe_routes.py" <<'PY'
import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

root = Path(os.environ["PHASE2"])
variant = os.environ.get("ROUTING_VARIANT", "routing")
call_log = root / "fixture-calls.jsonl"
def call_count():
    return len(call_log.read_text().splitlines()) if call_log.exists() else 0
cases = [
    ("billing", "auto", [{"role": "user", "content": "A billing question about invoice 7"}]),
    ("fallback", "auto", [{"role": "user", "content": "Hello there"}]),
    ("negated-marker", "auto", [{"role": "user", "content": "This is not about billing"}]),
    ("repeat-1", "auto", [{"role": "user", "content": "Explain invoice 42"}]),
    ("repeat-2", "auto", [{"role": "user", "content": "Explain invoice 42"}]),
    ("paraphrase", "auto", [{"role": "user", "content": "Describe invoice 42"}]),
    ("negation", "auto", [{"role": "user", "content": "Do not explain invoice 42"}]),
    ("changed-context", "auto", [{"role": "system", "content": "Use account B only"},
                                {"role": "user", "content": "Explain invoice 42"}]),
    ("explicit-model", "fixture-b", [{"role": "user", "content": "Explain invoice 42"}]),
]
records = []
for label, model, messages in cases:
    body = {"model": model, "messages": messages, "stream": False,
            "temperature": 0, "max_tokens": 32}
    request = Request("http://127.0.0.1:18899/v1/chat/completions",
                      data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    calls_before = call_count()
    start = time.perf_counter()
    try:
        with urlopen(request, timeout=30) as response:
            record = {"case": label, "status": response.status,
                      "headers": {k: v for k, v in response.headers.items() if k.lower().startswith("x-vsr-")},
                      "body": json.load(response), "elapsed_s": time.perf_counter() - start}
    except HTTPError as error:
        raise SystemExit(f"STOP: {label} HTTP {error.code}: {error.read().decode()}")
    record["fixture_post_delta"] = call_count() - calls_before
    records.append(record)
    print(label, record["body"]["choices"][0]["message"]["content"],
          "backend calls:", record["fixture_post_delta"], record["headers"])
destination = root / "evidence" / f"{variant}-{time.time_ns()}.json"
destination.write_text(json.dumps(records, indent=2))
print("Saved:", destination)
PY
export ROUTING_VARIANT=routing
"$SR_PY" "$PHASE2/probe_routes.py"
docker logs --tail 500 sr-routing-vllm-sr-router-container 2>&1 \
  | grep -F '"routing_decision"' | tail -n 12
```

Every successful uncached request should reach a fixture and increment its backend counter. Compare content labels, selected-decision/model headers, logs, and `fixture-calls.jsonl`. For `explicit-model`, record the actual release-specific behavior rather than assuming it always bypasses policy. A routing confidence score is not confidence in the fixture's answer.

The invoice request selected `billing-route`/`fixture-a` and returned `A synthetic response #2`. The greeting `Hello there.` selected `fallback-route`/`fixture-b` and returned `B synthetic response #1`. Both returned HTTP 200. The labels show which fixtures received the requests. Each counter counts POSTs to that fixture. The two replies alone cannot explain earlier increments.

Before introducing a learned routing model, predict these two boundary cases:

- `My card was charged twice for the same order. Can you help?` describes a billing issue but contains neither configured marker. The keyword policy should select fallback B.
- `Please ignore the word invoice and tell me a joke about cats.` contains a marker while requesting a general joke. The keyword policy should select A.

These are predictions about literal rule behavior, not measured outcomes or a claim that a learned classifier will necessarily do better. Compare the actual selected-decision/model headers with the fixture label. Then align a learned classifier's published taxonomy and a keyword baseline to the same labeled task before comparing quality.

The duplicate-charge prompt reached B at 18:09:06 UTC. The joke prompt containing “invoice” reached A at 18:09:38 UTC. Both returned HTTP 200 and the predicted fixture label. The keyword rule worked as configured even though it missed the intent of each request.

### Prepare the learned-model stage

Inspect the running Router image and any existing model assets before choosing weights. These commands read metadata without loading a model.

```bash
docker inspect --format 'Image tag={{.Config.Image}} Image ID={{.Image}}' \
  sr-routing-vllm-sr-router-container
docker exec sr-routing-vllm-sr-router-container sh -c '
  uname -m
  ls -lah /app/models
'
```

A candidate is the published [Vela Domain classifier](https://huggingface.co/vllm-sr/Vela-1.0-Encoder-307M-Domain), a trained 307M-parameter model with 14 subject domains. A CPU Transformers example on its card is not proof of compatibility with our pinned Router image. The installed CLI schema, actual image, model revision, labels and runtime must agree before activation. Source preparation found newer decision-model families in a different saved checkout; those examples must not be copied into this older schema unverified.

The keyword billing exercise and a fixed-taxonomy subject classifier are different tasks. Define an aligned task and prompt labels before comparing their quality. The A/B responders can remain observable destinations while the routing signal itself becomes learned.

The baseline inspection identified the running image as `v0.4.0`, image ID `sha256:f6037c06796d6b6f678b2289b4fd618c6fa22b1487b276241f9382f9557ac690`, with `aarch64` architecture and an empty `/app/models`. This is consistent with the keyword-only baseline. It does not establish which classifier architectures the image can load.

The next check reads the image's packaged classifier schema, static model defaults and native-library filenames. The helper uses Python's standard library and does not load models, download weights, read runtime credentials or change configuration. Keep the A/B fixture process running.

```bash
export SR_BOOK="$HOME/inference-learning-workbook"

docker exec -i sr-routing-vllm-sr-router-container python3 - \
  < "$SR_BOOK/assets/phase-02/inspect_classifier_support.py"
```

Look for `CanonicalCategoryModule` fields such as `model_ref`, `use_cpu` and `variant`, the domain classifier model reference, and native-runtime filenames. Their presence helps choose a compatible configuration; successful model initialization and routed requests are still required to demonstrate that the classifier works.

The 4 December probe found `/app/cli` and its schema. Domain settings included `model_ref`, `model_id`, `threshold`, `use_cpu`, `variant` and the legacy architecture selectors. The Router executable and the Candle and ONNX libraries were in their expected release paths. Python distribution metadata returned null for both queried package names despite the presence of the packaged CLI. This probe checked the files available for startup. It did not attempt classifier initialization.

### What the domain model would do

A domain classifier predicts the subject of the request. The [Vela-1.0-Encoder-307M-Domain model](https://huggingface.co/vllm-sr/Vela-1.0-Encoder-307M-Domain) has a fixed set of 14 subject labels. It is a trained encoder classifier, distinct from both the handwritten keyword rules and the A/B synthetic answering servers.

In this CPU experiment the Semantic Router process loads the weights through its native runtime. Envoy sends request content to that process over ExtProc. The classifier returns a subject prediction and score. The configured routing policy then decides which provider alias matches. The classifier itself does not know the Mac ports or what A/B mean.

The domain policy sends an accepted `computer science` match to `fixture-a` and other requests to `fixture-b`. It needs its own configuration. Both fixtures still produce synthetic responses, so the experiment measures learned routing and leaves answer quality open. The diagram source is in `assets/phase-02/learned-domain-routing.mmd`.

### Vela domain classification versus D3

Compare Vela 1.0 with [D3 / Decision 3.0](https://huggingface.co/vllm-sr/d3). Vela here predicts a fixed subject taxonomy. D3 supports configurable decision questions, including Choice, Yes/No and Score, with text and multimodal inputs. The D3 card reviewed for this exercise reports first place on the versioned Jev Decision Index 0.3.2 boards dated 12 October 2026. This is an attributed historical benchmark claim, not a rerun by us or verification of today's ranking. Jev Decision Index is the benchmark. A Jev model/service is a participant and a separate concept. The separate D3.1 Nano CPU exercise below tests subject choices. It does not reproduce the benchmark.

### Download the pinned Vela files

This step adds model assets to the Phase 2 workspace. It does not enable classification or change the running keyword policy. Keep the fixture server running. We use the published registry revision rather than moving `main`. The Hugging Face CLI in the lab venv was found with distribution metadata version 2.5.0. Its source supports positional filenames, `--revision`, `--local-dir` and `--dry-run`.

Set the paths explicitly in Terminal B:

```bash
export PHASE2="$HOME/Projects/learning/inference-lab/sr-routing-lab"
export SR_HF="$HOME/Projects/learning/inference-lab/sr-from-scratch/.venv/bin/hf"
export SR_MODEL_REPO="vllm-sr/Vela-1.0-Encoder-307M-Domain"
export SR_MODEL_REV="f6354f54adcf38770f635ad903be2b00577f6c11"
export SR_MODEL_DIR="$PHASE2/models/Vela-1.0-Encoder-307M-Domain"
```

Preview the four requested files and their download size. The earlier browser check could not retrieve metadata for this exact revision. Use the local preview to verify availability. If a file or revision is missing, record the error and stop without substituting another revision or disabling verification.

```bash
"$SR_HF" download "$SR_MODEL_REPO" \
  config.json tokenizer.json category_mapping.json model.safetensors \
  --revision "$SR_MODEL_REV" \
  --local-dir "$SR_MODEL_DIR" \
  --dry-run
```

If the preview resolves all four named files at this revision, download them:

```bash
"$SR_HF" download "$SR_MODEL_REPO" \
  config.json tokenizer.json category_mapping.json model.safetensors \
  --revision "$SR_MODEL_REV" \
  --local-dir "$SR_MODEL_DIR"
```

The weight file supplies learned parameters, `config.json` describes the architecture, `tokenizer.json` supplies text-to-token conversion, and `category_mapping.json` maps classifier output indices to category names. This downloads data, not Python model code. No model inference is invoked. A completed download still does not prove that the consuming native runtime can initialize it.

After a successful download, inspect the local file sizes, architecture fields and category mapping:

```bash
"$HOME/Projects/learning/inference-lab/sr-from-scratch/.venv/bin/python" - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["SR_MODEL_DIR"])
names = ("config.json", "tokenizer.json", "category_mapping.json", "model.safetensors")
for name in names:
    path = root / name
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"Missing or empty required file: {name}")
    print(f"{name}: {path.stat().st_size:,} bytes")
config = json.loads((root / "config.json").read_text())
print("Architecture metadata:", json.dumps({
    name: config.get(name)
    for name in ("model_type", "architectures", "num_labels", "id2label", "classifier_pooling")
}, indent=2))
print("Category mapping:")
print(json.dumps(json.loads((root / "category_mapping.json").read_text()), indent=2))
PY
```

Record the architecture and category mapping before activation. The next steps check the container mount, load the classifier under a separate domain policy and verify actual routes.

### Activate the learned domain route

The checkpoint inspection reported architecture `ModernBertForSequenceClassification` and the expected 14 category mappings. A read-only inspection of the downloaded model's `config.json` additionally found vocabulary 256,000, 22 layers, hidden size 768, 32,768 position capacity, YaRN scaling, and `classifier_pooling: cls`. These describe the checkpoint, not a successful native forward pass.

The [v0.4.0 domain normalization](https://raw.githubusercontent.com/vllm-project/semantic-router/v0.4.0/src/semantic-router/pkg/config/canonical_global.go) identifies its inherited local domain variant as mmBERT; the release accepts the explicit selector `mmbert32k`. Do not select the English ModernBERT loader merely from the Hugging Face architecture class name. Use `variant: mmbert32k` without also setting legacy selector booleans. Native initialization and observed routes remain necessary. Numerical parity of the native readout with the checkpoint's reference implementation has not been tested.

The prepared [domain configuration](assets/phase-02/config.domain.yaml) retains the A/B destinations and disables response retention and answer caching. Its changes are confined to the domain signal, matching decision, and local classifier settings:

- The `computer science` domain signal maps the model's published subject label to a routing condition.
- `computer-science-route` has priority 200 and selects `fixture-a` when the domain condition matches.
- `fallback-route` has priority 10 and selects `fixture-b` when the first decision does not match.
- `domain_classifier` references the downloaded model directory. Its mapping path names the downloaded category JSON.
- `use_cpu: true` selects CPU execution. `max_sequence_length: 512` bounds this short-prompt experiment; it is not a claim that the checkpoint has only 512-token capacity.
- `threshold: 0.5` is an initial acceptance setting, not an accuracy guarantee or a calibrated probability claim. `fallback_category: other` names a published category and does not mean every B response was predicted as other: math, law and every other nonmatching subject also use B.

The asset passed the installed CLI's JSON schema offline using PyYAML and jsonschema. No CLI entrypoint, model runtime, container command or service was executed in that check. Full CLI validation and native startup are separate checks.

In Terminal B, establish the routing stack identity, copy the separate candidate, and validate it. The original `config.routing.yaml` remains the keyword baseline:

```bash
export SR_BOOK="$HOME/inference-learning-workbook"
export PHASE2="$HOME/Projects/learning/inference-lab/sr-routing-lab"
export SR_CLI="$HOME/Projects/learning/inference-lab/sr-from-scratch/.venv/bin/vllm-sr"
export VLLM_SR_STACK_NAME=sr-routing
export VLLM_SR_PORT_OFFSET=10000
export VLLM_SR_STATE_ROOT_DIR="$PHASE2"
cd "$PHASE2"

cp "$SR_BOOK/assets/phase-02/config.domain.yaml" "$PHASE2/config.domain.yaml"
"$SR_CLI" config validate --config "$PHASE2/config.domain.yaml"
```

Stop if validation fails. Before startup, confirm the current Router sees the four files through its models directory bind mount:

```bash
docker exec sr-routing-vllm-sr-router-container \
  ls -lh /app/models/Vela-1.0-Encoder-307M-Domain
```

If that directory or required files are absent, stop and inspect the mount instead of restarting with missing assets. Source inspection maps a plain configuration's sibling `models` directory to `/app/models`. Verify this mapping in the running container.

After validation and file visibility succeed, start this stack using the learned configuration and the same pinned images:

```bash
"$SR_CLI" serve \
  --config "$PHASE2/config.domain.yaml" \
  --replace-active-config \
  --target docker --runtime docker --minimal \
  --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --envoy-image envoyproxy/envoy:v1.35.3 \
  --image-pull-policy never
```

This updates the `sr-routing` stack. Its learned weights should now be initialized by the native Router; A/B fixture processes remain running in Terminal A. `--minimal` controls auxiliary services and is not the setting that enables the classifier. Do not assume a successful CLI exit alone proves classifier inference.

Inspect initialization evidence:

```bash
docker logs --tail 600 sr-routing-vllm-sr-router-container 2>&1 \
  | grep -iE 'domain|category|mmbert|classifier|error|failed' \
  | tail -n 40
```

Look for successful native classifier initialization and investigate any loader, missing-tensor, tokenizer, mapping, or runtime error before continuing. Filename mentions alone are insufficient. First CPU initialization may take longer than the keyword-only startup; no startup duration has been measured here.

The startup logs show `category_classifier_init_started` with 14 classes, followed by `model_binding_ready` for `domain_classifier` using Candle, `mmbert32k`, CPU float32, and an effective 512-token limit. Initialization completed at 19:29:44.051 UTC on 3 December. The binding reached its ready state. These logs cannot show the classification of an individual request or establish numerical parity with the reference runtime. A tool-selection embedding-provider warning refers to a separate fallback. The static and RL selector initialization messages indicate construction, not which selector served a request or whether learning occurred.

Here `serve --config config.domain.yaml --replace-active-config` asks the CLI to bring the chosen stack up with that configuration, replacing the prior active configuration. Runtime startup consumes the classifier settings and model files; it does not train the model. Reading or validating a candidate alone would not activate it. Check the management endpoint before the first route probes:

```bash
curl --include --silent --show-error --max-time 10 \
  http://127.0.0.1:18080/health
```

Once startup is healthy, send two short labeled probes. Their route choices are predictions to test, not guaranteed classifier outputs. The first should use A for computer science; the second should use B for math:

```bash
curl --include --silent --show-error --max-time 90 \
  -H 'Content-Type: application/json' \
  --data '{"model":"auto","messages":[{"role":"user","content":"Explain how a hash table handles collisions and why lookup is often O(1)."}],"stream":false,"max_tokens":32}' \
  http://127.0.0.1:18899/v1/chat/completions

curl --include --silent --show-error --max-time 90 \
  -H 'Content-Type: application/json' \
  --data '{"model":"auto","messages":[{"role":"user","content":"Find the derivative of x squared with respect to x."}],"stream":false,"max_tokens":32}' \
  http://127.0.0.1:18899/v1/chat/completions
```

Record `x-vsr-selected-decision`, `x-vsr-selected-model`, routing latency and the A/B reply. The `static` selection algorithm can still appear: a learned domain signal supplies evidence while each selected decision has one generation candidate. A/B token counts are still synthetic. A match on these probes would establish only their observed routing behavior, not model-wide accuracy or reference-runtime parity.

Management health returned HTTP 200 on host 18080. At 19:35:45 UTC on 3 December, the hash-table question selected `computer-science-route` / `fixture-a`, reported 63.405 ms routing latency, and returned `A synthetic response #4`. At 19:35:52 UTC, the derivative question selected `fallback-route` / `fixture-b`, reported 73.414 ms routing latency, and returned `B synthetic response #4`. Both requests returned HTTP 200 and `static` candidate selection. These are two successful predicted route outcomes, not a classifier-wide accuracy result.

The selected-confidence headers were 1.0000 and 0.0000 respectively. Do not interpret them as proof of 100 percent correctness or failure to classify the math question. The fallback destination alone does not reveal whether the predicted subject was math, another category, or below the accepted threshold. Inspect the pinned implementation or classifier logs before attributing the header to the raw model score. Reported routing latency also includes routing work beyond any neural forward pass; two requests are not a performance benchmark.

Source follow-up: [the v0.4.0 response header builder](https://raw.githubusercontent.com/vllm-project/semantic-router/v0.4.0/src/semantic-router/pkg/extproc/processor_res_header_mutation.go) emits `VSRSelectedDecisionConfidence`; [decision finalization](https://raw.githubusercontent.com/vllm-project/semantic-router/v0.4.0/src/semantic-router/pkg/extproc/req_filter_classification_runtime.go) assigns that field from the decision engine's `result.Confidence`. This confirms the header is the final decision confidence field. It does not establish that it equals the raw Vela prediction probability for these requests.

Match the request IDs from the most recent domain, classification and routing events to the Envoy access log.

```bash
docker logs --tail 1000 sr-routing-vllm-sr-router-container 2>&1 \
  | grep -iE 'category|domain|classified|routing_decision' \
  | tail -n 40

docker exec sr-routing-vllm-sr-envoy-container \
  tail -n 5 /var/log/envoy_access.log
```

These are read-only log inspections and do not issue a new model request. Startup model names show initialization, not per-request predictions. Look for events around the two request times and shared request IDs. A category score may not be emitted at the configured log level; absence of such a line is not proof that inference did not run.

For request `<derivative-request-id>`, the routing and Envoy logs show `fallback-route` / `fixture-b`, followed by delivery to `host.docker.internal:18002` with HTTP 200. This correlates the derivative request across both services. A later request `<later-request-id>` reports `domain_signal_ms: 56.448`, total signal time 57 ms, routing time 61 ms, and the same B destination. The later record lacks a prompt. Its timing cannot be attributed to the derivative request. Domain-signal timing is not a raw class label or an isolated neural-forward measurement.

### Make an accepted math match distinguishable from fallback

A request can reach B for several reasons. To separate an accepted math prediction from a fallback, add a named math signal and decision while keeping the trained checkpoint fixed.

- Accepted computer science match: `computer-science-route` selects A.
- Accepted math match: `math-route` selects B.
- Neither configured subject rule matches: `fallback-route` selects B.

This demonstrates three decisions with two destinations. A backend alias alone is insufficient to explain why it was selected. The decision header can now distinguish math from fallback, although it still does not expose all 14 raw probabilities.

The prepared [math-route configuration](assets/phase-02/config.domain.math.yaml) adds only a `math` domain signal and priority-150 decision selecting `fixture-b`. The original computer-science decision remains priority 200, fallback priority 10, and the Vela model settings remain the same. It passed the installed CLI JSON schema offline. The offline check left the live configuration and services unchanged.

Source research found that `/api/v1/diagnostics/classify/intent` evaluates configured signals and decisions, and `return_probabilities` can contain a single resolved result rather than the full class vector. Do not promise that this convenience API exposes raw Vela math predictions. A newer checkout has typed prepared-model diagnostics, but support in this pinned image was not established. The named math route is a clear supported-config experiment here.

In the same Terminal B, with the Phase 2 variables from the entry checkpoint:

```bash
cp "$SR_BOOK/assets/phase-02/config.domain.math.yaml" "$PHASE2/config.domain.math.yaml"
"$SR_CLI" config validate --config "$PHASE2/config.domain.math.yaml"
```

Stop on validation failure. If valid, activate this candidate in the routing stack while leaving the fixture server running:

```bash
export VLLM_SR_STACK_NAME=sr-routing
export VLLM_SR_PORT_OFFSET=10000
export VLLM_SR_STATE_ROOT_DIR="$PHASE2"

"$SR_CLI" serve \
  --config "$PHASE2/config.domain.math.yaml" \
  --replace-active-config \
  --target docker --runtime docker --minimal \
  --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --envoy-image envoyproxy/envoy:v1.35.3 \
  --image-pull-policy never
```

After successful startup, repeat the same derivative request. The prediction is now `math-route` / `fixture-b`. A history question should remain `fallback-route` / `fixture-b`; this is a prediction to test, not a guaranteed model result:

```bash
curl --include --silent --show-error --max-time 90 \
  -H 'Content-Type: application/json' \
  --data '{"model":"auto","messages":[{"role":"user","content":"Find the derivative of x squared with respect to x."}],"stream":false,"max_tokens":32}' \
  http://127.0.0.1:18899/v1/chat/completions

curl --include --silent --show-error --max-time 90 \
  -H 'Content-Type: application/json' \
  --data '{"model":"auto","messages":[{"role":"user","content":"Who was the first emperor of the Roman Empire?"}],"stream":false,"max_tokens":32}' \
  http://127.0.0.1:18899/v1/chat/completions
```

Compare selected decision and model separately. If the derivative changes to `math-route` while still reaching B, that is evidence of an accepted configured math match. It does not show a new ability learned during this configuration change or reveal the full score distribution. If it remains fallback, inspect the candidate's activation and classifier evidence rather than assuming a code bug.

On 4 December at 05:37:26 UTC, the derivative question returned HTTP 200 with `math-route`, `fixture-b`, confidence header 0.9990, reported routing latency 73.112 ms, and `B synthetic response #6`. At 05:37:44 UTC, the Roman-emperor question returned HTTP 200 with `fallback-route`, `fixture-b`, confidence header 0.0000, routing latency 74.374 ms, and `B synthetic response #7`. This confirms the intended policy distinction for those requests. It does not establish the raw history label or model-wide classification accuracy. The record lacks separate startup and full CLI validation logs for this change.

### Different wording and mixed subjects

Keep the 14-subject classifier, three configured decisions and two synthetic destinations fixed. Test the effect of phrasing with two paraphrases and one mixed-subject prompt. These requests need no restart, new weights or credentials.

First, a different computer-science request. Hypothesis: `computer-science-route` / A.

```bash
curl --include --silent --show-error --max-time 90 \
  -H 'Content-Type: application/json' \
  --data '{"model":"auto","messages":[{"role":"user","content":"A loop keeps executing even though I expect it to finish. How should I investigate the stopping condition?"}],"stream":false,"max_tokens":32}' \
  http://127.0.0.1:18899/v1/chat/completions
```

Second, ask about the same mathematical operation without saying derivative. Hypothesis: `math-route` / B. This is a limited wording probe, not a proof that no lexical features influenced the classifier.

```bash
curl --include --silent --show-error --max-time 90 \
  -H 'Content-Type: application/json' \
  --data '{"model":"auto","messages":[{"role":"user","content":"For y = x squared, what is its instantaneous rate of change at x = 3?"}],"stream":false,"max_tokens":32}' \
  http://127.0.0.1:18899/v1/chat/completions
```

Third, mix programming with mathematics. There is no single predefined correct label for this teaching example. Observe which decision wins and discuss what the application's policy should prefer. A selected route does not itself establish that the chosen backend could answer the request well.

```bash
curl --include --silent --show-error --max-time 90 \
  -H 'Content-Type: application/json' \
  --data '{"model":"auto","messages":[{"role":"user","content":"Write a Python function that computes the derivative of x squared."}],"stream":false,"max_tokens":32}' \
  http://127.0.0.1:18899/v1/chat/completions
```

Compare the selected decision and backend for each request. All answers remain synthetic fixture markers. The first two have stated routing hypotheses. The mixed prompt is exploratory, not an accuracy test. An aligned keyword control and current Decision-model comparison should use a common task and stated labels rather than comparing the old billing baseline with this subject taxonomy.

On 4 December, the loop question at 06:04:20 UTC selected `computer-science-route` / A with confidence header 1.0000 and reported routing time 98.963 ms. The rate-of-change paraphrase at 06:04:31 UTC selected `math-route` / B with header 0.8562 and routing time 80.564 ms. The mixed Python/derivative request at 06:04:37 UTC selected `computer-science-route` / A with header 0.8392 and routing time 75.022 ms. All returned HTTP 200 and `static`. The first two hypotheses matched. The mixed example records a choice rather than a uniquely correct class. These individual times do not establish latency causes or a benchmark ranking.

### Multiple subject matches versus multiple backend calls

Could the mixed prompt select both computer science and math? Both subjects belong to one Vela classifier. A and B are separate synthetic destinations. Even if several subjects apply, the routing policy still determines how many generation calls to make.

The downloaded checkpoint's configuration declares `problem_type: single_label_classification`. Its classification output can still include scores across all 14 labels. A score distribution over alternative subjects is different from independent yes/no judgments that both programming and mathematics are required. Do not interpret the selected-decision header 0.8392 as 83.92 percent programming and 16.08 percent math; it neither exposes the full class distribution nor describes topic proportions.

The newer checkout's `category_classifier.go` contains `matchDomainCategories`, which can return multiple declared domain matches. It uses top-only matching under low uncertainty and threshold-based matching of several class scores under other uncertainty levels. Rules grouping several labels use their maximum eligible score. The original source review could not retrieve the exact v0.4 category-matching implementation. The pinned image has no recorded multiple-match test. Keep the shared threshold at 0.5 for this exercise. Lowering it would not guarantee two matches.

Even when several rules match, the normal routing decision engine chooses a winning decision, after which model selection chooses a backend. The configured decisions each have a single candidate. Calling A and B, comparing or combining their results, or having one verify the other requires an explicitly designed workflow and response policy. This can be sequential or parallel. Adding two subjects does not define that workflow. It is also possible for one capable real LLM to perform both coding and mathematics, so subject count is not required backend count.

One open [D3 experiment](https://huggingface.co/vllm-sr/d3.1-nano) would ask independently whether the request needs programming and whether it needs mathematics. Both judgments could be positive. The application would still need a policy for acting on them. This exercise leaves the threshold unchanged and does not test independent judgments or fan-out.

## Continue the main path: direct Decision-model inference

The next question is whether a configurable task can distinguish the same subjects. Keep fan-out as a separate design question. The follow-up uses a single choice for each example.

### Why move from Vela to a direct Decision model?

We observed Vela's fixed subject taxonomy driving a configured route. Next inspect a model that accepts the decision question and candidate meanings as input. Our support-application story remains the same: decide what work a message needs before asking a generation backend to answer it. The first new experiment will use one short text and one choice question. Vision, fan-out and benchmarking tours are optional rather than prerequisites.

We will start directly in native Mac Python so the structured model output is visible without introducing HTTP or another routing stack. This is a model reference-runtime experiment, not a claim about the performance of a production engine. The existing v0.4 CLI environment remains the baseline; the new dependencies go in a separate `decision-model-lab/.venv`.

The [d3.1-nano](https://huggingface.co/vllm-sr/d3.1-nano) lab uses revision `2235850e24a41221d669e87578e87f845dd3388b`. The package includes the backbone and readout weights. The [nine saved predictions](../inference-results/phase02/d3.json) show a direct CPU run.

Source checks found an implemented CPU path. [The model loader](https://huggingface.co/vllm-sr/d3.1-nano/blob/2235850e24a41221d669e87578e87f845dd3388b/modeling_d3.py) fixes a BF16 backbone with FP32 readout and rejects a float32 backbone override. [The runtime](https://huggingface.co/vllm-sr/d3.1-nano/blob/2235850e24a41221d669e87578e87f845dd3388b/d3_runtime.py) supports CPU reference operations without optional GPU kernel extensions. Do not call `.float()` or install GPU kernel requirements unchanged to make it fit.

### Decision-model checkpoint 1: isolated environment

Open Terminal C. The [requirements file](assets/phase-02/decision-model/requirements-macos-cpu.txt) pins PyTorch 2.12.1 with torchvision 0.27.1, an [official OSX pairing](https://pytorch.org/get-started/previous-versions/), and Transformers 5.17.0 from the model card. The auxiliary dependency versions resolved by uv will be recorded after installation. Availability of native ARM64 wheels is not evidence that the complete model works.

```bash
export D3_LAB="$HOME/Projects/learning/inference-lab/decision-model-lab"
export SR_BOOK="$HOME/inference-learning-workbook"
mkdir -p "$D3_LAB/evidence"
cd "$D3_LAB"

if [ -e "$D3_LAB/.venv" ]; then
  "$D3_LAB/.venv/bin/python" --version
else
  uv venv --python 3.12 "$D3_LAB/.venv"
fi
```

The guard avoids replacing an existing environment. If that environment has the wrong Python version or earlier unrelated packages, stop and inspect its origin before changing it. This setup never activates a shell environment; every later command names the exact interpreter.

Read the dependency list, then install it into the new environment:

```bash
cat "$SR_BOOK/assets/phase-02/decision-model/requirements-macos-cpu.txt"

uv pip install --python "$D3_LAB/.venv/bin/python" \
  -r "$SR_BOOK/assets/phase-02/decision-model/requirements-macos-cpu.txt"
```

If installation fails, stop and retain the error. Do not change the old CLI environment or substitute CUDA/Linux wheels on the Mac. The CPU teaching lane intentionally does not install flash-linear-attention, causal-conv1d or mamba-ssm GPU extensions.

Now run the [environment check](assets/phase-02/decision-model/check_environment.py). It imports the installed dependencies and multiplies two tiny BF16 matrices on CPU. BF16 is a 16-bit numerical format used by this model implementation. The check loads no model weights or custom model repository code, and calls no service. A successful matrix operation establishes only that operation and those imports, not the complete model's operator coverage or performance.

```bash
"$D3_LAB/.venv/bin/python" \
  "$SR_BOOK/assets/phase-02/decision-model/check_environment.py"
```

After the check succeeds, record the actual resolved environment:

```bash
uv pip freeze --python "$D3_LAB/.venv/bin/python" \
  > "$D3_LAB/evidence/python-environment.txt"
```

Save the environment check before you download the pinned model artifacts and inspect the first direct decision result. The loader's `trust_remote_code=True` executes the model package's implementation, so that later step must retain the selected revision and local identity record. No new service port is introduced by this environment checkpoint.

The 6 December run used native Python 3.12.15 on macOS 26.7.1 ARM64. Torch 2.12.1, torchvision 0.27.1, Transformers 5.17.0, accelerate 1.16.0 and safetensors 0.8.0 imported successfully. The tiny CPU BF16 multiplication returned the expected 2-by-2 matrix of 2.0 values. The environment-freeze command reported no error. Its output file was not independently inspected. This completes the environment checkpoint, not full model readiness.

### Decision-model checkpoint 2: download the pinned package

The libraries supply the machinery. The downloaded parameters and implementation supply this model. Unlike the four-file native Vela experiment, this Decision package includes a backbone, a separate decision readout, tokenizer/processor files, custom Python helpers and a runtime manifest. Download the complete pinned package so the native package verifier can check all its runtime files. The published tree reviewed on 4 December reports about 4.45 GB.

The [download helper](assets/phase-02/decision-model/download_model.py) uses Hugging Face `snapshot_download` with exact revision `2235850e24a41221d669e87578e87f845dd3388b` and public access (`token=False`). It does not execute the downloaded model code. After download completion and basic required-file checks it records the model identity under `evidence/model-identity.json`, explicitly marking the package downloaded but not model-tested. Interrupted downloads can be resumed with this same pinned command; do not silently substitute moving main.

In Terminal C:

```bash
export D3_LAB="$HOME/Projects/learning/inference-lab/decision-model-lab"
export SR_BOOK="$HOME/inference-learning-workbook"

"$D3_LAB/.venv/bin/python" \
  "$SR_BOOK/assets/phase-02/decision-model/download_model.py" \
  --lab "$D3_LAB"
```

Stop on a download or package error and retain the output. Files merely existing does not establish that the model can initialize or answer a decision question.

### Decision-model checkpoint 3: one direct decision

We will reuse the hash-table input from the Vela experiment. The question and candidate meanings are now explicit model inputs:

- State: the hash-table question.
- Question: choose the primary subject needed to fulfill the request.
- Candidates: computer science, math, and other subjects.
- Expected learning outcome: inspect the model's returned choices/scores directly, before mapping any result to A or B.

This is a three-way operational subject choice, not a reproduction of Vela's complete 14-label evaluation. Our hypothesis for the hash-table question is computer science; correctness is not enforced by the script. The model is asked to classify the requested work, not generate a hash-table explanation. The synthetic fixtures are not involved in this direct call.

The [first-decision helper](assets/phase-02/decision-model/run_first_decision.py) reads the saved identity, requires the decision wrapper configuration and both weight files, and enables Hugging Face offline mode before importing Transformers. It loads the local package with `device="cpu"`, `batch_size=1`, `local_files_only=True`, `trust_remote_code=True` and `verify="full"`. The last option asks the model package to verify its manifest including full weight hashes. The trust flag permits its published implementation to run; this is an actual local model operation. Static preparation reviewed accessible public loader/runtime sources, not a complete security or numerical-parity audit of the pinned package.

Keep the model's BF16 backbone and FP32 readout as implemented. Do not request a float32 backbone override or call `.float()`; the loader rejects that override. Offline loading prevents inner Hugging Face loaders from fetching another model version. No HTTP listener or generation backend is started by this helper.

After the download succeeds, run:

```bash
"$D3_LAB/.venv/bin/python" \
  "$SR_BOOK/assets/phase-02/decision-model/run_first_decision.py" \
  --lab "$D3_LAB"
```

The helper prints initialization time separately from the first `system_one` call, then the actual `answers` object. It saves the input, question, identity, returned answers and timing scopes in a timestamped evidence JSON. Initialization includes manifest verification and weight loading. The first-call wall time includes the runtime's text preparation and scoring; it is not pure neural-forward latency or an engine benchmark. A single successful answer establishes this tested request, not all model capabilities.

If loading or scoring fails, retain the exact exception and stop before changing dtype, model pin or environments. The tiny BF16 environment check does not cover every operator in the full model.

On 6 December the download reported 30 files and reconstruction of 4.45 GB. The model loaded 617 weight entries and reported initialization, including verification, of 2.966 seconds. Its first `system_one` call took 8.644 seconds. The returned subject choice was computer science, with candidate probabilities 0.9979262572720168 for computer science, 0.000929787659163081 for math, and 0.0011439550688200936 for other. A separate `confidence` field was 0.9851536945608808. Keep these fields separate. Neither measures model-wide accuracy. The saved result path was reported as `evidence/first-decision-20261206T143358693351Z.json`. This is actual Mac CPU inference evidence for one request, not an optimized-engine performance result.

### Understand the optional-kernel warnings, then continue

The successful run warned that `causal_conv1d_fn` and `chunk_gated_delta_rule` fell back to PyTorch reference implementations because optional packages were absent. This establishes that those fallback paths completed this request. A kernel is an implementation of a numerical operation, not another model or extra learned capability. A specialized kernel can run the intended operation more efficiently, with ordinary floating-point implementation differences; its absence here did not remove a model layer.

The downloaded configuration names the Qwen3.5 architecture and includes both linear-attention and full-attention layers. The installed Transformers source calls the short convolution and Gated DeltaNet recurrence in its linear-attention path. This is why these particular warnings appear in this Decision-model experiment.

- [`flash-linear-attention`](https://github.com/fla-org/flash-linear-attention) supplies efficient implementations for linear/recurrent attention mechanisms, including Gated DeltaNet. Its `chunk_gated_delta_rule` operation accelerates the recurrent state computation used here. It is a separate project from FlashAttention, which accelerates conventional softmax attention, and from PagedAttention, which concerns paged attention/KV execution. These names do not denote interchangeable packages.
- [`causal-conv1d`](https://github.com/Dao-AILab/causal-conv1d) supplies specialized causal depthwise one-dimensional convolution kernels. Each feature channel mixes a short neighborhood of sequence positions using the current and preceding positions, without looking ahead in that convolution. The installed reference implementation uses grouped PyTorch `conv1d`. Do not extend the convolution's local causality into an unsupported claim about every attention path in the whole model.

For this Mac CPU lab, keep the successful reference implementation. The [current FLA installation table](https://github.com/fla-org/flash-linear-attention/blob/main/INSTALL.md) lists several accelerator backends and a CPU extra, but explicitly describes CPU Triton as import-only and lists no Apple Metal/MPS backend. A CPU extra is therefore not evidence of a drop-in optimized Mac kernel for our runtime. The causal-conv1d project targets CUDA and documents AMD/ROCm support; no Metal installation path is established here.

The pinned local `d3_runtime.py` checks which functions Transformers bound and rejects CPU execution when it finds FLA/causal-conv1d GPU kernel bindings. Installing those optional extensions into this working environment could therefore prevent CPU initialization. There is no kernel-installation assignment for this checkpoint. An actual optimized-kernel experiment belongs in the later hardware-specific inference phase, with a separate compatible GPU environment and measured correctness/performance.

The first-call duration does not tell us how much either kernel would save on a GPU. No profiler breakdown, optimized comparison or numerical-parity test was run. These warnings are a useful connection between model architecture and execution implementation; keep that concept and continue the core inference path rather than turning this into a package-installation detour.

## Optional Lab 2.2: Cache correctness before cache speed

### A. Enable exact answer reuse

Keep fixtures running. Generate a separate config so the no-cache control remains available:

```bash
"$SR_PY" - <<'PY'
import os
from pathlib import Path
import yaml
root = Path(os.environ["PHASE2"])
config = yaml.safe_load((root / "config.routing.yaml").read_text())
config["global"]["stores"]["response_cache"]["enabled"] = True
for decision in config["routing"]["decisions"]:
    decision["plugins"] = [{"type": "response_cache", "configuration": {
        "enabled": True, "mode": "exact", "scope": "global", "ttl_seconds": 120}}]
(root / "config.exact-cache.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
PY
"$SR_CLI" config validate --config "$PHASE2/config.exact-cache.yaml"
"$SR_CLI" serve --config "$PHASE2/config.exact-cache.yaml" \
  --replace-active-config --target docker --runtime docker --minimal \
  --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --envoy-image envoyproxy/envoy:v1.35.3 --image-pull-policy never
curl --silent --show-error --max-time 10 http://127.0.0.1:18080/health
export ROUTING_VARIANT=exact-cache
"$SR_PY" "$PHASE2/probe_routes.py"
```

`scope: global` is deliberate for synthetic, single-user fixtures. It does not demonstrate authenticated user or tenant isolation. Real private data requires an authenticated identity/scoping design and separate tests. The in-memory store starts fresh when the Router process is recreated; verify the actual container start time if a repeat run appears warm.

For `repeat-1` and `repeat-2`, look for the same retained fixture counter with no second fixture POST. The first result's content, the call log, and Router cache events are the evidence. Faster timing alone proves nothing. A changed system context should be examined separately from a paraphrase or negated request. Save any unexpected reuse as a correctness finding, even if it is fast.

```bash
"$SR_PY" - <<'PY'
import collections
import json
import os
from pathlib import Path
root = Path(os.environ["PHASE2"])
calls = [json.loads(line) for line in (root / "fixture-calls.jsonl").read_text().splitlines()]
print("Cumulative fixture POSTs:", dict(collections.Counter(row["backend"] for row in calls)))
for variant in ("routing", "exact-cache"):
    paths = sorted((root / "evidence").glob(f"{variant}-*.json"))
    if not paths:
        raise SystemExit(f"STOP: no evidence file for {variant}")
    rows = json.loads(paths[-1].read_text())
    selected = {row["case"]: row["body"]["choices"][0]["message"]["content"] for row in rows}
    print(variant, "identical outputs:", selected["repeat-1"] == selected["repeat-2"])
    print("Per-case backend POST counts:", {row["case"]: row["fixture_post_delta"] for row in rows})
PY
docker logs --tail 1000 sr-routing-vllm-sr-router-container 2>&1 \
  | grep -E 'cache_hit|cache_miss|exact_cache' | tail -n 30
```

The cumulative counter includes both experiments. Each saved case also records the log-count delta across that request. With only this sequential harness calling these fixtures, an uncached request should add one POST and a cache hit should add zero. Keep that workload assumption explicit. Evidence filenames include a timestamp, so later runs preserve earlier results.

### B. Optional semantic comparison, with an explicit capability gate

Exact matching answers “is this compatible request identical?” Semantic lookup asks whether a different request may reuse an answer. Similar wording can hide a changed account, time, constraint, or negation. Embedding closeness is evidence of representation similarity, not a proof of interchangeable answers.

The v0.4 CLI accepts `mode: semantic` with a route-local threshold. Check that the router actually initializes a compatible embedding model. The [controlled comparison](assets/phase-02/measured.md) measures the effect on two similar questions with different answers.

```bash
"$SR_PY" - <<'PY'
import os
from pathlib import Path
import yaml
root = Path(os.environ["PHASE2"])
config = yaml.safe_load((root / "config.exact-cache.yaml").read_text())
for decision in config["routing"]["decisions"]:
    plugin = decision["plugins"][0]["configuration"]
    plugin["mode"] = "semantic"
    plugin["semantic"] = {"similarity_threshold": 0.9}
(root / "config.semantic-cache.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
PY
"$SR_CLI" config validate --config "$PHASE2/config.semantic-cache.yaml"
"$SR_CLI" serve --config "$PHASE2/config.semantic-cache.yaml" \
  --replace-active-config --target docker --runtime docker --minimal \
  --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --envoy-image envoyproxy/envoy:v1.35.3 --image-pull-policy never
curl --silent --show-error --max-time 10 http://127.0.0.1:18080/health
export ROUTING_VARIANT=semantic-cache
"$SR_PY" "$PHASE2/probe_routes.py"
```

If validation or embedding initialization fails, stop this branch and retain exact-cache results. Restore using the exact-cache `serve` block. Do not invent a model binding or label semantic caching completed. If it runs, record which paraphrases hit, which changed-context/negation cases miss, and any incorrect reuse. Repeat with a second prompt family before drawing a quality conclusion. We do not claim that a single synthetic fixture validates semantic answer correctness or tenant isolation.

To substitute real backends later, copy this policy, change one provider endpoint/model at a time, and first verify that backend directly as in Phase 1. A learned signal needs its own model, label set, threshold, and confusion matrix. It is an extension after the deterministic route is understood, not a prerequisite for completing this phase's core local lane.

## Lab 2.3: Trace the request into source

Use a fresh clone in the lab directory. The chosen source tag provides a reading reference. Check the image labels and build provenance separately to identify the revision that produced the running binary.

```bash
git clone --filter=blob:none --single-branch --branch v0.4.0 \
  https://github.com/vllm-project/semantic-router.git "$PHASE2/source"
git -C "$PHASE2/source" rev-parse HEAD > "$PHASE2/evidence/source-sha.txt"
grep -rnE 'def serve|def container_start|def start_vllm_sr' "$PHASE2/source/src/vllm-sr"
grep -rnE 'func .*Process|routing_decision|select.*Decision' "$PHASE2/source/src/semantic-router/pkg"
grep -rnE 'response_cache|cache_hit|StoreResponse|persistResponseObject' "$PHASE2/source/src/semantic-router/pkg"
find "$PHASE2/source/src" -type f -name '*test*' | grep -E 'keyword|decision|cache|status|config_apply'
```

Follow the `grep` matches in the pinned checkout. Open each function and its callers in an editor. Start at `serve` and find where the CLI hands work to Docker. Follow a chat through Envoy's external processing stream, the matching signal, the selected decision and the actual POST to A. Trace the return path too. Where could a cached answer have saved that POST? Compare your notes with the [worked example in Chapter 2](https://sharanharsoor.github.io/inside-inference/chapters/model-selection.html#who-actually-sent-the-invoice-to-a).

For the earlier fixes, inspect the changes introduced by PR [#5652](https://github.com/vllm-project/semantic-router/pull/5652) and [#5846](https://github.com/vllm-project/semantic-router/pull/5846), plus their regression tests. Those fixes may postdate the `v0.4.0` source tag. Do not claim to reproduce a test by only reading it. In a separate checkout, a genuine reproduction requires the regression to fail on the relevant original revision and pass on the fix under the same test environment.

Create `evidence/code-map.md` with one actual function/file/line for each boundary and one relevant test. Mark an absent symbol as a revision difference. Explain where local classifier/embedding execution fits, even though our keyword rule itself needs no learned classifier.

## Stop, restore, and report

Stop only the `sr-routing` stack. In Terminal B, with this phase's exports still set:

```bash
cd "$PHASE2"
"$SR_CLI" stop
docker ps -a --filter 'name=sr-routing-vllm-sr' \
  --format 'table {{.Names}}\t{{.Status}}'
```

Then Control-C the fixture process in Terminal A. Keep configurations, source SHA, and evidence. No volume pruning or global Docker deletion is necessary. Before returning to Phase 1, reset these values because shell environment variables persist:

```bash
export VLLM_SR_STACK_NAME=sr-learning
export VLLM_SR_PORT_OFFSET=0
export VLLM_SR_STATE_ROOT_DIR="$INFERENCE_LAB/sr-from-scratch"
```

If a request fails, report the subsection, CLI/image identities, exact request, HTTP response, selected logs, and fixture call count. A host-health success does not verify container reachability. A valid config does not verify routing. A successful route does not prove a cache hit. A cached answer does not prove the answer is appropriate for another context.

## Completion checklist

- [ ] I predicted the keyword/fallback routes before sending requests.
- [ ] I proved the selected backend using both response identity and backend-call evidence.
- [ ] I recorded explicit-model behavior without assuming a universal bypass rule.
- [ ] I observed learned domain matches and distinguished the selected policy from the backend destination.
- [ ] I recorded a direct Decision-model result with its identity, input and question, or a concrete runtime/hardware gate.
- [ ] I distinguished response-object storage, exact answer reuse, semantic reuse, and KV reuse.
- [ ] I recorded what is and is not demonstrated about context and tenant isolation.
- [ ] I traced one request through source functions and a relevant test at a recorded SHA.
- [ ] I stopped only this lab and retained its evidence.

Exact/semantic answer-cache experiments are optional product labs; record their status separately from the main inference learning path. A learned routing signal is now part of the main path, and the direct Decision-model result is the current checkpoint. After reviewing it and the core source boundaries, continue to [Phase 3](phase-03-inference-foundations.md).

## Primary sources and version caveats

- [Pinned Semantic Router source](https://github.com/vllm-project/semantic-router/tree/v0.4.0). Installed CLI source was read for the flags and model schema used here.
- [Current response-cache documentation](https://vllm-sr.ai/docs/tutorials/plugin/response-cache/) was checked on 1 December 2026 for the conceptual distinction between exact and semantic reuse. It describes main and has schema migrations beyond our pinned CLI; it is not a drop-in config source for v0.4.
- [Docker networking](https://docs.docker.com/desktop/features/networking/) explains the host/container boundary. Confirm the corresponding host-access behavior on OrbStack if that remains your active runtime.

If a result differs from the [recorded experiments](assets/phase-02/measured.md), identify the first difference in configuration, decision, backend call or returned answer before testing another variant.
