# Phase 1: operate Semantic Router yourself

Start with the original request, then run [the seven-call control](assets/phase-01/receipts.md) to see which calls reach a backend and which read stored state. The control also covers custom management ports and two isolated CLI regressions.

[Book index](README.md) | [Previous: Phase 0, your system passport](phase-00-machine-and-request.md) | [Next, after this chapter: Phase 2](phase-02-semantic-router-internals.md)

## 1.0 The story we are continuing

You own a small customer-support application. A user types a message, the application asks a model for help, and the user sees an answer. That sounds like one action. In a deployed system it crosses several boundaries: your application, an API endpoint, a proxy, a policy service, the model provider, and possibly retained conversation state.

In our experiments, curl and a small Python client stand in for the application's HTTP client. `ORD-42` is synthetic conversation content, not a connection to a real order system. The use case gives the experiments a reason; the artifact you are learning to operate is the model-request path.

Our goal is to turn that hidden journey into something you can explain, predict, operate and recover. By the end of this chapter, you should be able to point at one real answer and say which endpoint accepted the request, which policy chose the backend, which service generated the text, which evidence connects those events, and what you would inspect if one boundary failed.

For now we keep **one real backend, Gemini**, throughout the core experiment. A support app could call that backend directly; Semantic Router is not required merely because a single model exists. We add the gateway as a controlled teaching step: hold the model constant, change the path, and learn what that extra layer actually does. Phase 2 then gives the gateway a routing choice between two identifiable backends. You will understand that choice better because you first understood one route.

![The learning story across the first chapters](assets/story/learning-story.png)

### What Phase 0 gave you, and why it matters now

Phase 0 was the reconnaissance chapter. Its output is your **system passport**: the machine and runtime, the executable you mean by `vllm-sr`, the named stack, the observed ports, the image identities, and the boundary between known and unverified facts.

On 1 December, the named Router, Envoy and Redis containers were running, management on 8080 returned HTTP 200, and the network memberships matched the port map. On 2 December, the image inspection returned Linux ARM64 image identities. The value `Revision=not-recorded` told us the source-commit label was absent. These observations give us a starting point.

What they did **not** answer is the question a support-app user cares about: can this deployment produce a model answer now? The previous dated baseline came from 19 November. We will answer the fresh generation question explicitly instead of inferring it from a running container.

If Phase 0 still feels vague, return only to the passport and explain each fact in your own words. Do not start the command list again as a memory exercise. A command is an instrument for a question. Its saved output lets you revisit the reasoning later.

### Read this chapter in three passes through the same system

First, sections 1.1 and 1.2 ask whether the chosen backend can answer at all. Second, sections 1.3 and 1.4 place the same backend behind our gateway and connect the answer to its request path. Third, sections 1.5 and 1.6 ask what happens across time: how a later conversation turn finds earlier context, and how a proposed configuration becomes an active process.

Sections 1.7 through 1.10 are operational extensions: a UI, incident evidence, a controllable broken dependency, and shutdown. They deepen the same story; they are not prerequisites for understanding the first answer. Section 1.11 is a reference when a result diverges, and 1.12 is the handover to Phase 2.

The version boundary is deliberately fixed: this chapter uses the older **CLI 0.4.0 + Router image v0.4.0 + Envoy 1.35.3** design already present in your lab. Current documentation can describe a standalone frontend. Keep that newer design separate. We are learning one system at a time, not accumulating installation recipes.

### A bookmark that prevents starting from zero

At the end of a study session, write three sentences in a dated note under your evidence directory:

> I last completed section ___. The evidence was ___. My next question is ___.

Also record the current source configuration, management port, and which lab services you intentionally left running. On return, reread this opening, your passport and those sentences. Recreate shell variables with 1.1. Rerun a service probe only when you need a current claim, not because the earlier explanation has disappeared from the screen.

The earliest results are dated observations. The [live staging experiment](assets/phase-01/staging.md) records the later paired run and explains how a saved change can appear unchanged before activation.


## 1.1 Return after a break: establish today's state

The support application needs a destination. Before sending it a message, we need to know which terminal context and which deployment we are addressing. Otherwise an error from one old stack can be mistaken for a failure in another.

This small setup restores **your working context**, not the whole product. An exported variable lasts for that shell session; a container managed by Docker can outlive that terminal. That difference explains why your terminal could forget `sr_cli` while the stack continued running for twelve days.

Start in Terminal A:

```bash
export SR_BOOK=$HOME/inference-learning-workbook
export SR_LAB_DIR=$HOME/Projects/learning/inference-lab/sr-from-scratch
export VLLM_SR_STACK_NAME=sr-learning
export VLLM_SR_PORT_OFFSET=0
export VLLM_SR_STATE_ROOT_DIR="$SR_LAB_DIR"
export VLLM_SR_ENVOY_LOG_LEVEL=info
mkdir -p "$SR_LAB_DIR/evidence/phase-01"
cd "$SR_LAB_DIR"
export SR_EVIDENCE="$SR_LAB_DIR/evidence/phase-01/$(date +%Y%m%dT%H%M%S)"
mkdir -p "$SR_EVIDENCE"
```

`SR_BOOK` locates these explanations and nonsecret helpers. `SR_LAB_DIR` locates the application workspace. The `VLLM_SR_*` settings select the named learning stack, host-port offset and state location. The dated evidence directory keeps this attempt separate from the previous one. No image is pulled and no service is started by this block.

Now choose the instruments for two different questions: Docker inventory tells us whether processes exist, while an HTTP request tells us whether a particular application endpoint answers. Predict which of those could succeed while the other fails.

```bash
command -v docker
docker context show
docker ps -a --filter 'name=sr-learning-vllm-sr' \
  --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}'
curl --silent --show-error --include --max-time 10 http://127.0.0.1:8080/health
```

The 1 December example showed three `sr-learning-*` containers showing `Up 12 days`, with Router publications 8080, 9190 and 50051, Envoy publication 8899, and Redis publication 6379. The HTTP body was:

```json
{"status":"healthy","service":"classification-api"}
```

That answered “are these processes present, and does management answer?” It did not establish that Gemini accepted the credentials or generated a reply. The `classification-api` service label is this version's name for that health surface; it does not show that a learned classifier ran on a chat.

If those observations still match, **continue the running stack**. You have no reason to recreate it just to reread this chapter. If Docker is unavailable, open your existing runtime and repeat its context/inventory checks. If the named containers are absent or stopped, keep that fact and use the explicit start branch in 1.3. If management is published on another port, first consult your last bookmark; do not assume 8080 merely because it appears in this book.

We also need the intended local tool, because your global command and the lab's isolated executable are different paths:

```bash
test -x "$SR_LAB_DIR/.venv/bin/vllm-sr"
"$SR_LAB_DIR/.venv/bin/vllm-sr" --version
"$SR_LAB_DIR/.venv/bin/vllm-sr" serve --help
```

The earlier isolated CLI reported 0.4.0. Its help should contain `--config`, `--replace-active-config`, `--router-image`, `--envoy-image`, `--dashboard-image`, `--minimal`, `--target` and `--runtime`. Reading help checks the command surface without deploying anything.

Only if that venv is missing, use this setup branch:

```bash
uv venv --python 3.12 "$SR_LAB_DIR/.venv"
uv pip install --python "$SR_LAB_DIR/.venv/bin/python" 'vllm-sr==0.4.0'
"$SR_LAB_DIR/.venv/bin/vllm-sr" --version
"$SR_LAB_DIR/.venv/bin/vllm-sr" serve --help
```

This branch downloads package dependencies if needed. If the release cannot be resolved or its flags differ, stop the setup branch rather than replacing it with current main silently. A version string alone also does not prove identical editable source.

Define our shorthand and save tool identity:

```bash
sr_cli() { "$SR_LAB_DIR/.venv/bin/vllm-sr" "$@"; }
sr_cli --version > "$SR_EVIDENCE/cli-version.txt"
uv pip freeze --python "$SR_LAB_DIR/.venv/bin/python" > "$SR_EVIDENCE/cli-environment.txt"
```

You are ready to move on when you can say which stack you are addressing, whether its management endpoint answered, and which CLI will run. The next question is deliberately narrower than the whole gateway: **can our chosen model backend answer directly?**


## 1.2 Prove the support app can reach a model

Imagine temporarily removing every local component from the drawing. If your support app cannot obtain a model answer on this simplest path, adding a Router will not repair the key, model access or provider endpoint.

```mermaid
flowchart LR
    A[Your application represented by a small Python client] -->|One bounded HTTPS request| G[Gemini model service]
    G -->|Generated answer and token usage| A
```

We use a diagnostic sentence, not a real customer's conversation: “Reply with exactly: SR backend connected.” The wording makes it easy to recognize the returned text; it does not measure model quality. `gemini-2.5-flash-lite` is the provider model used in our working November comparison. The experiment is to verify the exact key, endpoint, model and payload together now.

Read the helper before running it:

```bash
less "$SR_BOOK/assets/phase-01/gemini_lab.py"
```

The helper uses Python's HTTP client, keeps the API key out of command arguments and normal output, saves the synthetic response, and makes one bounded probe. It obtains the key from `GOOGLE_API_KEY` if already present, otherwise hidden terminal input. It does not write a credential file.

If you already use a dotenv file, the optional reader belongs in the same isolated Python environment as the helper. Set the path to a file you control and record the package versions. Hidden terminal input also works without this dependency.

```bash
uv pip install --python "$SR_LAB_DIR/.venv/bin/python" python-dotenv
# export SR_GEMINI_ENV_FILE="$HOME/.config/inference-lab/provider.env"
uv pip freeze --python "$SR_LAB_DIR/.venv/bin/python" > "$SR_EVIDENCE/cli-environment.txt"
```

An already exported `GOOGLE_API_KEY` takes precedence over that file. To force hidden input instead, run `unset GOOGLE_API_KEY SR_GEMINI_ENV_FILE`; this alternative does not need `python-dotenv`. Installing the reader does not prove the file contains a usable key. The probe below tests the actual provider operation.

If you see `Optional file loading requires python-dotenv in this lab venv.`, this optional file-reading branch was selected but its dependency is absent. Install the reader with the command above and repeat the helper command you were running. That failed attempt stopped before the Gemini probe or any container startup; it did not replace an already-running stack.

Probe only:

```bash
"$SR_LAB_DIR/.venv/bin/python" "$SR_BOOK/assets/phase-01/gemini_lab.py" probe
```

When it succeeds, the helper prints direct HTTP 200, requested/returned model, a nonempty answer, usage, and its evidence path. That is the observation to save. It verifies only this Gemini request; it says nothing about another application API or credential.

The official deprecation page checked on 1 December still listed `gemini-2.5-flash-lite` without an announced shutdown date. That is not an access guarantee for your key. A 401/403 is an auth/access result; a 404 can be model/path availability; a 429 is quota/rate limiting. Save the response and use the fixture lane in section 1.9 if you want to continue local learning without changing cloud models.

On 19 November the provider returned `SR backend connected.`, model `gemini-2.5-flash-lite`, and usage `9 + 4 = 13` for that earlier payload. A different token limit or provider behavior can change the exact metadata. Look for a nonempty generated answer, HTTP success, and the saved response from **this** attempt.

Why use a small Python client instead of placing an authorization value in a curl argument? The helper keeps the key in memory, sends the HTTPS request with a header, and records the synthetic response without exposing the key in normal command arguments or output. You still control each action. Reading the file does not execute its probe.

A direct success only establishes this direct Gemini operation. If you keep an already-running Router, it may hold an older credential in its own environment. The later routed request must verify that path separately. Matching text does not prove both processes used the same key. When we explicitly start the stack in 1.3, the helper probes the exact configured model/key pair before passing that same key to the CLI child.

If direct access fails, record the failure layer. A 401/403 concerns authentication or access; a 404 can concern model or path availability; a 429 concerns quota/rate limiting. Do not restart Docker to fix an unverified cloud credential. You can study the remaining diagrams and use the credential-free fixture lane in 1.9 while that provider issue is unresolved, but mark real generation as blocked.

We now have a baseline question answered, or a precise place where it is blocked. Next we will add the local gateway around the **same** model. Keeping the model constant lets us ask what changed because of the gateway.


## 1.3 Give the application a stable front door

A direct provider call bakes a destination into the application. The support app would have to know every provider-specific change if we kept expanding that approach. We want to learn a different contract: the app calls one local API and names a logical model; routing configuration decides the physical destination.

With only one eligible backend, that choice is intentionally simple. We are not claiming that the gateway improves a one-model app automatically. We are isolating its responsibilities before Phase 2 introduces a meaningful alternative destination.

```mermaid
sequenceDiagram
    participant A as Support app client
    participant E as Envoy front door
    participant R as Semantic Router policy service
    participant G as Same Gemini backend
    A->>E: Chat to 8899, model auto
    E->>R: Inspect request over ExtProc 50051
    R-->>E: Select logical model and modify request
    E->>G: Provider request over HTTPS 443
    G-->>E: Generated answer
    E->>R: Configured response processing
    R-->>E: Processed response information
    E-->>A: Client reply
```

Envoy owns the HTTP forwarding path. Semantic Router supplies policy and request/response processing through the external-processing interface. The Router is not a second model that generates our support reply. Gemini still performs generation. Nor is the drawing a serial chain in which the Router must forward the provider HTTP connection itself.

**ExtProc means External Processing.** Envoy's ExtProc filter sends configured HTTP processing events to a separate processor over a bidirectional gRPC stream. The processor can inspect or modify messages and return a response directly. In this lab, that processor is Semantic Router on port 50051. External means outside Envoy's process. See the [Envoy 1.35.3 ExtProc documentation](https://www.envoyproxy.io/docs/envoy/v1.35.3/configuration/http/http_filters/ext_proc_filter).

For our model request, the Router returns policy/request updates through ExtProc and Envoy forwards HTTP to Gemini. For our saved-response GET, the Router uses the immediate-response capability to return the retained object through Envoy. These are two uses of the same interface. A gRPC processing stream is an internal interface, separate from the client's choice of streaming model output.

There is no additional ExtProc container. Envoy contains the ExtProc filter (a processing stage inside the proxy), and our existing Semantic Router process implements the external processor. Envoy connects from an automatically assigned source port to the Router's listening port 50051. The same Router process also listens on management 8080 in our baseline, 9080 in the later port experiment, and metrics 9190.

### Write down the intended contract before activating it

We create a new workbook source file, leaving any existing configuration files in place. You can read and validate it even while the old stack continues running. Only the explicit activation branch below changes that stack.

The schema version `v0.3` below is the configuration schema, not the installed CLI release number.

```bash
cat > "$SR_LAB_DIR/config.workbook.yaml" <<'YAML'
version: v0.3
listeners:
  - name: http-8899
    address: 127.0.0.1
    port: 8899
    timeout: 300s
providers:
  defaults:
    model: gemini-lab
  models:
    - name: gemini-lab
      provider_model_id: gemini-2.5-flash-lite
      api_format: openai
      backend_refs:
        - name: primary
          provider: gemini
          base_url: https://generativelanguage.googleapis.com/v1beta/openai
          api_key_env: GOOGLE_API_KEY
          weight: 100
routing:
  modelCards:
    - name: gemini-lab
  decisions:
    - name: default-route
      description: Send every lab request to the Gemini backend.
      priority: 100
      rules:
        operator: AND
        conditions: []
      modelRefs:
        - model: gemini-lab
          use_reasoning: false
global:
  services:
    management_api:
      bind_address: 0.0.0.0
      port: 8080
    response_api:
      enabled: true
      store_backend: redis
YAML

sr_cli config validate --config "$SR_LAB_DIR/config.workbook.yaml"
```

A valid summary with one listener, one model and one default decision tells us the CLI accepted the structure. It does not show that a service loaded this file. If you chose to continue the old running stack, this new file is still only a source proposal.

Read the contract as a support-app owner:

- `gemini-lab` is our public logical alias; `gemini-2.5-flash-lite` is the provider's model ID.
- `auto` in a client request asks the Router to select a route. The catch-all chooses `gemini-lab`.
- Empty `AND` conditions define the catch-all, so no learned classifier is needed for this decision.
- `api_key_env` names a credential source. It contains no secret value.
- `management_api.bind_address: 0.0.0.0` is inside the container. Docker's host publication is independently checked below.
- Responses storage is explicit here so Redis is no longer a surprise default.
- We omit a reasoning model family and send explicit `reasoning_effort: none` in the lab requests. `use_reasoning: false` alone is not a universal provider-specific thinking switch.

Preview generated proxy configuration:

```bash
sr_cli config envoy --config "$SR_LAB_DIR/config.workbook.yaml" \
  > "$SR_EVIDENCE/envoy.preview.yaml"
grep -nE 'ext_proc|cluster_name:|address:|port_value:|sni:|substitution:' \
  "$SR_EVIDENCE/envoy.preview.yaml"
```

`grep` searches the generated text: `-n` includes line numbers, and `-E` lets `|` mean any of the listed patterns. It ships with macOS, so this step does not require the separate `rg` (ripgrep) tool. A `command not found: rg` error affects the search step, not the configuration validation or running containers.

The preview should contain ExtProc 50051 and Google HTTPS 443. Ask yourself what generated this text and which process, if any, has read it. The answer is still only the local CLI until we explicitly deploy or observe the active configuration. That distinction will matter again when we change a management port in 1.6.

### Decide whether this is a continuation or an intentional start

If your Phase 0 passport and section 1.1 show the named stack already running on the expected ports, **skip the start command for now** and proceed to the observations below, then 1.4. That next real request will test the current path. Our new `config.workbook.yaml` does not become active merely because you created it. If its intended alias/model differs from the active route, stop and decide deliberately whether to adopt the new source.

If the stack is absent/stopped, or you intentionally want to replace its effective configuration with the source you just reviewed, run this start branch:

```bash
"$SR_LAB_DIR/.venv/bin/python" "$SR_BOOK/assets/phase-01/gemini_lab.py" serve \
  --config config.workbook.yaml
```

This command deliberately replaces the **named learning stack's** effective configuration. It does not target the old default `vllm-sr-*` stack. The helper probes the exact key again, then passes that key in the CLI child's environment. It pins Router v0.4.0, Envoy 1.35.3 and Dashboard v0.4.0 images, and selects minimal mode. Missing images can be downloaded. Tag names are not content digests; record the actual images below.

`--replace-active-config` matters: merely naming a different source file can preserve an existing runtime document. Use it only for this intentional learning-stack replacement.

If you ran the start branch, observe its startup. Keep a second terminal available for logs if startup is slow. First-time image or internal model downloads can take longer than cached startup. A timeout leaves evidence to inspect; do not repeatedly launch replacements without reading the error.

```bash
sr_cli status
docker ps -a --filter 'name=sr-learning-vllm-sr' \
  --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}'
curl --silent --show-error --include --max-time 10 http://127.0.0.1:8080/health
```

For either continuation or startup, the baseline observation is Router and Envoy running, managed Redis running, and management healthy. Dashboard can show `Status unknown` because it is disabled in minimal mode; Docker inventory is the evidence that no Dashboard exists in this named stack.

If your passport already has these unchanged bindings and image identities, read that evidence rather than rerunning this capture for its own sake. After a new start or changed image, update the following records. Mounts answer how generated files reach a container; network membership answers which container DNS names can be shared. We print selected fields without dumping container environments:

```bash
docker inspect --format '{{.Name}}: {{json .HostConfig.PortBindings}}' \
  sr-learning-vllm-sr-router-container sr-learning-vllm-sr-envoy-container \
  > "$SR_EVIDENCE/port-bindings.txt"
docker inspect --format '{{.Name}}{{range .Mounts}}{{printf "\n  %s -> %s [%s]" .Source .Destination .Type}}{{end}}' \
  sr-learning-vllm-sr-router-container sr-learning-vllm-sr-envoy-container \
  > "$SR_EVIDENCE/mounts.txt"
docker inspect --format '{{.Name}}: {{range $name, $net := .NetworkSettings.Networks}}{{$name}} {{end}}' \
  sr-learning-vllm-sr-router-container sr-learning-vllm-sr-envoy-container sr-learning-vllm-sr-redis \
  > "$SR_EVIDENCE/networks.txt"
docker image inspect --format '{{json .RepoTags}} {{json .RepoDigests}} {{.Id}} {{.Os}}/{{.Architecture}}' \
  ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 envoyproxy/envoy:v1.35.3 \
  > "$SR_EVIDENCE/images.txt"
```

Expected host ports: traffic 8899, management 8080, metrics 9190, ExtProc 50051; Redis normally publishes 6379. In-container Envoy admin 9901 is a separate surface and was not published in our baseline. `EXPOSE` in an image is metadata; `.HostConfig.PortBindings` describes the container's configured publication. Successful HTTP verifies more than either.

### Why the CLI can start the stack before 8080 exists

At this point “operator” means you or software administering the system. The CLI is one tool you use. Depending on the command, it edits local files, talks to Docker, or calls the Router's application API. Those are different jobs.

```mermaid
flowchart LR
    U[You or administration software] --> C[Semantic Router CLI]
    C -->|Create and start containers| D[Docker client and engine]
    D --> R[Running Router and other containers]
    C -.->|Check application readiness after startup| R
```

The CLI normally reuses or pulls **prebuilt images**, then creates containers from them; generating runtime YAML does not build a new image. For local `serve`, inspected source prepares files/networks, starts required storage and runtime containers through Docker commands, and only then checks readiness. Its readiness command runs inside the Router container and requests the local management `/ready` endpoint. A Router HTTP API is not needed to create the Router in the first place.

The observed 12-day uptime is consistent with this lifecycle: the CLI can finish while detached containers keep running under the Docker engine. Closing its terminal would not automatically stop those containers. Uptime alone does not tell us whether that original terminal was actually closed.

### Why health answered on a different door

The application uses port 8899 to ask a model question. An operator uses management 8080 to ask about or change the running Router. The earlier `GET /health` and `config plan --endpoint http://127.0.0.1:8080` were management requests. They were not extra stages of every model request. This is the concrete meaning of data plane and management/control plane in this lab.

An app backend could be an authorized administrative client. Docker, in this flow, is the lifecycle service that starts processes. It does not ask the Router's management API to create itself. `vllm-sr logs` asks the runtime for logs; `vllm-sr config plan` asks the running Router to preview configuration. The same CLI can be a client of different services.

An explicit admin host/path/listener could proxy to Router management, with appropriate access and filter rules. Separate external ports are a design choice. A direct management path can remain useful when traffic routing is broken and lets operators use distinct access rules and timeouts. Proxying can centralize access/TLS but adds dependence on that proxy. These are tradeoffs, not a verified account of the maintainers' original intent. Our inspected template does not configure that alternative.

Do not add every optional component to the picture yet. Minimal mode deliberately omits Dashboard and observability, while required storage can still run. You have already observed the three core containers. Now we can test the one outcome they are meant to support: an answer through the gateway.


### Checkpoint 1

Explain what is running and which endpoint answers management requests. Docker
inventory should identify the named Router, Envoy and Redis containers; a fresh
request to management `/health` tests the Router's management surface. These
observations do not yet establish that a chat through Envoy succeeds. The next
checkpoint adds that real request; Checkpoint 3 then adds retained conversation
state. A successful direct Gemini probe is a separate provider baseline.

## 1.4 Send one real chat and trace it

With a successful direct baseline, we know what the provider could do for that exact request. The next experiment changes the destination to our local front door while keeping the diagnostic prompt and intended backend the same. Before running it, predict three names: the client's selector, the Router's logical model, and the provider's model ID. If you cannot distinguish them yet, reread the contract in 1.3.

We use `curl` here because it makes the HTTP boundary visible: target URL, JSON request, raw headers, HTTP status, saved body and client elapsed time. The command creates no new model server. It sends one bounded generation request to the stack that is actually running.

Create and send the request:

```bash
cat > "$SR_EVIDENCE/chat.request.json" <<'JSON'
{
  "model": "auto",
  "messages": [{"role": "user", "content": "Reply with exactly: SR backend connected."}],
  "stream": false,
  "reasoning_effort": "none",
  "max_tokens": 128
}
JSON

curl --silent --show-error --connect-timeout 10 --max-time 90 --retry 0 \
  --dump-header "$SR_EVIDENCE/chat.headers.txt" \
  --output "$SR_EVIDENCE/chat.response.json" \
  --write-out 'HTTP %{http_code}\nTotal seconds %{time_total}\n' \
  -H 'Content-Type: application/json' \
  --data-binary @"$SR_EVIDENCE/chat.request.json" \
  http://127.0.0.1:8899/v1/chat/completions

"$SR_LAB_DIR/.venv/bin/python" -m json.tool "$SR_EVIDENCE/chat.response.json"
grep -iE '^(HTTP/|x-vsr-|x-request-id:)' "$SR_EVIDENCE/chat.headers.txt"
```

A success to look for is HTTP 200 with a nonempty answer. The headers should identify the actual selected logical route/model; our intended alias is `gemini-lab`. The body describes the provider model. If you continued an existing deployment, these are observations of that running configuration, not proof that it adopted the source file we just wrote.

These are the key fields from the **19 November run**.

```text
HTTP/1.1 200 OK
x-vsr-response-path: upstream
x-vsr-selected-decision: default-route
x-vsr-selected-model: gemini-lab
x-vsr-selected-algorithm: static

response.model = gemini-2.5-flash-lite
response.choices[0].message.content = SR backend connected.
```

Read this result as a chain of claims. HTTP 200 says the client received success. The answer text shows a generation result was returned. The selected-model header says what the Router selected, while the provider model field describes the response it handled. The log correlation next connects those claims to the actual outgoing request. IDs, wording and timing need not match this old example. After an unexplained HTTP error, stop the dependent retention experiments and save the body.

Read the mounted Envoy destination configuration and the existing request logs:

```bash
docker exec sr-learning-vllm-sr-envoy-container \
  grep -nE 'address:|port_value:|sni:' /etc/envoy/envoy.yaml
docker logs --tail 1000 sr-learning-vllm-sr-router-container 2>&1 \
  | grep -F '"routing_decision"' | tail -n 5
docker exec sr-learning-vllm-sr-envoy-container tail -n 5 /var/log/envoy_access.log
```

These commands inspect three different views: the proxy's mounted configuration file, a policy decision, and an outgoing HTTP access record. The file alone does not establish Envoy's in-memory configuration, particularly if it was edited without a reload. The matching access entry establishes the upstream destination used for that request. Do not interpret a different request's line as proof for your current request. Match a request ID across the decision and access entry.

In the recorded trace, the Router and Envoy logged the same request ID. The Router event selected `default-route` and `gemini-lab` from original model `auto`. The matching Envoy entry showed a successful Google request using `/v1beta/openai/chat/completions`. That shared identifier links the policy decision to the outgoing call. Find the equivalent pair in your own trace.

Interpretation rules:

- A catch-all confidence of zero is the rule evaluator's default score, not the model's confidence in its answer.
- Routing latency measures one Router span. Client elapsed time includes more work. Subtracting them does not isolate pure GPU generation or all proxy overhead.
- A healthy management response alone does not prove successful generation.
- Our Gemini 3 experiment once failed because the older Router rejected an upstream `extra_content` field. A clean Flash-Lite reply worked. That is recorded as historical bug B001; do not assume today's main still has the same defect or file a duplicate.

### Checkpoint 2

Draw the distinction between HTTP forwarding through Envoy and policy inspection through ExtProc. Explain `auto`, `gemini-lab`, and `gemini-2.5-flash-lite` without treating them as three model servers.

After a successful routed request and matching trace, you can explain one complete reply through the support app's stable front door. But a support conversation has a second turn. If the user says “what order number did I mention?”, a new request needs earlier context. That is the question that makes Redis relevant next; we did not introduce it merely because another container happened to be visible.


## 1.5 Why retain responses in Redis if it is not an answer cache?

Return to our support assistant. A user starts with an order number, closes the browser, then returns with a different question. A stateless model call does not automatically know what another HTTP request contained. Somebody must retain and resupply the relevant context. One design is for your application and its database to do all of that; the Responses API also offers retained objects addressed by ID.

There are two separate choices here. Deployment configuration selects the response-store backend, such as `global.services.response_api.store_backend: redis`. A client request does not select Redis by name: `store: true` asks to retain the new exchange, and `previous_response_id` asks to load earlier context by ID from the configured store. The gateway follows those controls; it does not infer from the wording of a question whether a Redis lookup would be useful.

If your application already loads conversation history from PostgreSQL or another database, it can send that history with the new question and omit `previous_response_id`. For a Responses request that does not need gateway retention, explicitly choose `store: false`. This still permits normal routing and generation. `store: false` controls writing the new response object; if you also supply a previous response ID, that ID still requests a history read. These controls concern the response-object store, not every other cache or storage feature.

You can choose that policy once in your application and consistently send `store: false`. The API's per-request flexibility does not require you to switch policies between messages. Your stated production preference is application-owned durable history: the app loads the relevant context from its database, sends it through the gateway with the new question, and persists the returned answer itself. This lab's response-retention feature is optional for that design.

Our expiring Redis objects demonstrate a different contract: keep an exchange accessible by ID for a limited continuation/retrieval window. A shared store lets Router instances use the same retained objects, while TTL bounds their retention. This can be useful when the gateway is responsible for that window, but it is not a substitute for a durable application record with a longer retention requirement. After the key expires, the ID cannot retrieve that object from this store. These are use cases and consequences of the design, not a claim about the maintainers' original motivation or a requirement for every inference application. Per-request `store: false` also does not deprovision Redis or disable other configured consumers.

The concrete sequence we will test is:

1. A user says, "My order number is ORD-42." A new model response is generated and stored under ID A.
2. The browser reconnects. It can fetch the exact saved answer using ID A, without asking the model to generate it again.
3. The user then asks, "What order number did I mention?" and supplies `previous_response_id: A`.
4. The Router retrieves retained input/output history, reconstructs context, and asks the model to generate a **new** answer. It can store that answer under ID B.

```mermaid
sequenceDiagram
    participant C as Client
    participant R as Gateway (Envoy and Semantic Router)
    participant S as Response store
    participant M as Model service
    C->>R: First input, store=true
    R->>M: Generate first answer
    M-->>R: Answer A
    R->>S: Retain input, output, metadata under ID A
    R-->>C: Response ID A and answer
    C->>R: New input, previous_response_id=A
    R->>S: Load retained context A
    S-->>R: Earlier input and output
    R->>M: Earlier context plus new question
    M-->>R: Newly generated answer B
    R-->>C: Response ID B and answer
```

This explains the use case before the database choice. The second user question is different from the first, so an answer cache would not solve the missing-context problem. A response ID points to a particular exchange; the Router can retrieve its prior input/output and use it in a new generation request. A separate GET by that ID retrieves the original saved answer without asking the question again.

The sequence diagram temporarily groups Envoy and Semantic Router as one gateway so we can focus on the retained object. Inside that gateway, provider HTTP forwarding still belongs to Envoy, exactly as established in 1.4. We have not changed the request path or introduced a new direct Router-to-provider connection.

Why each field exists:

- **ID:** address a specific saved object; continue from or retrieve it.
- **Input/output:** reconstruct the context needed for another turn, or display the original exchange.
- **Model and usage:** explain which backend produced this result and what usage it reported.
- **Status and errors:** let a client interpret the saved object's outcome. Do not infer that every background/asynchronous API mode is implemented by this release.
- **Previous response/conversation IDs:** connect turns. A single response does not necessarily create a separate conversation object.
- **TTL:** expire retained records. An ID is not a promise of permanent storage.

Redis is a backend choice for this state, not a requirement for the concept of conversation history. Shared external state can be useful across processes, but persistence across failures depends on the actual Redis persistence/volume configuration and ownership controls. We have not tested failover or durability here.

Retained text is not an inference engine's KV cache. Using a previous response ID does not, by itself, prove fewer input tokens, lower billing, or reuse of GPU attention tensors. The model may process the reconstructed context again.

### Why Redis here instead of PostgreSQL?

PostgreSQL is a reasonable system of record for an application's durable chat history, particularly when messages relate to users, organizations, permissions, billing or reporting. It is not inherently too slow for chat applications. Relative cost and latency depend on workload, indexes, data volume, deployment and durability settings; we have no benchmark or cost evidence that settles them for your application.

The inspected Router response store performs a simpler operation: serialize one response object as JSON, address it by ID, and write it to Redis with a TTL. Redis directly supports point lookups and per-key expiry, which fit this retained-context workload. That fit is an architectural inference from the code, not a documented statement of why the maintainers rejected other databases.

Expiry is not impossible in PostgreSQL. An application can use an `expires_at` column, exclude expired rows when reading, and clean them up with scheduled deletion or partition retention. Redis exposes key expiration directly. Neither design automatically makes the data an answer cache. TTL and memory-pressure eviction are different: eviction can remove unexpired history and break continuation, so cache-style eviction is not automatically a benefit for retained conversation state. Redis can also persist data, with guarantees depending on its configured persistence and replication; do not equate every Redis deployment with a disposable cache.

In the specific saved response-store implementation we inspected, supported backends are **memory and Redis**. PostgreSQL provisioned elsewhere in Semantic Router serves other features, including replay or vector metadata. It does not establish PostgreSQL support for Responses objects. Do not set `response_api.store_backend: postgres` in this lab and expect it to work without a corresponding implementation.

Your application can keep canonical conversation history in PostgreSQL while a Router uses Redis for expiring response IDs. These stores then have distinct retention and ownership contracts. That is one possible design, not a requirement to duplicate every message. Prefer a single clear source of truth over accidental duplicate history.

Primary references: [Redis EXPIRE](https://redis.io/docs/latest/commands/expire/), [Redis eviction](https://redis.io/docs/latest/develop/reference/eviction/), [Redis persistence](https://redis.io/docs/latest/operate/oss_and_stack/management/persistence/), [PostgreSQL JSON types](https://www.postgresql.org/docs/current/datatype-json.html), and [PostgreSQL partition maintenance](https://www.postgresql.org/docs/current/ddl-partitioning.html#DDL-PARTITIONING-MAINTENANCE).

### First predict what evidence would prove retention

A running Redis process is not enough. A configured Redis address is not enough. Even a successful model response with an ID is not enough to show that its object was written. We want to follow **one newly created ID** from HTTP into a Redis key, read its bytes, and then use it for another turn. That is the proof this scene is building toward.

Start by asking what this Router is configured to use. We read only selected nonsecret fields, then look for initialization events:

### Inspect today's storage configuration

```bash
docker exec -i sr-learning-vllm-sr-router-container python3 - <<'PY'
import json, os, yaml
with open(os.environ['VLLM_SR_RUNTIME_CONFIG_PATH']) as stream:
    c = yaml.safe_load(stream) or {}
g = c.get('global') or {}
s = (g.get('services') or {}).get('response_api') or {}
r = s.get('redis') or {}
k = (g.get('stores') or {}).get('response_cache') or {}
print(json.dumps({'response_api': {'enabled': s.get('enabled'), 'store_backend': s.get('store_backend'), 'redis_address': r.get('address')}, 'response_cache_explicit_fields': {name: k[name] for name in ('enabled', 'backend_type') if name in k}}, indent=2))
PY
docker logs --tail 5000 sr-learning-vllm-sr-router-container 2>&1 \
  | grep -E '"(redis_store_initialized|response_api_initialized|response_api_store_init_failed)"'
```

Expected configured address: `sr-learning-vllm-sr-redis:6379`. Successful initialization logs show a startup connection check succeeded. They do not prove a particular request was stored. Omitted cache fields do not mean disabled; the inspected CLI's response-cache defaults were enabled/memory.

The November initialization event reported `ttl_seconds: 86400`, `pool_size: 10`, standalone mode and prefix `sr:`. This meant the store was initialized with a 24-hour TTL and configured pool size ten. It did not show ten active connections or a write by your chat request. After a ten-day break an old key can legitimately be gone. That is why the next experiment creates a fresh ID rather than asking you to remember a November ID.

### Establish access to the actual response store

The Router and our diagnostic reader are separate Redis clients. A working Router connection does not automatically authenticate a terminal command. First check access without supplying a password:

```bash
docker exec sr-learning-vllm-sr-redis redis-cli --raw -n 0 PING
```

`PONG` means this invocation can execute PING without a password supplied by the command. It does not prove all commands are allowed or a response exists. `NOAUTH` means this invocation requires authentication.

The 3 December run returned `NOAUTH`. It also exposed a separate file-availability discrepancy: Docker listed `/usr/local/etc/redis/redis.conf` as a read-only bind mount, but even root could not find that path inside the container. The host source, `.vllm-sr/storage-secrets/redis.sr-learning.conf`, was a readable regular file. Those are observed facts. They do not establish why the container path is missing or who changed anything. The earlier reader failed before reaching Redis; its failed GET redirection left an empty JSON file.

For this named stack we can test the credential from the host file instead of depending on that missing container path. Set the exact path you inspected, without placing its contents in the terminal:

```bash
export SR_REDIS_CONFIG_FILE="$SR_LAB_DIR/.vllm-sr/storage-secrets/redis.sr-learning.conf"
```

Read the [host-based Redis reader](assets/phase-01/redis_lab.py) if you want to inspect its implementation. It uses only Python's standard library, supports the CLI-managed unquoted `requirepass <token>` format, and allows only PING, TYPE, TTL and GET for this named container and database 0. It reads the credential only when you run it, puts the value in a child process environment, and passes only the variable name `REDISCLI_AUTH` to Docker. It creates no credential file, excludes the value from command arguments, and redacts it from captured output. This does not hide process environments from privileged observers.

Define our shortcut and run only the connection check first:

```bash
sr_redis() {
  "$SR_LAB_DIR/.venv/bin/python" "$SR_BOOK/assets/phase-01/redis_lab.py" "$@"
}
sr_redis PING
```

An actual `PONG` establishes that this helper and credential can execute PING against the running instance at that time. On 3 December, the lab recorded PONG from this host-based reader. That verifies this access check, not the response's presence or remaining lifetime. Host file readability alone would not have established that its value was current. If a later run reports an unsupported file format, authentication failure, missing file or connection error, preserve the nonsecret message and pause this branch. Define the shortcut again after opening a new terminal.

The name-only forwarding behavior is source-verified in Docker's [exec implementation](https://github.com/docker/cli/blob/master/cli/command/container/exec.go) and [environment validator](https://github.com/docker/cli/blob/master/opts/env.go). Check it against the Docker CLI on the machine running this exercise. Helper syntax and mocked-process checks are not a live Redis result.

If your initial bare PING succeeded, this simpler reader is an alternative; choose it instead of the authenticated helper:

```bash
sr_redis() {
  docker exec sr-learning-vllm-sr-redis redis-cli -e --raw -n 0 "$@"
}
sr_redis PING
```

Continue the object experiment only after the chosen reader returns PONG. The `-e` option makes Redis command errors fail the process. PING success does not prove GET permission, response presence or the remaining TTL. We check those facts using one exact response ID below.

### Create the first retained turn

Predict what will be different from 1.4. The destination is still local traffic port 8899, but the client API is now `/v1/responses`; `store: true` explicitly requests retention. The order number occurs only in the first input. This first call should create an answer and an object identity, not merely populate a file on your Mac.

```bash
cat > "$SR_EVIDENCE/turn-a.request.json" <<'JSON'
{
  "model": "auto",
  "input": "Remember for this conversation: my order number is ORD-42. Reply only: Noted.",
  "store": true,
  "stream": false,
  "max_output_tokens": 128,
  "reasoning": {"effort": "none"}
}
JSON
curl --silent --show-error --connect-timeout 10 --max-time 90 --retry 0 \
  --dump-header "$SR_EVIDENCE/turn-a.headers.txt" \
  --output "$SR_EVIDENCE/turn-a.response.json" \
  --write-out 'HTTP %{http_code}\n' -H 'Content-Type: application/json' \
  --data-binary @"$SR_EVIDENCE/turn-a.request.json" \
  http://127.0.0.1:8899/v1/responses
"$SR_LAB_DIR/.venv/bin/python" -m json.tool "$SR_EVIDENCE/turn-a.response.json"
```

Look for HTTP 200, `object: response`, completed status and a response ID. The 3 December response body reported `status: completed`, model `gemini-2.5-flash-lite`, and output `Noted.`. The saved record lacks the HTTP status. Call the top-level ID `<first-response-id>` in the discussion below. Use the real value from your fresh run in commands. A completed generation leaves two open questions. Did the store retain it? Can another request continue it?

Extract the fresh ID only after success:

```bash
export SR_EVIDENCE
unset SR_RESPONSE_ID SR_RESPONSE_KEY
if SR_RESPONSE_ID=$(
  "$SR_LAB_DIR/.venv/bin/python" - <<'PY'
import json, os, re
from pathlib import Path
r = json.loads((Path(os.environ['SR_EVIDENCE']) / 'turn-a.response.json').read_text())
assert r.get('object') == 'response' and r.get('status') == 'completed', 'No completed response object'
assert re.fullmatch(r'resp_[A-Za-z0-9_-]+', r.get('id', '')), 'No valid response ID'
print(r['id'])
PY
); then
  export SR_RESPONSE_ID
  export SR_RESPONSE_KEY="sr:response:$SR_RESPONSE_ID"
  printf 'Response ID: %s\n' "$SR_RESPONSE_ID"
else
  unset SR_RESPONSE_ID SR_RESPONSE_KEY
  printf '%s\n' 'STOP: no validated response object. Do not run dependent storage or continuation steps.' >&2
fi
```

Inspect that exact object:

```bash
if [ -n "${SR_RESPONSE_KEY:-}" ]; then
  sr_redis TYPE "$SR_RESPONSE_KEY"
  sr_redis TTL "$SR_RESPONSE_KEY"
  if sr_redis GET "$SR_RESPONSE_KEY" > "$SR_EVIDENCE/turn-a.redis.pending.json" &&
    "$SR_LAB_DIR/.venv/bin/python" -m json.tool "$SR_EVIDENCE/turn-a.redis.pending.json"; then
    mv "$SR_EVIDENCE/turn-a.redis.pending.json" "$SR_EVIDENCE/turn-a.redis.json"
  else
    printf '%s\n' 'STOP: retrieval failed or returned no valid JSON object. Inspect TYPE, TTL and command errors before continuing.' >&2
  fi
else
  printf '%s\n' 'STOP: no validated response key.' >&2
fi
```

Expected type `string`, positive remaining TTL and JSON containing the retained input/output. `TTL -2` means the key is absent; `-1` means no expiry. Actual key bytes and TTL are the evidence. A response ID in HTTP alone is not proof of persistence.

On 3 December, Redis returned type `string`, remaining TTL `84824` seconds (23 hours 33 minutes 44 seconds) and an object whose ID matched `<first-response-id>`. Its input contained the order number and its output was `Noted.`. We could retrieve this exchange at the time of the check. Durability across a restart needs a separate experiment.

The JSON also contains `ttl: 0001-01-01T00:00:00Z`. In the inspected source, the stored object has a Go timestamp field, while the Redis store assigns the key's expiry separately when setting its value. The zero timestamp in the JSON is not the live key countdown. Your actual Redis TTL read establishes that the key has an expiry.

### Retrieve the saved answer without generating again

```bash
if [ -n "${SR_RESPONSE_ID:-}" ]; then
  curl --silent --show-error --max-time 15 \
  --dump-header "$SR_EVIDENCE/turn-a.get.headers.txt" \
  --output "$SR_EVIDENCE/turn-a.get.json" \
  --write-out 'HTTP %{http_code}\n' \
  "http://127.0.0.1:8899/v1/responses/$SR_RESPONSE_ID"
  "$SR_LAB_DIR/.venv/bin/python" -m json.tool "$SR_EVIDENCE/turn-a.get.json"
else
  printf '%s\n' 'STOP: no validated response ID.' >&2
fi
```

The inspected GET handler reads the response store instead of calling the model generation endpoint. Compare the response ID and output with the first object. This is explicit retrieval by ID, not question matching.

The 3 December gateway GET returned HTTP 200, the same response ID and creation time, and the original `Noted.` output. This verifies application-facing retrieval of that saved exchange. Envoy receives the HTTP request, Semantic Router reads its configured Redis response store, and the Router supplies an immediate response over ExtProc for Envoy to return. Envoy does not read Redis directly. The returned usage describes the original generation; GET is not a new generation request.

### Continue with a different question

Before sending turn B, read the request we construct below. It contains the first response's ID but not `ORD-42`. Predict where the missing order number would have to come from if the new answer includes it. This is a second generation call; it does not retrieve the original “Noted” answer.

```bash
if [ -n "${SR_RESPONSE_ID:-}" ]; then
  "$SR_LAB_DIR/.venv/bin/python" - <<'PY'
import json, os
from pathlib import Path
request = {'model': 'auto', 'input': 'What order number did I mention? Reply with the order number only.', 'previous_response_id': os.environ['SR_RESPONSE_ID'], 'store': True, 'stream': False, 'max_output_tokens': 128, 'reasoning': {'effort': 'none'}}
(Path(os.environ['SR_EVIDENCE']) / 'turn-b.request.json').write_text(json.dumps(request, indent=2))
PY
curl --silent --show-error --connect-timeout 10 --max-time 90 --retry 0 \
  --dump-header "$SR_EVIDENCE/turn-b.headers.txt" \
  --output "$SR_EVIDENCE/turn-b.response.json" \
  --write-out 'HTTP %{http_code}\n' -H 'Content-Type: application/json' \
  --data-binary @"$SR_EVIDENCE/turn-b.request.json" \
  http://127.0.0.1:8899/v1/responses
  "$SR_LAB_DIR/.venv/bin/python" -m json.tool "$SR_EVIDENCE/turn-b.response.json"
else
  printf '%s\n' 'STOP: create and verify turn A before requesting continuation.' >&2
fi
```

Expected: a new response ID and an answer containing `ORD-42`, although the second input did not repeat it. This is a second generation call. The response-store source loads the previous chain and materializes context. Verify the new object's `previous_response_id` by fetching its Redis key just as above. The two saved request files make the absence of the order number from the second input inspectable.

The follow-up completed with a new ID, `<follow-up-id>`, output `ORD-42`, and `previous_response_id` equal to `<first-response-id>`. The usage counts were 40 input and 4 output tokens. The reference connects the two exchanges. This run did not independently read back the second Redis object. To test its persistence, repeat the earlier read using the new ID.

Optional control: repeat turn B with `previous_response_id` omitted and `store: false`, saving it under a third filename. That is one additional generation call. Compare answers and do not treat a model's lucky guess as proof of retained history. The object linkage plus stored input/output is stronger evidence than answer text alone.

### Checkpoint 3

Explain why question A and question B differ, what the response ID addresses, why this is useful after a browser reconnect, and why this does not establish a response-cache hit or GPU KV reuse.

At this point your explanation of the support app has acquired time: a first reply, retained context, a later question, and a new reply. You also know that a stored object can expire. The next operational question is similar in shape: when you change a setting on disk, at what moment does the running service begin using it? We will keep source intent and live behavior separate just as we separated a response file from a successful Redis write.


## 1.6 Preview and activate a management-port change

The support app's message path is working, or its failure is now located. You are also the person who operates that path. Suppose your deployment needs a different management port. Editing a YAML number feels like a change, but a running process already owns a socket and Docker already owns a host publication. Which of these facts did the file edit actually alter?

This scene answers that question with one controlled change: management 8080 becomes 9080, while customer traffic stays on 8899. The value 9080 is not a tuning recommendation. It is a visibly different setting that makes the boundary between a proposal and an active service measurable. This same boundary explains the two CLI bugs you previously contributed fixes for.

```mermaid
flowchart LR
    A[Running now: management 8080] --> B[Separate proposal: management 9080]
    B --> C[validate and plan: preview only]
    C -. explicit activation later .-> D[Recreate learning stack from new source]
    D --> E[Verify health and Docker mapping on 9080]
```

In November the baseline plan returned `valid: true, changed: false`; a separate port-9080 candidate returned `valid: true, changed: true`. Both had the same `current_etag`, and health plus Docker bindings remained on 8080. You had successfully asked “what would change?”, not “please change the running listener.”

Think of it as a reviewed blueprint. `validate` checks whether the proposal has a permitted structure. `plan` compares its intended meaning with the current configuration view. Activation is a later action that must be verified from the actual service. No networking principle makes a process rebind merely because the blueprint was edited.

### Establish the baseline before proposing a change

In 1.3 you could continue an already-running deployment without recreating it. Start this experiment by observing that deployment: health checks its management listener, while a plan compares our intended source with the Router's configuration view. No recreation is needed just to perform these checks.

```bash
curl --silent --show-error --include --max-time 10 http://127.0.0.1:8080/health
sr_cli config plan --config "$SR_LAB_DIR/config.workbook.yaml" \
  --endpoint http://127.0.0.1:8080 --mode merge
```

The 3 December observation returned management HTTP 200 at 08:47:09 UTC and a merge plan with `valid: true, changed: false`. This gives us a useful unchanged baseline before the port proposal. Candidate and current ETag strings differed in that result; the hashes alone do not show an activation or explain their calculation. The plan's change result and the actual health response answer distinct questions.

If your baseline instead reports changed true, inspect why the source differs before treating the next candidate as a port-only experiment. If you deliberately choose to adopt the workbook source, the explicit activation branch is:

```bash
"$SR_LAB_DIR/.venv/bin/python" "$SR_BOOK/assets/phase-01/gemini_lab.py" serve \
  --config config.workbook.yaml
```

This optional baseline activation probes the configured model/key pair and then replaces the named learning stack's effective configuration. Run it only for that intentional adoption, then repeat health and the baseline plan. It is not a prerequisite when the already-running baseline checks match. Next we create a separate proposal; that file alone will not change the listener.

### Stage the proposal while the old listener keeps answering

Before you run the next block, predict the answer to `curl ...:8080/health` at its end. We write a separate complete source candidate, validate it and ask for a plan through the still-current management entrance. The candidate includes the explicit container bind address because a port-only authored block can bypass the CLI's container default injection.

```bash
"$SR_LAB_DIR/.venv/bin/python" - <<'PY'
import os
from pathlib import Path
import yaml
p = Path(os.environ['SR_LAB_DIR'])
c = yaml.safe_load((p / 'config.workbook.yaml').read_text())
c['global']['services']['management_api'] = {'bind_address': '0.0.0.0', 'port': 9080}
(p / 'config.workbook.management-9080.yaml').write_text(yaml.safe_dump(c, sort_keys=False))
PY
sr_cli config validate --config "$SR_LAB_DIR/config.workbook.management-9080.yaml"
sr_cli config plan --config "$SR_LAB_DIR/config.workbook.management-9080.yaml" \
  --endpoint http://127.0.0.1:8080 --mode merge
curl --silent --show-error --include --max-time 10 http://127.0.0.1:8080/health
```

Expected valid/changed proposal and continued health on 8080. In the inspected v0.4 implementation, do not expect a management-port plan necessarily to reject with `RESTART_REQUIRED`. A successful plan does not prove the socket can rebind through hot reload.

The 3 December candidate passed validation and returned a valid, changed merge plan. Its reported current ETag remained the same as the baseline plan, while health on 8080 returned HTTP 200 at 08:54:22 UTC. This is an observed preview followed by a still-answering baseline listener. Activation of 9080 remains the next separate operation.

### Cross the activation boundary, then verify it

Only now are we asking the running deployment to change. The helper invokes the same explicit lifecycle used for startup, but with the new source. Predict both a new management health destination and a changed Docker publication before running it:

```bash
"$SR_LAB_DIR/.venv/bin/python" "$SR_BOOK/assets/phase-01/gemini_lab.py" serve \
  --config config.workbook.management-9080.yaml
```

This performs a direct credential/model probe and then replaces the selected stack's effective configuration. It is a real runtime mutation, unlike `plan`. Keep the source file in the lab root so all variants share the same state directory.

The source file is still intent. These next observations check two consuming layers: Docker publication and the application listener. The final status command checks whether the CLI agrees with them:

```bash
docker inspect --format '{{.Name}}: {{json .HostConfig.PortBindings}}' \
  sr-learning-vllm-sr-router-container
curl --silent --show-error --include --max-time 10 http://127.0.0.1:9080/health
sr_cli status router
```

Expected Docker publication for management 9080 and HTTP 200 on 9080. The old CLI's status implementation may still probe the wrong port and report unknown. If so, record the disagreement with the direct probe and image/CLI provenance. This is the class of problem behind issue #5643 and PR #5652, not automatic evidence of a new unfixed upstream defect.

On 3 December, Docker listed management 9080, ExtProc 50051 and metrics 9190 on the Router. Envoy still published 8899. At 09:15:37 UTC, `/health` on 9080 returned HTTP 200. This checks the management listener. A new chat tests the application path after replacement.

```bash
curl --silent --show-error --connect-timeout 10 --max-time 90 \
  --dump-header "$SR_EVIDENCE/post-port-change.headers.txt" \
  --output "$SR_EVIDENCE/post-port-change.response.json" \
  --write-out 'HTTP %{http_code}\n' \
  -H 'Content-Type: application/json' \
  --data-binary @- \
  http://127.0.0.1:8899/v1/chat/completions <<'JSON'
{
  "model": "auto",
  "messages": [{"role": "user", "content": "Reply with exactly: SR backend connected."}],
  "stream": false,
  "reasoning_effort": "none",
  "max_tokens": 128
}
JSON
"$SR_LAB_DIR/.venv/bin/python" -m json.tool "$SR_EVIDENCE/post-port-change.response.json"
```

This makes one real model request, using the same basic chat path as Checkpoint 2. Inspect its actual HTTP status, generated text and reported model before declaring application traffic successful after the management change. The launcher's earlier direct provider probe would not by itself establish this routed path.

The post-change request returned HTTP 200, reported model `gemini-2.5-flash-lite`, and output `SR backend connected.` with reported usage 9 input / 4 output / 13 total. Combined with the separately observed health response on 9080, this verifies the application and management paths at those checks. It does not refresh Redis storage evidence after recreation.

### See the listening ports and outgoing connections

![Current v0.4.0 lab: host publications, container listeners and outgoing connections](assets/story/current-port-map.png)

The arrows point toward listening destination ports. `e` is a placeholder for an automatically allocated source port; different connections can use different values. No numeric source ports were captured. A service can listen on several ports and initiate several outgoing connections, rather than having one fixed ingress/egress pair. Replies return over each hop's existing connection or stream.

In `9080 -> 9080`, the first number is the Mac's published destination and the second is the Router container's listener. These are not the client's source port and server's destination port. The client uses an automatically assigned source port to reach host9080, which Docker forwards to container9080. Envoy's internal ExtProc connection instead targets the Router container address directly on50051. The URL chooses a management endpoint; the HTTP operation determines whether it checks health, previews a config or requests a change. Our config plan operations only previewed changes.

For example, the client's connection ends at Envoy's traffic listener 8899. Envoy opens separate connections to Router ExtProc 50051 and the Gemini HTTPS endpoint 443. The Router's policy reply uses the existing ExtProc stream; it does not require a new callback to Envoy 8899. Internal container-DNS connections do not depend on the Mac's published port mappings.

This is a dated illustration of the studied paths, not a packet capture or a complete inventory of startup/download connections. The dashed Redis path uses earlier storage observations; metrics 9190 is published but its HTTP endpoint was not tested here. The minimal lab omits Dashboard. Envoy's source-configured internal admin 9901 is omitted for clarity; it is not host-published in the supplied inspection. Image `EXPOSE` metadata such as 10000 is not evidence of a running listener.

Editable [SVG](assets/story/current-port-map.svg), [Mermaid source](assets/story/current-port-map.mmd) and [rendering code](assets/story/build_current_port_map.py) are retained for future articles. The pictured management port is still 9080; the restoration step below returns the documented baseline to 8080.

### How the second contribution fits

Issue #5662 / PR #5846 concerned whether `config apply --endpoint <custom-local-port>` recognizes the endpoint as the local stack and stages a restart-required change appropriately. That is a different path from status probing.

The installed legacy CLI inspected for this workbook has a simpler remote `apply` implementation and lacks the newer local pending-restart staging path. Therefore **this lab does not pretend to replay that newer implementation on the old binary**. Phase 2's source/test walk and Phase 9's contribution workflow show how to inspect pinned fixes separately. Do not install current main into this venv to force a mixed-version replay.

### Return the support app's lab to the known baseline

A controlled experiment has a restore step. We will leave management on the documented 8080 entrance so later chapters do not inherit an unexplained custom port. Predict the resulting health check, then explicitly activate the original workbook source:

```bash
"$SR_LAB_DIR/.venv/bin/python" "$SR_BOOK/assets/phase-01/gemini_lab.py" serve \
  --config config.workbook.yaml
curl --silent --show-error --include --max-time 10 http://127.0.0.1:8080/health
```

Expected 8080 healthy again. This restore is an explicit activation, not an assumption that copying a source file changed the process.

After restoring, inspect the named Router and Envoy publications and send one new bounded chat. The successful chat during the 9080 experiment is evidence for that runtime state, not the newly restored one.

```bash
docker inspect --format '{{.Name}}: {{json .HostConfig.PortBindings}}' \
  sr-learning-vllm-sr-router-container sr-learning-vllm-sr-envoy-container
curl --silent --show-error --connect-timeout 10 --max-time 90 \
  --output "$SR_EVIDENCE/restored-baseline.response.json" \
  --write-out 'HTTP %{http_code}\n' \
  -H 'Content-Type: application/json' \
  --data-binary @- \
  http://127.0.0.1:8899/v1/chat/completions <<'JSON'
{
  "model": "auto",
  "messages": [{"role": "user", "content": "Reply with exactly: SR backend connected."}],
  "stream": false,
  "reasoning_effort": "none",
  "max_tokens": 128
}
JSON
"$SR_LAB_DIR/.venv/bin/python" -m json.tool "$SR_EVIDENCE/restored-baseline.response.json"
```

Look for management on 8080, Envoy on 8899, HTTP 200 from management and a successful new routed answer. The helper also makes its separate direct provider probe before replacing runtime containers. Test Redis separately if you want to verify retention after restoration.

After restoration the Router published 50051, 8080 and 9190. Envoy published 8899. A fresh routed request returned HTTP 200 with `SR backend connected.` from Gemini Flash-Lite. The reported counts were 9 input tokens and 4 output tokens, 13 in total. The trace lacks a fresh management health response. Check it separately on 8080.

### Checkpoint 4

Explain the source file, generated/persisted runtime document, startup listener, and host port publication. Explain why querying port 8080 to plan a future 9080 setting is correct.

Now synthesize the three conversations you can distinguish: the app asks for an answer, the operator manages a running application, and the CLI asks the runtime to create or stop containers. This fuller picture is a summary of the scenes you have reached, rather than a diagram you had to memorize before the first request.

![Three different questions use different paths](assets/story/three-question-paths.png)

You have now connected two kinds of state to actual consumers: retained conversation objects must be readable by the next turn, and source configuration must be activated by a process before the new socket exists. The remaining sections are optional ways to observe and diagnose that same deployment. They do not introduce a new product story.


## 1.7 Optional Dashboard and observability

The support app and its operator already have HTTP/CLI interfaces. A Dashboard supplies another view of those capabilities; it does not become the generator of the answers. This is optional now. Read it when you want to connect a UI action to a request you already understand from curl.

Your Phase 0 inventory showed an old stopped Dashboard container, not a running UI for `sr-learning`. Predict what would happen if you opened 8700 before starting one. An image is stored software; a web page needs a running listener.

Inspect possible port conflicts first:

```bash
lsof -nP -iTCP:8700 -sTCP:LISTEN
lsof -nP -iTCP:3000 -sTCP:LISTEN
lsof -nP -iTCP:9090 -sTCP:LISTEN
lsof -nP -iTCP:16686 -sTCP:LISTEN
```

No output/nonzero from `lsof` normally means no matching listener. If another project owns one of these ports, keep this optional module deferred; do not stop that project to make the workbook pass.

Start normal mode deliberately:

```bash
"$SR_LAB_DIR/.venv/bin/python" "$SR_BOOK/assets/phase-01/gemini_lab.py" serve \
  --config config.workbook.yaml --dashboard
```

The helper's `--dashboard` means omit the CLI's `--minimal`. In this CLI that enables **Dashboard and observability**, not just one extra container. Router, Envoy, Dashboard, storage and observability can now increase the container count and image downloads. Inspect the actual inventory rather than memorizing a fixed number.

```bash
docker ps -a --filter 'name=sr-learning-vllm-sr' \
  --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}'
curl --silent --show-error --output /dev/null --write-out 'Dashboard HTTP %{http_code}\n' \
  --max-time 15 http://127.0.0.1:8700/
open http://127.0.0.1:8700
```

Expect the Dashboard page once its container is ready. Follow the UI's displayed setup/auth requirements if present. Do not infer a working UI from `sr_cli dashboard --no-open`, which can merely print an address. Use the playground for a synthetic prompt and compare its routing behavior with your saved curl request. Opening a page is not proof of a successful model response.

Return to minimal mode with the baseline `gemini_lab.py serve --config config.workbook.yaml` command. Check the inventory and management health afterward.

You can now recognize that several user interfaces can administer or exercise the same backend. If a UI action fails, the request path you traced in 1.4 is still your diagnostic map. The next section shows what evidence to keep before changing anything.


## 1.8 Save a useful incident bundle

Imagine the support app shows an error while a health check stays green. Before restarting anything, ask which boundary failed and what would distinguish your hypotheses. Capture the failed command, UTC timestamp, HTTP code, response body and selected service evidence. Do not dump the complete container environment or the complete credential file.

```bash
date -u '+%Y-%m-%dT%H:%M:%SZ'
docker ps -a --filter 'name=sr-learning-vllm-sr' \
  --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}'
docker inspect --format '{{.Name}} status={{.State.Status}} exit={{.State.ExitCode}} error={{.State.Error}}' \
  sr-learning-vllm-sr-router-container sr-learning-vllm-sr-envoy-container
docker logs --tail 200 sr-learning-vllm-sr-router-container
docker logs --tail 100 sr-learning-vllm-sr-envoy-container
```

Read logs locally and redact any sensitive content before sharing a screenshot. Synthetic lab payloads make an incident easier to share. A failure record is progress: label it with the module number and do not mark the unexecuted downstream steps complete.

You can use that incident bundle when the model is a cloud service. To practice recovery without waiting for a cloud failure, we need a dependency you can stop and restart deliberately. That is the limited job of the fixture in the next scene.


## 1.9 Fixture lane: diagnose one deliberately broken hop

This is a rehearsal for an unavailable model backend. We replace only the generating dependency with a tiny deterministic HTTP server you own. It returns a fixed JSON answer and invented token counts. It performs no inference, so a successful fixture call proves a network/protocol path rather than model execution.

Make the prediction first: if the upstream dependency stops, should Router management stop answering too? The answer comes from the separate paths you learned earlier. We will preserve the gateway, break one dependency, observe which request fails, then restore only that dependency.

Terminal B, after setting the same `SR_BOOK`/`SR_LAB_DIR` paths in that terminal:

```bash
"$SR_LAB_DIR/.venv/bin/python" "$SR_BOOK/assets/phase-01/fixture_backend.py" \
  --host 0.0.0.0 --port 18000
```

It binds a host interface accessible to Docker. It is an unauthenticated synthetic lab server; keep private prompts out of it and stop this exact terminal process with Ctrl-C afterward.

Terminal A, test directly:

```bash
curl --silent --show-error --include --max-time 5 http://127.0.0.1:18000/health
```

Create a separate fixture configuration by modifying only a loaded copy of the workbook configuration:

```bash
"$SR_LAB_DIR/.venv/bin/python" - <<'PY'
import os
from pathlib import Path
import yaml
p = Path(os.environ['SR_LAB_DIR'])
c = yaml.safe_load((p / 'config.workbook.yaml').read_text())
c['providers']['defaults']['model'] = 'fixture-lab'
c['providers']['models'] = [{'name': 'fixture-lab', 'api_format': 'openai', 'backend_refs': [{'name': 'primary', 'provider': 'vllm', 'endpoint': 'host.docker.internal:18000', 'protocol': 'http', 'weight': 100}]}]
c['routing']['modelCards'] = [{'name': 'fixture-lab'}]
c['routing']['decisions'][0]['modelRefs'] = [{'model': 'fixture-lab', 'use_reasoning': False}]
(p / 'config.workbook.fixture.yaml').write_text(yaml.safe_dump(c, sort_keys=False))
PY
sr_cli config validate --config "$SR_LAB_DIR/config.workbook.fixture.yaml"
sr_cli serve --config "$SR_LAB_DIR/config.workbook.fixture.yaml" --replace-active-config \
  --target docker --runtime docker --minimal \
  --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --envoy-image envoyproxy/envoy:v1.35.3 --image-pull-policy ifnotpresent
```

This launch does not require a Google key. On Docker Desktop/OrbStack, `host.docker.internal` identifies the host from the container; `127.0.0.1` inside a container refers to that container. If that host alias is unavailable in your runtime, stop at the network diagnosis rather than substituting a guessed host IP.

Send a fixture request:

```bash
curl --silent --show-error --include --max-time 15 \
  -H 'Content-Type: application/json' \
  --data '{"model":"auto","messages":[{"role":"user","content":"fixture network test"}],"stream":false,"max_tokens":32}' \
  http://127.0.0.1:8899/v1/chat/completions
```

Expected: HTTP 200 and `FIXTURE: network path connected.` If direct access worked but routed access fails, compare actual Envoy destination/port with the fixture bind and Docker host alias before proceeding.

Now press Ctrl-C **only in Terminal B** to stop the fixture. Repeat the same routed request and the management health probe on 8080. Expected: the model path fails, while management can remain healthy. Exact HTTP failure code/message depends on the proxy's error path; record the observation rather than demand a particular 502 or 503.

Restart the same fixture command in Terminal B and repeat the routed request. Expected: recovery without rebuilding the entire stack. Restore Gemini with the baseline helper command when you finish, or leave the credential-free fixture lane selected and record that choice. Stop Terminal B after moving away from the fixture.

### Checkpoint 5

Explain which hop you broke, what stayed healthy, what evidence identified the failed dependency, and why the fixed answer is not proof that a local LLM ran.

The useful result is not simply “the request works again.” It is your explanation of why one stopped process broke the model path while another endpoint could stay healthy, and why restarting that exact process restored it. Keep that explanation beside the captured output.


## 1.10 Stop and resume deliberately

We finish by closing the loop deliberately. You know what the CLI started and which resources belong to this story, so you can stop them without disturbing your other applications. Stop only this named learning stack:

```bash
sr_cli stop --target docker --runtime docker
docker ps -a --filter 'name=sr-learning-vllm-sr' \
  --format 'table {{.Names}}\t{{.Status}}'
```

The exact inventory after teardown is the evidence of what remains. Do not use `docker system prune`, volume pruning, or broad removal commands. Retain evidence and authored YAML. To resume, reestablish section 1.1's variables and use the explicit source/launcher for the lane you chose.

Before closing the terminal, update the three-sentence bookmark from the opening. If you leave a service running instead, record that choice. Next time you will restore context and test the needed boundary rather than reconstruct the whole story from scratch.


## 1.11 Troubleshooting branches

Use this as an index to the question you were answering, not a list of fixes to try at random. First classify the failure: terminal context, container lifecycle, management, upstream connectivity, protocol/route, or retained state. Then choose the corresponding evidence below.

- **`sr_cli` or `sr_redis` not found:** these are shell functions. Rerun their definitions in the current terminal.
- **Missing `SR_EVIDENCE`:** recreate section 1.1's dated evidence directory and export it. Do not reuse a stale response ID from a previous run.
- **Docker connection failure:** start/check OrbStack or Docker and its current context first.
- **Port already allocated:** inspect `docker ps` and `lsof`. Identify the owner. Use another isolated stack/offset only after updating the entire port ledger; do not kill an unrelated service.
- **Image unavailable:** inspect the exact tagged image/error/platform. A cached image and a remote pull are different dependencies. Do not change to `latest` without a new version manifest.
- **Direct Gemini 401/403/404/429:** preserve the direct error. Router restarts do not repair an invalid key, unavailable model, or quota. Use the fixture lane for local topology learning while resolving provider access.
- **Direct Gemini works, routed 502:** inspect the Router's error event and Envoy access entry. Unknown response fields in the older build are one historical failure class, not the only possible cause.
- **Health works, generation fails:** this is possible. Probe the upstream directly and inspect the selected model/destination.
- **`response_api_initialized` missing from tailed logs:** startup may be outside the tail window. Do not equate missing historical log lines with a failed connection. Inspect a fresh bounded restart or the actual read/write result.
- **Responses POST fails although Chat works:** the API translation path is different. Save its HTTP body and request ID. Record retention/continuation as not yet demonstrated; continue other modules without declaring a new upstream defect.
- **Responses POST succeeds, Redis key absent:** verify returned ID, DB/prefix/address, TTL and persistence error logs. A successful generation alone does not prove retention. `TTL -2` after expiry is expected.
- **Previous response not found:** verify a fresh ID, same selected stack and unexpired data. The store cannot reconstruct missing context merely from an ID string.
- **Dashboard unavailable:** inspect whether its container actually runs, then port 8700, then its logs. Minimal mode disables it. Image presence is insufficient.
- **Custom-port health succeeds, CLI status unknown:** record the version-specific status-probe disagreement. Restore the baseline source explicitly if you want to proceed on 8080.
- **Candidate valid but no port change:** validation/planning is preview. Only the explicit activation step should change the live listener/publication.

## 1.12 Completion record

Return to the end goal: your support app receives a model answer through a path you can explain and operate. Before ticking boxes, tell that story without looking at a command:

> My client sent __ to __. Envoy asked __ over __. The selected logical model was __ and the physical backend was __. The provider generated __. I connected those events using __. A management check proved __, but did not prove __. A later turn obtained earlier context from __. A proposed setting became active only after __, which I verified using __.

Use your saved request, response, headers and matching log ID to fill those blanks. Where an experiment is still blocked, say so. Understanding the boundary and identifying missing evidence is better than inventing a successful run.

Create a short `phase-01-notes.md` in your evidence directory. Fill these boxes only from your own observations:

- [ ] I can restart from a new terminal using my saved lab settings.
- [ ] I recorded the CLI environment and actual image identifiers.
- [ ] I can explain the component and port map.
- [ ] I verified the real backend directly and through the Router, or clearly marked provider access blocked and completed the fixture lane separately.
- [ ] I correlated one request across Router and Envoy logs.
- [ ] I can distinguish retained conversation text, answer reuse and attention-tensor KV state, while leaving their deeper implementations to later chapters.
- [ ] I created a fresh retained response and inspected its exact Redis key, or recorded the precise blocked result.
- [ ] I continued a different question with `previous_response_id`, or marked that experiment unverified.
- [ ] I previewed a port change and separately verified a real activation and restore.
- [ ] I understand which historical contribution path is absent from this old CLI.
- [ ] I either inspected Dashboard/observability or explicitly deferred the optional module.
- [ ] I diagnosed and restored one deliberately broken local backend hop.
- [ ] I stopped only my learning resources and preserved the evidence.

Passing only a subset is useful progress. A fixture does not satisfy the real-generation checkbox, and a code review does not satisfy a runtime experiment.

### The handover to Phase 2

Carry forward a **request dossier**, not just a memory that some commands passed: one source contract, the exact selected stack/image identities, a direct result, a routed result, a matching request ID/log pair, and your explanation of any unverified branch. Keep the system passport from Phase 0 beside it.

Phase 0 answered “what exists and what do these addresses identify?” Phase 1 answered “how does one real request move through it, and how do I operate that path over time?” Phase 2 will ask “when there are two eligible backends, can I predict and verify which one policy chooses, and when is answer reuse correct?”

We intentionally learned one route before two. You now have a baseline against which a new route or cache can be compared. The writing style of Phase 2 will be revised after you have evaluated these connected first chapters; its existing workbook remains available as a reference, not an instruction to rush ahead.


## Sources and boundaries

- [Current Semantic Router overview](https://vllm-sr.ai/docs/overview/semantic-router-overview/), checked 1 December. Current main can differ from this legacy lab.
- [Gemini OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai) and [deprecation schedule](https://ai.google.dev/gemini-api/docs/deprecations), checked 1 December. Availability is still tested per key/model/request.
- [Legacy plan implementation](https://github.com/vllm-project/semantic-router/blob/v0.4.0/src/semantic-router/pkg/apiserver/route_router_config_plan.go).
- Local source inspected: this lab venv's `cli/commands/runtime.py`, `runtime_support.py`, `config_management.py`, `managed_storage_detection.py`, `service_defaults.py`, `runtime_stack.py`, and `container_start.py`.
- Source files for the response lifecycle include `pkg/extproc/req_filter_response_api.go`, `processor_response_object.go`, `pkg/responseapi/store.go` and `pkg/responsestore/redis_store.go`. Check the revision of your running image before matching a trace to a source line.
- Historical issue/fix context: [#5643](https://github.com/vllm-project/semantic-router/issues/5643), [#5652](https://github.com/vllm-project/semantic-router/pull/5652), [#5662](https://github.com/vllm-project/semantic-router/issues/5662), [#5846](https://github.com/vllm-project/semantic-router/pull/5846), and response-field compatibility [#5847](https://github.com/vllm-project/semantic-router/pull/5847). The linked discussions record the review history.

