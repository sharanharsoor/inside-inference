# Phase 9: Integrate the stack and choose a contribution

Written 1 December 2026. This final phase turns the earlier exercises into one explainable system and one bounded contribution proposal. Complete the real local-engine path in [Phase 4](phase-04-vllm-engine.md) or [Phase 6](phase-06-sglang.md), plus the supported local parts of [Phase 8](phase-08-llm-d.md). The optional GPU extensions are not prerequisites to a useful local capstone.

The 29 December 2026 CPU experiments have two parts. First diagnose a wire-format incompatibility. Then [trace a model choice, a replica choice and a picker outage](assets/phase-09/real-pool.md) across two real vLLM servers. The native Metal commands describe an alternate path. No issue or PR was submitted.

## 9.0 Define the capstone before starting

The Mac capstone contains a real model engine and Semantic Router. The separate Kubernetes simulator exercise demonstrates control-plane behavior. Keep those demonstrations separate in your recording. Compose SR with a real llm-d pool only after the GPU-cluster extension has its own generation and routing evidence.

```mermaid
flowchart LR
    C[Client] --> E[Envoy traffic entry]
    E <--> R[Semantic Router model policy]
    E --> M[Local real inference engine]
    M --> W[Model weights and KV state]
    R -. optional retained Responses objects .-> D[Redis]
```

This diagram is the pinned Semantic Router v0.4.0 Envoy topology from our early labs. It does not describe every later SR release. In a real distributed extension, model policy chooses an appropriate model/pool, while endpoint routing selects a serving replica within the chosen pool. These are different decisions.

### Choose an outcome you can demonstrate

Write these five sentences in your own words before using commands:

1. The client sends an OpenAI-compatible request to ______.
2. The component selecting the logical model is ______.
3. The component actually generating tokens is ______.
4. The request's host/container network boundary is ______.
5. The simulator demonstration is separate because ______.

Your final evidence should include one real response, one route trace, one controlled failure/recovery, and one honest explanation of timing and caching. A large architecture diagram without a working request is not the capstone.

## 9.0b One real incident, from first symptom to recovery

Imagine the operator sees a healthy router, but every visitor gets an error. The usual instinct is to restart the server. Before doing that, use the same prompt and move the probe one hop closer to the model.

This is the recorded CPU capstone. The native Mac variation in 9.1 to 9.4 uses a different model format and backend port. Choose one. The working CPU replay needs the model folder from the Phase 5 CPU comparison, the installed Semantic Router v0.4.0 CLI from Phase 1, Docker, and the cached images below. No hosted provider or API key is needed. Keep this stack separate from the Kubernetes demonstration.

```mermaid
flowchart TD
    C[Client] --> E[Envoy on host port 9099]
    E --> S[Router ext_proc on 50051]
    S --> E
    E --> A[vLLM HTTP on host port 18010]
    A --> Q[Qwen generation on CPU]
    O[Operator] --> M[Router management on host port 8280]
```

**Follow the three model names.** The client requests `auto`. The policy chooses `local-engine-lab`. The provider translates this to `lab-engine`, the model alias served by vLLM. Qwen2.5-0.5B-Instruct is the underlying checkpoint. Envoy forwards traffic to the backend and consults the router during processing. In this stack a valid model response must also survive the return path.

### What came back

| Test | Direct chat | Routed chat | Router health |
|---|---|---|---|
| Original engine, three prompts | 200 | 502 | 200 |
| Text-only adapter, same three | 200 | 200 | 200 |
| Engine stopped | Connection failed | 503 | 200 |
| Matching settings, adapter absent | 200 | 502 | 200 |
| Matching settings, adapter restored | 200 | 200 | 200 |

The answer to “Reply only with the word Blue.” was `Blue.` including the period. The other two responses identified Paris and evaluated 14 + 8 as 22. The punctuation is worth noticing. Working transport does not guarantee perfect instruction following.

1. **Confirm the route.** Matching request IDs joined the router decisions to Envoy. All nine requests selected `local-default` and `local-engine-lab`, including the failures.
2. **Find the boundary.** Direct chat worked. For each 502 the router logged `neutral_response_decode_failed` and named `choices[0].weight_versions`. The direct vLLM 0.35.0 JSON contained that field with a null value. The strict decoder in the tested router rejected it.
3. **Change one variable.** The first working run also omitted optional instrumentation flags. That left two explanations. In the control pair we held those flags fixed and removed only the adapter. The same 502 returned. Restoring the adapter brought back 200.
4. **Distinguish a second failure.** With only inference stopped, direct chat failed to connect and Envoy returned 503. The health probe continued to reach the management service. A different failure at a different boundary required a different fix.

Inspect the [joined trace](../inference-results/phase09/trace.json), [three original attempts](../inference-results/phase09/original-incompatible.json), [successful requests](../inference-results/phase09/healthy.json), [outage](../inference-results/phase09/down.json), [control](../inference-results/phase09/no-adapter.json) and [recovery](../inference-results/phase09/restored.json).

The [adapter](assets/phase-09/compat.py) runs in the vLLM HTTP process. It removes a null `weight_versions` member on successful non-streaming chat JSON. It leaves a populated value intact. It buffers the small JSON response and assumes a controlled local text-only client. It is a teaching workaround for this specific version pair. We did not validate production use, tools, compression, general streaming compatibility or a newer router release.

### Repeat the working request

Check that the `sr-capstone` stack name and host ports 9099, 8280, 9390, 50251, 6579 and 18010 are unused. Work only with your own fresh lab. Use the same public model snapshot from Phase 5. Set these in both terminals.

```bash
export WORKBOOK="$HOME/inference-learning-workbook"
export LAB9="$WORKBOOK/assets/phase-09"
export CPU_MODEL="$HOME/Projects/learning/inference-lab/engine-lab/models/qwen05-hf"
export PHASE54_PORT=18010
export SR_CLI="$HOME/Projects/learning/inference-lab/sr-from-scratch/.venv/bin/vllm-sr"
export VLLM_SR_STACK_NAME=sr-capstone VLLM_SR_PORT_OFFSET=200
```

Terminal A starts the model and HTTP adapter on a loopback-only host binding. The [launcher](assets/phase-09/serve.sh) mounts the model and adapter read-only.

```bash
sh "$LAB9/serve.sh"
```

Terminal B starts the gateway after the model is ready. Keep the generated state and logs out of any public bundle. The [routing configuration](assets/phase-09/route.yaml) assumes the Docker host alias available in this Mac lab.

```bash
curl -fsS http://127.0.0.1:18010/health
export RUN9="$HOME/Projects/learning/inference-lab/capstone-$(date +%Y%m%dT%H%M%S)"
mkdir -p "$RUN9"
cd "$RUN9"
cp "$LAB9/route.yaml" config.local-engine.yaml
"$SR_CLI" config validate --config config.local-engine.yaml
"$SR_CLI" serve --config "$PWD/config.local-engine.yaml" \
  --replace-active-config --target docker --runtime docker --minimal \
  --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --envoy-image envoyproxy/envoy:v1.35.3 --image-pull-policy never
```

Read the [probe](assets/phase-09/capstone.py) before running it. Each stage opens its output file exclusively. Preserve a failed run and use a new file when retrying.

```bash
python3 "$LAB9/capstone.py" --stage healthy --output healthy.json
docker exec sr-capstone-vllm-sr-envoy-container tail -n 5 /var/log/envoy_access.log
docker logs --tail 250 sr-capstone-vllm-sr-router-container 2>&1 | grep -E 'routing_decision|neutral_response_decode_failed'
```

For the outage, stop only the engine in Terminal A. Wait until Docker has removed `guide-capstone-engine`, then run the first line below in Terminal B. Restart the same engine in A, wait for health and run the recovery line. If a shutdown is still completing, Docker may briefly report a name conflict. Let that container finish before restarting.

```bash
python3 "$LAB9/capstone.py" --stage down --output down.json
# After restarting the engine and confirming its health
python3 "$LAB9/capstone.py" --stage restored --output restored.json
```

To reproduce the negative control, stop A and copy its launcher alongside the original with only `--middleware compat.lab_response` removed. Run that copy and repeat a direct and routed request. In the tested pair, expecting successful recovery would make the probe assertion fail. Inspect the saved responses before restoring the adapter. Finish in Terminal B with `"$SR_CLI" stop` after confirming the stack name and working directory, then stop Terminal A.

### Decide whether the reproduction is still actionable

We traced the 502 to one response member and [replayed six fixtures on two source revisions](assets/phase-09/codec.md). The later codec accepted both null and populated versions of the field and preserved the answer. The same source also passed 22 upstream provider fixtures. Existing work already addresses this symptom. Keep this as a version compatibility lesson and avoid opening a duplicate. Sections 9.6 and 9.7 explain what to do if a different issue remains reproducible.


## 9.1 Re-establish the known local engine

Use the Phase 4 or Phase 6 chapter to start one supported engine. For the Phase 4 Mac lane, the model is the pinned MLX-format Qwen 0.5B snapshot, the served alias is `lab-engine`, and the HTTP port is `8010`. These are lab choices, not product requirements. Keep its foreground terminal open.

In a second terminal, establish the capstone workspace:

```bash
export WORKBOOK_DIR=$HOME/inference-learning-workbook
export LEARN_ROOT="$HOME/Projects/learning/inference-lab"
export PHASE9="$LEARN_ROOT/phase-09"
export SR_CLI="$LEARN_ROOT/sr-from-scratch/.venv/bin/vllm-sr"
mkdir -p "$PHASE9/evidence" "$PHASE9/router"
"$SR_CLI" --version
curl --fail --silent --show-error --max-time 10 http://127.0.0.1:8010/v1/models \
  > "$PHASE9/evidence/engine-models.json"
python3 -m json.tool "$PHASE9/evidence/engine-models.json"
```

Expected: CLI `0.4.0` for this legacy topology and a model listing that includes the Phase 4 served alias. If versions or aliases differ, record the difference and use the matching prior chapter. Do not silently feed the legacy recipe into a newer CLI.

### Prove direct generation now

```bash
curl --silent --show-error --max-time 90 \
  --dump-header "$PHASE9/evidence/direct.headers.txt" \
  --output "$PHASE9/evidence/direct.response.json" \
  --write-out 'HTTP %{http_code}\nTotal seconds %{time_total}\n' \
  -H 'Content-Type: application/json' \
  --data-binary @- http://127.0.0.1:8010/v1/chat/completions <<'JSON'
{
  "model": "lab-engine",
  "messages": [{"role": "user", "content": "Reply with exactly: Local capstone connected."}],
  "stream": false,
  "max_tokens": 64,
  "temperature": 0
}
JSON

python3 -m json.tool "$PHASE9/evidence/direct.response.json"
```

Expected: HTTP 200 and a model-generated answer. A small model may not obey the exact-text instruction perfectly. Inspect the response rather than inventing the expected content. If generation fails, repair the direct engine before introducing Router.

## 9.2 Create an isolated Router configuration

Use a new stack named `sr-capstone` and host-port offset `200`. The source listener remains `8899`, while the expected host traffic port becomes `9099`; default management becomes host `8280`. The backend address `host.docker.internal:8010` does not receive that offset. It identifies the independently running engine.

Check these host ports before starting:

```bash
lsof -nP -iTCP:9099 -sTCP:LISTEN
lsof -nP -iTCP:8280 -sTCP:LISTEN
lsof -nP -iTCP:9390 -sTCP:LISTEN
lsof -nP -iTCP:6579 -sTCP:LISTEN
```

No listener is the desired preflight result. `lsof` may exit 1 when it finds none. If a port is occupied, identify its owner. Do not stop an unrelated project to make this guide work; choose a free, consistent offset and recalculate the host-port ledger.

Create this source configuration:

```bash
cat > "$PHASE9/router/config.local-engine.yaml" <<'YAML'
version: v0.3
listeners:
  - name: capstone-http
    address: 127.0.0.1
    port: 8899
    timeout: 120s
providers:
  defaults:
    model: local-engine-lab
  models:
    - name: local-engine-lab
      provider_model_id: lab-engine
      api_format: openai
      backend_refs:
        - name: local-engine
          provider: vllm
          endpoint: host.docker.internal:8010
          protocol: http
          weight: 100
routing:
  modelCards:
    - name: local-engine-lab
  decisions:
    - name: local-default
      description: Send this capstone's requests to the local real engine.
      priority: 100
      rules:
        operator: AND
        conditions: []
      modelRefs:
        - model: local-engine-lab
          use_reasoning: false
YAML

"$SR_CLI" config validate --config "$PHASE9/router/config.local-engine.yaml"
```

`provider: vllm` here selects the configured OpenAI-compatible backend integration; it does not turn an MLX-based server into CUDA vLLM. Record the engine actually running. The logical alias, served HTTP model ID, and model checkpoint are separate identities.

### Check images and start only the capstone stack

```bash
docker image inspect \
  ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  envoyproxy/envoy:v1.35.3 redis:7-alpine \
  --format '{{json .RepoTags}} {{.Id}} {{.Os}}/{{.Architecture}}'
export VLLM_SR_STACK_NAME=sr-capstone
export VLLM_SR_PORT_OFFSET=200
cd "$PHASE9/router"
"$SR_CLI" serve --config "$PHASE9/router/config.local-engine.yaml" \
  --replace-active-config --target docker --runtime docker --minimal \
  --router-image ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  --envoy-image envoyproxy/envoy:v1.35.3 \
  --image-pull-policy never
```

The image inspection must succeed first. If an image is missing, return to Phase 1's explicit image-acquisition step. A fresh runtime directory can also require the Router's selected model-runtime artifacts; inspect those startup logs and keep the download within your lab budget. No Google key is required for this local-backend capstone.

`--minimal` omits Dashboard and observability components while required storage can still run. Verify actual inventory rather than assuming a fixed container count from the flag name.

```bash
"$SR_CLI" status
docker ps -a --filter name=sr-capstone-vllm-sr \
  --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}'
curl --fail --silent --show-error --max-time 10 http://127.0.0.1:8280/health
```

Expected host bindings follow the chosen offset, but Docker inspection and actual probes are the evidence. A status disagreement in this legacy version is not permission to declare generation healthy or broken without probing the relevant endpoint.

### Test the container-to-host boundary

```bash
docker exec sr-capstone-vllm-sr-router-container python3 -c \
  'import urllib.request; print(urllib.request.urlopen("http://host.docker.internal:8010/v1/models", timeout=5).status)'
```

Expected: HTTP 200 from the model listing as seen inside the runtime network. This does not generate tokens. OrbStack documents [`host.docker.internal`](https://docs.orbstack.dev/docker/network#connecting-to-servers-on-mac) for reaching Mac servers. Other runtimes and bind addresses can behave differently. If the host probe worked but this fails, diagnose host-gateway DNS, the engine's listening interface, and firewall/routing. Consult the selected runtime's instructions before changing the bind address. A host-only successful curl does not establish container reachability.

## 9.3 Prove routed generation and explain the path

```bash
curl --silent --show-error --max-time 90 \
  --dump-header "$PHASE9/evidence/routed.headers.txt" \
  --output "$PHASE9/evidence/routed.response.json" \
  --write-out 'HTTP %{http_code}\nTotal seconds %{time_total}\n' \
  -H 'Content-Type: application/json' \
  --data-binary @- http://127.0.0.1:9099/v1/chat/completions <<'JSON'
{
  "model": "auto",
  "messages": [{"role": "user", "content": "Reply with exactly: Local capstone connected."}],
  "stream": false,
  "max_tokens": 64,
  "temperature": 0
}
JSON

python3 -m json.tool "$PHASE9/evidence/routed.response.json"
grep -iE '^(HTTP/|x-vsr-|x-request-id:)' "$PHASE9/evidence/routed.headers.txt"
docker logs --tail 200 sr-capstone-vllm-sr-router-container 2>&1 \
  | grep -E 'routing_decision|neutral_response_decode_failed|upstream_response_decode_failed'
docker exec sr-capstone-vllm-sr-envoy-container tail -n 10 /var/log/envoy_access.log
```

Expected: successful generation, a selected logical model/decision consistent with the configuration, and a traceable upstream request. Record the actual headers supported by this revision. Correlate one request ID across Router and Envoy where emitted. A selected-model header alone does not prove a particular replica processed a request.

If the legacy Router rejects a provider-specific response field, save the direct body, routed error, image identity, and decoder log. Recheck the relevant upstream fix before proposing a contribution. Do not automatically upgrade several components or strip fields from saved evidence. The capstone has then found a compatibility boundary that needs diagnosis, not a successful end-to-end run.

Run the same three small functional prompts directly and through Router, saving each result separately: an exact text request, a simple arithmetic question, and a short explanation. These are functional observations. Unpaired client-time differences do not isolate pure proxy overhead, because queueing, warmup, cache state, and generation length can differ.

### Retained responses and caches remain separate

The optional Redis experiment in Phase 1 shows storage and retrieval by response ID. Prefix KV reuse in Phase 5 reuses compatible internal state. Response caching in Phase 2 reuses a final answer under a cache policy. Identify which mechanism, if any, each capstone request actually exercised. Do not label every faster second request a cache hit.

## 9.4 Deliberately break one hop, then restore it

Before the failure, save a known-successful routed request. In the local engine's foreground terminal, press Ctrl-C. Leave Router and Envoy running. Then make one bounded direct request and one routed request using the same earlier commands with a ten-second timeout and new filenames.

Also check the independent management endpoint:

```bash
curl --include --silent --show-error --max-time 5 http://127.0.0.1:8280/health
docker logs --tail 100 sr-capstone-vllm-sr-router-container 2>&1
```

Record the actual failure code and elapsed time. A control-plane health response may still succeed while generation fails; test this instead of assuming it. Explain whether the failure is a TCP connection problem, HTTP rejection, unavailable model, protocol mismatch, or policy result.

Restore the engine with its exact Phase 4 or 6 launch, verify direct generation again, then repeat one routed request. Recovery is complete only when the requested output succeeds, not when a process merely reappears in a listing.

## 9.5 Present the separate llm-d demonstration

Use the Phase 8 pinned simulator environment and its saved smoke-test, endpoint-selection, and recovery evidence. If you stopped it, follow that chapter's restart checks and do not reuse the old green result as a current result.

Your capstone narrative should say:

```text
This local request used a real model on my Mac.
This separate Kubernetes request used simulated inference.
The model-policy choice happened here: ...
The endpoint-selection choice happened here: ...
These timings are client measurements: ...
These values are simulator outputs: ...
The optional real GPU-pool composition remains: executed / deferred.
```

The [combined CPU lab](assets/phase-09/real-pool.md) uses file discovery and two real model servers. To extend that result to a Kubernetes InferencePool, repeat the direct and routed tests inside that network and check replica identities, credentials, failures and recovery again.

## 9.6 Choose a contribution with evidence

List the parts you enjoyed and the evidence you can produce: configuration validation, protocol handling, observability, scheduling, KV accounting, cache identity, deployment/controller behavior, performance tools, documentation, or kernels. For each candidate, answer:

1. Can I reproduce the behavior on hardware I can access?
2. Can I locate the code and its nearest relevant test?
3. Can I describe a bounded user-visible improvement?
4. Can I verify it without changing unrelated components?
5. Is it still present at a recorded upstream revision, and is someone already working on it?

The first contribution need not be the deepest kernel. Choose a defect or improvement whose behavior and validation you understand. Keep the earlier bug backlog as a lead list, not a list of confirmed current bugs.

### Create a fresh research checkout, not a modification to earlier PR worktrees

The following commands use Semantic Router as the example project. Other repositories have their own governance and test requirements.

```bash
mkdir -p "$PHASE9/contribution"
git clone https://github.com/vllm-project/semantic-router.git "$PHASE9/contribution/semantic-router"
export CONTRIBUTION_REPO="$PHASE9/contribution/semantic-router"
git -C "$CONTRIBUTION_REPO" rev-parse HEAD > "$PHASE9/evidence/contribution-base-sha.txt"
sed -n '1,240p' "$CONTRIBUTION_REPO/CONTRIBUTING.md"
cat "$CONTRIBUTION_REPO/.github/PULL_REQUEST_TEMPLATE.md"
find "$CONTRIBUTION_REPO/.github/ISSUE_TEMPLATE" -type f
```

Read the checked-out issue form and nearest `AGENTS.md` before editing. Recheck governance immediately before submission. The [current contributing guide](https://github.com/vllm-project/semantic-router/blob/main/CONTRIBUTING.md) checked during authoring requires acceptance and one owning workgroup for nontrivial implementation/PR work. Assignment or a reaction alone does not establish acceptance. Do not assume those rules are identical in another project or forever unchanged.

### Search for existing work using your own chosen keywords

```bash
gh auth status
gh api user --jq .login
gh issue list --repo vllm-project/semantic-router --state all \
  --search 'replace with the specific symptom and component'
gh pr list --repo vllm-project/semantic-router --state all \
  --search 'replace with the same specific symptom and component'
```

The search strings are explicit editing points. Use at least two phrasings, inspect related closed work, and compare exact revisions. Seeing your GitHub username proves account selection for this operation; it does not verify any Gemini, SSO, database, or other service credential.

Write a local issue draft following the selected repository's actual form. Include minimal reproduction, versions, expected/actual behavior, sanitized output, and limitations. Screenshots supplement copyable text and should not expose credentials. If the defect is already fixed upstream, consider a missing regression, release documentation, or another issue only when the remaining gap is reproduced.

External publication is an intentional later action. Review the complete draft and any attachments before using GitHub's submission commands. This workbook creates no issue, comment, PR, or review request for you.

### After acceptance, begin a focused implementation

Confirm the actual issue state using its number:

```bash
export ISSUE_NUMBER=12345
gh issue view "$ISSUE_NUMBER" --repo vllm-project/semantic-router \
  --json title,state,labels,assignees,url
```

Replace `12345` with your accepted tracking issue, and inspect its actual labels/assignment. Then configure identity only in this new checkout:

```bash
git -C "$CONTRIBUTION_REPO" config --local user.name "${CONTRIBUTOR_NAME:?Set your own author name}"
git -C "$CONTRIBUTION_REPO" config --local user.email "${CONTRIBUTOR_EMAIL:?Set your own Git email}"
git -C "$CONTRIBUTION_REPO" switch -c "fix/issue-$ISSUE_NUMBER"
git -C "$CONTRIBUTION_REPO" var GIT_AUTHOR_IDENT
git -C "$CONTRIBUTION_REPO" status --short
```

Your global work identity stays separate. Follow the selected repository's current certificate/sign-off requirements. No AI co-author trailer is required by this workbook.

Implement one regression test around the observed contract, reproduce its failure on the original revision, make the smallest relevant fix, and demonstrate the test passing. Use isolated checkouts/worktrees for before/after comparison; do not temporarily swap source files in the running learning installation. Record any skipped integration/GPU checks as unrun.

For current SR work, inspect the actual changed-file list and substitute those paths into the repository's impact/check commands:

```bash
cd "$CONTRIBUTION_REPO"
git diff --stat
git status --short
export CHANGED_FILES='replace with the actual space-separated changed paths'
make impact ENV=cpu CHANGED_FILES="$CHANGED_FILES"
make check CHANGED_FILES="$CHANGED_FILES"
```

The selected revision's `CONTRIBUTING.md` and nearest directory instructions determine additional integration coverage. A formatter passing does not establish runtime correctness. A unit test passing does not establish a live deployment result. Keep the check set proportionate to the change and expand it when a failure, risk, or repository rule justifies doing so.

### Prepare the reviewable result

Use the actual PR template from the checked-out repository. Its current SR sections are Purpose, Test Plan, and Test Result. Describe the concrete trigger, new behavior, owner, actual executed checks, and remaining limitations. Link `Closes #<issue>` only when the PR really resolves that issue.

Review the complete diff and staged changes, then commit with a DCO sign-off when required:

For a newly created test or source file, stage that exact new path deliberately with `git add <new-file-path>` first. `git add --patch` alone does not discover untracked files. Review every staged new file in the cached diff below.

```bash
git diff --check
git diff
git add --patch
git diff --cached --stat
git diff --cached
git commit -s
git log -1 --format=full
```

The interactive commit lets you write the final factual message after inspecting the staged scope. Check the author and sign-off email. Push/fork/PR publication follows your selected repository's current instructions after the local result is ready. Recheck duplicates and issue acceptance immediately beforehand. Preserve exact PR-body newlines by using a body file if you use `gh`.

The current SR guide distinguishes CI that runs automatically from checks needing committer authorization. Inspect the actual failed/pending job and bot message. A contributor without the required repository permission cannot self-authorize restricted CI. Waiting for authorization is not evidence that tests passed, and a green CI summary alone is not proof of a deployment's application result.

## 9.7 Finish the capstone and publish the learning honestly

Create a final local report with these headings:

```text
System and version manifest
Real components and simulated components
Request path with process/port/config ownership
Direct and routed response evidence
Failure and recovery timeline
Latency/caching observations and measurement limits
What I can explain from source
Contribution candidate and current duplicate/governance check
Unrun hardware-dependent extensions
Article outline and reproducibility instructions
```

Use generic component names in the article's main diagrams. Put our exact `sr-capstone`/`sr-learning` names, ports, and filesystem conventions in the reproducibility appendix. Preserve editable diagram code, exact commands, sanitized raw results, and screenshots. A clear failure and correction can teach more than an unsupported claim of effortless success.

### Cleanup

Stop only the capstone stack, using the same stack selectors and its own working directory:

```bash
export VLLM_SR_STACK_NAME=sr-capstone
export VLLM_SR_PORT_OFFSET=200
cd "$PHASE9/router"
"$SR_CLI" stop
docker ps -a --filter name=sr-capstone-vllm-sr \
  --format 'table {{.Names}}\t{{.Status}}'
```

Stop the engine in its own foreground terminal when finished. Keep evidence, model revisions, and the original `sr-learning` workspace. Do not remove unrelated containers or global caches.

## Completion checklist

- [ ] I can narrate one real local request end to end and identify every relevant process and port.
- [ ] I verified the engine directly and from the Router's network, then through the public traffic endpoint.
- [ ] I have actual generated output and a correlated route trace.
- [ ] I deliberately broke one hop and verified output after restoring it.
- [ ] I can distinguish model selection, replica selection, retained response storage, final-answer caching, and KV reuse.
- [ ] I identify simulator observations and unexecuted GPU extensions explicitly.
- [ ] I wrote a workload-specific conclusion without promising a universally best engine.
- [ ] I rechecked my contribution candidate against a recorded current revision, existing work, and current governance.
- [ ] Any proposed code change has before/after regression evidence and honest test results.
- [ ] My article assets and reproducibility notes are preserved without secrets.

When every local item is supported, you have completed a valid Mac capstone. The optional GPU-cluster capstone remains a separate milestone. Bring back the numbered section and sanitized failing evidence whenever a step needs correction; you do not need a chat round trip between successful steps.
