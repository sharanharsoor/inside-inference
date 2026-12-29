# Phase 0: understand the system before asking it to answer

Compare [the measured host](../inference-results/phase00/host.json) with [the port ledger](../inference-results/phase00/port-ledger.md). The [full experiment index](EXPERIMENTS.md) links the follow-up tests.

[The story and reading order](README.md) | [Next chapter: operate one real request](phase-01-operate-semantic-router.md)

## Before opening a terminal

Imagine that you own a small customer-support assistant. Your application accepts a message, asks a model to help, and displays an answer. Later you may want to choose between models, preserve a conversation, investigate failures, and understand where time and memory go. That is the one application we will keep returning to throughout this book. It is a fictional learning use case, not a claim that this lab contains production support data.

At first, the application could call Gemini directly. A single provider does not make a routing layer compulsory. We will deliberately place a local gateway in front of that same provider so we can understand one additional layer at a time. Once that path is familiar, Phase 2 adds a meaningful choice between destinations. Only later do we move inside inference engines and KV memory.

![Where the first two chapters lead](assets/story/learning-story.png)

For now, picture only this:

```mermaid
flowchart LR
    A[Our support application] --> G[Local gateway we want to understand]
    G --> M[Model service that generates an answer]
```

Suppose the application fails to answer. Before editing YAML or restarting containers, what would you need to know? You would need to identify the software handling each part, the address the application calls, and which boundary actually failed. An image on disk, a running process, a healthy administrative endpoint, and a successful model answer are different observations. Confusing them leads to random restarts.

**This chapter's end goal is a system passport:** one short explanation of the components, addresses, software identities, and remaining unknowns in your lab. Your existing port ledger can become that passport. The goal is not a directory full of command output. By the end, you should be able to explain why the next chapter tests Gemini directly before testing the gateway.

## Reading an existing inventory

If this is your first run, use the recorded output to make a prediction. On a return visit, check what has changed. Repeat a command when you need a missing observation or want to test a prediction.

The example inventory combines three observations made on different dates.

- On **1 December**, the Router, Envoy and Redis containers showed `Up 12 days`. Management on `8080` answered HTTP 200.
- On **2 December**, the image inspection identified Linux ARM64 builds for Router and Envoy. Neither supplied a source revision label.
- The ledger started as a blank file. Later in this lab we will fill its rows from these observations.
- At the time of this inventory the most recent evidence of **real model generation** came from **19 November**. The inventory left that test for the next lab.

These dates help you resume without erasing what you learned. They do not promise a service stays healthy indefinitely. The logical map is reusable; a runtime health claim belongs to the time it was checked.

### One session prerequisite before any command

If you are only reading the worked examples, leave the terminal alone. If you
choose to run any command in this chapter, establish these paths once first,
even when you skip an earlier optional experiment:

```bash
export INFERENCE_LAB=$HOME/Projects/learning/inference-lab
export SR_LAB_DIR="$INFERENCE_LAB/sr-from-scratch"
export PHASE0_EVIDENCE="$INFERENCE_LAB/evidence/phase-00-$(date +%Y%m%dT%H%M%S)"
mkdir -p "$PHASE0_EVIDENCE"
```

`export` makes each value available to child commands in this terminal. It does
not permanently configure the machine. The timestamp gives a fresh experiment
its own output directory, preserving old captures. If you are simply reading an
existing passport, keep that file; no fresh directory or repeated lab is needed.
Do not paste a later `tee` command into a new terminal without establishing its
output directory first.

## 0.1 First find the actors, not the ports

The gateway in our selected release consists of Envoy and Semantic Router. Envoy receives the application's HTTP request. It asks Semantic Router to inspect the request and select a route. Envoy then makes the outgoing HTTP request to the model service. In this first lab, that service is hosted Gemini.

```mermaid
flowchart LR
    A[Support application] -->|Send a chat| E[Envoy]
    E <-->|Inspect and choose a route| R[Semantic Router]
    E <-->|Generate the answer| M[Gemini]
```

Notice the branching shape. Semantic Router is consulted by Envoy; it is not simply another HTTP forwarding box between Envoy and Gemini. Phase 1 proves the distinction with configuration and logs. You do not need the details of gRPC yet to understand this responsibility split.

Three words now need precise meanings. An **image** is a packaged software artifact. A **container** is an instance created from an image. A **process** is executing software, inside a container or directly on the host. Downloading a Dashboard image makes software available; it does not start a web UI.

Our lab adds Redis for a configured storage feature. It is a supporting component, not another compulsory forwarding hop for every chat. We will give it a concrete job when the support conversation has a second turn in Phase 1. For now, note "supporting response store" rather than forcing an unfamiliar database into the main request path.

### Read an inventory before collecting your own

The 1 December inventory included the following containers.

```text
sr-learning-vllm-sr-envoy-container     Up 12 days
sr-learning-vllm-sr-router-container    Up 12 days
sr-learning-vllm-sr-redis               Up 12 days
vllm-sr-dashboard-container            Exited (143) 4 weeks ago
```

Read these as statements about **instances**, not a checklist of everything we must start. The first three belong to our `sr-learning` stack. The unprefixed Dashboard belongs to an older stack and was stopped. Its state does not make the separate minimal learning stack incomplete.

`sr-learning` is simply the name we chose to distinguish this experiment from other work. It is not a fourth software component. Minimal mode omits Dashboard and observability, while still allowing storage required by the effective configuration.

Predict before typing: if the Dashboard image appears in an image list but its container is exited, will opening a browser make it start? No. Starting it is an explicit deployment action, which belongs to Phase 1 rather than this observational chapter.

### When you need to collect this evidence yourself

Use the session paths established above. Creating their evidence directory did
not start a service; the next command asks the existing container runtime for
an observation.

Ask Docker which instances exist:

```bash
docker ps -a --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}' \
  | tee "$PHASE0_EVIDENCE/container-inventory.txt"
```

`ps -a` includes stopped instances, which explains the weeks-old services in your output. `tee` displays and saves output; it does not interpret it. Start with `NAMES` and `STATUS`, and identify our named stack. Other projects' Postgres or notebook containers are not automatically part of it.

Now ask a different question, which software packages are cached:

```bash
docker image ls --digests --filter 'reference=ghcr.io/vllm-project/semantic-router/*' \
  | tee "$PHASE0_EVIDENCE/router-image-inventory.txt"
```

This list cannot establish which services are running. It identifies artifacts. You can now answer the first diagnostic question: **are we discussing missing software, a stopped instance, or an active service?**

That still does not tell the support application where to send a message. We need addresses next.

## 0.2 Turn an address into a path you can explain

Calling `http://127.0.0.1:8899` selects an address and a port. On your Mac, that loopback address means your Mac's local network namespace. Inside a container, the same address usually refers to that container's namespace. The text is the same; the place from which it is used changes its meaning.

Docker's port publication connects these namespaces. Your output contained:

```text
127.0.0.1:8899->8899/tcp
```

The left side is the host address and port your application can call. The right side is the container destination port. The numbers happen to match here. They do not have to match, and `EXPOSE` metadata alone does not establish this publication.

Notice `10000/tcp` in the Envoy row without a host-address arrow. That is exposed-port metadata in this display, not proof that the Mac publishes 10000 or serves the application there. Your actual gateway publication was 8899.

### Why did lsof say OrbStack instead of Router?

`lsof` observes host processes and sockets. The sample output showed OrbStack listening on the published ports because it manages forwarding into the container environment. It did not show a native macOS process named Semantic Router on every port.

```bash
lsof -nP -iTCP -sTCP:LISTEN \
  | tee "$PHASE0_EVIDENCE/host-listeners.txt"
```

The flags select listening TCP sockets with numeric addresses/ports. This helps find a host-port owner or conflict. It cannot alone explain which program behind a forwarding socket handles an HTTP request. Combine it with Docker's configured bindings:

```bash
docker inspect --format '{{.Name}}: {{json .HostConfig.PortBindings}}' \
  sr-learning-vllm-sr-router-container \
  sr-learning-vllm-sr-envoy-container
```

The recorded Router binding included:

```text
"8080/tcp":[{"HostIp":"127.0.0.1","HostPort":"8080"}]
```

The map key names the container port. `HostIp` and `HostPort` name the host side. This supports the conclusion that the Router's container port 8080 is published on the Mac's loopback port 8080. It does not yet prove the application answered successfully.

### Why are there several ports?

They support different conversations. The support application uses traffic port **8899** to ask a model question. Envoy consults Semantic Router using **50051** for policy processing. An administrator uses the Router's management API on **8080** to inspect or manage it. Metrics on **9190** describe observations. Redis on **6379** supports storage. Dashboard **8700** matters only if that UI is started.

You already acted as an administrator when you queried `/health`. "Operator" means you or administration software, not another container or an implicit Kubernetes controller. Phase 1 shows the CLI using Docker operations to start containers and Router HTTP management operations after the application exists. The Router cannot create itself through a management endpoint that is not yet listening.

It would be technically possible to proxy administrative HTTP through an explicitly configured gateway route. Our deployment exposes a direct administrative path. The important distinction is the APIs' function and access, not a rule that every system must use separate external port numbers.

### Where do the container names work?

The network inspection supplied another piece of the passport:

```text
Router:  application network + data network
Envoy:   application network
Redis:   data network
```

Collect the exact names when you need them:

```bash
docker inspect \
  --format '{{.Name}}: {{range $name, $network := .NetworkSettings.Networks}}{{$name}} {{end}}' \
  sr-learning-vllm-sr-router-container \
  sr-learning-vllm-sr-envoy-container \
  sr-learning-vllm-sr-redis
```

On our user-defined Docker networks, containers can use configured container/service names for discovery. Such a name is not automatically a DNS name on the Mac. `host.docker.internal` names another direction, a runtime-supported way for a container to reach the host. We verify that direction later with a local fixture.

Membership explains the intended topology; it is not a complete security audit. You now know **where a request could go**. Next we ask whether a service actually answers.

## 0.3 Ask one small question, then stop at what it proves

Suppose all three containers say `Up`. Can we tell the support team generation works? No. Running containers do not establish that a provider accepted a request and returned usable output.

Our first active probe is deliberately narrower. It asks the Router's management API whether its health endpoint responds:

```bash
curl --include --silent --show-error --max-time 10 \
  http://127.0.0.1:8080/health \
  | tee "$PHASE0_EVIDENCE/management-health.txt"
```

`--include` keeps headers so you can see the HTTP status. `--show-error` preserves transport errors, `--max-time 10` bounds the attempt, and `tee` keeps evidence. This command does not ask Gemini to generate text.

The observed response on 1 December included:

```text
HTTP/1.1 200 OK
Date: Tue, 01 Dec 2026 15:02:46 GMT

{"status":"healthy","service":"classification-api"}
```

This establishes a successful management-health request at that time. `classification-api` is the build's service label, not proof that a classifier ran on a chat. It says nothing about today's Gemini quota or generated answer, because that operation was never exercised by this command.

![Different questions require different evidence](assets/story/evidence-ladder.png)

Read this as increasing coverage, not a compulsory deployment sequence. A model request can work without optional response retention. Conversely, a healthy Redis connection cannot prove a model reply.

The important result is: **our observed minimal stack was running and management was reachable; the next unanswered question is whether the model path works now.** We are not failing Phase 0 because it did not test something reserved for Phase 1.

If health fails, use the map instead of guessing:

- No named container exists: creation/startup has not been established. Phase 1 supplies that branch.
- Router is stopped: inspect bounded startup logs in Phase 1. Image inspection cannot fix a stopped process.
- Container runs but the binding differs: use the observed management publication and record the changed configuration.
- Management works but a chat fails: keep the management success and investigate the separate traffic/model path.

Your evidence should narrow the next question. It does not need to prove everything at once.

## 0.4 Identify the machine and software you are reasoning about

Now the hardware and version commands have a reason. Another engineer reproducing a failure needs to know which artifact ran. Installing a local model later requires the actual platform and memory budget.

### The Mac and Linux container environment are different layers

```bash
uname -m | tee "$PHASE0_EVIDENCE/host-architecture.txt"
sysctl -n machdep.cpu.brand_string | tee "$PHASE0_EVIDENCE/chip.txt"
sysctl -n hw.memsize | tee "$PHASE0_EVIDENCE/memory-bytes.txt"
sw_vers | tee "$PHASE0_EVIDENCE/macos.txt"
df -h "$INFERENCE_LAB" | tee "$PHASE0_EVIDENCE/disk.txt"
```

`uname` identifies architecture; the chip name identifies the processor; memory bytes divided by `1024**3` gives GiB; the OS version determines supported Mac engine backends; free disk tells us whether dependencies and model artifacts have room. Disk capacity is not model-memory capacity.

The inventory reported M4 Pro and 48 GB memory. This helps choose a small first local model. It does not mean all 48 GB are free for weights, and ARM64 does not mean CUDA support.

```bash
docker version --format 'Client={{.Client.Version}} {{.Client.Os}}/{{.Client.Arch}} Server={{.Server.Version}} {{.Server.Os}}/{{.Server.Arch}}' \
  | tee "$PHASE0_EVIDENCE/docker-version.txt"
docker context show | tee "$PHASE0_EVIDENCE/docker-context.txt"
```

The client runs on your host; its selected engine runs the Linux container environment. A macOS ARM64 client and Linux ARM64 server are therefore compatible observations. The context identifies which engine your commands address. If that engine is unavailable, reinstalling the Router Python package is not the first remedy.

### Which vllm-sr program did the shell choose?

```bash
command -v vllm-sr
test -x "$SR_LAB_DIR/.venv/bin/vllm-sr"
"$SR_LAB_DIR/.venv/bin/vllm-sr" --version \
  | tee "$PHASE0_EVIDENCE/isolated-cli-version.txt"
"$SR_LAB_DIR/.venv/bin/python" --version \
  | tee "$PHASE0_EVIDENCE/python-version.txt"
```

The first command identifies the executable a bare `vllm-sr` resolves to. The explicit paths identify the isolated environment our next chapter uses. Global and venv executables can differ, which matters when their flags or fixes differ.

The earlier lab reported CLI 0.4.0. If the isolated path is absent, record that and use Phase 1's setup branch. Do not silently substitute another executable. A failed `test` returns a nonzero status without necessarily printing a sentence.

### Which image, rather than which tag name?

The 2 December inspection recorded:

```text
Router: v0.4.0, linux/arm64, digest beginning f6037c06796d
Envoy:  v1.35.3, linux/arm64, digest beginning 4d496918618a
Both:   Revision=not-recorded
```

The full identifiers belong in your capture; their first twelve characters keep this example readable. These images reported matching local IDs and registry digests. Do not generalize that equality to every multi-platform image.

One more connection matters: inspecting a tag identifies the local image object
that tag currently names, not necessarily the image used by an existing
container. A tag could have moved since the container started. For an existing
named stack, record the container's actual image ID too:

```bash
docker inspect --format '{{.Name}} actual-image-id={{.Image}} configured-reference={{.Config.Image}}' \
  sr-learning-vllm-sr-router-container sr-learning-vllm-sr-envoy-container \
  | tee "$PHASE0_EVIDENCE/running-container-images.txt"
```

If those containers do not exist, skip this observation and let Phase 1 create
them. When they do exist, compare `.Image` with the inspected local image ID.
This bridges the package on disk to the instance actually running. The command
is prepared here; its result was not in the original December observations.

Refresh that capture only when needed and for images actually present:

```bash
docker image inspect \
  --format 'Tags={{json .RepoTags}} ID={{.Id}} Digests={{json .RepoDigests}} Platform={{.Os}}/{{.Architecture}} Exposed={{json .Config.ExposedPorts}} Revision={{with index .Config "Labels"}}{{with index . "org.opencontainers.image.revision"}}{{.}}{{else}}not-recorded{{end}}{{else}}not-recorded{{end}}' \
  ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0 \
  envoyproxy/envoy:v1.35.3 \
  | tee "$PHASE0_EVIDENCE/image-provenance.txt"
```

A tag is a readable reference. A digest identifies registry content. An image ID identifies the local object. A source revision label, when supplied, can connect the artifact to a code commit. These answer related but different questions.

`Revision=not-recorded` means this metadata did not establish a commit. It is not an application failure. The earlier formatter incorrectly assumed the optional Labels map existed; your corrected run repaired the inspection without restarting a healthy service. Sometimes the measuring tool fails independently of the measured system.

If a friend says a behavior was fixed in source, your passport helps ask the right follow-up: **am I running that changed artifact?** A new checkout on disk is not automatically a new container image.

## 0.5 Write the handover to your next chapter

The ledger is your memory bridge, not homework for its own sake. When returning after a break, remember the system, the strongest evidence, and the next unanswered question instead of every command.

Here is a useful passport paragraph based on the recorded output:

> My support application's local entrance is Envoy at 127.0.0.1:8899. Envoy consults the Router for policy. Router management is separately published at 127.0.0.1:8080. On 1 December, the named Router, Envoy and Redis containers were running and management returned HTTP 200. That does not show a fresh model answer. My next task is to verify the model directly and then through this local path.

That explanation lets you predict why a successful 8080 check does not eliminate an 8899 or upstream-provider failure.

Compare your ledger with the example below. Write down one conclusion and one question that needs another check. Replace the example values with your own measurements before treating the ledger as a current report.

```bash
if [ -d "${PHASE0_EVIDENCE:-}" ]; then
  cat > "$PHASE0_EVIDENCE/my-port-ledger.md" <<'MD'
# My system passport

Use case: understand one support-assistant request through a local gateway.
Evidence basis: supplied inventory/health on 1 December and image inspection on 2 December 2026.

- App entrance: 127.0.0.1:8899 -> Envoy container port 8899.
- Management: 127.0.0.1:8080 -> Router port 8080; health answered HTTP 200 on 1 December.
- Metrics publication: 127.0.0.1:9190 -> Router port 9190; contents not checked here.
- Policy channel: Router port 50051; mounted proxy configuration and correlated runtime activity are examined in Phase 1.
- Redis publication: 127.0.0.1:6379 -> Redis port 6379; response-store consumer previously verified, fresh retention untested.
- Dashboard: absent from the named minimal stack; old unprefixed Dashboard stopped.
- Networks: Router on app/data; Envoy on app; Redis on data.
- Images: Router v0.4.0, Envoy v1.35.3, Linux ARM64. Full identities in image-provenance.txt; source revision labels absent.
- CLI: isolated sr-from-scratch venv, earlier reported 0.4.0; preserve the current version capture.

Conclusion: an active container, a published address, management health and model generation are separate claims.
Next question: does the model answer now, directly and then through the gateway?
MD
  cat "$PHASE0_EVIDENCE/my-port-ledger.md"
else
  printf '%s\n' 'Use your existing Phase 0 evidence directory before writing the passport.'
fi
```

Copy the whole block, including the standalone closing `MD` and final `fi`. `heredoc>` means the shell is waiting for remaining input, not that the Router failed. Ctrl-C cancels an unfinished entry. Writing this explanation does not reverify the services it describes.

### Check understanding before running anything else

Try these using the story rather than a memorized command:

1. The Dashboard image exists, but its container is stopped. What could you claim about a live UI? Only that the software is available; a running UI was not established.
2. The named containers are up and 8080 answers, but a chat fails. Which success do you keep? Management health. Which path remains to investigate? Traffic and the model backend.
3. Why record image identity? To distinguish the executing artifact from a tag, package version, or source checkout someone edited.
4. Why will Phase 1 call Gemini directly first? To separate provider access from the local gateway's behavior.

If an answer feels shaky, reread its scene. Repeating an unrelated inventory command will not create the missing connection.

## 0.6 Close this chapter without losing your place

You are ready for Phase 1 when you can explain your own passport and its unknowns. You do not need every optional service running, a revision label the image never supplied, or another set of screenshots merely to satisfy a checklist.

After several days away, read the passport paragraph first. When you are about to operate the lab, refresh the narrow observations that can change instead of rebuilding everything from memory:

```bash
docker ps -a --filter 'name=sr-learning-vllm-sr' \
  --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
curl --include --silent --show-error --max-time 10 http://127.0.0.1:8080/health
```

If output differs, preserve the old result as history and record the new state. A stopped or absent lab is an entry condition for Phase 1's startup branch, not proof that your earlier learning disappeared. The map still tells you what you intend to start and where to look.

Our handover is specific: **we know the actors and addresses, we have management evidence, and we still need a current model answer.** [Phase 1](phase-01-operate-semantic-router.md) begins with that unanswered question. It tests the provider, adds the gateway to the same request, then explains how to operate and recover the resulting system. That is why these observations belong before it.

Keep four sentences in your session bookmark: what the application is trying to do; the path you can explain; the latest verified boundary and date; the one question you will answer next. You can resume from that, rather than from an empty terminal and an unexplained command list.

### Sources and boundaries

This chapter uses recorded observations and the selected legacy CLI/Router 0.4.0 with Envoy 1.35.3. It does not assume current main has the same architecture.

For implementation detail: [Docker networking](https://docs.docker.com/desktop/features/networking/), [image inspection](https://docs.docker.com/reference/cli/docker/image/inspect/), [client/engine roles](https://docs.docker.com/engine/), and [pinned Semantic Router source](https://github.com/vllm-project/semantic-router/tree/v0.4.0). OrbStack is a separate runtime; observations from your selected setup remain authoritative for this lab.
