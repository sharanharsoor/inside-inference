# Which command opened the port?

A program called `vllm-sr` starts Semantic Router. The router's management port doesn't exist yet. How does the program contact a service that hasn't started to ask it to start?

## The command has more than one job

There's a tidy way to make the puzzle disappear. Draw the arrow from the command to **Docker**.

In the [original Mac lab](../lab/inference-results/phase00/host.json), the Docker client ran on macOS and talked to an engine running Linux. That engine could start containers long before any chat software was ready. The Semantic Router command-line interface, or CLI, was one of its customers.

Follow four actions in the [0.4.0 startup walkthrough](../lab/inference-learning-workbook/phase-01-operate-semantic-router.md). They all start with the same program name.

| Action | What receives the work? | What to look for afterward |
|---|---|---|
| `vllm-sr config validate` | A local configuration reader | A result about the proposed file |
| `vllm-sr config envoy` | A local configuration generator | A preview for the proxy |
| `vllm-sr serve` in Docker mode | Docker, then the programs it starts | Running containers, published ports and readiness |
| `vllm-sr config plan` with an endpoint | The running management service | A preview of a proposed change |

The launcher prepared files and networks, arranged for the necessary storage and application containers to start, then checked readiness. In this version that check ran inside the router container against its local `/ready` endpoint. A later operator check from the Mac used `/health`. The first could succeed even if a host port had never been published.

The command can finish while the containers keep running. It's a little like booking a rehearsal room. The person who unlocks the building can go home long before the musicians do.

## A port can be open in two different places

Inside a container, a TCP server ordinarily asks the operating system for a **socket**, binds it to an address and port, and starts listening. The [Python socket examples](https://docs.python.org/3/library/socket.html#example) make those calls explicit. A listener can now accept incoming connections where the network allows.

Outside the container, [Docker can publish a port](https://docs.docker.com/engine/network/port-publishing/). This creates a path from an address on the host to a destination in the container. The exact machinery depends on the runtime. The listening process on a Mac might even belong to [OrbStack's forwarding layer](https://docs.orbstack.dev/docker/network#port-forwarding).

Here's the [second lab's inventory](../lab/inference-results/phase01/base.json), read from the Mac toward the containers. The host ports were deliberately shifted by 300 so we could recognize the second installation.

| Mac loopback | Destination | Job |
|---|---|---|
| 9199 | Envoy 8899 | Receive the application's chat |
| 8380 | Router 8080 | Answer management requests |
| 9490 | Router 9190 | Expose measurements |
| 50351 | Router 50051 | Process proxy events |
| 6679 | Redis 6379 | Store response records |

In `9199 → 8899`, **both numbers describe destinations** at different points in the journey. A client connecting to 9199 usually gets a temporary *source* port from the operating system. The [networking term is ephemeral port](https://www.rfc-editor.org/rfc/rfc6056.html#section-2). We didn't record its number. It would be a mistake to draw the reply as a fresh connection back to a server on the client's port 9199. The reply travels over the connection the client established.

## Who calls the model?

A proxy is a service that accepts a request and can forward it. Envoy did that job here. Semantic Router supplied the policy that helped Envoy decide where to send the chat. A single customer question could involve several independent conversations.

```mermaid
flowchart TD
    C[Chat client] -->|9199 to 8899| E[Envoy]
    E -->|Processing stream on 50051| R[Semantic Router]
    E -->|Fresh question on 18002| F[Local test backend]
    R -->|Saved turns on 6379| S[Redis]
    O[Operator] -->|8380 to 8080| R
```

Each arrow shows who initiates the connection. Envoy's [external processing filter](https://www.envoyproxy.io/docs/envoy/v1.35.3/configuration/http/http_filters/ext_proc_filter) opens a two-way stream to the router. That stream carries instructions about processing a request or response. The filter lives inside Envoy. The router implements the other end. There's no extra container for the filter.

For traffic between these containers, Envoy could use the router's network name and port 50051. The router could reach Redis on 6379. Neither needed the host's offset port for that trip. In the [local control](../lab/inference-learning-workbook/assets/phase-01/retention_control.py), the test backend on the Mac listened on 18002 only while the script was running. A [different run](../lab/inference-results/phase01/hosted-summary.json) used a hosted model over HTTPS. Starting a router doesn't, by itself, start every server its configuration names.

Sometimes the backend isn't needed at all. In the [seven-call trace](../lab/inference-results/phase01/retention.json), reading a saved response by ID returned “Noted.” with zero new backend calls. A linked follow-up made one. That's why a minimal startup could include a Redis container while leaving the optional Dashboard out. The older stopped Dashboard in the [first inventory](../lab/inference-results/phase00/port-ledger.md) supplied no web interface to this stack.

Management had its own path too. After a [configuration preview](../lab/inference-results/phase01/planned.json), 8380 still answered. Only [after activation](../lab/inference-results/phase01/changed.json) did 8381 answer in its place. Chat stayed on 9199. In a later [deliberate engine outage](../lab/inference-results/phase09/down.json), management returned 200 while the chat returned 503. You can have a perfectly useful conversation with the operator interface about a broken application.

## Try separating the two actions

Here's an optional experiment with **predicted outcomes**. It wasn't run for this article. It needs a local Docker engine using ordinary bridge networking, Bash or zsh, curl and an unused host port 18180. Docker may download the Python image. Run it on a development machine. It uses one disposable container, no host mounts and no model.

The trick is to start [Python's small HTTP server](https://docs.python.org/3.12/library/http.server.html#command-line-interface) on 8001 while publishing **8000**. Then start a second listener on 8000 in that same container. We can change exactly one thing without touching the mapping.

```bash
(
  set -eu
  cid=$(docker run -d --rm -w /tmp -p 127.0.0.1:18180:8000 \
    python:3.12-alpine python -m http.server 8001 --bind 0.0.0.0)
  trap 'docker stop -t 2 "$cid" >/dev/null' EXIT

  wait_for_http() {
    docker exec "$cid" python -c '
import http.client, sys, time
for _ in range(30):
    try:
        c = http.client.HTTPConnection("127.0.0.1", int(sys.argv[1]), timeout=1)
        c.request("GET", "/")
        if c.getresponse().status == 200:
            print("HTTP 200 inside on", sys.argv[1])
            break
    except OSError:
        pass
    finally:
        c.close()
    time.sleep(0.1)
else:
    raise SystemExit("No HTTP 200 inside the container")
' "$1"
  }

  host_probe() {
    curl --noproxy '*' --max-time 3 -fsS -o /dev/null \
      -w 'Host HTTP status %{http_code}\n' http://127.0.0.1:18180/
  }

  wait_for_http 8001
  docker port "$cid"
  host_probe || echo "The first host request failed as predicted"
  docker exec -d "$cid" python -m http.server 8000 --bind 0.0.0.0
  wait_for_http 8000
  docker port "$cid"
  host_probe
)
```

First expect HTTP 200 **inside** on 8001, even though [the mapping list](https://docs.docker.com/reference/cli/docker/container/port/) has no entry for it. At the same moment, the host has a mapping to 8000 but no HTTP server there. The first host probe should fail to get a successful HTTP reply. A refusal, a reset or an empty reply can look different across runtimes.

After [the second process starts](https://docs.docker.com/reference/cli/docker/container/exec/), expect the same publication and a successful host response. The subshell stops its own container on exit. If the first host probe already returns 200, check the Docker context and actual mapping before trusting the experiment.

## Same version, different program?

Yes. A version is a label a program reports. In a Python [editable installation](https://pip.pypa.io/en/stable/topics/local-project-installs/#editable-installs), a developer can change a source file and leave the package version untouched. Even the command you invoke can change as your shell switches [virtual environments](https://docs.python.org/3.12/library/venv.html#how-venvs-work).

Start with `command -v vllm-sr` to see which command the shell resolves. Compare that result with the launcher you intended to run, for example `.venv/bin/vllm-sr --version`. Then check the package behind the launcher. A local source checkout and an installed command can point to different copies.

We checked two later Semantic Router source trees. In each tree's `src/vllm-sr` directory, the following read the package's version and fingerprinted the file that handles local stack configuration. This checks the source tree directly, independently of any installed command.

```bash
python3 -B - <<'PY'
import cli
from hashlib import sha256
from pathlib import Path
source = Path(cli.__file__).with_name("local_stack_config.py")
print(cli.__version__, sha256(source.read_bytes()).hexdigest()[:12])
PY
```

```text
0.5.0 6a11642a3156
0.5.0 01ad313ecac3
```

Only the second file defined `publishes_management_endpoint`, which checks the running management port against Docker's bindings. Those are source observations. The [separate live staging test](../lab/inference-results/phase01/live-staging.json) measured behavior across two CLI revisions against one router image. One revision treated the target as remote. The other staged the change locally. The server kept answering on its old port until restart.

The same question comes up with images. A tag can move. A [registry digest](https://docs.docker.com/dhi/explore/security-concepts/digests/) identifies particular content, possibly an index spanning several platforms. To identify an existing container's local image, set `container` to the name or ID from `docker ps` and start with the container itself.

```bash
docker inspect --format '{{.Config.Image}} {{.Image}}' "$container"
```

The first field is the requested reference. The second identifies the image used. The Mac lab recorded the image identities and platform, but the images lacked a source revision label.

So when a teammate says “I have the same version and it works here”, ask them to trace one request with you. Which executable did each shell choose, which image did Docker start, and which process answered?
