"""Pair the endpoint-selection chapter's commands with their source and traces."""

SRC = "lab/inference-learning-workbook/assets/phase-08/"
DATA = "lab/inference-results/phase08/"
INPUTS = "examples/distributed/"
READER = "tools/inspect_distributed.py"
START = "chapters/08.md#run-the-experiments-yourself"
WORKSHEET = "lab/inference-learning-workbook/phase-08-llm-d.md"
VERSIONS = DATA + "versions.json"
LOCAL = [SRC + "replica_lab.py", SRC + "sim_bridge.go", SRC + "build-bridge.sh"]
TRIALS = [DATA + name + ".json" for name in ("replicas", "replicas-2", "replicas-3")]
SCORER = [SRC + "score.go", SRC + "test-scorers.sh"]
THIRD = [INPUTS + "candidates.json", INPUTS + "scored.json"]
PROXY = [
    SRC + name
    for name in ("epp_lab.py", "check_epp.py", "proxy.yaml", "endpoints.json")
]
PREFIX = [SRC + "epp_prefix_clients.py", SRC + "epp_prefix.yaml", *PROXY]
QUEUES = [SRC + "epp_clients.py", SRC + "epp.yaml", *PROXY]
WATCH = [SRC + "epp_clients.py", SRC + "epp_live.yaml", *PROXY]
KIND = SRC + "kind_lab.py"
RENDER = [
    SRC + name
    for name in (
        "base/bridge.yaml",
        "base/kustomization.yaml",
        "broken/kustomization.yaml",
    )
]
CLUSTERS = [DATA + "kind.json", DATA + "kind-2.json"]
METRICS = [
    SRC + name
    for name in (
        "queue_lab.py",
        "queue_adapter.go",
        "queue_clients.py",
        "queue.yaml",
        "hpa.yaml",
        "sim.yaml",
        "check_scaling.py",
    )
]
SCALE = [DATA + "autoscale.json", DATA + "autoscale-summary.json", *METRICS, KIND]

REPLAY = [
    ("Trace ten students under two placement rules", *TRIALS, *LOCAL),
    ("Check shared blocks, sleep and replacement", *TRIALS, *LOCAL),
    ("Find the one visit the picker missed", DATA + "live-prefix.json", *PREFIX),
    (
        "Join the picker decision to Envoy and B's counters",
        DATA + "live-prefix.json",
        *PREFIX,
    ),
    (
        "Move the line between the two replicas",
        DATA + "live-epp.json",
        *QUEUES,
        SRC + "replica_lab.py",
        *TRIALS,
        DATA + "summary.json",
    ),
    ("Withdraw a healthy server and restore it", DATA + "live-membership.json", *WATCH),
    (
        "Examine the individual queue and prefix scores",
        DATA + "scores.json",
        SRC + "scores.json",
        *SCORER,
        DATA + "scorer-tests.txt",
    ),
    ("Add a third candidate without changing A or B", *THIRD, *SCORER, VERSIONS),
    (
        "Compare the six timed dispatches",
        DATA + "scored-route.json",
        SRC + "scored_route.py",
        *SCORER,
        *LOCAL,
    ),
    (
        "Follow the selector from two matches to zero",
        *CLUSTERS,
        KIND,
        *RENDER,
        DATA + "base.yaml",
        DATA + "broken.yaml",
        DATA + "repaired.yaml",
    ),
    (
        "Count visits before and after a new replica joins",
        *CLUSTERS,
        DATA + "replacement-window.txt",
        KIND,
        SRC + "sim.yaml",
    ),
    ("Read the controller timeline and both queues", *SCALE),
    ("Split verified replies at the first answer from B", *SCALE),
    ("Track missing demand through repair and scale-down", *SCALE),
    (
        "Compare file membership and Service traffic in two separate runs",
        DATA + "live-membership.json",
        *WATCH,
        DATA + "kind-2.json",
        KIND,
        SRC + "sim.yaml",
        WORKSHEET + "#optional-upstream-simulator-stack",
    ),
]

LIVE = [
    ("Prepare a new directory and check the tools", "Setup", VERSIONS, WORKSHEET),
    ("Build the simulator bridge and run three trials", "Live lab", *LOCAL, *TRIALS),
    (
        "Test the upstream plugins and score both inputs",
        "Live lab",
        *SCORER,
        SRC + "scores.json",
        *THIRD,
        DATA + "scores.json",
    ),
    (
        "Read the scorer code and time both decisions",
        "Live lab",
        SRC + "scored_route.py",
        *SCORER,
        *LOCAL,
    ),
    (
        "Prepare the ARM64 binaries and container images",
        "Setup",
        SRC + "prepare-kind.sh",
        VERSIONS,
        SRC + "epp_lab.py",
    ),
    ("Run the five calls through the live picker and directly", "Live lab", *PREFIX),
    (
        "Test live queue scoring and membership changes",
        "Live lab",
        *QUEUES,
        SRC + "epp_live.yaml",
    ),
    (
        "Render and compare the two Service selectors",
        "Setup",
        *RENDER,
        DATA + "base.yaml",
        DATA + "broken.yaml",
    ),
    (
        "Scale and replace replicas in a disposable cluster",
        "Live lab",
        KIND,
        SRC + "sim.yaml",
        *RENDER,
        *CLUSTERS,
    ),
    (
        "Run the autoscaler outage and verify the traces",
        "Live lab",
        SRC + "build-adapter.sh",
        KIND,
        *METRICS,
        SRC + "check_evidence.py",
    ),
]

TITLES = {8: {}}
MAP = {8: {}}
for i, (title, *files) in enumerate(REPLAY):
    TITLES[8][2 * i + 1] = title
    MAP[8][2 * i + 1] = ("Offline check", READER, *files)
    MAP[8][2 * i + 2] = ("Offline output", READER, *files)
for i, (title, label, *files) in enumerate(LIVE, start=2 * len(REPLAY) + 1):
    TITLES[8][i] = title
    MAP[8][i] = (label, *files, START)
