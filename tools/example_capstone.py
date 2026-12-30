"""Sources and evidence behind the final chapter's two live experiments and codec tests."""

ASSET = "lab/inference-learning-workbook/assets/"
SRC = ASSET + "phase-09/"
P8 = ASSET + "phase-08/"
DATA = "lab/inference-results/phase09/"
EXTRA = "examples/capstone/"
USAGE = EXTRA + "usage/"
DRIVER = "tools/replay_usage.py"
START = "chapters/09.md#run-the-experiments-yourself"
READER = "tools/inspect_capstone.py"
SINGLE = SRC + "capstone.py"
ROUTE = SRC + "route.yaml"
ADAPTER = SRC + "compat.py"
SERVER = SRC + "serve.sh"
POOL = SRC + "replica_pool.sh"
PICK = SRC + "picker_fault.py"
TRIAL = SRC + "pool_trial.py"
PROBE = SRC + "codec_probe.go"
FIELDS = EXTRA + "fields.go"
FIXTURES = [DATA + "provider-tests.txt", EXTRA + "provider-repeat.txt"]
CHECKS = [DATA + "codec-release.json", DATA + "codec-target-main.json"]
CONTROLS = [
    DATA + n + ".json"
    for n in (
        "original-incompatible",
        "healthy",
        "down",
        "no-adapter",
        "restored",
        "trace",
    )
]
LAUNCH = [
    POOL,
    SRC + "pool-route.yaml",
    ADAPTER,
    P8 + "proxy.yaml",
    P8 + "epp.yaml",
    P8 + "endpoints.json",
]
BOTH = [DATA + "pool-real.json", DATA + "pool-repeat.json"]
OUTAGE = [DATA + "picker-fault.json", DATA + "picker-repeat.json"]

REPLAY = [
    ("Compare two chats with the management reply", SINGLE, ROUTE, CONTROLS[0]),
    (
        "Pair the decision and the error by request ID",
        DATA + "incompatible-events.json",
        ROUTE,
        SERVER,
    ),
    (
        "Follow the adapter through nine routed calls",
        SINGLE,
        SERVER,
        ADAPTER,
        *CONTROLS,
    ),
    ("Read the two decisions behind Blue", TRIAL, BOTH[0], *LAUNCH),
    ("Count completed requests between four snapshots", TRIAL, BOTH[0]),
    ("Match both proxies to the same request", TRIAL, *BOTH, P8 + "proxy.yaml"),
    ("Compare the two independent launches", TRIAL, *BOTH, POOL, SRC + "real-pool.md"),
    (
        "Locate the last completed hop in the outage",
        PICK,
        TRIAL,
        *OUTAGE,
        P8 + "proxy.yaml",
    ),
    ("Compare six inputs across two revisions", PROBE, *CHECKS, SRC + "codec.md"),
    (
        "Check which fields reach the caller under three policies",
        FIELDS,
        EXTRA + "fields.json",
    ),
    ("Read the reply and streaming test results", *FIXTURES, SRC + "codec.md"),
    ("Read the same event two ways", USAGE + "stream.go", USAGE + "stream.txt", DRIVER),
    ("Cut one stream at five different places", "tools/stream_endings.py", USAGE + "endings.json"),
    ("Check how a reply accounts for every token", USAGE + "totals.go", USAGE + "totals.txt", DRIVER),
    ("Test three deliberate changes to the reply", FIELDS, EXTRA + "fields.json"),
]

LIVE = [
    ("Prepare a separate working directory", "Setup", START),
    (
        "Open the release and later source side by side",
        "Setup",
        PROBE,
        SRC + "codec.md",
        START,
    ),
    (
        "Run both codec probes and the provider tests",
        "Live lab",
        PROBE,
        FIELDS,
        *FIXTURES,
        START,
    ),
    (
        "Compare your results with the book",
        "Live lab",
        *CHECKS,
        EXTRA + "fields.json",
        START,
    ),
    ("Recreate the two receipt experiments", "Live lab", DRIVER, USAGE + "totals.go", USAGE + "stream.go", USAGE + "totals.txt", USAGE + "stream.txt", START),
    ("Repeat the five cuts with the Python decoder", "Live lab", "tools/stream_endings.py", USAGE + "endings.json", START),
    ("Check the Docker context, names and ports", "Setup", POOL, SERVER, START),
    ("Install an isolated router CLI", "Setup", ROUTE, START),
    (
        "Download the pinned CPU checkpoint",
        "Setup",
        ASSET + "engine-labs/model_snapshot.py",
        START,
    ),
    ("Fetch the six images and record their identifiers", "Setup", SERVER, POOL, START),
    (
        "Prepare the bare control and second terminal",
        "Setup",
        SERVER,
        ROUTE,
        ADAPTER,
        START,
    ),
    ("Start vLLM with the response adapter", "Live lab", SERVER, ADAPTER, START),
    (
        "Validate the alias and start the first gateway",
        "Live lab",
        ROUTE,
        SERVER,
        START,
    ),
    ("Send the three direct and routed pairs", "Live lab", SINGLE, CONTROLS[1], START),
    ("Probe the route with the engine down", "Live lab", SINGLE, CONTROLS[2], START),
    ("Start the same engine without the adapter", "Live lab", SERVER, ADAPTER, START),
    (
        "Reproduce the 502 and read the router error",
        "Live lab",
        SINGLE,
        CONTROLS[3],
        DATA + "incompatible-events.json",
        START,
    ),
    ("Check that the reply comes back again", "Live lab", SINGLE, CONTROLS[4], START),
    ("Stop the first gateway and check the shared port", "Cleanup", ROUTE, START),
    ("Launch the second proxy, picker and replicas", "Live lab", *LAUNCH, START),
    ("Create the backlog and follow six chats", "Live lab", TRIAL, *BOTH, START),
    ("Interrupt and restore the lab picker", "Live lab", PICK, TRIAL, *OUTAGE, START),
    (
        "Stop the gateway and remove the recorded pool",
        "Cleanup",
        SRC + "pool_stop.sh",
        START,
    ),
]

TITLES = {9: {}}
MAP = {9: {}}
for i, (title, *files) in enumerate(REPLAY):
    TITLES[9][2 * i + 1] = title
    MAP[9][2 * i + 1] = ("Offline check", READER, *files)
    MAP[9][2 * i + 2] = ("Offline output",)
for i, (title, label, *files) in enumerate(LIVE, start=2 * len(REPLAY) + 1):
    TITLES[9][i] = title
    MAP[9][i] = (label, *files)
