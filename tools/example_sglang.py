"""Commands, experiments and individual records for the SGLang chapter."""

ASSET = "lab/inference-learning-workbook/assets/"
DATA = "lab/inference-results/phase06/"
SRC = ASSET + "phase-06/"
CPU = ASSET + "engine-labs/"
START = "chapters/06.md#run-the-experiments-yourself"
READER = "tools/inspect_sglang.py"
METADATA = DATA + "environment.json"
PATCH = SRC + "darwin-single-cpu.patch"
TREE = SRC + "radix_walk.py"
REPLAY_TREE = SRC + "radix_replay.py"
SHAPE = SRC + "attention_shape.py"
PROBES = [SRC + "probes.py", CPU + "prefix_compare.py", CPU + "continuous_batching.py"]
ENGINE = [SRC + "engine_lab.py", *PROBES]
PRESSURE = [SRC + "radix_pressure.py", *ENGINE]
CHECK = SRC + "check_pressure.py"
SCHEMA = [SRC + "schema_timing.py", *PRESSURE]
CUTS = [
    "tools/sglang_cuts.py",
    "tools/sglang_watch.py",
    "examples/sglang/cuts.json",
    TREE,
    *PRESSURE,
]
ONLINE = "mac3-online"
OFF = "mac3-control"
VLLM = "vllm-cpu"
LOG = SRC + "scheduler_trace.py"
AUDIT = SRC + "audit_streams.py"
COMPARE = SRC + "review.py"


def records(folders, *files):
    return [f"{DATA}{folder}/{name}" for folder in folders for name in files]


CAPTURES = [
    READER,
    CHECK,
    *PRESSURE,
    DATA + "pressure/plan.json",
    DATA + "pressure/pressure-summary.json",
    *records(
        ["pressure/256", "pressure/512"],
        "configuration.json",
        "events.jsonl",
        "server.log",
    ),
]
STREAMS = records([ONLINE, VLLM], "metadata.json", "workload.json", "workload.jsonl")
REPLAY = [
    (
        "Split an edge, pin A and reclaim one slot",
        READER,
        TREE,
        DATA + "radix.json",
        REPLAY_TREE,
        DATA + "radix-replay.json",
        *PROBES,
        START,
    ),
    (
        "Read both Qwen answers and their usage",
        READER,
        METADATA,
        DATA + "mac2-offline/offline.json",
        DATA + ONLINE + "/first.json",
        DATA + ONLINE + "/metadata.json",
        *ENGINE,
        PATCH,
        START,
    ),
    ("Rebuild seven visits from the server and client logs", *CAPTURES),
    ("Change recency and capacity across all 28 calls", *CAPTURES),
    ("Compare eight cuts with and without the observer", *CUTS, START),
    ("Check how much of the bug report survived", *CUTS, START),
    (
        "Match the two clocks with the prefill chunks",
        READER,
        LOG,
        *ENGINE,
        *records(
            [ONLINE, OFF],
            "metadata.json",
            "prefix.jsonl",
            "prefix-summary.json",
            "server.log",
            "scheduler-trace.json",
        ),
    ),
    ("Count rows at the PyTorch call", READER, SHAPE, DATA + "attention-shape.json"),
    (
        "Compare page boundaries at three concurrency levels",
        READER,
        COMPARE,
        DATA + "comparison.json",
        *records([ONLINE, VLLM], "prefix.jsonl", "prefix-summary.json"),
        *STREAMS,
        *ENGINE,
        CPU + "cpu_engine.sh",
    ),
    (
        "Count sequences inside each repeated prefill batch",
        READER,
        *records([ONLINE], "server.log", "workload.json", "workload.jsonl"),
        *ENGINE,
    ),
    (
        "Grade the color and deadlines for 144 replies",
        READER,
        AUDIT,
        DATA + "stream-audit.json",
        *STREAMS,
        *PROBES,
    ),
    (
        "Parse the three contracts and check the facts",
        READER,
        *SCHEMA,
        DATA + ONLINE + "/structure.json",
        *(
            "examples/sglang/schema-repeat/" + filename
            for filename in (
                "events.jsonl",
                "plan.json",
                "configuration.json",
                "summary.json",
            )
        ),
        *records(
            ["schema"],
            "configuration.json",
            "plan.json",
            "events.jsonl",
            "summary.json",
        ),
    ),
]
LIVE = [
    ("Check out SGLang 1.0.1 in a new directory", "Setup", START, METADATA),
    ("Follow the four source locations in the checkout", "Setup", START),
    (
        "Create the Apple Silicon CPU environment",
        "Setup",
        SRC + "apple-py312-constraints.txt",
        PATCH,
        START,
    ),
    (
        "Inspect the tree and the attention routine without weights",
        "Live lab",
        TREE,
        SHAPE,
        START,
    ),
    (
        "Download the pinned CPU checkpoint",
        "Setup",
        CPU + "model_snapshot.py",
        METADATA,
        START,
    ),
    (
        "Check Qwen, replay the inventory and generate offline",
        "Live lab",
        REPLAY_TREE,
        TREE,
        *ENGINE,
        START,
    ),
    (
        "Run the pressure tests at 256 and 512 slots",
        "Live lab",
        CHECK,
        *PRESSURE,
        START,
    ),
    (
        "Trace the live component and compare against the control",
        "Live lab",
        *CUTS,
        START,
    ),
    ("Collect the online and control traces", "Live lab", LOG, *ENGINE, START),
    ("Time the grammar and run the wrong-answer control", "Live lab", *SCHEMA, START),
    (
        "Start the optional vLLM container in a second terminal",
        "Live lab",
        CPU + "cpu_engine.sh",
        START,
    ),
    (
        "Run the same workload and grade both engines",
        "Live lab",
        COMPARE,
        AUDIT,
        *PROBES,
        START,
    ),
]

TITLES = {6: {}}
MAP = {6: {}}
for i, (title, *files) in enumerate(REPLAY):
    TITLES[6][2 * i + 1] = title
    MAP[6][2 * i + 1] = ("Offline check", *files)
    MAP[6][2 * i + 2] = ("Offline output", *files)
for i, (title, label, *files) in enumerate(LIVE, start=2 * len(REPLAY) + 1):
    TITLES[6][i] = title
    MAP[6][i] = (label, *files)
