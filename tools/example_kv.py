"""Commands, source files and observations for the cache chapter."""

LAB = "lab/inference-learning-workbook/phase-05-kv-cache.md#"
SRC = "lab/inference-learning-workbook/assets/engine-labs/"
HAND = "lab/inference-learning-workbook/assets/phase-05/"
DATA = "lab/inference-results/phase05/"
TRANSFER = "lab/inference-results/phase05-transfer/"
EX = "examples/kv/"
READ = "tools/inspect_kv.py"
START = "chapters/05.md#run-the-experiments-yourself"
PROBE = SRC + "prefix_compare.py"
LIVE_CPU = ["tools/slot_probe.py", PROBE, SRC + "continuous_batching.py"]
BOUNDARY = ["tools/kv_boundary.py", EX + "boundaries.json", *LIVE_CPU]
INVENTORY = [
    "tools/kv_inventory.py",
    EX + "replication.json",
    EX + "recheck.json",
    *LIVE_CPU,
]
PAUSES = [
    "tools/kv_pauses.py",
    EX + "pauses.json",
    SRC + "active_pressure.py",
    *LIVE_CPU,
]
HANDOFF = [
    HAND + "transfer.py",
    TRANSFER + "roundtrip.json",
    EX + "roundtrip.json",
    HAND + "transfer.md#run-the-handoff",
]
TIMING = [
    HAND + "transfer_benchmark.py",
    HAND + "transfer.py",
    HAND + "transfer-timing.md#run-the-experiment",
]
REPLAY = [
    (
        "Reconstruct the fifth block from the gauge",
        READ,
        EX + "block_cost.py",
        SRC + "kv_footprint.py",
        DATA + "geometry.json",
        LAB + "how-the-measured-run-reached-five-blocks",
    ),
    (
        "Read the five saved visits to the toy cache",
        READ,
        SRC + "prefix_blocks.py",
        DATA + "toy-prefix-blocks.jsonl",
        START,
    ),
    (
        "Rebuild the shelf after all nine visits",
        READ,
        SRC + "prefix_blocks.py",
        DATA + "toy-prefix-blocks.jsonl",
        LAB + "how-a-full-cache-lost-a-reusable-prefix",
    ),
    ("Move one edit and check the iteration log", *BOUNDARY, START),
    (
        "Compare five rounds with reuse off and on",
        READ,
        PROBE,
        SRC + "cpu_engine.sh",
        DATA + "off.json",
        DATA + "on.json",
        DATA + "comparison.json",
        LAB + "the-experiment-we-actually-ran-on-linux-arm64",
    ),
    ("Reverse the order and read both answers", *INVENTORY, START),
    (
        "Look for the inventory after twelve more documents",
        READ,
        SRC + "pressure_probe.py",
        PROBE,
        SRC + "cpu_engine.sh",
        DATA + "pressure.json",
        LAB + "what-survived-a-32-mib-pool",
    ),
    (
        "Find the interrupted requests in both timelines",
        READ,
        SRC + "active_pressure.py",
        SRC + "cpu_engine.sh",
        DATA + "iterations32.json",
        DATA + "iterations48.json",
        DATA + "preempt32.json",
        DATA + "preempt48.json",
        HAND + "active-pressure.md#replay-the-experiment",
    ),
    ("Add context and decode positions in the repeat", *PAUSES, START),
    ("Check the handoff and the seven rejected inputs", READ, *HANDOFF),
    (
        "Time the first prediction after restoring the prefix",
        READ,
        TRANSFER + "transfer-benchmark.json",
        *TIMING,
    ),
    (
        "Check all 32 pairs in the second timing run",
        READ,
        EX + "transfer-benchmark.json",
        *TIMING,
    ),
]
LIVE = [
    ("Prepare the CPU workspace", "Setup", "tools/slot_probe.py", START),
    ("Fetch the pinned Qwen weights", "Setup", SRC + "model_snapshot.py", START),
    ("Run the one-position edit and eviction tests", "Live lab", *BOUNDARY),
    ("Run the inventory with caching enabled first", "Live lab", *INVENTORY),
    ("Compare two simultaneous readers in two pools", "Live lab", *PAUSES),
    (
        "Move real KV tensors between two CPU processes",
        "Live lab",
        *HANDOFF,
        "chapters/03.md#run-the-experiments-yourself",
    ),
    (
        "Run eight timed pairs at each prefix length",
        "Live lab",
        *TIMING,
        EX + "transfer-benchmark.json",
    ),
]

TITLES = {5: {}}
MAP = {5: {}}
for i, (title, *files) in enumerate(REPLAY):
    TITLES[5][2 * i + 1] = title
    MAP[5][2 * i + 1] = ("Offline check", *files)
    MAP[5][2 * i + 2] = ("Offline output", *files)
for i, (title, label, *files) in enumerate(LIVE, start=2 * len(REPLAY) + 1):
    TITLES[5][i] = title
    MAP[5][i] = (label, *files)
