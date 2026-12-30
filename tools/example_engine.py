"""Pair each Chapter 4 transcript with the program and evidence that produced it."""

LAB = "lab/inference-learning-workbook/phase-04-vllm-engine.md#"
SRC = "lab/inference-learning-workbook/assets/engine-labs/"
MAC = "lab/inference-learning-workbook/assets/phase-04/"
DATA = "lab/inference-results/phase04/"
EX = "examples/engine/"
READ = "tools/inspect_engine.py"
SLOTS = "tools/slot_probe.py"
PROMPTS = "tools/prompt_positions.py"
FIRST = "chapters/04.md#run-the-experiments-yourself"
PAIR = SRC + "continuous_batching.py"
TRACE = EX + "log-lines.txt"
CPU = [SLOTS, PAIR, SRC + "http_probe.py"]
REPLAY = [
    ("Find the first mixed step", READ, PAIR, DATA + "batching.json", TRACE, FIRST),
    (
        "Separate initialization from a chat call",
        READ,
        SRC + "offline_chat.py",
        EX + "offline-chat.json",
        LAB + "compare-with-offline-generation",
    ),
    (
        "Compare two replies to the queue question",
        READ,
        EX + "served-chat.json",
        EX + "offline-chat.json",
        EX + "slots-4.json",
        SLOTS,
        MAC + "first-chat-and-ipc.md",
    ),
    (
        "Compare one slot with four",
        *CPU,
        EX + "slots-1.json",
        EX + "slots-4.json",
        FIRST,
    ),
    (
        "Time eight answers with one, two and four clients",
        READ,
        SRC + "compare_concurrency.py",
        SRC + "http_probe.py",
        DATA + "concurrency.json",
        EX + "concurrency-clients.json",
        LAB + "47b-compare-client-concurrency",
    ),
    (
        "Look behind the single-client median",
        READ,
        SRC + "compare_concurrency.py",
        SRC + "http_probe.py",
        EX + "concurrency-clients.json",
        DATA + "concurrency.json",
        LAB + "47b-compare-client-concurrency",
    ),
    (
        "Measure the pauses during a long prompt",
        READ,
        SRC + "chunked_prefill.py",
        PAIR,
        DATA + "chunk512.json",
        DATA + "cpu-512.json",
        DATA + "cpu-1024.json",
        LAB + "48-long-prompts-compete-with-decoding",
    ),
    (
        "Follow the stream after the client leaves",
        READ,
        SRC + "cancel_recovery.py",
        DATA + "cancel.json",
        EX + "cancel-streams.json",
        "lab/inference-results/phase05/geometry.json",
        LAB + "49-failure-cancellation-and-recovery",
    ),
    (
        "Count submitted, cached and scheduled positions",
        PROMPTS,
        SLOTS,
        EX + "positions.json",
        TRACE,
        FIRST,
    ),
]
LIVE = [
    ("Prepare a CPU client in a new directory", "Setup", SLOTS, FIRST),
    ("Download the pinned Qwen checkpoint", "Setup", SRC + "model_snapshot.py", FIRST),
    (
        "Run three pairs on each CPU server",
        "Live lab",
        *CPU,
        EX + "slots-1.json",
        EX + "slots-4.json",
        FIRST,
    ),
    (
        "Ask A, B and B again on two fresh servers",
        "Live lab",
        PROMPTS,
        *CPU,
        EX + "positions.json",
        FIRST,
    ),
    (
        "Compare the two Qwen chat templates",
        "Live lab",
        PROMPTS,
        SRC + "model_snapshot.py",
        MAC + "qwen05-mlx-model.json",
        EX + "positions.json",
        FIRST,
    ),
    (
        "Find the workbook and prepare the Mac",
        "Setup",
        SRC + "model_snapshot.py",
        SRC + "inspect_runtime.py",
        SRC + "check_metal_runtime.py",
        LAB + "41-prepare-a-separate-workspace-and-inventory",
        LAB + "42-clone-and-pin-the-source-you-will-study",
        LAB + "44-pin-and-download-a-small-model",
    ),
    (
        "Check port 8010 on the Mac",
        "Setup",
        MAC + "installed-runtime.json",
        LAB + "43-install-the-native-mac-lane-in-its-own-environment",
    ),
    (
        "Start vLLM with the Metal plugin",
        "Live lab",
        MAC + "first-startup.txt",
        LAB + "47a-watch-a-request-join-a-running-batch",
    ),
    (
        "Check readiness and the public model name",
        "Live command",
        MAC + "first-chat-and-ipc.md",
        LAB + "45-start-one-model-with-bounded-memory",
    ),
    (
        "Send the staggered pair and eight-request workloads",
        "Live lab",
        PAIR,
        SRC + "compare_concurrency.py",
        SRC + "http_probe.py",
        DATA + "batching.json",
        DATA + "concurrency.json",
        LAB + "47b-compare-client-concurrency",
    ),
]
TITLES = {4: {}}
MAP = {4: {}}
for i, (title, *files) in enumerate(REPLAY):
    TITLES[4][2 * i + 1] = title
    MAP[4][2 * i + 1] = ("Offline check", *files)
    MAP[4][2 * i + 2] = ("Offline output", *files)
for i, (title, label, *files) in enumerate(LIVE, start=2 * len(REPLAY) + 1):
    TITLES[4][i] = title
    MAP[4][i] = (label, *files)
