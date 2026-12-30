"""Sources, measurements and single-step controls for the decoder chapter."""

ASSETS = "lab/inference-learning-workbook/assets/"
SRC = ASSETS + "phase-07/"
DATA = "lab/inference-results/phase07/"
REPEAT = "examples/draft/repeat/"
START = "chapters/07.md#run-the-experiments-yourself"
VERIFY = SRC + "verification.py"
TESTS = SRC + "test_verification.py"
MODEL = SRC + "model_lab.py"
CACHED = SRC + "cached_draft.py"
WEIGHTS = SRC + "weight_file.py"
BASIC = DATA + "model-lab.json"
TRACE = DATA + "cached-draft.json"
TOOLS = ["tools/inspect_draft.py", VERIFY]
DECODE = [*TOOLS, TRACE, BASIC, CACHED, MODEL]
NUMBERS = [*TOOLS, BASIC, REPEAT + "model-lab.json", MODEL]
LOADER = [
    ASSETS + "phase-05/" + name for name in ("transfer.py", "transfer_benchmark.py")
]
PROBE = "tools/draft_repair.py"
CAP = "tools/draft_horizon.py"
PRECISION = SRC + "kv_precision.py"
HEADER = DATA + "weight-file.json"
EXAMPLES = [
    ("Compare the two answers one ID at a time", *DECODE),
    ("Verify each guess in the copied sentence", *DECODE),
    ("Find the first mismatch and the later acceptance", *DECODE),
    ("Rebuild the cache one forward pass at a time", *DECODE),
    (
        "Test two histories of exactly the same length",
        PROBE,
        "examples/draft/repair.json",
        TRACE,
        CACHED,
        *LOADER,
    ),
    ("Count the calls and the positions thrown away", *DECODE),
    ("Compare both sets of six timing pairs", *DECODE, REPEAT + "cached-draft.json"),
    ("Locate the time spent on the explanation", *DECODE),
    (
        "Try five draft schedules on each answer",
        CAP,
        VERIFY,
        BASIC,
        TRACE,
        CACHED,
        *LOADER,
    ),
    (
        "Balance the probability of each possible output",
        *TOOLS,
        DATA + "probabilities.json",
        BASIC,
        MODEL,
        TESTS,
    ),
    (
        "Account for the bytes in the four-bit checkpoint",
        *TOOLS,
        WEIGHTS,
        HEADER,
        REPEAT + "weight-file.json",
    ),
    ("Measure the first prediction after rounding", *NUMBERS),
    (
        "Grade the answers after restoring three cache formats",
        *TOOLS,
        DATA + "kv-precision.json",
        REPEAT + "kv-precision.json",
        PRECISION,
        *LOADER,
    ),
    ("Trace the running maximum through five tiles", *NUMBERS),
    ("Recombine a projection and price a cache transfer", *NUMBERS, HEADER, WEIGHTS),
    (
        "Compare one recorded route with a two-position toy gate",
        *TOOLS,
        "examples/routing/subject.json",
        "tools/route_questions.py",
    ),
]
LIVE = [
    (
        "Check the verifier and lower the starting cap",
        "Offline check",
        TESTS,
        VERIFY,
        CAP,
        BASIC,
        TRACE,
    ),
    (
        "Prepare the CPU environment and the prompt",
        "Setup",
        *(
            ASSETS + "phase-03/" + name
            for name in (
                "requirements-macos-cpu.txt",
                "download_tokenizer.py",
                "inspect_tokenization.py",
            )
        ),
    ),
    ("Fetch the matching SmolLM2 weights", "Setup", *LOADER),
    (
        "Run the target and build its visual replay",
        "Live lab",
        MODEL,
        VERIFY,
        SRC + "build_replay.py",
        *LOADER,
    ),
    (
        "Collect paired timings with both caches enabled",
        "Live lab",
        CACHED,
        VERIFY,
        *LOADER,
    ),
    (
        "Leave one bad slot and vary the draft length",
        "Live lab",
        PROBE,
        CAP,
        TRACE,
        BASIC,
        VERIFY,
        *LOADER,
    ),
    ("Run all three cache formats on the inventory", "Live lab", PRECISION, *LOADER),
    (
        "Download the optional four-bit checkpoint",
        "Setup",
        ASSETS + "engine-labs/model_snapshot.py",
    ),
    ("Read the packed weights from the header", "Live lab", WEIGHTS, HEADER),
]

MAP = {7: {}}
TITLES = {7: {}}
for n, (title, *files) in enumerate(EXAMPLES):
    TITLES[7][n * 2 + 1] = title
    MAP[7][n * 2 + 1] = ("Offline check", *files)
    MAP[7][n * 2 + 2] = ("Offline output", *files)
for i, (title, label, *files) in enumerate(LIVE, start=2 * len(EXAMPLES) + 1):
    TITLES[7][i] = title
    MAP[7][i] = (label, *files, START)
