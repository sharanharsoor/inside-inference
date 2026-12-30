"""Commands and files for the SmolLM2 experiments."""

SRC = "lab/inference-learning-workbook/assets/phase-03/"
DATA = "lab/inference-results/phase03/"
FIRST = "chapters/03.md#run-the-experiments-yourself"
READ = "tools/inspect_tokens.py"
HEADS = "tools/attention_probe.py"
PREFIX = "tools/prefix_probe.py"
EX = "examples/tokens/"
MEASURE = "chapters/03.md#start-the-clocks-and-change-the-draw"
RUN = "chapters/03.md#catch-the-fiftieth-token"

checkpoints = [
    (
        "Count the pieces of the chat",
        READ,
        SRC + "inspect_tokenization.py",
        DATA + "tokenization.json",
        FIRST,
    ),
    (
        "Read the scores for the first token",
        READ,
        SRC + "first_forward.py",
        DATA + "first-forward.json",
        FIRST,
    ),
    (
        "Inspect the attention shapes",
        READ,
        SRC + "inspect_qkv.py",
        DATA + "qkv-inspection.json",
        RUN,
    ),
    ("Rebuild the three mixtures and check call 13", HEADS, EX + "attention.json", RUN),
    (
        "Compare the two decoders",
        READ,
        SRC + "compare_kv_decode.py",
        SRC + "greedy_decode.py",
        DATA + "kv-decode-comparison.json",
        DATA + "greedy-decode.json",
        RUN,
    ),
    (
        "Check the question marks layer by layer",
        PREFIX,
        EX + "invoices.json",
        "chapters/03.md#put-the-invoices-back-on-the-counter",
    ),
    (
        "Compare four measured workloads",
        READ,
        SRC + "time_prefill_decode.py",
        DATA + "prefill-decode-timing.json",
        EX + "repeated-timing.json",
        MEASURE,
    ),
    (
        "Compare the first and last five decode calls",
        READ,
        SRC + "time_prefill_decode.py",
        DATA + "prefill-decode-timing.json",
        MEASURE,
    ),
    (
        "Replay the two sampling experiments",
        READ,
        SRC + "inspect_sampling.py",
        SRC + "generate_sampling.py",
        DATA + "sampling-inspection.json",
        DATA + "sampled-generations.json",
        MEASURE,
    ),
]
TITLES = {3: {}}
MAP = {3: {}}
for i, (title, *files) in enumerate(checkpoints):
    TITLES[3][2 * i + 1] = title
    MAP[3][2 * i + 1] = ("Offline check", *files)
    MAP[3][2 * i + 2] = ("Offline output", *files)
TITLES[3].update(
    {
        19: "Create the CPU environment",
        20: "Download and verify the tokenizer",
        21: "Download the weights and run one pass",
        22: "Compare decoders and inspect call 13",
        23: "Reuse 33 positions for invoice 18",
        24: "Measure latency and sample new answers",
    }
)
MAP[3].update(
    {
        19: ("Setup", SRC + "requirements-macos-cpu.txt", FIRST),
        20: (
            "Setup",
            SRC + "download_tokenizer.py",
            SRC + "inspect_tokenization.py",
            DATA + "tokenization.json",
            FIRST,
        ),
        21: ("Live lab", SRC + "first_forward.py", DATA + "first-forward.json", FIRST),
        22: (
            "Live lab",
            SRC + "greedy_decode.py",
            SRC + "compare_kv_decode.py",
            SRC + "inspect_qkv.py",
            HEADS,
            EX + "attention.json",
            FIRST,
        ),
        23: ("Live lab", PREFIX, EX + "invoices.json", FIRST),
        24: (
            "Live lab",
            SRC + "time_prefill_decode.py",
            SRC + "inspect_sampling.py",
            SRC + "generate_sampling.py",
            EX + "repeated-timing.json",
            FIRST,
        ),
    }
)
