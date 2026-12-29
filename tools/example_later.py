"""Sources for chapter examples, numbered by fence including diagrams."""

_BOOK = "lab/inference-learning-workbook"
_ASSETS = f"{_BOOK}/assets"
_RUNS = "lab/inference-results"

MAP = {
    4: {
        1: (
            "Offline check",
            f"{_RUNS}/phase04/batching.json",
            f"{_BOOK}/check_results.py",
            f"{_ASSETS}/engine-labs/continuous_batching.py",
        ),
    },
    5: {
        1: (
            "Calculation",
            f"{_ASSETS}/engine-labs/kv_footprint.py",
            f"{_RUNS}/phase05/geometry.json",
            f"{_BOOK}/phase-05-kv-cache.md#predict-when-the-fifth-block-becomes-necessary",
        ),
    },
    6: {
        2: (
            "Code excerpt",
            f"{_ASSETS}/phase-06/radix_walk.py",
            f"{_RUNS}/phase06/radix.json",
        ),
    },
    7: {
        1: (
            "Code excerpt",
            f"{_ASSETS}/phase-07/verification.py",
            f"{_ASSETS}/phase-07/test_verification.py",
            f"{_ASSETS}/phase-07/model_lab.py",
        ),
        3: (
            "Code excerpt",
            f"{_ASSETS}/phase-07/cached_draft.py",
            f"{_BOOK}/phase-07-advanced-inference.md#74b-can-fewer-target-calls-take-longer",
            f"{_RUNS}/phase07/cached-draft.json",
        ),
    },
    8: {
        2: (
            "Code excerpt",
            f"{_ASSETS}/phase-08/epp_prefix_clients.py",
            f"{_ASSETS}/phase-08/epp_lab.py",
            f"{_BOOK}/phase-08-llm-d.md#can-a-perfect-routing-score-coexist-with-zero-reuse",
        ),
    },
    9: {
        1: (
            "Recorded output",
            f"{_RUNS}/phase09/incompatible-events.json",
            f"{_ASSETS}/phase-09/capstone.py",
            f"{_RUNS}/phase09/original-incompatible.json",
        ),
        2: (
            "Code excerpt",
            f"{_ASSETS}/phase-09/compat.py",
            f"{_ASSETS}/phase-09/serve.sh",
            f"{_BOOK}/phase-09-contribution-capstone.md#repeat-the-working-request",
        ),
        4: (
            "Offline check",
            f"{_RUNS}/phase09/pool-real.json",
            f"{_ASSETS}/phase-09/pool_trial.py",
            f"{_ASSETS}/phase-09/real-pool.md#repeat-from-a-clean-start",
        ),
        5: (
            "Code excerpt",
            f"{_ASSETS}/phase-09/codec_probe.go",
            f"{_ASSETS}/phase-09/codec.md#repeat-the-comparison",
        ),
    },
}

TITLES = {
    4: {1: "Find the first mixed batch"},
    5: {1: "Calculate bytes per KV block"},
    6: {2: "Pin one branch and evict another"},
    7: {
        1: "Check guesses against target predictions",
        3: "Check the cache length after cropping",
    },
    8: {2: "Bypass the picker on request three"},
    9: {
        2: "Remove null weight versions",
        4: "Trace the reply to its replica",
        5: "Replay the response through the codec",
    },
}
