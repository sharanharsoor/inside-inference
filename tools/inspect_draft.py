"""Chapter 7 evidence reader. No network, PyTorch, model or running engine required."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "lab/inference-results/phase07"
NEW = ROOT / "examples/draft/repeat"
sys.path.insert(0, str(ROOT / "lab/inference-learning-workbook/assets/phase-07"))
from verification import propose, verify_greedy, probability_check  # noqa: E402


def read(name, folder=OLD):
    return json.loads((folder / (name + ".json")).read_text())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def walk():
    model = read("model-lab")
    cache = read("cached-draft")
    for ref, case in zip(model["greedy"], cache["cases"]):
        gold, spec = ref["baseline"], ref["speculative"]
        expected = gold["ids"]
        check(expected == spec["ids"] == case["expected"], "Answer differs")
        current = case["prefix"][:]
        check(len(current) == ref["input_tokens"], "Prompt length")
        for i, step in enumerate(spec["trace"]):
            guess = propose(
                current,
                min(4, cache["max_new_ids"] - len(current) + ref["input_tokens"] - 1),
            )
            if 2 in guess:
                guess = guess[: guess.index(2)]
            check(guess == step["proposal"], "Lookup mismatch")
            result = verify_greedy(guess, step["target_greedy"])
            check(
                result == (step["committed"], step["matched"], step["action"]),
                "Verifier mismatch",
            )
            current.extend(result[0])
            check(
                current[len(case["prefix"]) :]
                == expected[: len(current) - len(case["prefix"])],
                "Wrong prefix",
            )
            check(
                step["input_positions"] == len(current) - len(result[0]) + len(guess),
                "Scored length",
            )
        check(current == case["prefix"] + expected, "Missing output")
        for stream in (gold, spec):
            check(
                stream["calls"] == len(stream["trace"])
                and stream["positions_processed"]
                == sum(t["input_positions"] for t in stream["trace"]),
                "Full-prefix count",
            )
        yield ref, case


def answers():
    for name, (ref, case) in zip(["copy", "explain"], walk()):
        a, b = ref["baseline"], ref["speculative"]
        print(
            f"{name}   prompt {len(case['prefix'])}   output {len(a['ids'])}   stop {b['stop']}"
        )
        print(f"  target calls {a['calls']} -> {b['calls']}   identical greedy IDs")
        print(" ", ref["answer"])


def forecast(which):
    ref, case = list(walk())[which]
    steps = ref["speculative"]["trace"]
    for i, s in enumerate(steps, 1):
        if which == 0 or s["proposal"]:
            print(
                f"{i:2}  {s['action']:10}  kept {s['matched']}/{len(s['proposal'])}  emit {s['committed_text']!r}"
            )
    s = steps[3]
    print("Call 4 draft ", *map(repr, s["proposal_tokens"]))
    print("Call 4 target", *map(repr, s["target_greedy_tokens"]))
    check(
        s["committed"] == case["trials"][0]["draft"]["trace"][3]["emitted"],
        "Cached replay",
    )


def validate(row, case, method):
    position = 0
    committed = []
    for t in row["trace"]:
        check(t["before"] == position, "Broken KV chain")
        guesses = len(t["draft"])
        check(
            t["fresh"] == (1 if committed else len(case["prefix"])) + guesses,
            "New inputs",
        )
        check(t["tentative"] == position + t["fresh"], "Wrong provisional length")
        check(t["discarded"] == guesses - t["kept"], "Wrong discard count")
        check(t["emitted"][:-1] == t["draft"][: t["kept"]], "Emission mismatch")
        committed.extend(t["emitted"])
        position = t["tentative"] - t["discarded"]
        check(
            t["after"] == position == len(case["prefix"]) + len(committed) - 1,
            "Wrong crop",
        )
    check(committed == row["ids"] == case["expected"], "Wrong IDs")
    check(sum(t["fresh"] for t in row["trace"]) == row["new_positions"], "Positions")
    check(
        sum(t["discarded"] for t in row["trace"]) == row["discarded_positions"],
        "Discards",
    )
    check(
        sum(len(t["draft"]) for t in row["trace"]) == row["proposed"], "Proposal count"
    )
    check(
        row["calls"] == len(row["trace"]) == len(committed) - row["accepted"],
        "Call count",
    )
    check(row["accepted"] + row["discarded_positions"] == row["proposed"], "Accepted")
    check(row["new_positions"] == position + row["discarded_positions"], "Missed work")
    if method == "ordinary":
        check(row["proposed"] == 0, "Draft in control")


def crop():
    print("call    old  fresh  provisional  drop  stay  pending ID")
    for ref, case in walk():
        row = case["trials"][0]["draft"]
        validate(row, case, "draft")
        if not ref["prompt"].startswith("Explain"):
            continue
        for i, t in enumerate(row["trace"], 1):
            if i <= 5 or t["draft"] or i == len(row["trace"]):
                print(
                    f"{i:4} {t['before']:6} {t['fresh']:6} {t['tentative']:12} {t['discarded']:5} {t['after']:5} {t['emitted'][-1]:11}"
                )


def work():
    print("task      path       calls  kept/tried  fresh  drop")
    for name, (ref, case) in zip(("copy", "explain"), walk()):
        for mode in ("ordinary", "draft"):
            r = case["trials"][0][mode]
            validate(r, case, mode)
            print(
                f"{name:9} {mode:10} {r['calls']:5} {r['accepted']:6}/{r['proposed']:<5} {r['new_positions']:5} {r['discarded_positions']:5}"
            )


def pairs():
    print("ms                  ordinary    draft   paired saving   wins")
    for label, folder in [("first", OLD), ("repeat", NEW)]:
        data = read("cached-draft", folder)
        check(data["threads"] == 2 and data["max_new_ids"] == 16, "Conditions")
        check(data["identity"] == read("cached-draft")["identity"], "Different model")
        for name, c, ref in zip(
            ("copy", "explain"), data["cases"], read("model-lab")["greedy"]
        ):
            check(ref["baseline"]["ids"] == c["expected"], "Answer differs")
            trials = c["trials"]
            check(
                len(trials) == 6
                and len({t["first"] for t in trials[::2]}) == 1
                and all(a["first"] != b["first"] for a, b in zip(trials, trials[1:])),
                "Pair order",
            )
            for trial in [c["warmup"], *trials]:
                for mode in ("ordinary", "draft"):
                    validate(trial[mode], c, mode)
            a, b = [
                [t[mode]["full_ms"] for t in trials] for mode in ("ordinary", "draft")
            ]
            savings = [x - y for x, y in zip(a, b)]
            check(savings == [t["paired_savings_ms"] for t in trials], "Paired times")
            print(
                f"{label:7} {name:9} {median(a):10.2f} {median(b):8.2f} {median(savings):15.2f}    {sum(s > 0 for s in savings)}/6"
            )


def costs():
    print("explain (ms)  first ID  lookup  target + pick  commit")
    for mode in ("ordinary", "draft"):
        trials = read("cached-draft")["cases"][1]["trials"]
        values = [
            median(t[mode][k] for t in trials)
            for k in (
                "first_ms",
                "lookup_ms",
                "forward_and_argmax_ms",
                "verify_and_crop_ms",
            )
        ]
        print(
            f"{mode:12} {values[0]:9.2f} {values[1]:7.2f} {values[2]:14.2f} {values[3]:7.2f}"
        )
    print("paired savings", *[f"{r['paired_savings_ms']:.2f}" for r in trials])


def sampling():
    rows = probability_check()
    check(
        rows == read("probabilities") == read("model-lab")["exact_single_step"],
        "Fractions",
    )
    for key, values in rows.items():
        print(f"{key:25}", *values)


def weight():
    w = read("weight-file")
    check(w == read("weight-file", NEW), "File metadata changed")
    parts = w["file_components"]
    check(sum(parts.values()) == w["file_bytes"], "File size")
    n = w["packed_weight_count"]
    check(n == 2 * parts["packed_weights"] and n % 64 == 0, "Nibble count")
    meta = parts["scales"] + parts["group_biases"]
    check(4 * (n // 64) == meta, "Scale and bias count")
    print(f"{n:,} packed weights in {n // 64:,} groups")
    for part in (
        "packed_weights",
        "scales",
        "group_biases",
        "other_parameters",
        "header_and_length",
    ):
        print(f"{part:21} {parts[part]:12,} bytes")
    print(f"{'file':21} {w['file_bytes']:12,} bytes")
    print("bits per grouped weight", 8 * (parts["packed_weights"] + meta) / n)


def rounding():
    a = read("model-lab")["precision"]
    check(
        a == read("model-lab", NEW)["precision"] and a["restored_baseline_checked"],
        "Baseline",
    )
    print("QKV       group    scales   top   P(top)     TV")
    for r in a["cases"]:
        if r["bits"]:
            check(
                r["group"] * r["scale_count"] == 30 * 960 * 576 == r["rounded_weights"],
                "Weight count",
            )
        print(
            f"{r['bits'] or 'original':8} {r['group'] or '-':6} {r.get('scale_count', 0):9,}   {r['top_text']}   {r['top_probability']:7.2%}  {r['total_variation']:.4f}"
        )


def storage():
    print("format     payload B    first ms   full ms   same IDs")
    for folder in [OLD, NEW]:
        d = read("kv-precision", folder)
        check(d["prefix_length"] == 73 and len(d["trials"]) == 72, "Inventory")
        gold = {t["object"]: t for t in d["quality_warmups"]["float32"]}
        for kind, size in zip(("float32", "float16", "int8"), (256, 128, 68)):
            n = d["storage"][kind]["tensor_bytes"]
            check(n == 73 * 2 * 30 * 3 * size, "Payload")
            rows = [r for r in d["trials"] if r["format"] == kind]
            check(
                len(rows) == 24 and set(r["object"] for r in rows) == set(gold),
                "Missing cases",
            )
            same = sum(
                r["emitted_ids"] == gold[r["object"]]["emitted_ids"] for r in rows
            )
            first, full = [
                median(r[k] for r in rows) for k in ("first_id_ms", "full_ms")
            ]
            print(f"{kind:8} {n:11,} {first:11.2f} {full:9.2f} {same:8}/24")
        if folder == OLD:
            print("repeat")
    for k, t in gold.items():
        print(f"{k:7} expected {t['expected']:7} got {t['generated_text']!r}")


def tiles():
    a = read("model-lab")["attention"]
    check(a == read("model-lab", NEW)["attention"], "Numerical repeat")
    check(a["key_shape"] == [38, 64] and a["query_position"] == 37, "Different head")
    t = next(r for r in a["tile_checks"] if r["tile"] == 8)
    old = None
    print("keys    running max   old scale   denominator")
    for row in t["trace"]:
        new = row["running_max"]
        scale = 0 if old is None else math.exp(old - new)
        start = row["start"]
        print(
            f"{start:2}..{start + row['tokens'] - 1:2} {new:12.5f} {scale:11.5f} {row['rescaled_denominator']:13.5f}"
        )
        old = new
    print("max coordinate error", format(t["max_error_vs_eager"], ".3g"))


def shards():
    r = read("model-lab")["attention"]["output_projection"]
    check(math.prod(r["partial_shape"]) * 4 == r["bytes_per_partial"], "Dtype")
    print("each partial", r["partial_shape"], r["bytes_per_partial"], "bytes")
    print("max error with one", format(r["first_partial_alone_error"], ".6g"))
    print("max error with sum", format(r["recombined_max_error"], ".6g"))
    a = read("weight-file")["kv_assumptions"]
    payload = (
        2 * a["layers"] * a["kv_heads"] * a["head_dim"] * a["bytes_per_element"] * 2048
    )
    print("Qwen at 2048 positions", payload // 2**20, "MiB")
    for rate in (10, 2):
        ms = 1000 * payload / (rate * 2**30)
        print(
            f"{rate:2} GiB/s   payload {ms:6.3f} ms   net saving {6 - 2 - ms:+6.3f} ms"
        )


def experts():
    """Contrast the measured request destination with a hand-built top-one gate."""
    routes = read("subject", ROOT / "examples/routing")
    (mixed,) = (r for r in routes["rows"] if r["label"] == "mixed")
    headers = mixed["headers"]
    check(
        mixed["status"] == 200
        and mixed["visits"] == [1, 0]
        and headers["x-vsr-selected-model"] == "fixture-a",
        "Check the mixed question and its fixture counters",
    )
    a, b = mixed["visits"]
    print(f"Recorded   {headers['x-vsr-selected-decision']}   A +{a}   B +{b}")
    print("Toy gate   input       scores       expert")
    # The three rows of this toy router matrix give x, y and -x-y.
    matrix = ((1, 0), (0, 1), (-1, -1))
    for position, state in [(17, (-1, -1)), (18, (2, 0))]:
        scores = tuple(a * state[0] + b * state[1] for a, b in matrix)
        check(scores.count(max(scores)) == 1, "Toy scores must have a unique winner")
        winner = scores.index(max(scores)) + 1
        print(f"{position:8}   {str(state):11} {str(scores):15} {winner}")


VIEWS = {
    "answers": answers,
    "copy": lambda: forecast(0),
    "comma": lambda: forecast(1),
    "crop": crop,
    "work": work,
    "pairs": pairs,
    "costs": costs,
    "sampling": sampling,
    "weight": weight,
    "rounding": rounding,
    "storage": storage,
    "tiles": tiles,
    "shards": shards,
    "experts": experts,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view", choices=[*VIEWS, "all"])
    args = parser.parse_args()
    for name, show in VIEWS.items():
        if args.view in (name, "all"):
            show()
