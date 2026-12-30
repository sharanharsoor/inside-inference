"""Inspect the saved Chapter 5 KV traces offline. Requires Python 3.9 or later.

These views check the recorded measurements and reconstruct the tables.
The toy and shelf views simulate cache decisions. No server or model is needed.
"""

import argparse
import json
from math import isclose, prod
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parents[1] / "lab/inference-results"
DATA = BASE / "phase05"
TRANSFER = BASE / "phase05-transfer"


def check(ok, reason):
    if not ok:
        raise SystemExit(f"Evidence check failed. {reason}")


def read(name, folder=DATA):
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


def geometry():
    """Count the K and V elements in every layer for one position."""
    data = read("geometry")
    g, pool, sample = data["geometry"], data["pool"], data["snapshot"]
    pair = 2 * g["layers"] * g["kv_heads"] * g["head_dim"]
    size = pair * g["assumed_kv_element_bytes"]
    width = g["positions_per_block"]
    block = width * size
    count, remainder = divmod(pool["budget_bytes"], block)
    usable = count - 1
    active = sample["kv_fraction"] * usable
    check(
        size == g["bytes_per_position"]
        and block == g["bytes_per_grouped_block"]
        and count == pool["predicted_blocks"] == pool["reported_blocks"]
        and remainder == pool["budget_remainder_bytes"]
        and usable == pool["usable_blocks"],
        "Block geometry and pool disagree.",
    )
    check(
        isclose(active, sample["inferred_active_blocks"])
        and isclose(active * block / 1024, sample["assigned_KiB"]),
        "Active block count disagrees with the usage gauge.",
    )
    print(
        f"{pair:,} KV elements x {g['assumed_kv_element_bytes']} assumed bytes = {size:,} B/position"
    )
    print(f"{width} positions/block = {block / 1024:g} KiB across all layers")
    print(
        f"{pool['budget_bytes'] / 2**20:g} MiB fits {count:,} blocks with {remainder / 1024:g} KiB left"
    )
    print(f"{count:,} reported - 1 reserved = {usable:,} usable")
    print(f"{sample['kv_fraction']:.10f} x {usable:,} = {active:.0f} active blocks")
    print(f"{active * block / 1024:g} KiB assigned. Exact occupancy unknown.\n")
    print("positions  blocks  used KiB  spare slots  spare KiB")
    for row in data["calculated_examples"]:
        n = row["positions"]
        blocks = (n + width - 1) // width
        spare = blocks * width - n
        check(
            blocks == row["blocks"]
            and spare == row["unused_slots"]
            and n * size == row["data_KiB"] * 1024
            and blocks * block == row["capacity_KiB"] * 1024,
            f"Incorrect capacity at {n} positions.",
        )
        print(
            f"{n:9}  {blocks:6}  {n * size / 1024:8g}  {spare:11}  {spare * size / 1024:9g}"
        )


def replay_toy():
    """Replay prefix_blocks.py using literal word prefixes as cache keys."""
    rows = [
        json.loads(line)
        for line in (DATA / "toy-prefix-blocks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    common = [
        "alpha",
        "beta",
        "gamma",
        "delta",
        "one",
        "two",
        "three",
        "four",
        "red",
        "green",
        "blue",
        "white",
    ]
    cases = (
        ("cold", "alice", common, "The pool starts empty."),
        ("same-prefix-new-suffix", "alice", common, "All three full blocks match."),
        (
            "first-token-changed",
            "alice",
            ["CHANGED"] + common[1:],
            "Every prefix includes the changed word.",
        ),
        ("other-tenant", "bob", common, "A new tenant changes every key."),
        (
            "original-after-pressure",
            "alice",
            common,
            "Filler requests displaced the original prefix.",
        ),
    )
    check(len(rows) == len(cases), "Expected five toy requests.")
    width, capacity = 4, 8
    resident = {}  # Insertion order runs from least to most recently used.

    snapshots = []

    def visit(tenant, words, label, first=1):
        keys = [
            (tenant, tuple(words[:end])) for end in range(width, len(words) + 1, width)
        ]
        reused = evicted = 0
        for key in keys:
            if key not in resident:
                break
            reused += 1
        for number, key in enumerate(keys, first):
            resident.pop(key, None)
            resident[key] = f"{label}{number}"
            if len(resident) > capacity:
                del resident[next(iter(resident))]
                evicted += 1
        snapshots.append((tuple(resident.values()), evicted))
        return reused, evicted

    visits = []
    removed = 0
    for row, suffix, (label, tenant, stem, reason) in zip(rows, "ABCDE", cases):
        if label == "original-after-pressure":
            for i in range(4):
                filler = [f"unrelated-{i}-{j}" for j in range(12)]
                _, lost = visit("alice", filler, "P", i * 3 + 1)
                removed += lost
        words = stem + ["question-" + suffix]
        tag = {"first-token-changed": "X", "other-tenant": "B"}.get(label, "A")
        hits, evicted = visit(tenant, words, tag)
        check(
            row["case"] == label
            and row["tenant"] == tenant
            and row["tokens_in_toy"] == len(words)
            and row["reused_prefix_tokens_in_toy"] == hits * width
            and row["unreused_tokens_in_toy"] == len(words) - hits * width
            and row["tail_slack_in_toy"] == -len(words) % width
            and row["evicted_blocks_this_request"] == evicted
            and row["resident_blocks"] == len(resident),
            f"Replay disagrees at {label}.",
        )
        visits.append((label, hits, evicted, len(resident), reason))
    return visits, snapshots, removed, capacity, width


def toy():
    """Check the five printed rows against the replay."""
    visits, _, removed, capacity, width = replay_toy()
    print(f"Toy pool holds {capacity} complete blocks of {width} words each.")
    print("case                     reused  evicted  resident")
    for label, hits, evicted, size, reason in visits:
        if label == "original-after-pressure":
            print(f"  Four intervening requests evicted {removed} blocks.")
        print(f"{label:24} {hits:6}  {evicted:7}  {size:8}")
        print(f"  {reason}")


def shelf():
    """Reconstruct the oldest-to-newest order, including all four filler visits."""
    _, snapshots, _, capacity, _ = replay_toy()
    names = (
        "Original",
        "New ending",
        "Edited",
        "Other tenant",
        *(f"Filler {i}" for i in range(1, 5)),
        "Original",
    )
    check(len(snapshots) == len(names), "Missing a visit.")
    print("Visit          Oldest to newest             Evicted")
    for name, (keys, evicted) in zip(names, snapshots):
        slots = keys + (".",) * (capacity - len(keys))
        order = " ".join(f"{tag:>3}" for tag in slots)
        print(f"{name:13}{order}{evicted:7}")
    evictions = sum(n for _, n in snapshots)
    print(f"Total evictions across {len(names)} visits = {evictions}")


def check_request(row, enabled, expected_hits):
    """Cross-check API usage, metric deltas and recorded timings."""
    d = row["deltas"]
    check(
        not row["warnings"]
        and d["ttft_n"] == d["prompt_n"] == d["prefill_n"] == 1
        and d["hits"]
        == d["cached"]
        == row["usage_cached"]
        == row["prefix_hits"]
        == expected_hits
        and d["queries"] == (row["tokens"] if enabled else 0)
        and d["prefill"] == row["computed"]
        and d["prompt"] == row["tokens"] == d["prefill"] + d["hits"]
        and isclose(d["ttft_s"] * 1000, row["server_ttft_ms"])
        and 0 < row["client_first_text_ms"] <= row["client_total_ms"],
        f"Request counts or timing disagree for {row['label']}.",
    )


def prefix():
    """Separate prompt reuse, server TTFT and client first text."""
    ref = read("comparison")
    cases = ("cold", "warm", "early-change", "unrelated")
    runs = {mode: read(mode) for mode in ("off", "on")}
    labels = [f"{i:02}-{case}" for i in range(1, ref["trials"] + 1) for case in cases]
    for mode, run in runs.items():
        check(
            run["mode"] == mode
            and [row["label"] for row in run["rows"]] == labels
            and all(
                run[key] == ref[key]
                for key in (
                    "version",
                    "model",
                    "prefix_tokens",
                    "trials",
                    "output_limit",
                )
            ),
            f"Unexpected setup for caching {mode}.",
        )
    print(f"{ref['model']} on vLLM {ref['version']}, {ref['trials']} trials per row")
    print("Server TTFT in ms. Hits and fresh count positions.")
    print("case          APC  hits fresh  median     min     max")
    for case in cases:
        for mode, run in runs.items():
            group = [r for r in run["rows"] if r["label"].split("-", 1)[1] == case]
            expected = ref["prefix_tokens"] if mode == "on" and case == "warm" else 0
            for r in group:
                check_request(r, mode == "on", expected)
            summary = ref["medians"][case][mode]
            check(
                all(
                    isclose(median(r[key] for r in group), summary[key])
                    for key in (
                        "prefix_hits",
                        "computed",
                        "server_ttft_ms",
                        "client_first_text_ms",
                    )
                )
                and len({r["computed"] for r in group}) == 1,
                f"Summary differs for {case} with caching {mode}.",
            )
            t = [r["server_ttft_ms"] for r in group]
            print(
                f"{case:13} {mode:3} {expected:5} {group[0]['computed']:5} {median(t):7.1f} {min(t):7.1f} {max(t):7.1f}"
            )
    warm = ref["medians"]["warm"]
    first = [warm[mode]["client_first_text_ms"] for mode in runs]
    print(f"Warm client first text, median {first[0]:.1f} -> {first[1]:.1f} ms")
    print("These rows record timing and counts only.")


def pressure():
    """Determine whether a once-reusable prefix survived unrelated work."""
    data = read("pressure")
    rows = data["rows"]
    filler = rows[2:-2]
    total = sum(r["tokens"] for r in filler)
    labels = (
        ["seed", "confirm"]
        + [f"distractor-{i:02}" for i in range(12)]
        + ["probe", "reseed-check"]
    )
    check(
        [r["label"] for r in rows] == labels and total == data["distractor_positions"],
        "Unexpected pressure sequence.",
    )
    print(f"{data['budget'] / 2**20:g} MiB pool, counts in prompt positions")
    print("request          total    reused    fresh")
    for row in rows:
        label = row["label"]
        hits = 1024 if label in ("confirm", "reseed-check") else 0
        check_request(row, True, hits)
        if label == "distractor-00":
            print(f"{'12 distractors':16} {total:5} {0:9} {total:8}")
        if not label.startswith("distractor"):
            print(f"{label:16} {row['tokens']:5} {hits:9} {row['computed']:8}")
    print("The probe lost reuse. The next request got it back.")
    print("A miss cannot count individual block evictions.")


def preempt():
    """Align five two-request trials with their iteration logs."""
    for budget in (32, 48):
        run = read(f"preempt{budget}")
        cfg, trials = run["config"], run["results"]
        trace = read(f"iterations{budget}")
        rows = trace["rows"]
        width = int(cfg["block_size"])
        slots = int(cfg["kv_cache_size_tokens"])
        check(
            int(cfg["kv_cache_memory_bytes"]) == budget * 2**20
            and slots % width == 0
            and width == 32
            and [t["requested_output"] for t in trials] == [16, 128, 128, 128, 16],
            f"Unexpected {budget} MiB setup.",
        )
        check(
            trace["fields"]
            == [
                "iteration",
                "context_tokens",
                "generation_requests",
                "kv_usage_percent",
            ]
            and all(row[0] == i for i, row in enumerate(rows)),
            f"Unexpected {budget} MiB iteration log.",
        )
        # Each pair starts with a full 512-position chunk after the pool empties.
        starts = [
            i for i, n, _, _ in rows if n == 512 and (i == 0 or rows[i - 1][3] == 0)
        ]
        check(len(starts) == len(trials) and starts[0] == 0, "Cannot separate trials.")
        print(f"{budget} MiB, {slots // width - 1} usable blocks of {width} positions")
        print("iterations    limit  preempt   prompt  context  extra")
        prompt = context = 0
        for trial, start, end in zip(trials, starts, starts[1:] + [len(rows)]):
            cap = trial["requested_output"]
            delta = trial["delta"]
            calls = trial["requests"]
            check(
                len(calls) == 2
                and all(
                    c["finish"] == "length"
                    and c["usage"]["completion_tokens"] == cap
                    and c["usage"]["prompt_tokens"] == 1280
                    for c in calls
                )
                and delta["generation_tokens_total"] == 2 * cap
                and delta["prefix_cache_hits_total"] == 0
                and all(
                    trial["after"][key] == 0
                    for key in (
                        "num_requests_running",
                        "num_requests_waiting",
                        "kv_cache_usage_perc",
                    )
                ),
                f"Check completions and idle state at iteration {start}.",
            )
            n = sum(c["usage"]["prompt_tokens"] for c in calls)
            logged = sum(row[1] for row in rows[start:end])
            preemptions = delta["num_preemptions_total"]
            check(
                n
                == delta["prompt_tokens_total"]
                == delta["request_prefill_kv_computed_tokens_sum"]
                and sum(row[1] for row in rows[start : start + 6]) == n
                and preemptions == int(budget == 32 and cap == 128)
                and logged - n == 62 * preemptions,
                f"Unexpected context work at iteration {start}.",
            )
            prompt += n
            context += logged
            span = f"{start}..{end - 1}"
            print(f"{span:12} {cap:6} {preemptions:8g} {n:8} {logged:8} {logged - n:6}")
        print(f"Prompt and prefill counters each total {prompt:,}.")
        print(f"Iteration context totals {context:,} (+{context - prompt}).")
        if budget == 32:
            print("step  context  generating  KV usage")
            for i, n, gen, usage in rows:
                if i in (87, 88, 150) or n == 62:
                    print(f"{i:4} {n:8} {gen:11} {usage:8.1f}%")
        print()


def transfer(folder=TRANSFER):
    """Verify a CPU handoff using the writer and reader reports."""
    data = read("roundtrip", folder)
    writer, reader = data["writer"], data["reader"]
    meta = writer["identity"]
    n = len(meta["prefix_ids"])
    tensors = 2 * meta["layers"]
    payload = tensors * prod(meta["tensor_shape"]) * 4
    check(
        data["writer_exited_before_reader_launch"]
        and writer["writer_pid"] != reader["reader_pid"]
        and meta["device"] == "cpu"
        and meta["dtype"] == "torch.float32"
        and n == meta["tensor_shape"][2] == writer["cached_positions"]
        and writer["tensor_count"] == tensors
        and writer["tensor_payload_bytes"] == payload
        and payload + writer["header_and_length_bytes"]
        == writer["safetensors_file_bytes"],
        "Writer, shape or file size mismatch.",
    )
    ids, rows = reader["restored_ids"], reader["trace"]
    fresh = sum(r["new_input_positions"] for r in rows)
    full = sum(r["reference_positions"] for r in rows)
    gap = max(r["max_abs_logit_difference"] for r in rows)
    check(
        ids == reader["reference_ids"] == [r["selected_id"] for r in rows]
        and reader["all_greedy_ids_equal"]
        and reader["all_step_logits_close"]
        and isclose(gap, reader["max_abs_logit_difference"])
        and fresh == reader["reader_fresh_positions"]
        and full == reader["reference_positions"],
        "Reader report differs from its step trace.",
    )
    for i, r in enumerate(rows):
        check(
            r["step"] == i + 1
            and r["new_input_positions"] == 1
            and r["cached_before"] == n + i
            and r["cached_after"] == r["reference_positions"] == n + i + 1
            and (i == 0 or r["input_id"] == ids[i - 1]),
            f"Invalid handoff at step {i + 1}.",
        )
    controls = reader["rejected_controls"]
    check(
        set(controls)
        == {
            "file_missing",
            "mismatch_prefix_ids",
            "mismatch_weights_sha256",
            "file_digest_mismatch",
            "incomplete_tensor_set",
            "wrong_shape",
            "wrong_dtype",
        },
        "Unexpected negative controls.",
    )
    print(f"CPU writer exited with {n} cached positions.")
    print(f"{tensors} FP32 tensors, {payload:,} bytes of KV")
    print(f"Safetensors file size {writer['safetensors_file_bytes']:,} bytes")
    print(f"Reader processed {fresh} fresh positions vs {full} full.")
    print(f"All {len(ids)} greedy IDs match. Max logit gap {gap:.3g}.")
    print(reader["decoded_text"])
    print(f"Reader rejected {len(controls)} controls")
    for name in controls:
        print(f"  {name}")


def cost(folder=TRANSFER):
    """Compute savings within each matched pair before taking the median."""
    data = read("transfer-benchmark", folder)
    suffix, pairs = len(data["suffix_ids"]), data["repeat_pairs"]
    lengths = [case["prefix_length"] for case in data["cases"]]
    check(
        lengths == [4, 32, 128, 512] and len(data["trials"]) == pairs * len(lengths),
        "Unexpected timing matrix.",
    )
    print(f"CPU, {suffix} suffix positions, reader times in ms")
    print("prefix  recompute  restore  paired saving   wins")
    for case in data["cases"]:
        n, summary = case["prefix_length"], case["summary"]
        rows = [r for r in data["trials"] if r["prefix_length"] == n]
        check(
            sorted(r["pair"] for r in rows) == list(range(1, pairs + 1)),
            f"Missing pair for {n}.",
        )
        recompute, restore, savings = [], [], []
        for row in rows:
            a, b = row["recomputed"], row["restored"]
            gain = a["ready_ms"] - b["ready_ms"]
            check(
                a["first_id"] == b["first_id"]
                and row["greedy_equal"]
                and b["positions_before"] == n
                and b["fresh_positions"] == suffix
                and a["fresh_positions"]
                == a["positions_after"]
                == b["positions_after"]
                == n + suffix
                and isclose(gain, row["paired_savings_ms"], abs_tol=1e-6),
                f"Check pair {row['pair']} at length {n}.",
            )
            recompute.append(a["ready_ms"])
            restore.append(b["ready_ms"])
            savings.append(gain)
        wins = sum(ms > 0 for ms in savings)
        check(
            wins == summary["reuse_faster_count"]
            and all(
                isclose(median(times), summary[field]["median"])
                for field, times in (
                    ("recompute_ms", recompute),
                    ("restored_ms", restore),
                    ("paired_savings_ms", savings),
                )
            ),
            f"Timing summary disagrees at {n}.",
        )
        print(
            f"{n:6} {median(recompute):10.3f} {median(restore):8.3f} {median(savings):14.3f} {wins:4}/{pairs}"
        )
    print("Saving = median of (recompute - restore) per pair.")
    print("Positive favors restore. Writer costs excluded.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    views = {
        fn.__name__: fn
        for fn in (geometry, toy, shelf, prefix, pressure, preempt, transfer, cost)
    }
    views["repeat"] = lambda: cost(BASE.parents[1] / "examples/kv")
    views["handoff"] = lambda: transfer(BASE.parents[1] / "examples/kv")
    parser.add_argument("view", choices=views)
    args = parser.parse_args()
    try:
        views[args.view]()
    except (
        OSError,
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        ZeroDivisionError,
    ) as error:
        parser.error(f"Could not read the saved evidence. {error}")
