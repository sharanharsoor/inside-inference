"""Read the Chapter 4 engine traces offline. Requires only Python 3.9 or later.

The lab directory holds the original summaries and the two-stream iteration log.
The examples directory adds offline_chat.py's report, individual timings and
completion counts from the measured client logs, and selected fields from
the model probes and cancel_recovery.py. No engine or network is required.
"""

import argparse
import json
from itertools import groupby
from math import isclose, isfinite
from operator import itemgetter
from pathlib import Path
from statistics import median
from textwrap import fill

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "lab/inference-results/phase04"
EXAMPLES = ROOT / "examples/engine"


def check(ok, reason):
    if not ok:
        raise SystemExit(f"Evidence check failed. {reason}")


def read(name, folder=RESULTS):
    return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))


def offline():
    """Separate engine initialization from a single call through the Python API."""
    d = read("offline-chat", EXAMPLES)
    check(
        d["interface"] == "LLM.chat"
        and d["engine_client"] == "SyncMPClient"
        and d["question"]
        and d["answer"].strip()
        and d["prompt_tokens"] > 0
        and 0 < d["completion_tokens"] <= 96
        and d["finish_reason"] == "stop"
        and d["engine_init_seconds"] > 0
        and d["chat_call_seconds"] > 0,
        "Check the offline request and timing fields.",
    )
    print(f"{d['interface']} via {d['engine_client']}")
    print(f"Engine init  {d['engine_init_seconds']:8.4f} s")
    print(f"Chat call    {d['chat_call_seconds']:8.4f} s")
    print(
        f"Tokens   {d['prompt_tokens']} in, {d['completion_tokens']} out. Finish   {d['finish_reason']}"
    )
    print(f"\n{d['question']}\n")
    print(fill(d["answer"], width=48))


def served():
    """Read two server replies and keep their environments separate."""
    local = read("served-chat", EXAMPLES)
    cpu = read("slots-4", EXAMPLES)["warmup"]
    offline_run = read("offline-chat", EXAMPLES)
    check(cpu["question"] == offline_run["question"], "Questions differ.")
    print(cpu["question"])
    for title, row in [("Metal", local), ("CPU", cpu)]:
        usage = row["usage"]
        check(
            row["model"] == "lab-engine"
            and usage["prompt_tokens"] + usage["completion_tokens"]
            == usage["total_tokens"],
            "Check the alias and usage.",
        )
        print(
            f"\n{title}   {row['model']}   {usage['prompt_tokens']} in, {usage['completion_tokens']} out   {row['finish']}"
        )
        print(fill(row["answer"], width=48))
    print(
        "\nMetal text matches the saved offline reply:",
        local["answer"] == offline_run["answer"],
    )


def batching():
    """Line up the client clock with counts from an isolated two-stream run."""
    d = read("batching")
    a, b = d["client_ms"]
    for client, name, limit in ((a, "A", 256), (b, "B", 24)):
        check(
            client["name"] == name
            and client["completion_tokens"] == client["limit"] == limit
            and client["finish_reason"] == "length",
            f"Unexpected stream length or finish reason for {name}.",
        )
    check(
        0
        <= a["sent"]
        < a["first_text"]
        < b["sent"]
        < b["first_text"]
        < b["finished"]
        < a["finished"],
        "B should start after A returns text and finish before A.",
    )
    steps = d["engine_steps"]
    check(
        [s["step"] for s in steps] == list(range(a["limit"])),
        "Missing or duplicate steps.",
    )
    # Each prefill produced a first token. Each active stream then decoded one
    # position per iteration. We infer stream identity from counts and order.
    starts = [s["step"] for s in steps if s["prefills"]]
    check(len(starts) == 2 and starts[0] == 0, "Expected two separate prefills.")
    join = starts[1]
    end = join + b["limit"]
    check(0 < join < end < len(steps), "Expected B to finish while A was decoding.")
    counts = itemgetter("prefills", "prompt_positions", "decodes", "decode_positions")
    for i, step in enumerate(steps):
        # Prompt positions are fresh work recorded by this engine run.
        prompt = {0: 38, join: 20}.get(i, 0)
        decoding = int(i > 0) + int(join < i < end)
        check(
            counts(step) == (int(prompt > 0), prompt, decoding, decoding),
            f"Unexpected workload at step {i}.",
        )

    print("Client ms from start")
    print("      Sent    First     Done   Tokens")
    for r in (a, b):
        print(
            f"{r['name']} {r['sent']:8.3f} {r['first_text']:8.3f} "
            f"{r['finished']:8.3f} {r['completion_tokens']:7}"
        )
    print("\nPer step     Prefills   Prompt   Decodes")
    for (prefills, prompt, decodes, _), group in groupby(steps, counts):
        ids = [s["step"] for s in group]
        span = str(ids[0]) if len(ids) == 1 else f"{ids[0]}..{ids[-1]}"
        print(f"{span:12} {prefills:8} {prompt:8} {decodes:9}")
    print(f"\nB joined at step {join}. Both decoded for {end - join - 1} steps.")
    print(
        f"2 first tokens + {sum(s['decode_positions'] for s in steps)} decodes"
        f" = {a['limit'] + b['limit']} output tokens"
    )


def chunks():
    """Rebuild the long prompt and compare the three trials in each run."""
    cases = (
        ("Metal", 512, "chunk512"),
        ("CPU", 512, "cpu-512"),
        ("CPU", 1024, "cpu-1024"),
    )
    times = (
        ("A solo gap", "solo_longest_gap_ms"),
        ("A mixed gap", "a_longest_gap_ms"),
        ("B first text", "b_first_text_ms"),
    )
    prompts = itemgetter("prompt_a", "prompt_b")
    original = prompts(read("chunk512"))
    print("Three trials per budget. Times in ms.")
    print("A shows the longest gap per trial.")
    print("B shares each step with one A decode.")
    for platform, budget, name in cases:
        d = read(name)
        trials, total = d["trials"], d["prompt_b_tokens"]
        check(
            prompts(d) == original
            and d["budget"] == budget
            and total == 1400
            and len(trials) == 3,
            f"Unexpected experiment in {name}.",
        )
        for trial in trials:
            parts = trial["chunks"]
            remaining = total
            check(
                len(parts) == trial["mixed_steps"] > 0,
                f"Missing mixed step in {name}.",
            )
            for offset, step in enumerate(parts):
                check(
                    step["step"] == parts[0]["step"] + offset
                    and step["prefills"]
                    == step["decodes"]
                    == step["decode_positions"]
                    == 1
                    and step["prompt_positions"] == min(budget - 1, remaining) > 0,
                    f"Check mixed step {offset} in {name}.",
                )
                remaining -= step["prompt_positions"]
            check(remaining == 0, f"Prompt positions do not add up in {name}.")
        sizes = " + ".join(str(s["prompt_positions"]) for s in trials[0]["chunks"])
        print(f"\n{platform} {budget}    B {sizes} = {total}")
        print("               Median       Min       Max")
        for label, key in times:
            values = [t[key] for t in trials]
            check(
                all(isfinite(v) and v > 0 for v in values)
                and median(values) == d["medians_ms"][key],
                f"Inconsistent {label} timings in {name}.",
            )
            print(
                f"{label:12} {median(values):8.3f} {min(values):9.3f} {max(values):9.3f}"
            )


def concurrency():
    """Compute throughput from elapsed wall time and latency from individual requests."""
    rows = read("concurrency")["measured"]
    clients = read("concurrency-clients", EXAMPLES)
    check(
        [r["concurrency"] for r in rows] == [1, 2, 4], "Unexpected concurrency levels."
    )
    print("8 replies x 64 tokens. Warm-ups excluded.")
    print("First text and full reply are medians in ms.")
    print("Users  Wall s   Req/s    Tok/s   First    Full")
    for row in rows:
        users, wall = row["concurrency"], row["wall_s"]
        requests = clients[row["label"]]
        tokens = [r["completion_tokens"] for r in requests]
        check(
            row["label"] == f"measured-c{users}"
            and row["requests"] == row["successful"] == len(requests) == 8
            and row["errors"] == 0
            and sorted(r["index"] for r in requests) == list(range(8))
            and row["max_tokens"] == 64
            and tokens == row["tokens_per_response"] == [64] * 8
            and row["output_tokens"] == sum(tokens),
            f"Unexpected workload at concurrency {users}.",
        )
        check(
            all(0 < r["ttfc_s"] <= r["e2e_s"] <= wall for r in requests)
            and sum(r["e2e_s"] for r in requests) <= wall * users,
            f"Inconsistent client times at concurrency {users}.",
        )
        rps, tps = len(requests) / wall, sum(tokens) / wall
        check(
            isclose(rps, row["successful_requests_per_s"])
            and isclose(tps, row["output_tokens_per_s"]),
            f"Throughput does not match wall time at concurrency {users}.",
        )
        for field in ("ttfc", "e2e"):
            values = [r[f"{field}_s"] for r in requests]
            # The nearest-rank 95th percentile of eight values is the maximum.
            check(
                isclose(median(values), row[f"{field}_median_s"])
                and isclose(max(values), row[f"{field}_p95_s_nearest_rank"]),
                f"Unexpected {field} summary at concurrency {users}.",
            )
        first, full = (1000 * row[f"{key}_median_s"] for key in ("ttfc", "e2e"))
        print(f"{users:5} {wall:7.3f} {rps:7.2f} {tps:8.1f} {first:7.2f} {full:7.2f}")
    # Sum of request durations is the area under the active-client count.
    area = sum(r["e2e_s"] for r in clients[rows[-1]["label"]])
    elapsed = rows[-1]["wall_s"]
    print("\nAverage requests in flight with four users")
    print(f"{area:.6f} / {elapsed:.6f} = {area / elapsed:.2f}")


def waits():
    """Locate the slowest first text in the eight single-client requests."""
    rows = sorted(
        read("concurrency-clients", EXAMPLES)["measured-c1"], key=itemgetter("index")
    )
    summary = read("concurrency")["measured"][0]
    check(
        summary["label"] == "measured-c1"
        and [r["index"] for r in rows] == list(range(8))
        and all(
            r["completion_tokens"] == 64 and 0 < r["ttfc_s"] <= r["e2e_s"]
            for r in rows
        ),
        "Unexpected single-client run.",
    )
    first = [r["ttfc_s"] for r in rows]
    full = [r["e2e_s"] for r in rows]
    for field, values in (("ttfc", first), ("e2e", full)):
        check(
            isclose(median(values), summary[f"{field}_median_s"])
            and isclose(max(values), summary[f"{field}_p95_s_nearest_rank"]),
            f"Unexpected single-client {field} summary.",
        )
    print("One client, in send order. All times in ms.")
    print("Reply   To first text   After first text    Full")
    for i, (start, end) in enumerate(zip(first, full), 1):
        remaining = (end - start) * 1000
        print(f"{i:5} {start * 1000:15.2f} {remaining:18.2f} {end * 1000:7.2f}")
    print(f"Median first {median(first) * 1000:.2f}   Full {median(full) * 1000:.2f}")
    print(f"p95    first {max(first) * 1000:.2f}   Full {max(full) * 1000:.2f}")


def cancel():
    """Compare client fragments, engine iteration samples and server metrics."""
    d, raw = read("cancel"), read("cancel-streams", EXAMPLES)
    error, ok = raw["failure"], raw["success"]
    check(
        error["status"] == error["error"]["code"] == 404
        and error["error"]["param"] == "model"
        and ok["status"] == 200
        and ok["text"].strip()
        and ok["model"] == d["model"],
        "Unexpected model lookup results.",
    )
    control, cut = raw["control"], raw["disconnect"]
    normal, samples = control["samples"][-1], cut["samples"]
    check(
        control["completion_tokens"] == normal["iterations"] == d["limit"]
        and control["finish_reason"] == "length"
        and not control["closed_early"]
        and cut["closed_early"]
        and cut["finish_reason"] is None
        and cut["fragments"] == d["cut_after_fragments"]
        and len(samples) == 3,
        "Control and interrupted streams do not match the test conditions.",
    )
    for s in [normal, *samples]:
        check(
            s["contiguous"]
            and s["prefills"] == 1
            and s["last"] - s["first"] + 1
            == s["iterations"]
            == s["decode_positions"] + 1,
            "Inconsistent iteration counts.",
        )
    previous = 0
    for s in samples:
        check(
            previous < s["elapsed_s"]
            and s["first"] == normal["last"] + 1
            and s["iterations"] == samples[0]["iterations"] < d["limit"],
            "Check sample order, intervening work or continued generation.",
        )
        previous = s["elapsed_s"]
    expected = f"Engine iterations reached {samples[-1]['iterations']} versus {normal['iterations']} "
    check(
        d["trace_result"].startswith(expected),
        "Stream counts disagree with the summary.",
    )
    before, after = d["before"], d["after_recovery"]
    baseline = before["kv_fraction"]
    idle = [before, normal["metrics"], *(s["metrics"] for s in samples), after]
    check(
        all(
            m["running"] == m["waiting"] == 0 and m["kv_fraction"] == baseline
            for m in idle
        )
        and cut["during"]["running"] == 1
        and 0 == baseline < cut["during"]["kv_fraction"] <= 1,
        "Check the idle and in-flight gauges.",
    )
    # The generation counter and the iteration log measure different events.
    generated = [m["generated"] for m in idle]
    deltas = [b - a for a, b in zip(generated, generated[1:])]
    recovery = raw["recovery"]
    check(
        deltas[0] == d["limit"]
        and 0 < deltas[1] < d["limit"]
        and deltas[2:4] == [0, 0]
        and deltas[-1] == recovery["usage"]["completion_tokens"] > 0
        and recovery["model"] == d["model"]
        and recovery["text"].strip()
        and recovery["finish_reason"] == "length"
        and after["finished_length"] - before["finished_length"] == 2
        and all(m["finished_abort"] == before["finished_abort"] for m in idle),
        "Unexpected generation counters or recovery.",
    )
    print(f"Unknown model HTTP {error['status']}. {ok['model']} HTTP {ok['status']}.")
    print(
        f"Control   {normal['iterations']} steps for {control['completion_tokens']} tokens"
    )
    print(f"Closed after {cut['fragments']} text fragments.")
    print(f"During stream   KV usage {cut['during']['kv_fraction']:.4%}")
    print("\nAfter close    Steps   Running   Waiting   KV")
    for s in samples:
        m = s["metrics"]
        print(
            f"{s['elapsed_s']:8.4f} s {s['iterations']:9} {m['running']:9g} "
            f"{m['waiting']:9g} {m['kv_fraction']:4.0%}"
        )
    print("\nGenerated token counter, interrupted stream")
    print(f"{generated[1]:g} to {generated[2]:g} (+{deltas[1]:g})")
    print(f"Recovery   {deltas[-1]:g} output tokens, {recovery['finish_reason']}")
    print(fill(recovery["text"].strip(), width=48))
    print(f"KV at baseline and after recovery   {baseline:.1%}")
    print(
        f"Abort counter   {before['finished_abort']:g} to {after['finished_abort']:g}"
    )


COMMANDS = (served, offline, batching, concurrency, waits, chunks, cancel)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {f.__name__: f for f in COMMANDS}
    parser.add_argument("view", choices=actions)
    args = parser.parse_args()
    try:
        actions[args.view]()
    except (OSError, KeyError, IndexError, ValueError, TypeError) as error:
        parser.error(f"Could not read the saved evidence. {error}")
