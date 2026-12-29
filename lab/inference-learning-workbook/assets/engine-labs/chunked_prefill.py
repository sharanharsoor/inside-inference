"""Phase 4.8. Measure streaming gaps and read a mixed prefill trace on localhost."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from http.client import HTTPException
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter, sleep

from continuous_batching import MODEL, check_server, local_connection, read_steps, stream


TARGET = 1400
A = "Count from one to a thousand in words."
A_LIMIT, B_LIMIT = 128, 8


def count_prompt(prompt):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "add_generation_prompt": True})
    with closing(local_connection()) as conn:
        conn.request("POST", "/tokenize", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"/tokenize HTTP {response.status}: {response.read(350)!r}")
        data = json.loads(response.read())
    if TARGET + B_LIMIT > data["max_model_len"]:
        raise RuntimeError("Check --max-model-len 2048 in Terminal 1.")
    return data["count"]


def build_prompt():
    # Ask the running tokenizer to include the chat template in the count.
    repeats = 1300
    for _ in range(4):
        text = "Read these colors:" + " blue" * repeats + "\nName the repeated color."
        count = count_prompt(text)
        if count == TARGET:
            return text
        repeats += TARGET - count
        if not 1 <= repeats <= 1500:
            break
    raise RuntimeError(f"Could not size B to {TARGET} tokens. Last tokenizer count: {count}")


def pair(prompt):
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = None

        def submit_b():
            nonlocal future
            future = pool.submit(stream, "B", prompt, B_LIMIT, start, trace=True)

        a = stream("A", A, A_LIMIT, start, submit_b, trace=True)
        return a, future.result()


def gap_ms(row):
    times = row["text_ms"]
    if len(times) < 2:
        raise RuntimeError("Too few nonempty text fragments to measure a gap.")
    return round(max(y - x for x, y in zip(times, times[1:])), 3)


def analyze(a, b, steps, budget):
    # The first prefill belongs to A. B is only launched after A returns text.
    if not steps:
        raise RuntimeError("No iteration rows found. Check the server log and logging flag.")
    if [s["step"] for s in steps] != list(range(steps[0]["step"], steps[0]["step"] + len(steps))):
        raise RuntimeError("Iteration sequence has gaps or duplicates.")
    if any(x.get("completion_tokens") != x["limit"] for x in [a, b]):
        raise RuntimeError("Output lengths differ from the requested limits.")
    if steps[0]["prefills"] != 1 or steps[0]["prompt_positions"] != a.get("prompt_tokens"):
        raise RuntimeError("Cannot isolate A's initial prefill. Check traffic and prefix caching.")
    if any(s["prefills"] + s["decodes"] > 2 or
           s["prompt_positions"] + s["decode_positions"] > budget for s in steps):
        raise RuntimeError("The trace exceeds the two-request workload or the selected budget.")
    chunks = [s for s in steps[1:] if s["prefills"]]
    if b.get("prompt_tokens") != TARGET or sum(s["prompt_positions"] for s in chunks) != TARGET:
        raise RuntimeError("B's prompt counts disagree. Check logging, prefix caching and other traffic.")
    if sum(s["decode_positions"] for s in steps) != a["limit"] + b["limit"] - 2:
        raise RuntimeError("Incomplete or unexpected decode counts. Check the saved trace.")
    return {"chunks": chunks, "mixed_steps": sum(s["decodes"] == 1 for s in chunks),
            "a_longest_gap_ms": gap_ms(a), "b_first_text_ms": round(b["first_text"] - b["sent"], 3)}


def trace_pair(prompt, log):
    offset = log.stat().st_size
    a, b = pair(prompt)
    # Wait for tee to catch up. With ordinary decoding each prefill supplies one prediction.
    for _ in range(20):
        sleep(0.1)
        steps = read_steps(log, offset)
        if sum(s["decode_positions"] for s in steps) >= A_LIMIT + B_LIMIT - 2:
            break
    return {"offset": offset, "a": a, "b": b, "engine_steps": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=(512, 1024), required=True)
    args = parser.parse_args()
    evidence = args.lab / "evidence"
    log = evidence / f"phase48-{args.budget}.log"
    if not log.is_file():
        raise RuntimeError(f"Start the matching Phase 4.8 server and log to {log}")
    budgets = re.findall(r"chunked prefill (?:is )?enabled .*?max_num_batched_tokens=(\d+)",
                         log.read_text(errors="replace"), re.IGNORECASE)
    if not budgets or int(budgets[-1]) != args.budget:
        raise RuntimeError("Check the chunked prefill startup line and selected budget.")
    check_server()
    prompt = build_prompt()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = evidence / f"phase48-{args.budget}-{stamp}"
    folder.mkdir()
    print("Evidence:", folder, flush=True)
    print(f"B has {TARGET} formatted tokens. Warming up one pair...", flush=True)
    warm = trace_pair(prompt, log)
    (folder / "warmup.json").write_text(json.dumps(warm, indent=2))
    analyze(warm["a"], warm["b"], warm["engine_steps"], args.budget)
    results = []
    for trial in range(1, 4):
        solo = stream("A", A, A_LIMIT, perf_counter(), trace=True)
        if solo["completion_tokens"] != A_LIMIT:
            raise RuntimeError("The baseline stream did not reach the A token limit.")
        sleep(0.3)  # Separate the control's final log lines from the paired trace.
        record = trace_pair(prompt, log)
        record["solo"] = solo
        (folder / f"trial-{trial}.json").write_text(json.dumps(record, indent=2))
        result = analyze(record["a"], record["b"], record["engine_steps"], args.budget)
        result["solo_longest_gap_ms"] = gap_ms(solo)
        results.append(result)
        print(f"Trial {trial}   step | B prompt positions | decode positions | total")
        for s in result["chunks"]:
            p, d = s["prompt_positions"], s["decode_positions"]
            print(f"          {s['step']:6} | {p:18} | {d:16} | {p+d:5}")
        if not result["mixed_steps"]:
            print("No mixed step captured. Concurrent scheduling is unconfirmed.")
    medians = {k: median(t[k] for t in results) for k in
               ("solo_longest_gap_ms", "a_longest_gap_ms", "b_first_text_ms")}
    summary = {"budget": args.budget, "prompt_a": A, "prompt_b": prompt,
               "prompt_b_tokens": TARGET, "trials": results, "medians_ms": medians}
    target = folder / "summary.json"
    target.write_text(json.dumps(summary, indent=2) + "\n")
    print("Client medians across three trials (ms):", json.dumps(medians))
    print("Saved:", target)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, HTTPException, ValueError, KeyError) as exc:
        raise SystemExit(f"Phase 4.8 stopped. {exc}") from exc
