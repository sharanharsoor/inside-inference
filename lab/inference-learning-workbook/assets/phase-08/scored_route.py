"""Drive real llm-d scorers from live simulator counters through a local teaching policy."""
import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

from replica_lab import pair


def trial(binaries, queue_weight, prefix_weight, tag):
    # Separate processes for every condition ensure B starts cold.
    with pair(binaries / "sim-bridge", 400) as (a, b):
        first = a.request("X", "warm1")
        repeat = a.request("X", "warm2")
        assert first["hits"] == 0 and repeat["hits"] == 16
        assert b.metrics()["queries"] == 0

        # Only X goes to A. A's last measured hit gives us a local prefix estimate.
        # A deployed router would use a producer instead of this controlled assumption.
        a.complete("X", "active", "background")
        a.observe(lambda m: m["running"] == 1)
        a.complete("X", "waiting", "background")
        load = {"A": a.observe(lambda m: m["running"] == m["waiting"] == 1),
                "B": b.metrics()}
        assert load["B"]["running"] == load["B"]["waiting"] == 0
        inputs = [
            {"Replica": "A", "Waiting": load["A"]["waiting"], "Matched": repeat["hits"] // 8},
            {"Replica": "B", "Waiting": load["B"]["waiting"], "Matched": 0},
        ]
        start = time.perf_counter()
        upstream = subprocess.run(
            [str((binaries / "score").resolve())], text=True, check=True,
            input=json.dumps([inputs]), capture_output=True, timeout=5)
        scores = json.loads(upstream.stdout)[0]
        combined = {s["Replica"]: (s["QueueScore"] * queue_weight
                                   + s["PrefixScore"] * prefix_weight) for s in scores}
        assert combined == {"A": prefix_weight, "B": queue_weight}
        chosen = max((a, b), key=lambda r: combined[r.name])
        check = a.metrics()
        if check["running"] != 1 or check["waiting"] != 1:
            raise RuntimeError("The queue drained during scoring. Retry with a longer delay.")
        sent = time.perf_counter()
        reply = chosen.complete("X", tag)
        end = time.perf_counter()
        assert reply["pod_header"] == chosen.name
        held = [a.complete("X", rid, "finish") for rid in ("active", "waiting")]
        final = {"A": a.observe(lambda m: m["running"] == m["waiting"] == 0),
                 "B": b.metrics()}
        extra = int(chosen is a)
        # Skip per-request counter attribution when several requests overlapped.
        assert final["A"]["queries"] == 17 * (4 + extra)
        assert final["A"]["hits"] == 16 * (3 + extra)
        assert final["B"]["queries"] == 17 * (1 - extra)
        assert final["B"]["hits"] == 0
        return {
            "condition": tag, "warm_hit_deltas": [first["hits"], repeat["hits"]],
            "load_at_scoring": load, "A_before_dispatch": check, "plugin_scores": scores,
            "weights": {"queue": queue_weight, "prefix": prefix_weight},
            "lab_scores": combined, "selected": chosen.name, "response": reply,
            "background_responses": held, "final_metrics": final,
            "score_through_echo_ms": round((end - start) * 1000, 2),
            "dispatch_through_echo_ms": round((end - sent) * 1000, 2),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binaries", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    # Warm the bridge executable before creating any queue.
    subprocess.run([str((args.binaries / "score").resolve())], input="[]",
                   capture_output=True, text=True, timeout=10, check=True)
    conditions = [("queue", 2, 1), ("prefix", 1, 2)]
    records = []
    for n in range(3):
        for name, q, p in (conditions if n % 2 == 0 else reversed(conditions)):
            row = trial(args.binaries, q, p, name + str(n + 1))
            print(row["condition"], row["lab_scores"], row["response"]["pod_header"],
                  row["response"]["http"], row["dispatch_through_echo_ms"], "ms", flush=True)
            records.append(row)
    report = {
        "upstream": "llm-d-router v1.0.0 queue and prefix scorers, llm-d-inference-sim v0.8.2",
        "workbook": "history-based prefix estimate, weighted sum, maximum picker and dispatch",
        "scope": "Two independent HTTP simulator processes. No live gateway, EPP service or GPU.",
        "delay_ms_per_simulator_request": 400,
        "median_dispatch_through_echo_ms": {
            name: statistics.median(r["dispatch_through_echo_ms"] for r in records
                                    if r["condition"].startswith(name))
            for name, _, _ in conditions
        },
        "trials": records,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["median_dispatch_through_echo_ms"])


if __name__ == "__main__":
    main()
