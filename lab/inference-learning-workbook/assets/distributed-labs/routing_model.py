"""Phase 8 selection arithmetic. No network, Kubernetes, or model execution."""

import json


def select(replicas):
    # Queue wait and uncached prefill use invented but explicit time units.
    scored = [dict(row, estimated_cost=row["queue_wait"] + 10 * (1 - row["cached_fraction"]))
              for row in replicas]
    return {"candidates": scored, "chosen": min(scored, key=lambda row: row["estimated_cost"])["name"]}


cases = {
    "warm_and_available": [
        {"name": "A", "queue_wait": 1, "cached_fraction": 0.9},
        {"name": "B", "queue_wait": 1, "cached_fraction": 0.1},
    ],
    "warm_but_overloaded": [
        {"name": "A", "queue_wait": 20, "cached_fraction": 0.9},
        {"name": "B", "queue_wait": 1, "cached_fraction": 0.1},
    ],
    "after_A_cache_loss": [
        {"name": "A", "queue_wait": 1, "cached_fraction": 0},
        {"name": "B", "queue_wait": 1, "cached_fraction": 0.1},
    ],
}

if __name__ == "__main__":
    print(json.dumps({
        "kind": "teaching score with invented inputs, not llm-d's production formula",
        "formula": "queue_wait + 10 * (1 - cached_fraction)",
        "cases": {name: select(rows) for name, rows in cases.items()},
    }, indent=2))
