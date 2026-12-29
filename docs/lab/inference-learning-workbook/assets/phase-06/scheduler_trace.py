"""Verify the prefix experiment against isolated scheduler logs. Exports only counts."""
import argparse
import json
from pathlib import Path
import re


def identify(batches, rows, budget):
    # Locate the complete, contiguous, sequential probe after health and chat warm-up.
    wanted = []
    for row in rows:
        pending = row["prompt"] - row["cached"]
        first = True
        while pending:
            new = min(budget, pending)
            pending -= new
            wanted.append((1, new, row["cached"] if first else 0, pending))
            first = False
    candidates = [i for i in range(len(batches))
                  if batches[i:i+len(wanted)] == wanted]
    if len(candidates) != 1:
        raise ValueError("Expected one contiguous match. Check the capture and chunk budget.")
    offset = candidates[0]
    selected = batches[offset:offset+len(wanted)]
    records = []
    current = []
    for _, new, cached, pending in selected:
        current.append({"new":new, "cached":cached, "pending":pending})
        if pending == 0:
            records.append({"label":rows[len(records)]["label"], "chunks":current})
            current = []
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    log = args.log or args.run / "server.log"
    pattern = re.compile(r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), "
                         r"#cached-token: (\d+), .*?#pending-token: (\d+)")
    batches = [tuple(map(int,parts)) for parts in pattern.findall(log.read_text())]
    rows = [json.loads(line) for line in (args.run / "prefix.jsonl").read_text().splitlines()]
    if len(rows) != 21:
        raise ValueError("Expected all 21 prefix probes")
    metadata = json.loads((args.run / "metadata.json").read_text())
    records = identify(batches, rows, metadata["chunked_prefill_size"])
    with (args.run / "scheduler-trace.json").open("x") as stream:
        print(json.dumps(records, indent=2),file=stream)
    print(len(records), "requests matched in order")
    print(sum(len(rec["chunks"]) for rec in records), "prefill batches")
    print(json.dumps(records[1:3],indent=2))


if __name__ == "__main__":
    main()
