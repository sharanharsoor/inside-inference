"""Test how the location of one edit changes reusable KV on an isolated vLLM CPU server."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from slot_probe import WEIGHT, check_weights, collect, server

# slot_probe puts the archived lab programs on the import path.
# isort: split
import prefix_compare as probe

POOL = 32 * 1024 * 1024
BLOCK = 32


def requests(base, replacement, suffix, fillers):
    yield "fill", base
    yield "repeat", base
    longer = base + [suffix]
    yield "append", longer
    for pos in (1, 32, 33, 64, 65, 96):
        changed = base.copy()
        changed[pos - 1] = replacement
        yield f"edit {pos}", changed
    yield "before load", longer
    for i, ids in enumerate(fillers, 1):
        yield f"load {i}", ids
    yield "after load", longer
    yield "repeat again", longer


def run(model, folder):
    model = model.resolve()
    check_weights(model)
    folder.mkdir(parents=True, exist_ok=False)
    os.environ.update(PHASE54_BLOCK=str(BLOCK), PHASE54_BYTES=str(POOL))
    log = folder / "server.log"
    rows = []
    with server(model, 4, log, reuse=True, pool_bytes=POOL) as image:
        probe.PORT = int(os.environ["BATCH_PORT"])
        probe.LIMIT = 1
        version = json.loads(probe.fetch("/version"))["version"]
        plan = dict(probe.prompts(probe.tokenize))
        base = plan["01-cold"][:96]
        (replacement,) = probe.tokenize("!")
        (suffix,) = probe.tokenize("?")
        fillers = [
            ids[:448]
            for name, ids in plan.items()
            if name.endswith(("-early-change", "-unrelated"))
        ][:7]
        data = {
            "version": version,
            "image": image,
            "weight_sha256": WEIGHT,
            "pool_bytes": POOL,
            "block_size": BLOCK,
            "base": base,
            "replacement": replacement,
            "suffix": suffix,
            "fillers": fillers,
            "rows": rows,
        }
        for i, (name, ids) in enumerate(requests(base, replacement, suffix, fillers)):
            offset = log.stat().st_size
            row = probe.measure_one(folder, "on", str(i), ids)
            row.update(label=name, steps=collect(log, offset, 1))
            rows.append(row)
            print(name, row["prefix_hits"], row["computed"], flush=True)
    data["observed_at_utc"] = datetime.now(timezone.utc).isoformat()
    probe.save(folder / "boundaries.json", data)
    read(folder / "boundaries.json")


def read(path):
    d = json.loads(path.read_text())
    base = d["base"]
    require = probe.require
    require(
        d["weight_sha256"] == WEIGHT
        and d["pool_bytes"] == POOL
        and d["block_size"] == BLOCK
        and len(base) == 96,
        "Unexpected setup",
    )
    require(
        d["replacement"] not in base
        and len(d["fillers"]) == 7
        and all(len(x) == 448 for x in d["fillers"]),
        "Unexpected test IDs",
    )
    require(
        len({base[0], d["replacement"], *(x[0] for x in d["fillers"])}) == 9,
        "Load prefixes must differ from all other cases",
    )
    plan = list(requests(base, d["replacement"], d["suffix"], d["fillers"]))
    require(len(plan) == len(d["rows"]), "Incomplete sequence")
    print("Request       input  shared  reused  computed  iteration")
    for (label, ids), row in zip(plan, d["rows"]):
        steps = row["steps"]
        hit = row["prefix_hits"]
        fresh = row["computed"]
        delta = row["deltas"]
        require(
            label == row["label"]
            and not row["warnings"]
            and len(ids) == row["tokens"] == fresh + hit == delta["prompt"]
            and delta["hits"] == delta["cached"] == row["usage_cached"] == hit
            and delta["prefill"] == fresh
            and delta["ttft_n"] == delta["prefill_n"] == delta["prompt_n"] == 1,
            "Counters disagree for " + label,
        )
        require(
            len(steps) == 1
            and steps[0]["prompt_positions"] == fresh
            and steps[0]["prefills"] == 1
            and steps[0]["decode_positions"] == 0,
            "Iteration differs for " + label,
        )
        shared = next(
            (i for i, (x, y) in enumerate(zip(base, ids)) if x != y), len(base)
        )
        if label.startswith("load "):
            require(hit == 0, "Unexpected filler match")
            if label == "load 1":
                print("  7 distinct prompts of 448 positions each, all misses")
            continue
        print(
            f"{label:13} {len(ids):5} {shared:7} {hit:7} {fresh:9} {steps[0]['prompt_positions']:10}"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    commands.add_parser("read").add_argument("path", type=Path)
    live = commands.add_parser("run")
    live.add_argument("--model", required=True, type=Path)
    live.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if args.action == "run":
        run(args.model, args.out)
    else:
        read(args.path)
