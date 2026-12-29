"""Replay Chapter 5's inventory questions or repeat the matched CPU experiment."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from textwrap import fill, indent

from slot_probe import WEIGHT, check_weights, server

# slot_probe puts the archived lab programs on the import path.
# isort: split
import prefix_compare as probe


def idle_gauge(folder, label):
    values = []
    for sample in ("before", "after"):
        path = folder / (label + "." + sample + ".prom")
        readings = [
            float(line.split()[-1])
            for line in path.read_text().splitlines()
            if line.startswith("vllm:kv_cache_usage_perc{") and 'engine="0"' in line
        ]
        probe.require(len(readings) == 1, "Expected one usage gauge for engine 0")
        values.append(readings[0])
    return values


def run(model, folder):
    model = model.resolve()
    check_weights(model)
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        PHASE54_BLOCK="32", PHASE54_BYTES="268435456", PHASE54_MODEL_ROOT="/model"
    )
    data = {
        "weight_sha256": WEIGHT,
        "block_size": 32,
        "order": ["on", "off"],
        "runs": {},
    }
    for mode in data["order"]:
        with server(model, 4, folder / (mode + ".log"), reuse=mode == "on") as image:
            probe.PORT = int(os.environ["BATCH_PORT"])
            probe.run(folder, mode)
        summary = json.loads((folder / mode / "summary.json").read_text())
        summary["image"] = image
        for row in summary["rows"]:
            reply = json.loads(
                (folder / mode / (row["label"] + ".response.json")).read_text()
            )
            row["idle_fraction"] = idle_gauge(folder / mode, row["label"])
            for k in ("text", "finish_reason", "usage"):
                row[k] = reply[k]
        data["runs"][mode] = summary
    print("The following comparison displays OFF first. The servers ran ON first.")
    probe.compare(folder)
    probe.save(folder / "replication.json", data)
    read(folder / "replication.json")


def read(path):
    data = json.loads(path.read_text())
    a, b = [data["runs"][mode] for mode in ("on", "off")]
    probe.require(
        data["order"] == ["on", "off"]
        and a["mode"] == "on"
        and b["mode"] == "off"
        and a["image"] == b["image"]
        and a["version"] == b["version"]
        and data["weight_sha256"] == WEIGHT,
        "Mismatched build or weights",
    )
    print(
        f"CPU v{a['version']}   launch order {' then '.join(data['order'])}   {data['block_size']} positions/block"
    )
    print("APC   case           hits  fresh   TTFT ms    first text    finish")
    for run in (a, b):
        rows = run["rows"]
        probe.require(
            [r["label"] for r in rows]
            == [f"{i:02d}-{c}" for i in range(1, 6) for c in probe.CASES],
            "Missing request or sequence change",
        )
        for r in rows:
            d = r["deltas"]
            probe.require(
                not r["warnings"]
                and d["prompt_n"] == d["prefill_n"] == d["ttft_n"] == 1
                and d["hits"] == d["cached"] == r["usage_cached"] == r["prefix_hits"]
                and r["computed"] == d["prefill"]
                and r["computed"] + r["prefix_hits"]
                == r["usage"]["prompt_tokens"]
                == r["tokens"]
                and r["usage"]["completion_tokens"] == 16
                and r["usage"]["prompt_tokens_details"]["cached_tokens"]
                == r["prefix_hits"]
                and len(r["idle_fraction"]) == 2
                and all(0 <= v <= 1 for v in r["idle_fraction"]),
                "Counter disagreement for " + r["label"],
            )
        for case in probe.CASES:
            group = [r for r in rows if r["label"][3:] == case]
            counts = {(r["prefix_hits"], r["computed"]) for r in group}
            probe.require(
                len(counts) == 1, "Counts vary across trials, inspect " + str(path)
            )
            hits, fresh = counts.pop()
            ttft, first, end = [
                median(r[key] for r in group)
                for key in ("server_ttft_ms", "client_first_text_ms", "client_total_ms")
            ]
            print(
                f"{run['mode']:5} {case:13} {hits:5} {fresh:6} {ttft:9.2f} {first:13.2f} {end:9.2f}"
            )
    print("Five trials per row. Median times in ms. 16 outputs per request.")
    first, second = a["rows"][:2]
    print(
        f"After cold, KV usage {first['idle_fraction'][1]:.1%}. Before warm, {second['idle_fraction'][0]:.1%}."
    )
    for r in (first, second):
        print(r["label"], "(" + r["finish_reason"] + ")")
        print(indent(fill(r["text"].strip(), width=58), "  "))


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
