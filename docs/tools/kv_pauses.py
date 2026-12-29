"""Compare complete context and decode counts under two memory budgets."""

import argparse
import json
import os
from datetime import datetime, timezone
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from slot_probe import WEIGHT, batching, check_weights, server

# slot_probe puts the archived lab programs on the import path.
# isort: split
import active_pressure as pressure
import prefix_compare as probe


def temporary_connection(host, port, *, timeout):
    """Keep the original client's 150 s timeout and redirect its fixed lab port."""
    if (host, port) != ("127.0.0.1", 18010):
        raise ValueError("Unexpected pressure test address")
    return HTTPConnection(host, int(os.environ["BATCH_PORT"]), timeout=timeout)


def run(model, folder):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    model = model.resolve()
    check_weights(model)
    folder.mkdir(parents=True, exist_ok=False)
    data = {
        "weight_sha256": WEIGHT,
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
        "runs": [],
    }
    for mib in (32, 48):
        log = folder / f"pool{mib}.log"
        pairs = []
        with (
            server(model, 2, log, reuse=True, pool_bytes=mib * 2**20) as image,
            patch.object(pressure, "HTTPConnection", temporary_connection),
        ):
            probe.PORT = int(os.environ["BATCH_PORT"])
            version = json.loads(probe.fetch("/version"))["version"]
            metrics, config = pressure.read()
            probe.require(
                metrics["prompt_tokens_total"] == 0
                and config["enable_prefix_caching"] == "True"
                and int(config["kv_cache_memory_bytes"]) == mib * 2**20,
                "Incorrect CPU server",
            )
            for i, cap in enumerate([16, 128, 128, 128, 16]):
                pair = pressure.runpair([60 + i * 2, 61 + i * 2], cap)
                probe.save(folder / f"pool{mib}-pair{i}.json", pair)
                pairs.append(
                    {
                        "limit": cap,
                        "delta": pair["delta"],
                        "finished": [
                            {"finish": r["finish"], "usage": r["usage"]}
                            for r in pair["requests"]
                        ],
                    }
                )
        rows = batching.read_steps(log, 0)
        fields = ["step", "prefills", "prompt_positions", "decodes", "decode_positions"]
        data["runs"].append(
            {
                "version": version,
                "image": image,
                "config": config,
                "pairs": pairs,
                "columns": fields,
                "iterations": [[r[k] for k in fields] for r in rows],
            }
        )
    probe.save(folder / "pauses.json", data)
    read(folder / "pauses.json")


def read(path):
    data = json.loads(path.read_text())
    require = probe.require
    runs = data["runs"]
    require(
        len(runs) == 2
        and runs[0]["image"] == runs[1]["image"]
        and data["weight_sha256"] == WEIGHT,
        "Mismatched setup",
    )
    print("Pool   stops   output   context   decode   scheduled")
    for run in runs:
        pairs = run["pairs"]
        require(
            [p["limit"] for p in pairs] == [16, 128, 128, 128, 16],
            "Incomplete trial series",
        )
        for p in pairs:
            require(
                len(p["finished"]) == 2
                and p["delta"]["generation_tokens_total"] == 2 * p["limit"]
                and all(
                    r["finish"] == "length"
                    and r["usage"]["prompt_tokens"] == 1280
                    and r["usage"]["completion_tokens"] == p["limit"]
                    for r in p["finished"]
                ),
                "Incomplete pair",
            )
        require(
            run["columns"]
            == ["step", "prefills", "prompt_positions", "decodes", "decode_positions"],
            "Unexpected iteration fields",
        )
        rows = run["iterations"]
        require(
            [r[0] for r in rows] == list(range(len(rows))) and len(rows) > 0,
            "Missing log rows",
        )
        mib = int(run["config"]["kv_cache_memory_bytes"]) // 2**20
        stops = sum(p["delta"]["num_preemptions_total"] for p in pairs)
        tokens = sum(p["delta"]["generation_tokens_total"] for p in pairs)
        context = sum(r[2] for r in rows)
        decode = sum(r[4] for r in rows)
        print(
            f"{mib} MiB {stops:5g} {tokens:8g} {context:9,} {decode:8,} {context + decode:11,}"
        )
    print("Stops count preemptions. All ten replies per pool finished.")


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
