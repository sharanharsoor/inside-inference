"""Change a previous lookup while holding the incoming SGLang allocation fixed.

The live part uses a fresh loopback server with a readout of the sizes
returned by the full-attention component. Replay uses simulated slot IDs.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "lab/inference-learning-workbook/assets/phase-06"
LENGTHS = (0, 48, 63, 64, 65, 66, 80, 96)
CASES = (*LENGTHS, "fork")
CAPACITY = 256
WEIGHT = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def launch(cmd, **kwargs):
    """Reuse the archived server lifecycle with a tracing entry point."""
    require(cmd[1:3] == ["-m", "sglang.launch_server"], "Unknown launch command")
    launcher = Path(__file__).with_name("sglang_watch.py")
    return subprocess.Popen([cmd[0], str(launcher), *cmd[3:]], **kwargs)


def branches(tok):
    def first64(text):
        return tok.encode(text * 16, add_special_tokens=False).ids[:64]

    common = first64(" After an update the queue stopped draining. Logs show retries.")
    return {
        "left": common
        + first64(" Inspect the network and check for slow connections."),
        "right": common + first64(" Examine the worker and check its retry policy."),
    }


def itinerary(n):
    if n == "fork":
        return ["left", "right", "left", "C", "right"]
    return ["A", "B"] + (["short"] if n else []) + ["A", "C", "B"]


def trial(port, alias, ids, capacity, folder):
    from radix_pressure import counters, request, write

    models = json.loads(request(port, "/v1/models"))["data"]
    require([m["id"] for m in models] == [alias], "Unexpected service")
    info = json.loads(request(port, "/server_info"))
    fields = (
        "version",
        "device",
        "dtype",
        "page_size",
        "max_total_tokens",
        "max_running_requests",
        "disable_radix_cache",
        "attention_backend",
        "radix_eviction_policy",
        "chunked_prefill_size",
    )
    require(
        info["max_total_tokens"] == capacity
        and info["page_size"] == 1
        and not info["disable_radix_cache"]
        and info["radix_eviction_policy"] == "lru",
        "Unexpected server settings",
    )
    write(folder, "config", {k: info[k] for k in fields})
    with (folder / "calls.jsonl").open("x") as out:
        for n in CASES:
            # This process just launched and identified its own isolated server.
            require(
                request(port, "/flush_cache?timeout=5", {}).startswith(
                    "Cache flushed."
                ),
                "Reset failed",
            )
            plan = ids if n == "fork" else dict(ids, short=ids["B"][:n])
            for key in itinerary(n):
                payload = {
                    "model": alias,
                    "prompt": plan[key],
                    "temperature": 0,
                    "ignore_eos": True,
                    "max_tokens": 1,
                    "stream": False,
                }
                before = counters(port)
                answer = json.loads(request(port, "/v1/completions", payload))
                delta = {k: v - before.get(k, 0) for k, v in counters(port).items()}
                u = answer["usage"]
                row = {
                    "length": n,
                    "key": key,
                    "prompt": u["prompt_tokens"],
                    "generated": u["completion_tokens"],
                    "cached": u["prompt_tokens_details"]["cached_tokens"],
                    "delta": delta,
                }
                print(json.dumps(row), file=out, flush=True)


def reconstruct(ids, n, need):
    """Repeat just the prefix operations, using invented slot numbers."""
    from radix_walk import EvictParams, RadixCache, Recorder, insert, lookup

    rec = Recorder()
    tree = RadixCache.create_simulated(mock_allocator=rec)
    slots = {"A": list(range(1, 97)), "B": list(range(97, 193))}
    for key in ("A", "B"):
        insert(tree, ids[key], slots[key])
    for key, length in (("B", n), ("A", 96)):
        if length:
            # The next-token score requires one fresh position. On completion,
            # this prefix already exists, so keep its original slot numbers.
            found = lookup(tree, ids[key][: length - 1])
            require(found.device_prefix_len == length - 1, "Incomplete tree prefix")
            insert(tree, ids[key][:length], slots[key][:length])
    require(tree.total_size() == 192, "Unexpected occupied slots")
    removed = tree.evict(EvictParams(num_tokens=need))
    require(
        all(x in slots["B"] for group in rec.freed for x in group),
        "Expected B to be older",
    )
    return {
        "freed_segments": [len(group) for group in rec.freed],
        "evicted": removed.num_tokens_evicted,
        "remaining_b": lookup(tree, ids["B"][:-1]).device_prefix_len,
    }


def combine(folder, ids, watching):
    path = folder / str(CAPACITY)
    calls = [
        json.loads(line) for line in (path / "calls.jsonl").read_text().splitlines()
    ]
    text = (path / "server.log").read_text()
    startup = [
        s
        for s in (
            "Tree Core: UnifiedTreeCore",
            "impl=UnifiedRadixCache",
            "hicache_attached=False",
            "'schedule_policy': 'fcfs'",
        )
        if s in text
    ]
    require(len(startup) == 4, "Check the live implementation")
    log = text.split("Cache flushed successfully!")[1:]
    require(len(log) == len(CASES), "Check the number of isolated runs")
    results = []
    for n, chunk in zip(CASES, log):
        rows = [r for r in calls if r["length"] == n]
        pick = re.findall(
            r"Schedule prefill: #picked=1, #left-in-queue=0, #running=0, "
            r"#preempted=0, kv-free-tokens=(\d+), kv-evictable-tokens=(\d+)",
            chunk,
        )
        work = re.findall(
            r"Prefill batch, #new-seq: 1, #new-token: (\d+), #cached-token: (\d+)",
            chunk,
        )
        require(
            len(rows) == len(pick) == len(work) == len(itinerary(n)),
            "Unexpected traffic",
        )
        for row, (free, eligible), (fresh, hit) in zip(rows, pick, work):
            row.update(
                free=int(free), eligible=int(eligible), fresh=int(fresh), hit=int(hit)
            )
        # The log records each removal after admission and before the next
        # admission. Match events inside that window, including the final probe.
        spans = chunk.split("Schedule prefill:")[1:]
        for row, span in zip(rows, spans):
            if not watching:
                require("CHAPTER6" not in span, "Traced control")
                continue
            row["leaves"] = [
                int(x)
                for x in re.findall(r"CHAPTER6 device_slots=(\d+) host_slots=0", span)
            ]
            require(
                sum(row["leaves"]) == row["delta"].get("evicted_tokens_total", 0),
                "Leaf accounting error",
            )
        c = rows[-2]
        item = {"length": n, "calls": rows}
        if n != "fork":
            item["replay"] = reconstruct(ids, n, c["fresh"] - c["free"])
        results.append(item)
    return {"startup": startup, "trials": results[:-1], "fork": results[-1]}


def run(model, folder, port):
    require(1024 < port < 65536, "Choose a free unprivileged port")
    require(
        sha256((model / "model.safetensors").read_bytes()).hexdigest() == WEIGHT,
        "Use the pinned Qwen2.5-0.5B-Instruct snapshot",
    )
    folder.mkdir(exist_ok=False, parents=True)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        SGLANG_USE_CPU_ENGINE="1",
        SGLANG_USE_MLX="0",
        OMP_NUM_THREADS="2",
        TORCH_COMPILE_DISABLE="1",
        TORCHDYNAMO_DISABLE="1",
        PYTHONUNBUFFERED="1",
    )
    sys.path.insert(0, str(SCRIPTS))
    from radix_pressure import prompts, run_server, write
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    ids = {**prompts(tokenizer), **branches(tokenizer)}
    started = datetime.now(timezone.utc).isoformat()
    control = folder / "control"
    control.mkdir()
    run_server(control, model.resolve(), port, CAPACITY, ids, probe=trial)
    baseline = combine(control, ids, watching=False)
    baseline["server"] = json.loads(
        (control / str(CAPACITY) / "config.json").read_text()
    )
    with patch(
        "radix_pressure.subprocess",
        SimpleNamespace(Popen=launch, TimeoutExpired=subprocess.TimeoutExpired),
    ):
        run_server(folder, model.resolve(), port, CAPACITY, ids, probe=trial)
    report = dict(
        started_utc=started,
        weights=WEIGHT,
        prompts=ids,
        server=json.loads((folder / str(CAPACITY) / "config.json").read_text()),
        control=baseline,
        **combine(folder, ids, watching=True),
    )
    write(folder, "cuts", report)
    return report


def compare(report):
    # Strip only the component observation and compare everything common to
    # both captures, including prompt counts, prefill and allocator counters.
    watched = {k: report[k] for k in ("server", "startup", "trials", "fork")}
    clean = json.loads(json.dumps(watched))
    for case in [*clean["trials"], clean["fork"]]:
        for row in case["calls"]:
            actual = row.pop("leaves")
            require(
                sum(actual) == row["delta"].get("evicted_tokens_total", 0),
                "Counter differs from individual component releases",
            )
    require(clean == report["control"], "The two servers did different work")


def show(report):
    cfg = report["server"]
    require(
        cfg["version"] == "1.0.1"
        and cfg["device"] == "cpu"
        and cfg["dtype"] == "bfloat16"
        and cfg["attention_backend"] == "torch_native"
        and cfg["max_total_tokens"] == CAPACITY
        and cfg["page_size"] == 1
        and cfg["max_running_requests"] == 1
        and cfg["radix_eviction_policy"] == "lru"
        and not cfg["disable_radix_cache"]
        and report["weights"] == WEIGHT,
        "Unexpected environment",
    )
    ids = [report["prompts"][k] for k in "ABC"]
    require(
        len({row[0] for row in ids}) == 3
        and len({tuple(row[1:]) for row in ids}) == 1
        and all(len(row) == 96 for row in ids),
        "Check prompt boundaries",
    )
    require([t["length"] for t in report["trials"]] == list(LENGTHS), "Missing trial")
    print("Earlier B   C needs   C short   C evicts   B hits next   Live leaves")
    for t in report["trials"]:
        n, rows, replay = t["length"], t["calls"], t["replay"]
        require([r["key"] for r in rows] == itinerary(n), "Out of order")
        for r in rows:
            size = n if r["key"] == "short" else 96
            require(
                r["length"] == n
                and r["prompt"] == size == r["fresh"] + r["cached"]
                and r["hit"] == r["cached"] == CAPACITY - r["free"] - r["eligible"]
                and r["generated"] == r["delta"]["num_requests_total"] == 1,
                "Scheduler, prefill and usage disagree",
            )
        c, back = rows[-2:]
        require(
            c["fresh"] == 96
            and c["free"] == 64
            and rows[-3]["cached"] == 95
            and (not n or rows[2]["cached"] == n - 1),
            "Check the fixed shortfall",
        )
        require(
            all(r["delta"].get("evicted_tokens_total", 0) == 0 for r in rows[:-2]),
            "Unexpected early eviction",
        )
        evicted = int(c["delta"]["evicted_tokens_total"])
        leaves = c["leaves"]
        require(
            leaves == replay["freed_segments"]
            and evicted == replay["evicted"] == sum(leaves)
            and c["delta"]["eviction_duration_seconds_count"] == 1
            and back["cached"] == replay["remaining_b"] == 96 - evicted,
            "Server and independent replay differ",
        )
        pieces = " + ".join(map(str, leaves))
        print(
            f"{n or 'skip':>9} {c['fresh']:9} {c['fresh'] - c['free']:9} "
            f"{evicted:10} {back['cached']:13}   {pieces}"
        )


def fork(report):
    p = report["prompts"]
    a, b = p["left"], p["right"]
    require(
        len(a) == len(b) == 128
        and a[:64] == b[:64]
        and a[64] != b[64]
        and a[0] != p["C"][0],
        "Check branch point",
    )
    rows = report["fork"]["calls"]
    require([r["key"] for r in rows] == itinerary("fork"), "Out of order")
    print("Common report 64 positions, private endings 64 each")
    print("request   free   reused   fresh   slots released   live leaves")
    for r in rows:
        require(
            len(p[r["key"]]) == r["prompt"] == r["cached"] + r["fresh"]
            and r["cached"] == r["hit"] == CAPACITY - r["free"] - r["eligible"]
            and sum(r["leaves"]) == r["delta"].get("evicted_tokens_total", 0)
            and r["generated"] == r["delta"]["num_requests_total"] == 1,
            "Check the fork trace",
        )
        parts = " + ".join(map(str, r["leaves"])) or "none"
        print(
            f"{r['key']:7} {r['free']:6} {r['hit']:8} {r['fresh']:7} {sum(r['leaves']):16}   {parts}"
        )
    require(
        rows[-2]["leaves"] == [64] and rows[-1]["cached"] == 64, "Check the survivor"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for view in ("read", "fork"):
        sub.add_parser(view).add_argument("file", type=Path)
    live = sub.add_parser("run")
    live.add_argument("--model", type=Path, required=True)
    live.add_argument("--out", type=Path, required=True)
    live.add_argument("--port", type=int, default=18264)
    args = parser.parse_args()
    data = (
        run(args.model, args.out, args.port)
        if args.mode == "run"
        else json.loads(args.file.read_text())
    )
    compare(data)
    if args.mode != "fork":
        show(data)
    if args.mode != "read":
        fork(data)
