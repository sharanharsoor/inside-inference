"""Stagger two local requests and summarize the engine steps seen during the run."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from http.client import HTTPConnection
from itertools import groupby
import json
import os
from pathlib import Path
import re
from time import perf_counter, sleep

from http_probe import parse_events


MODEL = "lab-engine"
STEP = re.compile(
    r"Iteration\((\d+)\):\s*(\d+) context requests,\s*(\d+) context tokens,"
    r"\s*(\d+) generation requests,\s*(\d+) generation tokens"
)


def local_connection():
    return HTTPConnection("127.0.0.1", int(os.environ.get("BATCH_PORT", "8010")), timeout=90)


def check_server():
    for path in ("/health", "/v1/models"):
        with closing(local_connection()) as conn:
            conn.request("GET", path)
            response = conn.getresponse()
            data = response.read()
            if response.status != 200:
                raise RuntimeError(f"{path} returned HTTP {response.status}")
            if path == "/v1/models":
                names = [m["id"] for m in json.loads(data)["data"]]
                if MODEL not in names:
                    raise RuntimeError(f"Expected {MODEL}, found {names}")


def stream(name, prompt, limit, start, on_first=None, *, trace=False):
    # Ignore EOS to keep the lengths different even if the model answers early.
    body = json.dumps({
        "model": MODEL, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": limit, "ignore_eos": True,
        "stream": True, "stream_options": {"include_usage": True},
    })
    row = {"name": name, "limit": limit, "completion_tokens": None}
    if trace:
        row["text_ms"] = []

    def mark(event):
        row[event] = round((perf_counter() - start) * 1000, 3)
        if not trace:
            print(f"{row[event]:9.3f} ms   {name}  {event}", flush=True)

    with closing(local_connection()) as conn:
        mark("sent")
        conn.request("POST", "/v1/chat/completions", body,
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{name} HTTP {response.status}: {response.read(512)!r}")
        for event in parse_events(response):
            if event.get("error"):
                raise RuntimeError(f"{name} stream error: {event['error']}")
            if event.get("usage"):
                row["completion_tokens"] = event["usage"].get("completion_tokens")
                if trace:
                    row["prompt_tokens"] = event["usage"].get("prompt_tokens")
            for choice in event.get("choices") or []:
                has_text = (choice.get("delta") or {}).get("content")
                if trace and has_text:
                    row["text_ms"].append(round((perf_counter() - start) * 1000, 3))
                if has_text and "first_text" not in row:
                    mark("first_text")
                    if on_first:
                        on_first()
                if choice.get("finish_reason"):
                    row["finish_reason"] = choice["finish_reason"]
    if "first_text" not in row or "finish_reason" not in row:
        raise RuntimeError(f"{name} did not return a complete text response")
    mark("finished")
    return row


def stagger():
    with ThreadPoolExecutor(max_workers=1) as pool:
        shorter = None
        start = perf_counter()

        def launch_b():
            nonlocal shorter
            shorter = pool.submit(stream, "B", "List the months of the year.", 24, start)

        a = stream("A", "Count from one to a thousand in words.", 256, start, launch_b)
        return [a, shorter.result()]


def read_steps(log, offset):
    if log.stat().st_size < offset:
        raise RuntimeError("The server log was truncated during the run. Repeat the test.")
    with log.open("rb") as handle:
        handle.seek(offset)
        lines = handle.read().decode("utf-8", errors="replace").splitlines()
    fields = ("step", "prefills", "prompt_positions", "decodes", "decode_positions")
    steps = []
    for line in lines:
        match = STEP.search(re.sub(r"\x1b\[[0-9;]*m", "", line))
        if match and "(dummy)" not in line:
            steps.append(dict(zip(fields, map(int, match.groups()))))
    return steps


def show(steps):
    if not steps:
        print("Inconclusive. No new iteration rows. Check the log path and "
              "--enable-logging-iteration-details in Terminal 1.")
        return
    print("\nEngine steps    Prefill requests    Decode requests")
    for (pre, dec), group in groupby(steps, lambda x: (x["prefills"], x["decodes"])):
        runs = list(group)
        span = str(runs[0]["step"])
        if len(runs) > 1:
            span += f"..{runs[-1]['step']}"
        print(f"{span:16}{pre:16}{dec:19}")
    if any(r["prefills"] + r["decodes"] > 2 for r in steps):
        print("More than two requests appeared. Repeat on an idle server for attribution.")
    mixed = next((r for r in steps if r["prefills"] and r["decodes"]), None)
    if mixed:
        print("First mixed step:", json.dumps(mixed))
    elif any(r["decodes"] >= 2 for r in steps):
        print("Shared decode observed. No mixed prefill/decode step captured.")
    else:
        print("No shared step confirmed. Client overlap alone is inconclusive.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True)
    evidence = parser.parse_args().lab / "evidence"
    log = evidence / "phase47-server.log"
    if not log.is_file():
        raise SystemExit(f"Start the Phase 4.7 server with its log at {log}")
    check_server()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    offset = log.stat().st_size
    requests = stagger()
    sleep(0.5)  # Let tee finish copying the final engine records.
    steps = read_steps(log, offset)
    target = evidence / f"phase47-batching-{stamp}.json"
    with target.open("x") as out:
        json.dump({"started_utc": stamp, "model": MODEL, "client_ms": requests,
                   "log_offset_bytes": offset, "engine_steps": steps}, out, indent=2)
        out.write("\n")
    show(steps)
    print("Saved:", target)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Probe failed. Check Terminal 1 and port 8010. {error}") from error
