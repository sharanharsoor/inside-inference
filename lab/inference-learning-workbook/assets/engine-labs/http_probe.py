"""Bounded client-side streaming measurements. No calls occur on import.

This is a teaching client, not an open-loop load generator. It measures the
arrival of the first nonempty text chunk, not a server-internal token timestamp.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import statistics
import time
import urllib.error
import urllib.request


def parse_events(lines):
    """Yield JSON data events. The lab servers emit one JSON object per data line."""
    for raw in lines:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        if payload:
            yield json.loads(payload)


def one_request(index, args, prompt):
    body = {"model": args.model, "temperature": 0, "max_tokens": args.max_tokens,
            "stream": True, "stream_options": {"include_usage": True}}
    if args.mode == "chat":
        body["messages"] = [{"role": "user", "content": prompt}]
        endpoint = "/v1/chat/completions"
    else:
        body["prompt"] = prompt
        endpoint = "/v1/completions"
    if args.schema:
        schema = json.loads(Path(args.schema).read_text())
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "lab_answer", "schema": schema}}
    request = urllib.request.Request(args.base_url.rstrip("/") + endpoint,
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    row = {"index": index, "model": args.model, "mode": args.mode,
           "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
           "max_tokens": args.max_tokens, "concurrency": args.concurrency,
           "label": args.label, "ttfc_s": None, "text_chunks": 0,
           "output": "", "usage": None, "finish_reason": None,
           "http_status": None, "error": None}
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            row["http_status"] = response.status
            row["content_type"] = response.headers.get("Content-Type")
            for event in parse_events(response):
                if event.get("error"):
                    raise RuntimeError(json.dumps(event["error"]))
                if event.get("usage") is not None:
                    row["usage"] = event["usage"]
                choices = event.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                fragment = ((choice.get("delta") or {}).get("content")
                            if args.mode == "chat" else choice.get("text"))
                if fragment:
                    if row["ttfc_s"] is None:
                        row["ttfc_s"] = time.perf_counter() - start
                    row["text_chunks"] += 1
                    row["output"] += fragment
                if choice.get("finish_reason") is not None:
                    row["finish_reason"] = choice["finish_reason"]
        if row["finish_reason"] is None:
            row["error"] = "stream ended without a finish_reason"
    except urllib.error.HTTPError as exc:
        row["http_status"] = exc.code
        row["error"] = exc.read(4096).decode("utf-8", errors="replace")
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["e2e_s"] = time.perf_counter() - start
    return row


def percentile(values, p):
    if not values:
        return None
    # Nearest-rank order statistic, deliberately explicit for tiny lab samples.
    import math
    return sorted(values)[max(0, math.ceil(p * len(values)) - 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    parser.add_argument("--model", default="lab-engine")
    parser.add_argument("--mode", choices=["chat", "completion"], default="chat")
    parser.add_argument("--prompt", default="Explain a queue in two sentences.")
    parser.add_argument("--prompt-file")
    parser.add_argument("--schema")
    parser.add_argument("--requests", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--label", default="unlabelled")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not 1 <= args.requests <= 32 or not 1 <= args.concurrency <= 4:
        parser.error("lab bounds: requests 1..32, concurrency 1..4")
    if not 1 <= args.max_tokens <= 256 or not 0 < args.timeout <= 180:
        parser.error("lab bounds: max-tokens 1..256, timeout (0,180]")
    if args.schema and args.mode != "chat":
        parser.error("this teaching client uses schemas only in chat mode")
    prompt = Path(args.prompt_file).read_text() if args.prompt_file else args.prompt
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = []
    # Refuse accidental overwriting of evidence from an earlier run.
    with out.open("x") as stream:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [pool.submit(one_request, i, args, prompt) for i in range(args.requests)]
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                rows.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
    elapsed = time.perf_counter() - start
    good = [row for row in rows if row["error"] is None and row["http_status"] == 200]
    ttfc = [row["ttfc_s"] for row in good if row["ttfc_s"] is not None]
    e2e = [row["e2e_s"] for row in good]
    print(json.dumps({"requests": len(rows), "successful": len(good),
        "errors": len(rows) - len(good), "wall_s": elapsed,
        "successful_requests_per_s": len(good) / elapsed,
        "ttfc_median_s": statistics.median(ttfc) if ttfc else None,
        "ttfc_p95_s_nearest_rank": percentile(ttfc, .95),
        "e2e_median_s": statistics.median(e2e) if e2e else None,
        "e2e_p95_s_nearest_rank": percentile(e2e, .95)}, indent=2))
    if len(good) != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
