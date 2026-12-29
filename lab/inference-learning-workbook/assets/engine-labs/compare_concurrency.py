"""Compare bounded client concurrency on the same local vLLM server."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys


PROBE = Path(__file__).with_name("http_probe.py")
PROMPT = "List the integers from one to twenty, with a short explanation."


def run_case(folder, clients, count, cap, warmup=False):
    label = ("warmup" if warmup else "measured") + f"-c{clients}"
    raw = folder / f"{label}.jsonl"
    result = subprocess.run([
        sys.executable, str(PROBE), "--model", "lab-engine",
        "--base-url", "http://127.0.0.1:8010", "--requests", str(count),
        "--concurrency", str(clients), "--max-tokens", str(cap),
        "--prompt", PROMPT, "--label", label, "--output", str(raw),
    ], text=True, stdout=subprocess.PIPE)
    if not result.stdout.strip():
        raise SystemExit(f"{label} did not return a summary. See the error above.")
    stats = json.loads(result.stdout)
    stats.update(label=label, concurrency=clients, max_tokens=cap)
    (folder / f"{label}.json").write_text(json.dumps(stats, indent=2) + "\n")
    if result.returncode or stats["successful"] != count or stats["errors"]:
        raise SystemExit(f"{label} failed. Check the server and the error fields in {raw}")
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    if len(rows) != count or any(r["ttfc_s"] is None for r in rows):
        raise SystemExit(f"Missing responses or first-text timings in {raw}")
    tokens = [(r.get("usage") or {}).get("completion_tokens") for r in rows]
    total = sum(tokens) if all(isinstance(n, int) for n in tokens) else None
    return dict(stats, output_tokens=total, tokens_per_response=tokens,
                output_tokens_per_s=total / stats["wall_s"] if total is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--concurrency", nargs="+", type=int, choices=(1, 2, 4),
                        default=[1, 2, 4])
    parser.add_argument("--requests", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()
    if len(set(args.concurrency)) != len(args.concurrency):
        parser.error("Choose each concurrency level once.")
    if not max(args.concurrency) <= args.requests <= 32 or not 1 <= args.max_tokens <= 256:
        parser.error("Use at least one request per client, up to 32, and 1 to 256 tokens.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = args.lab / "evidence" / f"phase47b-{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    print("Evidence:", folder, flush=True)
    print("Prompt:", PROMPT)
    print("Users   OK   Wall s    Req/s   Output tokens   Tokens/s   First ms   Full ms")
    measured = []
    for clients in args.concurrency:
        run_case(folder, clients, clients, args.max_tokens, warmup=True)
        row = run_case(folder, clients, args.requests, args.max_tokens)
        measured.append(row)
        rate = row["output_tokens_per_s"]
        display = f"{rate:.1f}" if rate is not None else "n/a"
        total = row["output_tokens"] if rate is not None else "n/a"
        print(f"{clients:5} {row['successful']:4} {row['wall_s']:8.3f} "
              f"{row['successful_requests_per_s']:8.2f} {total:15} {display:>10} "
              f"{row['ttfc_median_s'] * 1000:10.1f} {row['e2e_median_s'] * 1000:9.1f}",
              flush=True)
    summary = folder / "comparison.json"
    summary.write_text(json.dumps({"prompt": PROMPT, "measured": measured}, indent=2) + "\n")
    print("First and Full are client medians. Warm-ups excluded.")
    print("Saved:", summary)


if __name__ == "__main__":
    main()
