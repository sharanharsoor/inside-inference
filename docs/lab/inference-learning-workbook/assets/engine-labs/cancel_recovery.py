"""Run a local control stream, close an identical stream early, then test recovery."""
from __future__ import annotations

import argparse
from contextlib import closing
from http.client import HTTPException
import json
import math
from pathlib import Path
import re
from time import monotonic, sleep

from continuous_batching import MODEL, check_server, local_connection, read_steps
from http_probe import parse_events


LIMIT = 1024
CUT = 32
ENDPOINT = "/v1/chat/completions"
HEADERS = {"Content-Type": "application/json", "Connection": "close"}
METRICS = {
    "vllm:num_requests_running": "running",
    "vllm:num_requests_waiting": "waiting",
    "vllm:kv_cache_usage_perc": "kv_fraction",
    "vllm:generation_tokens_total": "generated",
    "vllm:request_success_total": "finished",
}


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2)
        f.write("\n")


def parse_metrics(text):
    values = {}
    for line in text.splitlines():
        name = line.split("{", 1)[0]
        if name not in METRICS or "}" not in line:
            continue
        labels, rest = line.rsplit("}", 1)
        tags = dict(re.findall(r'(\w+)="([^"]*)"', labels))
        if tags.get("model_name", MODEL) != MODEL or tags.get("engine", "0") != "0":
            continue
        key = METRICS[name]
        if key == "finished":
            key += "_" + tags.get("finished_reason", "unknown")
        number = float(rest.split()[0])
        if math.isfinite(number):
            values[key] = number
    return values


def snapshot(label):
    # Use a separate connection while the model is streaming.
    try:
        with closing(local_connection()) as conn:
            conn.timeout = 1.0
            conn.request("GET", "/metrics")
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"metrics HTTP {response.status}")
            data = parse_metrics(response.read().decode())
    except (OSError, HTTPException, ValueError, RuntimeError, IndexError) as exc:
        data = {"unavailable": str(exc)}
    print(f"{label:22} running={data.get('running','?')}  waiting={data.get('waiting','?')}"
          f"  KV fraction={data.get('kv_fraction','?')}", flush=True)
    return data


def run_stream(interrupt):
    body = {"model": MODEL, "temperature": 0, "max_tokens": LIMIT, "ignore_eos": True,
            "messages": [{"role": "user", "content": "Count from one to a thousand in words."}],
            "stream": True, "stream_options": {"include_usage": True}}
    row = {"fragments": 0, "finish_reason": None, "completion_tokens": None}
    with closing(local_connection()) as conn:
        conn.request("POST", ENDPOINT, json.dumps(body), HEADERS)
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Stream HTTP {response.status}: {response.read(300)!r}")
            for event in parse_events(response):
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                row["id"] = event.get("id", row.get("id"))
                if event.get("usage"):
                    row["completion_tokens"] = event["usage"].get("completion_tokens")
                for choice in event.get("choices") or []:
                    if choice.get("finish_reason"):
                        row["finish_reason"] = choice["finish_reason"]
                    if (choice.get("delta") or {}).get("content"):
                        row["fragments"] += 1
                        if row["fragments"] == CUT:
                            row["during"] = snapshot("during stream")
                if interrupt and row["fragments"] >= CUT and row["finish_reason"] is None:
                    # Leaving both context managers closes the response and its connection.
                    row["closed_early"] = True
                    return row
    row["closed_early"] = False
    return row


def trace(log, interrupt):
    offset = log.stat().st_size if log and log.is_file() else None
    result = run_stream(interrupt)
    start = monotonic()
    print(f"Client read {result['fragments']} text fragments. "
          f"Closed early: {result['closed_early']}.", flush=True)
    result.update(log_offset=offset, samples=[])
    for delay in ([0.25, 1.25, 4.0] if interrupt else [0.4]):
        sleep(max(0, delay - (monotonic() - start)))
        status = snapshot(f"after {monotonic()-start:.2f} s")
        sample = {"metrics": status, "elapsed_s": round(monotonic() - start, 4)}
        if offset is not None:
            steps = read_steps(log, offset)
            sample.update(iterations=len(steps), prefills=sum(x["prefills"] for x in steps),
                          decode_positions=sum(x["decode_positions"] for x in steps))
            if steps:
                sample.update(first=steps[0]["step"], last=steps[-1]["step"],
                              contiguous=all(b["step"] == a["step"] + 1
                                             for a, b in zip(steps, steps[1:])))
                print(f"  Engine iterations since submission: {len(steps)}", flush=True)
        result["samples"].append(sample)
    return result


def interpret(control, cut):
    if not cut["closed_early"]:
        return "No early disconnect captured."
    if not control["samples"] or len(cut["samples"]) < 2:
        return "Inconclusive. Too few samples to check for continuing generation."
    normal = control["samples"][-1]
    earlier, final = cut["samples"][-2:]
    for sample in (normal, earlier, final):
        if not sample.get("contiguous") or sample.get("prefills") != 1:
            return "Inconclusive. Check the live iteration log and isolate the server."
    if (control["completion_tokens"] != LIMIT or control["finish_reason"] != "length"
            or normal["decode_positions"] != LIMIT - 1):
        return "Inconclusive. The control did not establish the expected workload."
    if normal["last"] + 1 != final["first"]:
        return "Inconclusive. Other work or a gap appeared between the two traces."
    if earlier["last"] != final["last"]:
        return "Inconclusive. Engine work was still advancing between the last samples."
    if final["decode_positions"] >= normal["decode_positions"]:
        return "The recorded work reached the control length. Early stopping was not observed."
    if final["decode_positions"] < 1:
        return "Inconclusive. No decode positions were recorded for the second stream."
    return (f"Engine iterations reached {final['iterations']} versus {normal['iterations']} "
            "for the control. The last two samples were stable. This supports early stopping.")


def idle_state(before, after):
    if any(row.get(k) is None for row in (before, after)
           for k in ("running", "waiting", "kv_fraction")):
        return "Gauges incomplete. Idle state and KV return are unverified."
    if any(row[k] != 0 for row in (before, after) for k in ("running", "waiting")):
        return "The two snapshots do not both show an idle engine. Check for concurrent activity."
    if not math.isclose(before["kv_fraction"], after["kv_fraction"], abs_tol=1e-9):
        return "Idle counts returned, but the KV fraction differs from baseline."
    return "Running and waiting are zero. KV usage matches the initial snapshot."


def recover():
    check_server()
    body = {"model": MODEL, "messages": [{"role": "user", "content": "What is 2 + 2?"}],
            "temperature": 0, "max_tokens": 32, "stream": False}
    with closing(local_connection()) as conn:
        conn.request("POST", ENDPOINT, json.dumps(body), HEADERS)
        response = conn.getresponse()
        raw = response.read()
        if response.status != 200:
            raise RuntimeError(f"Recovery HTTP {response.status}: {raw[:300]!r}")
        data = json.loads(raw)
    choice = data["choices"][0]
    text = (choice.get("message", {}).get("content") or "").strip()
    if not text or choice.get("finish_reason") not in ("stop", "length"):
        raise RuntimeError("Recovery did not produce a completed text response.")
    print(f"Recovery HTTP 200. Text: {text!r}  Finish: {choice['finish_reason']}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    folder = args.out / "cancellation"
    folder.mkdir(parents=True, exist_ok=False)
    print("Evidence:", folder, flush=True)
    check_server()
    if not args.log or not args.log.is_file():
        print("No iteration log available. The engine trace will be inconclusive.")
    report = {"model": MODEL, "limit": LIMIT, "cut_after_fragments": CUT,
              "log": str(args.log) if args.log else None, "before": snapshot("baseline")}
    save(folder / "baseline.json", report)
    print("1. Read the entire control stream.", flush=True)
    control = trace(args.log, False)
    save(folder / "control.json", control)
    print("2. Close the matching stream early.", flush=True)
    cut = trace(args.log, True)
    save(folder / "disconnect.json", cut)
    report["trace_result"] = interpret(control, cut)
    print(report["trace_result"])
    print("3. Check health, model availability and fresh generation.", flush=True)
    save(folder / "recovery.json", recover())
    sleep(0.4)
    report["after_recovery"] = snapshot("after recovery")
    report["idle_result"] = idle_state(report["before"], report["after_recovery"])
    print(report["idle_result"])
    save(folder / "summary.json", report)
    print("Saved:", folder / "summary.json")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, HTTPException, ValueError, KeyError, IndexError) as exc:
        raise SystemExit(f"Phase 4.9 probe stopped. {exc}") from exc
