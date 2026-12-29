"""Phase 5.3 and 5.4. Matched sequential requests to the local Qwen server."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
from http.client import HTTPException
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median
from time import monotonic, sleep

import os
from http.client import HTTPConnection
from continuous_batching import MODEL

PORT = int(os.environ.get("PHASE54_PORT", "8010"))

def local_connection():
    return HTTPConnection("127.0.0.1", PORT, timeout=90)

TRIALS = 5
PREFIX = 1024
LIMIT = 16
CASES = ("cold", "warm", "early-change", "unrelated")
METRICS = {
    "queries": "prefix_cache_queries_total",
    "hits": "prefix_cache_hits_total",
    "cached": "prompt_tokens_cached_total",
    "prefill": "request_prefill_kv_computed_tokens_sum",
    "prefill_n": "request_prefill_kv_computed_tokens_count",
    "prompt": "request_prompt_tokens_sum",
    "prompt_n": "request_prompt_tokens_count",
    "ttft_s": "time_to_first_token_seconds_sum",
    "ttft_n": "time_to_first_token_seconds_count",
    "running": "num_requests_running",
    "waiting": "num_requests_waiting",
}
LOOKUP = {"vllm:" + name: key for key, name in METRICS.items()}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(path, data):
    with path.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")


def fetch(path, payload=None):
    with closing(local_connection()) as connection:
        connection.timeout = 20
        if payload is None:
            connection.request("GET", path)
        else:
            connection.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        response = connection.getresponse()
        require(response.status == 200, f"{path} returned HTTP {response.status}")
        return response.read().decode()


def tokenize(text):
    result = json.loads(fetch("/tokenize", dict(model=MODEL, prompt=text, add_special_tokens=False)))
    require(result["count"] == len(result["tokens"]), "Unexpected tokenizer response")
    return result["tokens"]


def prompts(encode):
    # Send explicit token IDs so text joins cannot move the common boundary.
    # A single leading ID changes between trials, including before the first block ends.
    tags = [encode(letter) for letter in "ABCDEFGHIJKLMNOZ"]
    require(all(len(t) == 1 for t in tags) and len({t[0] for t in tags}) == len(tags),
            "Need distinct single-token document labels for Qwen")
    end = encode("\nQuestion:")

    def body(sentence):
        ids = encode("".join(f"\nRecord {i}. {sentence}" for i in range(110)))
        length = PREFIX - 1 - len(end)
        require(0 < length <= len(ids), "Unexpected prefix length")
        return ids[:length] + end

    boxes = body("A red box contains three blue tokens.")
    birds = body("Two green birds fly above the valley.")
    q1 = encode(" Name the color of the boxes.\nAnswer:")
    q2 = encode(" What color are the tokens?\nAnswer:")
    q3 = encode(" Where are the birds flying?\nAnswer:")
    require(q1[0] != q2[0], "The two questions must diverge immediately after the prefix")
    plan = [("warmup", tags[-1] + birds + q3)]
    for i in range(TRIALS):
        prefix = tags[i] + boxes
        inputs = [prefix + q1, prefix + q2, tags[i+5] + boxes + q1, tags[i+10] + birds + q3]
        plan.extend((f"{i+1:02d}-{case}", ids) for case, ids in zip(CASES, inputs))
    require(all(len(ids) + LIMIT <= 2048 for _, ids in plan), "Prompt exceeds the context budget")
    return plan


def parse_metrics(text, mode):
    values, config = {}, {}
    for line in text.splitlines():
        name, sep, rest = line.partition("{")
        if not sep or (name not in LOOKUP and name != "vllm:cache_config_info"):
            continue
        labels, number = rest.rsplit("}", 1)
        tags = dict(re.findall(r'(\w+)="([^"]*)"', labels))
        if tags.get("engine") != "0":
            continue
        if name == "vllm:cache_config_info":
            config = tags
        elif tags.get("model_name") == MODEL:
            key = LOOKUP[name]
            require(key not in values, f"Ambiguous samples for {name}")
            values[key] = float(number.split()[0])
    require(config.get("enable_prefix_caching") == str(mode == "on"),
            f"Expected APC {mode}, found {config.get('enable_prefix_caching')}. Check Terminal 1.")
    require(config.get("block_size") == os.environ.get("PHASE54_BLOCK", "16") and config.get("kv_cache_memory_bytes") == os.environ.get("PHASE54_BYTES","268435456"),
            "Expected selected block size and the selected KV budget. Check launch flags.")
    require(set(values) == set(METRICS), f"Missing metrics {sorted(set(METRICS)-set(values))}")
    require(all(isfinite(x) for x in values.values()), "Nonfinite metric")
    return values


def complete(ids):
    payload = json.dumps(dict(model=MODEL, prompt=ids, add_special_tokens=False,
                              max_tokens=LIMIT, temperature=0, ignore_eos=True,
                              stream=True, stream_options={"include_usage": True}))
    first_text = usage = finish = request_id = metrics = None
    fragments = []
    with closing(local_connection()) as conn:
        start = monotonic()
        conn.request("POST", "/v1/completions", payload, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"Completion HTTP {response.status}: {response.read(500)!r}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            require(not event.get("error"), f"Stream error: {event.get('error')}")
            request_id = event.get("id", request_id)
            if event.get("usage"):
                usage, metrics = event["usage"], event.get("metrics")
            for choice in event.get("choices", []):
                piece = choice.get("text")
                if piece:
                    if first_text is None:
                        first_text = (monotonic() - start) * 1000
                    fragments.append(piece)
                finish = choice.get("finish_reason") or finish
        else:
            raise ValueError("Incomplete SSE stream")
        elapsed = (monotonic() - start) * 1000
    require(first_text is not None and finish and usage, "Missing text, finish reason or final usage")
    require(usage["prompt_tokens"] == len(ids) and usage["completion_tokens"] == LIMIT,
            f"Unexpected token counts {usage}")
    return dict(request_id=request_id, usage=usage, api_metrics=metrics, finish_reason=finish,
                client_first_text_ms=first_text, client_total_ms=elapsed, text="".join(fragments))


def deltas(before, after, length):
    d = {k: after[k]-before[k] for k in METRICS if k not in ("running", "waiting")}
    require(min(d.values()) >= 0, "Counter reset during request")
    require(d["ttft_n"] == d["prompt_n"] == d["prefill_n"] == 1,
            "Expected exactly one timed request. Check for other clients or a metrics delay.")
    require(d["prompt"] == length and d["ttft_s"] > 0, "Invalid request attribution or TTFT")
    return d


def measure_one(folder, mode, label, ids):
    before_text = fetch("/metrics")
    before = parse_metrics(before_text, mode)
    require(before["running"] == before["waiting"] == 0, "The server is busy")
    (folder / (label + ".before.prom")).write_text(before_text)
    result = complete(ids)
    save(folder / (label + ".response.json"), result)
    deadline = monotonic() + 4
    while True:
        after_text = fetch("/metrics")
        after = parse_metrics(after_text, mode)
        if (after["prefill_n"] > before["prefill_n"] and after["ttft_n"] > before["ttft_n"]
                and after["running"] == after["waiting"] == 0) or monotonic() >= deadline:
            break
        sleep(0.05)
    (folder / (label + ".after.prom")).write_text(after_text)
    require(after["running"] == after["waiting"] == 0, "Server did not return to idle")
    d = deltas(before, after, len(ids))
    from_api = (result["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    warnings = []
    if d["cached"] != d["hits"] or d["prefill"] + d["cached"] != len(ids):
        warnings.append("Cross-check cache counters against computed prefill")
    if from_api is not None and from_api != d["cached"]:
        warnings.append("API cached count differs from metric")
    return dict(label=label, tokens=len(ids), prefix_hits=int(d["hits"]),
                computed=int(d["prefill"]), usage_cached=from_api,
                server_ttft_ms=d["ttft_s"]*1000, client_first_text_ms=result["client_first_text_ms"],
                client_total_ms=result["client_total_ms"], deltas=d, warnings=warnings)


def medians(rows):
    fields = ("prefix_hits", "computed", "server_ttft_ms", "client_first_text_ms")
    return {case: {field: median(r[field] for r in rows if r["label"].split("-", 1)[1] == case)
                   for field in fields} for case in CASES}


def run(pair, mode):
    folder = pair / mode
    require(not folder.exists(), f"{folder} already exists. Choose a new PHASE54_PAIR for a new trial.")
    print(f"Checking the lab server on 127.0.0.1:{PORT} ...", flush=True)
    fetch("/health")
    data = json.loads(fetch("/v1/models"))["data"]
    require(len(data) == 1 and data[0]["id"] == MODEL and data[0]["max_model_len"] == 2048,
            "Expected just lab-engine, context 2048")
    root = Path(data[0]["root"])
    require(root.resolve() == Path(os.environ.get("PHASE54_MODEL_ROOT", pair.parents[2] / "models/qwen05-mlx")).resolve(),
            "Server is using a different model directory")
    version = json.loads(fetch("/version"))["version"]
    start = parse_metrics(fetch("/metrics"), mode)
    require(start["prompt_n"] == start["ttft_n"] == 0,
            f"The server on port {PORT} already counted {start['prompt_n']:g} prompts and "
            f"{start['ttft_n']:g} TTFT samples. No experiment prompts were sent. "
            f"Stop the old foreground lab server with Control-C in its terminal. "
            f"Run phase54_serve {mode} there and wait for startup. "
            f"Then retry phase54_measure {mode} in Terminal 2.")
    plan = prompts(tokenize)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / "inputs.json", dict(plan))
    print(f"APC {mode} | vLLM {version} | {PREFIX} common token IDs | {TRIALS} trials")
    print("Request             Input   Hits  Computed   TTFT ms   First text ms")
    rows = []
    for label, ids in plan:
        row = measure_one(folder, mode, label, ids)
        save(folder / (label + ".json"), row)
        print(f"{label:18} {len(ids):6} {row['prefix_hits']:6} {row['computed']:9} "
              f"{row['server_ttft_ms']:9.2f} {row['client_first_text_ms']:15.2f}", flush=True)
        if row["warnings"]:
            print("Check:", *row["warnings"])
        if label != "warmup":
            rows.append(row)
    save(folder / "summary.json", dict(mode=mode, version=version, model=root.name,
         observed_at_utc=datetime.now(timezone.utc).isoformat(), trials=TRIALS,
         prefix_tokens=PREFIX, output_limit=LIMIT, rows=rows, medians=medians(rows)))
    print("Saved", folder / "summary.json")


def compare(pair):
    missing = [m for m in ("off", "on") if not (pair / m / "summary.json").is_file()]
    require(not missing,
            f"No complete pair in {pair}. Missing summaries for {', '.join(missing)}. "
            "Check that both terminals use the same PHASE54_PAIR and each measurement printed Saved.")
    def load(mode, name):
        return json.loads((pair / mode / name).read_text())
    off, on = [load(mode, "summary.json") for mode in ("off", "on")]
    require(off["mode"] == "off" and on["mode"] == "on", "Wrong pair")
    require(all(off[k] == on[k] for k in ("version", "model", "prefix_tokens", "trials", "output_limit"))
            and load("off", "inputs.json") == load("on", "inputs.json"), "Inputs or runtime differ")
    messages = []
    for run_data in (off, on):
        for row in run_data["rows"]:
            name = run_data["mode"] + " " + row["label"]
            expected = PREFIX if run_data is on and row["label"].endswith("-warm") else 0
            if row["prefix_hits"] != expected:
                messages.append(f"{name}: expected {expected} hit tokens, saw {row['prefix_hits']}")
            messages.extend(f"{name}: {warning}" for warning in row["warnings"])
    print("Medians over five trials. Each pair reads OFF then ON.")
    print("Case             Hit tokens    KV computed    Server TTFT ms    First text ms")
    table = {}
    for case in CASES:
        a, b = off["medians"][case], on["medians"][case]
        savings = a["server_ttft_ms"] - b["server_ttft_ms"]
        table[case] = dict(off=a, on=b, server_ms_saved=savings,
                           server_percent_saved=100*savings/a["server_ttft_ms"])
        print(f"{case:14} {a['prefix_hits']:4}/{b['prefix_hits']:<4}     "
              f"{a['computed']:4}/{b['computed']:<4}     "
              f"{a['server_ttft_ms']:6.1f}/{b['server_ttft_ms']:<6.1f}    "
              f"{a['client_first_text_ms']:6.1f}/{b['client_first_text_ms']:<6.1f}")
    result = dict(medians=table, checks=messages, trials=TRIALS, version=off["version"],
                  model=off["model"], prefix_tokens=PREFIX, output_limit=LIMIT)
    path = pair / "comparison.json"
    if not path.exists():
        save(path, result)
    else:
        require(json.loads(path.read_text()) == result, "Saved comparison differs. Preserve both runs.")
    if messages:
        print("Check evidence before interpreting timings:", *messages, sep="\n")
    else:
        print("All measured requests matched the expected hit counts.")
    print(f"Warm median server TTFT, OFF minus ON: {table['warm']['server_ms_saved']:+.2f} ms")
    print("Comparison:", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("command", choices=("off", "on", "compare"))
    args = parser.parse_args()
    try:
        if args.command == "compare":
            compare(args.pair)
        else:
            run(args.pair, args.command)
    except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError) as exc:
        raise SystemExit(f"Stopped: {exc}") from None
