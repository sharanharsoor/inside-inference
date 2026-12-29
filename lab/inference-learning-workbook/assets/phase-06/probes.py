"""Send identical loopback HTTP requests to either engine. Retain individual trials."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine-labs"))
from prefix_compare import prompts

ALIAS = "lab-engine"
SCHEMA = {"type": "object", "properties": {
    "city": {"type": "string"}, "country": {"type": "string"}},
    "required":["city", "country"], "additionalProperties":False}
QUESTION = "Return only JSON with exactly city and country, giving the capital of France and its country."


def write(folder, name, data):
    with (folder / (name + ".json")).open("x") as f:
        print(json.dumps(data, indent=2, allow_nan=False), file=f)


def request(port, path, body=None):
    with closing(HTTPConnection("127.0.0.1", port, timeout=60)) as conn:
        if body is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(body), {"Content-Type":"application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"{path} returned {response.status} {response.read(240)!r}")
        return response.read().decode()


def send(port, ids):
    body = json.dumps(dict(model=ALIAS, prompt=ids, temperature=0,
                          ignore_eos=True, max_tokens=16, stream=True,
                          stream_options={"include_usage":True}))
    first, usage, finish = None, None, None
    text = []
    with closing(HTTPConnection("127.0.0.1", port, timeout=60)) as conn:
        start = time.perf_counter()
        conn.request("POST", "/v1/completions", body, {"Content-Type":"application/json"})
        res = conn.getresponse()
        if res.status != 200:
            raise ValueError(f"Completions returned {res.status} {res.read(240)!r}")
        for line in res:
            if not line.startswith(b"data:"):
                continue
            piece = line[5:].strip()
            if piece == b"[DONE]":
                break
            event = json.loads(piece)
            if event.get("error"):
                raise ValueError(str(event["error"]))
            usage = event.get("usage") or usage
            for part in event.get("choices", []):
                fragment = part.get("text")
                if fragment:
                    if first is None:
                        first = (time.perf_counter() - start) * 1000
                    text.append(fragment)
                finish = part.get("finish_reason") or finish
        else:
            raise ValueError("Missing stream terminator")
        elapsed = (time.perf_counter() - start) * 1000
    if not finish or first is None or not usage or usage.get("prompt_tokens") != len(ids):
        raise ValueError(f"Incomplete or mismatched prompt accounting {usage}")
    if usage.get("completion_tokens") != 16:
        raise ValueError("Unexpected output length")
    return {"http":200, "prompt":len(ids), "generated":usage["completion_tokens"],
            "cached":(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "first_ms":round(first, 3), "total_ms":round(elapsed, 3),
            "finish":finish, "text":"".join(text)}


def score(text):
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return False, False
    ok = (type(data) is dict and set(data) == {"city","country"}
          and all(type(v) is str for v in data.values()))
    correct = ok and data["city"].casefold() == "paris" and data["country"].casefold() == "france"
    return ok, correct


def structured(port):
    rows = []
    for schema in (False, True):
        for trial in range(3):
            payload = {"model":ALIAS, "temperature":0, "max_tokens":64,
                       "messages":[{"role":"user", "content":QUESTION}]}
            if schema:
                payload["response_format"] = {"type":"json_schema", "json_schema":{
                    "name":"capital", "schema":SCHEMA}}
            try:
                before = counters(port)
                result = json.loads(request(port, "/v1/chat/completions", payload))
                after = counters(port)
                choice = result["choices"][0]
                answer = choice["message"]["content"]
                valid, correct = score(answer)
                rows.append(dict(schema=schema, trial=trial+1, text=answer, valid=valid,
                                 structured_counter_delta=(after.get("num_so_requests_total",0) -
                                                           before.get("num_so_requests_total",0)),
                                 correct=correct, finish=choice["finish_reason"]))
            except (ValueError, KeyError, OSError) as exc:
                rows.append(dict(schema=schema, trial=trial+1, error=str(exc)[:240]))
                break
    return rows


def counters(port):
    totals = {}
    for line in request(port, "/metrics").splitlines():
        for suffix in ("cached_tokens_total", "time_to_first_token_seconds_count",
                       "time_to_first_token_seconds_sum", "num_requests_total", "num_so_requests_total"):
            if line.startswith("sglang:" + suffix + "{"):
                totals[suffix] = totals.get(suffix, 0) + float(line.rsplit("}", 1)[1].split()[0])
    return totals


def probe(port, folder, engine, control=False):
    from tokenizers import Tokenizer
    import os
    info = json.loads(request(port, "/v1/models"))["data"]
    if len(info) != 1 or info[0]["id"] != ALIAS:
        raise ValueError("Expected one local model named lab-engine")
    metadata = {"observed_utc":datetime.now(timezone.utc).isoformat(), "engine":engine,
                "model":ALIAS, "control":control}
    if engine == "sglang":
        info = json.loads(request(port, "/server_info"))
        fields = ("version", "device", "dtype", "max_total_tokens", "max_running_requests",
                  "page_size", "chunked_prefill_size", "attention_backend", "context_length",
                  "grammar_backend", "disable_radix_cache", "enable_cache_report", "mlx_enable_sampling")
        metadata.update({field:info.get(field) for field in fields})
        if metadata["disable_radix_cache"] is not control or not metadata["enable_cache_report"]:
            write(folder, "metadata", metadata)
            raise ValueError("Unexpected effective cache flags")
    else:
        metadata["version"] = json.loads(request(port, "/version"))["version"]
    tc = Path(os.environ["PHASE6_MODEL"]) / "tokenizer.json"
    metadata["tokenizer_sha256"] = sha256(tc.read_bytes()).hexdigest()
    tokenizer = Tokenizer.from_file(str(tc))
    plan = prompts(lambda text: tokenizer.encode(text, add_special_tokens=False).ids)
    metadata["prompt_plan_sha256"] = sha256(json.dumps(plan).encode()).hexdigest()
    write(folder, "metadata", metadata)
    print(metadata, flush=True)
    warmup = json.loads(request(port,"/v1/chat/completions",
                         dict(model=ALIAS, temperature=0, max_tokens=48,
                              messages=[dict(role="user", content="Explain a queue in two sentences.")])))
    first = warmup["choices"][0]["message"]["content"]
    if not first:
        raise ValueError("Expected generated text")
    write(folder, "first", {"answer":first, "usage":warmup.get("usage")})
    responses = []
    with (folder / "prefix.jsonl").open("x") as f:
        for label, ids in plan:
            before = counters(port) if engine == "sglang" else {}
            row = dict(label=label, **send(port, ids))
            if before:
                after = counters(port)
                delta = {k:v-before.get(k,0) for k,v in after.items()}
                row["deltas"] = delta
                if delta.get("time_to_first_token_seconds_count") == 1:
                    row["server_ttft_ms"] = round(delta["time_to_first_token_seconds_sum"]*1000,3)
            print(json.dumps(row), file=f, flush=True)
            if label != "warmup":
                responses.append(row)
    summary = {}
    for case in ["cold", "warm", "early-change", "unrelated"]:
        rows = [r for r in responses if r["label"].split("-",1)[1] == case]
        summary[case] = {k:statistics.median(r[k] for r in rows)
                         for k in ["prompt", "cached", "first_ms", "total_ms", "server_ttft_ms"]
                         if all(r.get(k) is not None for r in rows)}
    write(folder, "prefix-summary", summary)
    print(summary, flush=True)
    if control:
        return
    ids = plan[1][1]
    send(port, ids)
    workloads = []
    with (folder / "workload.jsonl").open("x") as f:
        for trial, order in enumerate(((1,2,4), (2,4,1), (4,1,2)), start=1):
            for c in order:
                start = time.perf_counter()
                with ThreadPoolExecutor(max_workers=c) as pool:
                    rows = list(pool.map(lambda _:send(port, ids), range(8)))
                elapsed = time.perf_counter() - start
                for row in rows:
                    print(json.dumps(dict(trial=trial, concurrency=c, **row)), file=f, flush=True)
                workloads.append(dict(trial=trial, concurrency=c, success=len(rows),
                    output_tokens=sum(row["generated"] for row in rows), wall_s=round(elapsed,4),
                    tokens_per_s=round(sum(row["generated"] for row in rows)/elapsed,2),
                    first_ms=statistics.median(row["first_ms"] for row in rows),
                    total_ms=statistics.median(row["total_ms"] for row in rows)))
    write(folder, "workload", workloads)
    if engine == "sglang":
        write(folder, "structure", structured(port))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["sglang","vllm"], required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    probe(args.port, args.out, args.engine)
