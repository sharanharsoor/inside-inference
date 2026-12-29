"""Measure SGLang LRU evictions in two dedicated, short-lived loopback servers."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys

from engine_lab import cli, settings, wait_ready
from probes import request, write

CAPACITIES = (256, 512)
N = 96
TARGETS = ("evicted_tokens_total", "eviction_duration_seconds_count",
           "cached_tokens_total", "num_requests_total")


def check(condition, why):
    if not condition:
        raise ValueError(why)


def prompts(tokenizer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids
    sequence = encode(" A red box contains three blue tokens." * 20)
    labels = {k:encode(k) for k in "ABC"}
    check(len({tuple(v) for v in labels.values()}) == 3 and all(len(v)==1 for v in labels.values()),
          "Need three distinct single-token labels")
    plan = {k:v+sequence[:N-1] for k,v in labels.items()}
    check(all(len(v) == N for v in plan.values()), "Unexpected prompt length")
    return plan


def counters(port):
    result = {}
    for line in request(port, "/metrics").splitlines():
        name = line.split("{",1)[0].removeprefix("sglang:")
        if name in TARGETS and line.startswith("sglang:"):
            result[name] = result.get(name,0) + float(line.rsplit("}",1)[1].split()[0])
    return result


def trial(port, alias, ids, capacity, folder):
    served = json.loads(request(port, "/v1/models"))["data"]
    check(len(served)==1 and served[0]["id"]==alias, "Refusing to touch an unrelated server")
    info = json.loads(request(port, "/server_info"))
    fields = ("version","device","dtype","max_total_tokens","page_size","max_running_requests",
              "radix_eviction_policy","disable_radix_cache","enable_cache_report",
              "attention_backend","chunked_prefill_size","context_length")
    cfg = {k:info.get(k) for k in fields}
    write(folder, "configuration", cfg)
    print(cfg, flush=True)
    check(cfg["max_total_tokens"] == capacity and cfg["page_size"] == 1 and
          cfg["radix_eviction_policy"] == "lru" and cfg["disable_radix_cache"] is False,
          "Unexpected cache configuration")
    with (folder/"events.jsonl").open("x") as stream:
        for keep, lose in (("A","B"), ("B","A")):
            # This endpoint belongs exclusively to the just-created disposable process.
            check(request(port, "/flush_cache?timeout=5", {}).startswith("Cache flushed."),
                  "Could not clear the isolated server")
            for step, name in enumerate(("A", "B", keep, "C", keep, lose, lose),1):
                payload = {"model":alias, "prompt":ids[name], "temperature":0, "max_tokens":1,
                           "ignore_eos":True, "stream":False}
                before = counters(port)
                response = json.loads(request(port, "/v1/completions",payload))
                after = counters(port)
                usage = response["usage"]
                delta = {k:after[k]-before.get(k,0) for k in after}
                row = dict(capacity=capacity, touched=keep, step=step, key=name,
                           prompt=usage["prompt_tokens"], generated=usage["completion_tokens"],
                           cached=usage["prompt_tokens_details"]["cached_tokens"], delta=delta,
                           finish=response["choices"][0]["finish_reason"])
                print(json.dumps(row),file=stream,flush=True)
                print(row,flush=True)
                check(row["prompt"] == N and row["generated"]==1 and delta.get("num_requests_total")==1,
                      "Incomplete request or unexpected traffic")


def run_server(root, model, port, capacity, ids, probe=trial):
    folder = root/str(capacity)
    folder.mkdir()
    alias = "radix-lab-" + secrets.token_hex(8)
    options = settings(model, "cpu", True)
    options.update(context_length=192, max_total_tokens=capacity, max_running_requests=1,
                   served_model_name=alias, chunked_prefill_size=128, log_schedule_decisions=True,
                   radix_eviction_policy="lru")
    with socket.socket() as check_sock:
        check_sock.bind(("127.0.0.1",port))
    command = [sys.executable, "-m", "sglang.launch_server", "--host", "127.0.0.1",
               "--port",str(port),"--enable-metrics", *cli(options)]
    with (folder/"server.log").open("x") as log:
        process = subprocess.Popen(command,stdout=log,stderr=log,start_new_session=True)
        try:
            wait_ready(process,port)
            probe(port,alias,ids,capacity,folder)
        finally:
            for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGKILL):
                if process.poll() is not None:
                    break
                try:
                    os.killpg(process.pid,sig)
                    process.wait(timeout=12)
                except ProcessLookupError:
                    break
                except subprocess.TimeoutExpired:
                    pass
            process.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--port",type=int,default=18024)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    check(1024 < args.port < 65535, "Two adjacent unprivileged ports required")
    model=args.model.resolve()
    check((model/"model.safetensors").is_file(), "Use the local CPU Qwen checkpoint")
    os.environ.update(HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",SGLANG_USE_CPU_ENGINE="1",
                      SGLANG_USE_MLX="0",OMP_NUM_THREADS="2",TORCH_COMPILE_DISABLE="1",
                      TORCHDYNAMO_DISABLE="1",PYTHONUNBUFFERED="1")
    from tokenizers import Tokenizer
    ids = prompts(Tokenizer.from_file(str(model/"tokenizer.json")))
    args.out.mkdir(parents=True,exist_ok=False)
    write(args.out,"plan",{"started_utc":datetime.now(timezone.utc).isoformat(),
                           "ids":ids,"threads":2,
                           "tokenizer_sha256":sha256((model/"tokenizer.json").read_bytes()).hexdigest()})
    for offset,cap in enumerate(CAPACITIES):
        run_server(args.out,model,args.port+offset,cap,ids)
    print("Both dedicated services stopped. Review the traces before interpreting the results.")


if __name__ == "__main__":
    main()
