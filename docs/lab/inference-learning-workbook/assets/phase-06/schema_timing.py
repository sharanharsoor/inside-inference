"""Time ordinary and constrained chat on an isolated CPU engine, then check the content."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from probes import QUESTION, SCHEMA, counters, request, score, write
from radix_pressure import check, run_server


def run(port, alias, ids, capacity, folder):
    models = json.loads(request(port, "/v1/models"))["data"]
    check(len(models)==1 and models[0]["id"]==alias, "Unexpected model alias")
    cfg = json.loads(request(port, "/server_info"))
    keys = ("version","device","dtype","grammar_backend","context_length",
            "max_total_tokens","chunked_prefill_size","max_running_requests")
    check(cfg["grammar_backend"]=="llguidance", "Unexpected grammar backend")
    write(folder, "configuration", {k:cfg[k] for k in keys})
    mismatch = {"type":"object","properties":{"city":{"type":"string","enum":["Rome"]},
                "country":{"type":"string","enum":["Italy"]}},"required":["city","country"],
                "additionalProperties":False}
    formats = {"plain":None, "schema":SCHEMA,"wrong-enums":mismatch}
    order = [("warmup","plain"),("warmup","schema")]
    for i in range(6):
        pair = ["plain","schema"] if i%2==0 else ["schema","plain"]
        order.extend((str(i+1),k) for k in pair)
    order.append(("control","wrong-enums"))
    rows = []
    with (folder/"events.jsonl").open("x") as stream:
        for group, mode in order:
            check(request(port, "/flush_cache?timeout=5",{}).startswith("Cache flushed."),
                  "Dedicated service failed to reset")
            body={"model":alias,"temperature":0,"max_tokens":64,
                  "messages":[{"role":"user","content":QUESTION}]}
            if formats[mode]:
                body["response_format"]={"type":"json_schema","json_schema":{
                    "name":"capital","schema":formats[mode]}}
            before = counters(port)
            start = perf_counter()
            result = json.loads(request(port,"/v1/chat/completions",body))
            elapsed = (perf_counter()-start)*1000
            after = counters(port)
            usage = result["usage"]
            answer = result["choices"][0]["message"]["content"]
            valid,correct = score(answer)
            delta = {k:after[k]-before.get(k,0) for k in after}
            parsed = json.loads(answer) if valid else None
            row = dict(group=group, mode=mode, text=answer, total_ms=round(elapsed,3),
                       valid=valid, correct=correct, finish=result["choices"][0]["finish_reason"],
                       matches_requested_enum=(parsed=={"city":"Rome","country":"Italy"})
                         if mode=="wrong-enums" else None,
                       prompt=usage["prompt_tokens"], generated=usage["completion_tokens"],
                       cached=usage["prompt_tokens_details"]["cached_tokens"],
                       server_ttft_ms=round(delta["time_to_first_token_seconds_sum"]*1000,3),
                       grammar_increase=delta.get("num_so_requests_total"),
                       ttft_count=delta.get("time_to_first_token_seconds_count"))
            rows.append(row)
            print(json.dumps(row),file=stream,flush=True)
            print(row,flush=True)
            check(row["ttft_count"] == 1 and row["cached"]==0, "Unexpected traffic or prefix reuse")
    summary = {}
    for mode in ("plain","schema"):
        subset = [r for r in rows if r["group"].isdigit() and r["mode"]==mode]
        check(len(subset)==6,"Expected six measured requests per mode")
        summary[mode] = {"valid":sum(r["valid"] for r in subset),
                         "correct_parsed":sum(r["correct"] for r in subset),
                         "medians":{k:round(median(r[k] for r in subset),3)
                                    for k in ("server_ttft_ms","total_ms","generated","prompt")}}
    write(folder,"summary",summary)
    print(summary)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--port",type=int,default=18026)
    opts=parser.parse_args()
    check((opts.model/"model.safetensors").is_file(), "Local snapshot required")
    opts.out.mkdir(parents=True,exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false",SGLANG_USE_CPU_ENGINE="1",
                      SGLANG_USE_MLX="0",OMP_NUM_THREADS="2",TORCH_COMPILE_DISABLE="1",
                      TORCHDYNAMO_DISABLE="1",PYTHONUNBUFFERED="1")
    write(opts.out,"plan",{"started_utc":datetime.now(timezone.utc).isoformat(),
                           "question":QUESTION, "schema":SCHEMA, "threads":2})
    run_server(opts.out,opts.model.resolve(),opts.port,512,None,probe=run)
