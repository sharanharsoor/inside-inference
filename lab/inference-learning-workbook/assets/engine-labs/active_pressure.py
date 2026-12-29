"""Run only on a dedicated, newly started lab CPU server. Probe bounded concurrency."""
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPConnection
from pathlib import Path
from threading import Barrier

def call(path, body=None):
    conn=HTTPConnection("127.0.0.1",18010,timeout=150)
    try:
        conn.request("GET" if body is None else "POST",path,
                     None if body is None else json.dumps(body),{"Content-Type":"application/json"})
        response=conn.getresponse()
        assert response.status==200, (path,response.status)
        return response.read().decode()
    finally:
        conn.close()

names=["num_requests_running","num_requests_waiting","kv_cache_usage_perc","num_preemptions_total",
       "prompt_tokens_total","generation_tokens_total","prefix_cache_hits_total","request_prefill_kv_computed_tokens_sum"]
def read():
    raw=call("/metrics")
    values={}
    for line in raw.splitlines():
        name=line.split("{")[0].removeprefix("vllm:")
        if name in names and 'engine="0"' in line and 'model_name="lab-engine"' in line:
            values[name]=float(line.split("}")[1].split()[0])
        if name=="cache_config_info" and 'engine="0"' in line:
            config=dict(re.findall(r'(\w+)="([^"]*)"',line))
    assert len(values)==len(names) and config["block_size"]=="32"
    return values, {k:config[k] for k in ("kv_cache_memory_bytes","kv_cache_size_tokens","block_size","enable_prefix_caching")}

def runpair(markers,steps):
    base,conf=read()
    start=time.perf_counter()
    gate=Barrier(2)
    def request(marker):
        gate.wait(timeout=5)
        begin=time.perf_counter()
        body=dict(model="lab-engine",prompt=[marker]+[310]*1279,add_special_tokens=False,
                  max_tokens=steps,temperature=0,ignore_eos=True)
        resp=json.loads(call("/v1/completions",body))
        choice=resp["choices"][0]
        assert resp["usage"]["completion_tokens"]==steps and resp["usage"]["prompt_tokens"]==1280
        return dict(request_id=resp["id"],marker=marker,elapsed_ms=round(1000*(time.perf_counter()-begin),2),
                    usage=resp["usage"],finish=choice["finish_reason"])
    samples=[]
    with ThreadPoolExecutor(2) as pool:
        futures=[pool.submit(request,m) for m in markers]
        while True:
            s,_=read()
            samples.append(dict(ms=round(1000*(time.perf_counter()-start)),**{k:s[k] for k in names[:4]}))
            if all(f.done() for f in futures) and s[names[0]]==s[names[1]]==0 and s["generation_tokens_total"]>=base["generation_tokens_total"]+2*steps:
                break
            if time.perf_counter()-start>160 or any(f.done() and f.exception() for f in futures):
                raise RuntimeError([f.exception() for f in futures if f.done()])
            time.sleep(.075)
    result=dict(config=conf,requests=[f.result() for f in futures],requested_output=steps,
                delta={k:s[k]-base[k] for k in names[3:]},peak={k:max(x[k] for x in samples) for k in names[:3]},
                after=s,samples=samples)
    print(steps,result["delta"],result["peak"],flush=True)
    return result

if __name__=="__main__":
    path=Path(sys.argv[1])
    assert not path.exists()
    metrics,config=read()
    assert metrics["prompt_tokens_total"]==0 and config["enable_prefix_caching"]=="True"
    record=dict(utc=datetime.now(timezone.utc).isoformat(),config=config,results=[])
    for i,steps in enumerate([16,128,128,128,16]):
        record["results"].append(runpair([60+2*i,61+2*i],steps))
        path.write_text(json.dumps(record,indent=2)+"\n")
