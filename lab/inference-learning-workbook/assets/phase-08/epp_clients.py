"""Calls made solely inside the lab's network namespace."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path
import re
import time
import urllib.request
import uuid

addresses = {"a": "127.0.0.2:18001", "b": "127.0.0.3:18002", "proxy": "127.0.0.1:18899"}
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(target, tag):
    uid = str(uuid.uuid4())
    prompt = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " + tag
    data = json.dumps({"prompt":prompt, "model":"phase8-synthetic-workbook-only", "max_tokens":32}).encode()
    req = urllib.request.Request("http://" + addresses[target] + "/v1/completions", data=data,
                                 headers={"Content-Type":"application/json", "X-Request-Id":uid})
    start = time.monotonic()
    with opener.open(req,timeout=10) as res:
        text = json.load(res)["choices"][0]["text"]
        return {"id":uid, "elapsed_ms":round((time.monotonic()-start)*1000,2),
                "status":res.status, "echo":text==prompt, "backend":res.headers["X-Inference-Pod"],
                "returned_id":res.headers["X-Request-Id"]}


def snapshot():
    result={}
    for replica in ("a","b"):
        with opener.open("http://" + addresses[replica] + "/metrics",timeout=3) as r:
            rows=r.read().decode().splitlines()
        counts = {}
        for line in rows:
            m=re.match(r"vllm:num_requests_(waiting|running)(?:\{[^}]*\})?\s+([.\d]+)", line)
            if m:
                counts[m[1]]=int(float(m[2]))
        assert len(counts)==2, counts
        result[replica]=counts
    return result


def trial(pool,n,busy):
    # Three direct requests build a queue independently of the picker.
    tasks=[pool.submit(request,busy,f"job{n}b{i}") for i in range(3)]
    deadline=time.monotonic()+3
    while snapshot()[busy]["waiting"]<2:
        if time.monotonic()>deadline:
            raise TimeoutError("No waiting queue observed")
        time.sleep(.015)
    # Leave several 50 ms scrape periods before sending the probe via Envoy.
    time.sleep(.23)
    prior=snapshot()
    probe=request("proxy",f"probe{n}")
    after=snapshot()
    return {"busy":busy,"before":prior,"probe":probe,"after":after,
            "background":[job.result() for job in tasks]}


def watched_members(pool):
    path=Path("/discovery/endpoints.json")
    original=json.loads(path.read_text())
    runs=[]
    for index,size in enumerate([2,1,2]):
        stage={"members":[r["name"] for r in original["endpoints"][:size]]}
        if index:
            # Preserve the inode and write the complete small file in one system call.
            payload=json.dumps({"endpoints":original["endpoints"][:size]}).encode()
            with path.open("r+b",buffering=0) as stream:
                assert stream.write(payload.ljust(max(len(payload),path.stat().st_size),b" "))>=len(payload)
            start=time.monotonic()
            time.sleep(.28)
            stage["settle_ms"]=round((time.monotonic()-start)*1000,2)
        if size==1:
            stage["direct_b"]=request("b","still-serving")
        stage.update(trial(pool,index,"a"))
        runs.append(stage)
    return runs


with ThreadPoolExecutor(max_workers=4) as pool:
    smoke=request("proxy","smoke")
    if "--watch" in sys.argv:
        runs=watched_members(pool)
    else:
        runs=[trial(pool,i,busy) for i,busy in enumerate(("a","b","a","b"))]
    print(json.dumps({"addresses":addresses,"smoke":smoke,"runs":runs,"drained":snapshot()}))
