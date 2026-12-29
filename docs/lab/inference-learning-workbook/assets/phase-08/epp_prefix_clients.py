"""Can a real placement estimate get ahead of simulated engine state?"""
import json
import re
import time
import urllib.request
import uuid

addresses = {"a":"127.0.0.2:18001","b":"127.0.0.3:18002","proxy":"127.0.0.1:18899"}
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def counters():
    values={}
    for pod in ("a","b"):
        with opener.open("http://"+addresses[pod]+"/metrics",timeout=3) as response:
            rows=response.read().decode().splitlines()
        values[pod]={}
        for line in rows:
            m=re.match(r"vllm:prefix_cache_(hits|queries)(?:_total)?(?:\{[^}]*\})?\s+([.\d]+)",line)
            if m:
                values[pod][m[1]]=int(float(m[2]))
    return values


def measure(target,topic):
    before=counters()
    rid=str(uuid.uuid4())
    prompt=" ".join(topic+str(n) for n in range(129))
    payload=json.dumps({"model":"phase8-synthetic-workbook-only","prompt":prompt,"max_tokens":200}).encode()
    req=urllib.request.Request("http://"+addresses[target]+"/v1/completions",data=payload,
                              headers={"Content-Type":"application/json","X-Request-Id":rid})
    with opener.open(req,timeout=10) as r:
        result={"id":rid,"sent_to":target,"prompt":topic,"http":r.status,
                "echo":json.load(r)["choices"][0]["text"]==prompt,
                "id_matches":r.headers["X-Request-Id"]==rid,"chosen":r.headers["X-Inference-Pod"]}
    time.sleep(.22)
    result.update(before=before,after=counters())
    return result


events=[measure("proxy","chapter")]
events.append(measure("proxy","chapter"))
# Pressure on exactly the last selected simulator is invisible to the picker.
events.append(measure(events[-1]["chosen"],"other"))
events.append(measure("proxy","chapter"))
events.append(measure("proxy","chapter"))
print(json.dumps({"runs":events,"addresses":addresses}))
