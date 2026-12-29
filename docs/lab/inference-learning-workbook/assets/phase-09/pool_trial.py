"""Send a real query following either no load or a verified queue on replica A or B."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import http.client,json,subprocess,sys,time

# Execute the load generator inside the common loopback namespace.
inside=r'''
import json,sys,time,urllib.request
replicas={"a":"127.0.0.2:18001","b":"127.0.0.3:18002"}
mode=sys.argv[1]
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
if mode in replicas:
    data=dict(model="lab-engine",prompt="Counting integers from one to a hundred in order\n1,2,3,",
              stream=False,max_tokens=96,temperature=0,ignore_eos=True)
    req=urllib.request.Request("http://"+replicas[mode]+"/v1/completions",json.dumps(data).encode(),
                              {"Content-Type":"application/json"})
    with opener.open(req,timeout=90) as r:
        reply=json.load(r)
        print(json.dumps(dict(code=r.status,usage=reply["usage"],id=reply["id"])))
else:
    snapshots={}
    for k,addr in replicas.items():
        with opener.open("http://"+addr+"/metrics",timeout=5) as r:
            lines=r.read().decode().splitlines()
        values={}
        for field in ("num_requests_running","num_requests_waiting","request_success_total","generation_tokens_total"):
            selected=[line.split("}")[1].split()[0] for line in lines if line.startswith("vllm:"+field+"{")]
            assert selected
            values[field]=sum(map(float,selected))
        snapshots[addr]=values
    print(json.dumps(snapshots))
'''
def local(task):
    return json.loads(subprocess.check_output(["docker","exec","-i","pool9-host","python","-",task],
        input=inside,text=True,timeout=115))
def logs(*args):
    return subprocess.run(["docker",*args],text=True,stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT,check=True,timeout=10).stdout.splitlines()
def probe():
    payload=dict(model="auto",messages=[dict(role="user",content="Reply only with the word Blue.")],
                 max_tokens=12,temperature=0,stream=False)
    c=http.client.HTTPConnection("127.0.0.1",9199,timeout=60)
    start=time.perf_counter()
    try:
        c.request("POST","/v1/chat/completions",json.dumps(payload),{"Content-type":"application/json"})
        resp=c.getresponse()
        data=json.loads(resp.read())
        assert resp.status==200,(resp.status,data)
        return dict(ms=round((time.perf_counter()-start)*1000,3),id=data["id"],model=data["model"],
                    alias=resp.getheader("x-vsr-selected-model"),decision=resp.getheader("x-vsr-selected-decision"),
                    path=resp.getheader("x-vsr-response-path"),usage=data["usage"],
                    answer=data["choices"][0]["message"]["content"])
    finally:
        c.close()
def joined(uid):
    for _ in range(35):
        incoming=[s for s in logs("exec","deep-lab-vllm-sr-envoy-container","tail","-n","25",
                        "/var/log/envoy_access.log") if uid in s]
        pool=[json.loads(s) for s in logs("logs","--tail","80","pool9-proxy") if uid in s and s.startswith("{")]
        router=[json.loads(s) for s in logs("logs","--tail","350","deep-lab-vllm-sr-router-container")
                if uid in s and '"msg":"routing_decision"' in s]
        if len(incoming)==len(pool)==len(router)==1:
            r=router[0]
            return dict(front=incoming[0],router={k:r[k] for k in ("request_id","original_model","decision","selected_model","routing_latency_ms")},picker=pool[0])
        time.sleep(.25)
    raise RuntimeError("Could not join the three access records")
addr={"a":"127.0.0.2:18001","b":"127.0.0.3:18002"}
def trial(load):
    before=local("snapshot")
    assert all(x["num_requests_waiting"]==x["num_requests_running"]==0 for x in before.values())
    with ThreadPoolExecutor(2) as ex:
        futures=[ex.submit(local,load) for i in range(2)] if load else []
        snap=before
        if load:
            for _ in range(25):
                snap=local("snapshot")
                if snap[addr[load]]["num_requests_waiting"]>=1:
                    break
                time.sleep(.05)
            else: raise RuntimeError("No live queue")
        time.sleep(.35)
        snap=local("snapshot")
        answer=probe()
        during=local("snapshot")
        extra=[f.result() for f in futures]
    time.sleep(.4)
    after=local("snapshot")
    uid=answer["id"].removeprefix("chatcmpl-")
    trace=joined(uid)
    chosen=trace["picker"]["upstream"]
    print(load,snap,answer,trace["picker"],flush=True)
    deltas={ep:int(after[ep]["request_success_total"]-before[ep]["request_success_total"]) for ep in before}
    assert deltas=={ep:(2 if ep==addr.get(load) else 0)+int(ep==chosen) for ep in before},deltas
    assert all(x["usage"]["completion_tokens"]==96 for x in extra)
    assert trace["picker"]["target"]==chosen and trace["router"]["selected_model"]==answer["alias"]
    assert answer["model"]=="lab-engine" and answer["path"]=="upstream"
    return dict(load=load,before=before,queued=snap,after_answer=during,after=after,completed=deltas,
                background=extra,answer=answer,trace=trace)
if __name__=="__main__":
    path=Path(sys.argv[1])
    assert not path.exists()
    record=dict(utc=datetime.now(timezone.utc).isoformat(),runtime="2 Qwen vLLM CPU replicas, SR v0.4.0, EPP v1.0.0, static discovery",runs=[])
    for busy in [None,"a","b","a","b",None]:
        record["runs"].append(trial(busy))
        path.write_text(json.dumps(record,indent=2)+"\n")
