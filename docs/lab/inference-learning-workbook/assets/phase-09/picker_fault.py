"""Observe a planned lab-only picker interruption with live engine counters."""
from pathlib import Path
import json,os,subprocess,sys,time,http.client
from pool_trial import local,logs,joined

def check(stage):
    def pool_rows():
        return [json.loads(s) for s in logs("logs","--tail","50","pool9-proxy") if s.startswith("{") and "request_id" in s]
    old={x["request_id"] for x in pool_rows()}
    before=local("snapshot")
    health=http.client.HTTPConnection("127.0.0.1",8380,timeout=5)
    health.request("GET","/health")
    h=health.getresponse()
    assert h.status==200
    h.read()
    health.close()
    c=http.client.HTTPConnection("127.0.0.1",9199,timeout=30)
    payload={"model":"auto","messages":[{"role":"user","content":"Reply only with the word Blue."}],
                "max_tokens":12,"temperature":0,"stream":False}
    c.request("POST","/v1/chat/completions",json.dumps(payload),{"Content-Type":"application/json"})
    r=c.getresponse()
    raw=r.read().decode()
    c.close()
    time.sleep(1.5)
    after=local("snapshot")
    count=sum(after[k]["request_success_total"]-before[k]["request_success_total"] for k in after)
    for _ in range(32):
        fresh=[x for x in pool_rows() if x["request_id"] not in old and x["status"]==r.status]
        if r.status==200:
            fresh=[x for x in fresh if x["request_id"]==json.loads(raw)["id"].removeprefix("chatcmpl-")]
        incoming=logs("exec","deep-lab-vllm-sr-envoy-container","tail","-12","/var/log/envoy_access.log")
        if len(fresh)==1 and any(fresh[0]["request_id"] in x for x in incoming):
            break
        time.sleep(.4)
    else: raise RuntimeError("No fresh joined request within log flush window")
    report={"stage":stage,"router_health":h.status,"status":r.status,"completed":count,
            "received":json.loads(raw)["choices"][0]["message"]["content"] if r.status==200 else raw[:220],
            "gateway":next(x for x in incoming if fresh[0]["request_id"] in x),
            "pool":fresh[0]}
    report["router"]=joined(fresh[0]["request_id"])["router"]
    print(report,flush=True)
    return report

if __name__=="__main__":
    p=Path(sys.argv[1])
    assert not p.exists()
    cid=Path(os.environ["POOL_STATE"],"epp.id").read_text().strip()
    assert cid and cid==logs("inspect","-f","{{.Id}}","pool9-epp")[0]
    rows=[check("baseline")]
    assert rows[0]["status"]==200
    try:
        subprocess.run(["docker","stop","-t","5",cid],check=True)
        rows.append(check("picker stopped"))
    finally:
        subprocess.run(["docker","start",cid],check=True)
    time.sleep(6)
    rows.append(check("recovered"))
    p.write_text(json.dumps(rows,indent=2)+"\n")
    assert all(r["pool"]["request_id"] in r["gateway"] for r in rows)
    assert rows[1]["completed"]==0 and rows[1]["status"]>=400 and rows[2]["status"]==200
    assert all(rows[i]["received"]=="Blue." and rows[i]["completed"]==1 for i in [0,2])
    assert all(r["router"]["decision"]=="local-default" and r["router"]["request_id"]==r["pool"]["request_id"] for r in rows)
    assert rows[1]["pool"]["upstream"] is None
