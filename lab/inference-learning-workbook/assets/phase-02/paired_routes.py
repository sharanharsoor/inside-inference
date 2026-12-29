"""Trace two real models through a classifier and independently verify the chosen backend."""
import contextlib,datetime,json,re,sys,time
from pathlib import Path
from http.client import HTTPConnection

backends={18010:"lab-engine",18011:"lab-smol"}
def fetch(port,path,data=None):
    with contextlib.closing(HTTPConnection("127.0.0.1",port,timeout=90)) as c:
        c.request("GET" if data is None else "POST",path,json.dumps(data) if data else None,
                  {"Content-Type":"application/json"})
        r=c.getresponse()
        raw=r.read().decode()
        assert r.status==200,(port,path,r.status,raw[:200])
        return raw,{k.lower():v for k,v in r.getheaders() if k.lower().startswith(("x-vsr-","x-lab-"))}
def counts():
    result={}
    for port,key in backends.items():
        v=fetch(port,"/metrics")[0].splitlines()
        result[key]=sum(float(line.split("}")[1].split()[0]) for line in v
          if line.startswith("vllm:request_success_total{") and f'model_name="{key}"' in line)
    return result
def trial(label,text,expected,port,model):
    before=counts()
    data=dict(model=model,messages=[dict(role="user",content=text)],stream=False,
              temperature=0,max_tokens=32)
    ts=time.perf_counter()
    raw,h=fetch(port,"/v1/chat/completions",data)
    elapsed=round(1000*(time.perf_counter()-ts),2)
    res=json.loads(raw)
    for i in range(30):
        after=counts()
        if sum(after.values())>sum(before.values()):break
        time.sleep(.1)
    delta={k:after[k]-before[k] for k in after}
    assert sum(delta.values())==1,delta
    row=dict(label=label,text=text,expected=expected,port=port,requested=model,
             served=res["model"],headers=h,backend_completion_delta=delta,
             answer=res["choices"][0]["message"]["content"],finish=res["choices"][0]["finish_reason"],
             usage=res["usage"],elapsed_ms=elapsed)
    print(label,h.get("x-vsr-selected-decision"),delta,flush=True)
    return row
if __name__=="__main__":
    dest=Path(sys.argv[1])
    assert not dest.exists()
    data=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=[])
    cases=json.loads(Path(__file__).with_name("paired_subjects.json").read_text())
    for port,key in backends.items():
        assert json.loads(fetch(port,"/v1/models")[0])["data"][0]["id"]==key
        data["rows"].append(trial("direct-"+key,"What is two plus three?",None,port,key))
    for label,expected,text in cases:
        data["rows"].append(trial(label,text,expected,9199,"auto"))
        dest.write_text(json.dumps(data,indent=2)+"\n")
    for model in ["smol-tutor","qwen-tutor"]:
        data["rows"].append(trial("explicit-"+model,cases[0][2],None,9199,model))
        dest.write_text(json.dumps(data,indent=2)+"\n")
