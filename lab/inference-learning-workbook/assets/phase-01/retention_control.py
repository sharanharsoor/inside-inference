"""Measure what arrives at the synthetic backend for linked, unlinked and manual history."""
import contextlib, json, io, os, threading, time, sys
from pathlib import Path
from http.client import HTTPConnection
from http.server import HTTPServer, BaseHTTPRequestHandler
from datetime import datetime, timezone
import redis_lab

class Echo(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_POST(self):
        q=json.loads(self.rfile.read(int(self.headers["content-length"])))
        messages=q["messages"]
        self.server.calls.append(messages)
        seen="ORD-42" in json.dumps(messages)
        ans="Noted." if "Remember" in str(messages[-1]) else ("ORD-42" if seen else "UNKNOWN")
        res=dict(id=f"chatcmpl-control-{len(self.server.calls)}",object="chat.completion",
                 choices=[dict(index=0,message=dict(role="assistant",content=ans),finish_reason="stop")],
                 created=int(time.time()),model=q["model"],usage=dict(prompt_tokens=1,completion_tokens=1,total_tokens=2))
        raw=json.dumps(res).encode()
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

def ttl(key):
    stream=io.StringIO()
    with contextlib.redirect_stdout(stream):
        assert redis_lab.main(["TTL","sr:response:"+key])==0
    return int(stream.getvalue())

def run(server,dest):
    assert not dest.exists()
    start="Remember this order number ORD-42. Reply with Noted."
    follow="Which order number did I mention?"
    rows=[]
    def request(label,data=None,key=None):
        n=len(server.calls)
        with contextlib.closing(HTTPConnection("127.0.0.1",9199,timeout=30)) as c:
            payload={"model":"auto","stream":False,"max_output_tokens":32,**(data or {})}
            c.request("GET" if key else "POST","/v1/responses"+("/"+key if key else ""),
                      None if key else json.dumps(payload),{"Content-Type":"application/json"})
            r=c.getresponse()
            obj=json.loads(r.read())
            after=len(server.calls)
            out=dict(label=label,code=r.status,request=key or payload,backend_calls=after-n,
                     messages_seen=server.calls[n:],answer=obj.get("output_text"),id=obj.get("id"),
                     error=obj.get("error"),ttl=ttl(obj["id"]) if obj.get("id") else None)
        print(label,out["code"],out["backend_calls"],out["answer"],out["ttl"],flush=True)
        rows.append(out)
        dest.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),rows=rows),indent=2)+"\n")
        return out["id"]
    key=request("save",dict(input=start,store=True))
    assert key
    request("read",key=key)
    request("no-context",dict(input=follow,store=False))
    ephemeral=request("linked",dict(input=follow,previous_response_id=key,store=False))
    assert ephemeral
    request("try-read-transient",key=ephemeral)
    request("manual",dict(input=[{"role":"user","content":start},{"role":"assistant","content":"Noted."},
                                  {"role":"user","content":follow}],store=False))
    request("read-original-again",key=key)
if __name__=="__main__":
    redis_lab.CONTAINER="deep-lab-vllm-sr-redis"
    with HTTPServer(("127.0.0.1",18002),Echo) as s:
        s.calls=[]
        threading.Thread(target=s.serve_forever,daemon=True).start()
        try: run(s,Path(sys.argv[1]))
        finally: s.shutdown()
