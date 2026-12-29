"""Can equivalent-looking requests have different correct answers? Synthetic data only."""
import json, sys, threading, time
from datetime import datetime, timezone
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

def question(n):
    return f"What is the total on invoice number {n}?"

ledger={question(17):"17.40",question(18):"96.10"}

class Ledger(BaseHTTPRequestHandler):
    def log_message(self,*_): pass
    def do_POST(self):
        q=json.loads(self.rfile.read(int(self.headers["content-length"])))
        text=q["messages"][-1]["content"]
        if self.path!="/v1/chat/completions" or text not in ledger:
            return self.send_error(400)
        self.server.calls.append(text)
        body=json.dumps(dict(id=f"chatcmpl-demo-{len(self.server.calls)}",
             created=int(time.time()),object="chat.completion",model=q["model"],
             choices=[dict(index=0,finish_reason="stop",message=dict(role="assistant",content=ledger[text]))],
             usage=dict(prompt_tokens=1,completion_tokens=1,total_tokens=2))).encode()
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(body)))
        self.end_headers()
        self.wfile.write(body)

def test(path,order):
    assert not path.exists()
    results=dict(utc=datetime.now(timezone.utc).isoformat(),ledger=ledger,rows=[])
    with HTTPServer(("127.0.0.1",18001),Ledger) as backend:
        backend.calls=[]
        threading.Thread(target=backend.serve_forever,daemon=True).start()
        try:
            for i in order:
                q=question(i)
                payload={"model":"auto","messages":[{"role":"user","content":q}],
                         "stream":False,"temperature":0,"max_tokens":32}
                before=len(backend.calls)
                c=HTTPConnection("127.0.0.1",9199,timeout=20)
                try:
                    c.request("POST","/v1/chat/completions",json.dumps(payload),{"Content-Type":"application/json"})
                    r=c.getresponse()
                    assert r.status==200
                    actual=json.loads(r.read())["choices"][0]["message"]["content"]
                    row=dict(invoice=i,expected=ledger[q],actual=actual,correct=actual==ledger[q],
                             calls=len(backend.calls)-before,source=r.getheader("x-vsr-response-path"))
                    results["rows"].append(row)
                    print(row,flush=True)
                finally:
                    c.close()
        finally:
            backend.shutdown()
    results["received_by_backend"]=backend.calls
    path.write_text(json.dumps(results,indent=2)+"\n")

if __name__=="__main__":
    start=int(sys.argv[2])
    assert start in {17,18}
    test(Path(sys.argv[1]),[start,35-start,35-start,start])
