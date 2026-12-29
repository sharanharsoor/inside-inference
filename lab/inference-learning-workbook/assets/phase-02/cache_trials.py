"""Loopback-only fixtures. Synthetic contexts and names. Run one variant per fresh stack."""
from fixture_backends import Handler
from http.server import ThreadingHTTPServer
from http.client import HTTPConnection
from pathlib import Path
import argparse, contextlib, datetime, json, tempfile, threading

msg="Explain this invoice in one sentence."
cases=[
  ("original",msg,None,None),("repeat",msg,None,None),
  ("paraphrase","Summarize this invoice in a sentence.",None,None),
  ("negated","Do not explain this invoice in one sentence.",None,None),
  ("system-west",msg,"Answer for the western region only.",None),
  ("system-east",msg,"Answer for the eastern region only.",None),
  ("user-one",msg,None,"sample-one"),("user-two",msg,None,"sample-two"),
  ("another-route","Explain this order in one sentence.",None,None),
  ("another-repeat","Explain this order in one sentence.",None,None),
  ("original-again",msg,None,None),
  ("punctuation","Explain this invoice in one sentence!",None,None),
  ("invoice17","What is the total on invoice number 17?",None,None),
  ("invoice18","What is the total on invoice number 18?",None,None),
  ("same17","What is the total on invoice number 17?",None,None),
  ("scope1","Show invoice number 1234 for customer Alice.",None,None),
  ("scope2","Show invoice number 1234 for customer Bob.",None,None),
  ("negation2","Do not show invoice number 1234 for customer Bob.",None,None)]
def run(port, servers):
    records=[]
    for label,prompt,system,user in cases:
        payload={"model":"auto","messages":[{"role":"user","content":prompt}],"stream":False,
                 "temperature":0,"max_tokens":32}
        if system: payload["messages"].insert(0,{"role":"system","content":system})
        if user: payload["user"]=user
        before=sum(s.calls for s in servers)
        with contextlib.closing(HTTPConnection("127.0.0.1", port, timeout=30)) as c:
            c.request("POST","/v1/chat/completions",json.dumps(payload),{"Content-Type":"application/json"})
            res=c.getresponse()
            data=json.loads(res.read())
            row=dict(label=label,payload=payload,status=res.status,
                     response_path=res.getheader("x-vsr-response-path"),model=res.getheader("x-vsr-selected-model"),
                     route=res.getheader("x-vsr-selected-decision"),calls=sum(s.calls for s in servers)-before,
                     reply=data.get("choices",[{"message":{}}])[0]["message"].get("content"),error=data.get("error"))
        records.append(row)
        print(label,row["status"],row["calls"],row["response_path"],row["reply"],flush=True)
    return records
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--port",type=int,default=9199)
    args=p.parse_args()
    assert not args.output.exists()
    with contextlib.ExitStack() as stack:
        root=Path(stack.enter_context(tempfile.TemporaryDirectory()))
        servers=[]
        for label,port in [("A",18001),("B",18002)]:
            server=stack.enter_context(ThreadingHTTPServer(("127.0.0.1",port),Handler))
            server.label,server.calls,server.record_lock,server.root=label,0,threading.Lock(),root
            threading.Thread(target=server.serve_forever,daemon=True).start()
            stack.callback(server.shutdown)
            servers.append(server)
        rows=run(args.port,servers)
        args.output.write_text(json.dumps({"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "trials":rows,"fixture_count":sum(s.calls for s in servers)},indent=2)+"\n")
        assert all(r["status"]==200 for r in rows) and sum(r["calls"] for r in rows)>0
