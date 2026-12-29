"""Observe the deep-lab stack and record only public endpoint and version data."""
import json, sys, re, subprocess, os, datetime
from pathlib import Path
from http.client import HTTPConnection

assert os.environ["VLLM_SR_STACK_NAME"]=="deep-lab" and os.environ["VLLM_SR_PORT_OFFSET"]=="300"
def command(*cmd):
    return subprocess.run(cmd,text=True,capture_output=True,timeout=35)
def probe(port,uri):
    c=HTTPConnection("127.0.0.1",port,timeout=4)
    try:
        c.request("GET",uri)
        r=c.getresponse()
        body=r.read().decode()
        return dict(status=r.status,observed=json.loads(body) if uri=="/health" else sum(x.startswith("# HELP ") for x in body.splitlines()))
    except OSError as e:
        return dict(error=type(e).__name__)
    finally: c.close()

def main():
    cli=os.environ["SR_CLI"]
    p=Path(sys.argv[1])
    assert not p.exists()
    result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cli=command(cli,"--version").stdout.strip(),containers={})
    for suffix in ["router-container","envoy-container","redis"]:
        name="deep-lab-vllm-sr-"+suffix
        fmt='{{.Image}} {{json .HostConfig.PortBindings}}'
        row=command("docker","inspect","--format",fmt,name).stdout.strip()
        digest,ports=row.split(" ",1)
        result["containers"][suffix]=dict(image=digest,published=json.loads(ports))
    out=command(cli,"status","router")
    result["status"]=[s.strip() for s in out.stdout.splitlines() if s.strip().startswith(("State ","Router "))]
    result["health"]={port:probe(port,"/health") for port in [8380,8381]}
    result["metrics"]=probe(9490,"/metrics")
    print(result["status"],result["health"],result["metrics"])
    p.write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__": main()
