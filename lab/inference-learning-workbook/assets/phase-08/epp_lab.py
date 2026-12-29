"""Run the stock llm-d router and Envoy against two isolated simulator processes."""
import argparse
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import tempfile
import time

assets=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("bin", type=Path)
parser.add_argument("output",type=Path)
mode=parser.add_mutually_exclusive_group()
mode.add_argument("--prefix", action="store_true")
mode.add_argument("--watch", action="store_true")
args=parser.parse_args()
config="epp_prefix.yaml" if args.prefix else "epp.yaml"
if args.watch:
    config="epp_live.yaml"
images={"client":"python:3.11-slim",
        "epp":"ghcr.io/llm-d/llm-d-router-endpoint-picker:v1.0.0",
        "proxy":"envoyproxy/envoy:v1.35.3"}
tag="epp8-"+secrets.token_hex(6)
created={}
volumes=[]
evidence={"scope":"Stock llm-d EPP with file discovery, Envoy and two simulated engines. No Kubernetes or GPU.",
          "images":{},"network":"isolated, shared loopback only","delay_ms":650,
          "scrape_ms":50,"cleaned_up":False}


def docker(*cmd,body=None,timeout=25):
    result=subprocess.run(["docker",*cmd],input=body,text=True,capture_output=True,timeout=timeout)
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:] or result.stdout[-2000:])
    return result.stdout.strip()


def start(key,opts,files,command):
    network="none" if key=="client" else "container:"+created["client"]
    cid=docker("create","--pull","never","--name",tag+"-"+key,"--network",network,
               "--security-opt","no-new-privileges","--cap-drop","ALL",
               "--memory=384m","--cpus=1",*opts,images[key],*command)
    created[key]=cid
    for f in files:
        docker("cp",str(f),cid+":/"+f.name)
    docker("start",cid)
    print("Started",key,flush=True)


def logs(key):
    p=subprocess.run(["docker","logs","--tail","600",created[key]],text=True,
                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=8)
    return p.stdout.splitlines()


def exercise():
    for key,img in images.items():
        arch,ident=docker("image","inspect","--format","{{.Os}}/{{.Architecture}} {{.Id}}",img).split()
        if arch!="linux/arm64":
            raise RuntimeError("Expected Linux ARM64 for "+key)
        if key=="epp" and ident.split(":")[-1] not in (
             "024188e998f516879f68532016ca24fabca00afbdcc2af9a61b17634e197df2c",
             "97de872e77bd0259f533b37836a789809327c4540d6bdbb11929d4731062eb43",
             "ebc45665233bdb9bd31b0823eccd3bb3b7b9dfa1a516b23389411d716dff590c"):
            raise RuntimeError("EPP image identity differs from the recorded release")
        evidence["images"][key]={"image":img,"arch":arch,"id":ident}
    c_opts=["--user","10001:10001"]
    e_opts=[]
    if args.watch:
        # One temporary volume in the isolated lab. No host filesystem mounts.
        vol=tag+"-discovery"
        if docker("volume","ls","-q","--filter","name="+vol):
            raise RuntimeError("Volume already exists")
        volumes.append(docker("volume","create",vol))
        c_opts.extend(["--volume",vol+":/discovery"])
        e_opts.extend(["--volume",vol+":/discovery:ro"])
    start("client",c_opts,[args.bin/"simulator-linux"],["sleep","150"])
    if args.watch:
        # Only the synthetic addresses are shared. The picker mounts them read-only.
        shared=Path(tmp)/"endpoints.json"
        shared.write_bytes((assets/"endpoints.json").read_bytes())
        shared.chmod(0o666)
        docker("cp",str(shared),created["client"]+":/discovery/endpoints.json")
    specs=json.loads((assets/"endpoints.json").read_text())["endpoints"]
    extra=[]
    if args.prefix:
        extra=["--enable-kvcache","--block-size=64","--kv-cache-size=2","--hash-seed=42"]
        evidence["simulated_cache"]={"blocks":2,"block_tokens":64,"seed":42}
    for ep in specs:
        docker("exec","-d","-e","POD_NAME="+ep["name"],"-e","POD_IP="+ep["address"],created["client"],
               "/simulator-linux","--port="+ep["port"],"--mode=echo","--model=phase8-synthetic-workbook-only",
               "--time-to-first-token=650ms","--max-num-seqs=1","--enable-request-id-headers","--zmq-endpoint=",*extra)
    start("epp",e_opts,[assets/config,assets/"endpoints.json"],
          ["--config-file=/"+config,"--pool-name=pair","--pool-namespace=lab","--secure-serving=false",
           "--emit-endpoint-scores","--refresh-metrics-interval=50ms","--v=4"])
    start("proxy",["--entrypoint","/usr/local/bin/envoy","--user","10001:10001"],[assets/"proxy.yaml"],
          ["-c","/proxy.yaml","--concurrency","1","--log-level","warning"])
    time.sleep(2)
    for key,cid in created.items():
        if docker("inspect","--format","{{.State.Running}}",cid)!="true":
            raise RuntimeError("Stopped "+key)
    def process():
        return docker("inspect","--format","{{.State.StartedAt}} {{.RestartCount}} {{.State.Running}}",created["epp"])
    if args.watch:
        evidence["picker_before"]=process()
    client_options=["--watch"] if args.watch else []
    evidence.update(json.loads(docker("exec","-i",created["client"],"python","-",*client_options,
                               body=(assets/("epp_prefix_clients.py" if args.prefix else "epp_clients.py")).read_text(),timeout=45)))
    # The access logger can flush several completed requests in one batch.
    expected=4 if args.prefix or args.watch else 5
    if args.watch:
        evidence["picker_after"]=process()
        evidence["file_events"]=[s for s in logs("epp") if "watching endpoints file" in s or
                                 "endpoints file changed" in s or "failed to reload endpoints" in s]
    deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        evidence["proxy"]=[json.loads(s) for s in logs("proxy") if s.startswith("{") and "request_id" in s]
        if len(evidence["proxy"])>=expected:
            break
        time.sleep(.5)
    if len(evidence["proxy"])!=expected:
        raise RuntimeError("Incomplete proxy access trace")
    evidence["picker_log"]=[s for s in logs("epp") if "Candidate pods for picking" in s or
                              "file-discovery mode" in s or "Running picker plugin" in s]
    print("Measured",len(evidence["runs"]),"trials",flush=True)
    print(evidence["proxy"],flush=True)


def interrupt(*_):
    raise InterruptedError("Lab interrupted")


signal.signal(signal.SIGTERM,interrupt)
with tempfile.TemporaryDirectory() as tmp:
    os.environ.pop("DOCKER_CONTEXT",None)
    os.environ.update(DOCKER_CONFIG=tmp,DOCKER_HOST="unix:///var/run/docker.sock")
    try:
        exercise()
    except BaseException:
        for key in created:
            print(key,*logs(key)[-20:],sep="\n")
        raise
    finally:
        for cid in reversed(list(created.values())):
            docker("rm","-f","-v",cid)
        for volume in volumes:
            docker("volume","rm",volume)
            assert not docker("volume","ls","-q","--filter","name="+volume)
        assert not docker("ps","-aq","--filter","name="+tag)
        evidence["cleaned_up"]=True
        print("Removed isolated containers",flush=True)
    args.output.write_text(json.dumps(evidence,indent=2)+"\n")
