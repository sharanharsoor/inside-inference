"""Run a disposable, local Kind lab with tightly scoped cleanup and a fresh kubeconfig."""
import argparse
import json
import os
import re
import secrets
import select
import signal
import subprocess as sp
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

ASSETS = Path(__file__).resolve().parent
NODE = 'kindest/node@sha256:a1ed56cfb0e7b93589bdf97c8cd566405a265939e3620fc4f5de89adff580ae5'
PYTHON = 'python:3.11-slim'
NS = 'inference-bridge'
NAME = 'p8-' + secrets.token_hex(5)
IMAGE = 'local/phase8-sim:' + NAME
CTX = 'kind-' + NAME
parser = argparse.ArgumentParser()
parser.add_argument('binary_directory', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--autoscale', action='store_true', help='Run the isolated HPA exercise')
args = parser.parse_args()
BIN = args.binary_directory.resolve()
data = {'kind_cluster': NAME, 'node_image': NODE, 'image': IMAGE, 'cleaned_up': False}


def save(stage, result):
    print(stage, json.dumps(result), flush=True)
    data[stage] = result
    args.output.write_text(json.dumps(data, indent=2) + '\n')


def run(*cmd, body=None, timeout=180):
    return sp.run(cmd, input=body, stdout=sp.PIPE, text=True,
                  check=True, timeout=timeout).stdout.strip()


def k(*args, body=None):
    return run(*kc, '-n', NS, *args, body=body)


def wait_for(action, expected, seconds=50):
    deadline = time.monotonic()+seconds
    while True:
        value = action()
        if expected(value):
            return value
        if time.monotonic() > deadline:
            raise RuntimeError(f'Condition timed out, last value {value}')
        time.sleep(.5)


def endpoints(svc):
    result = json.loads(k('get','endpointslices','-l',f'kubernetes.io/service-name={svc}','-o','json'))
    return sorted(e['targetRef']['name'] for item in result['items'] for e in item.get('endpoints',[]) or []
                  if e['conditions'].get('ready') and not e['conditions'].get('terminating'))


def pods(name):
    obj = json.loads(k('get','pods','-l',f'app={name}','-o','json'))
    return sorted([dict(name=p['metadata']['name'], uid=p['metadata']['uid'],
                        image=p['status']['containerStatuses'][0]['imageID'])
                   for p in obj['items'] if not p['metadata'].get('deletionTimestamp')],key=lambda x:x['name'])


def bridge_request():
    script = """
import json, urllib.request
try:
    with urllib.request.urlopen('http://inference-bridge/',timeout=3) as resp:
        print(json.dumps(dict(status=resp.status,pod=json.load(resp)['pod'])))
except OSError as exc:
    print(json.dumps(dict(status=0,error=type(exc).__name__)))
"""
    return json.loads(k('exec','deploy/inference-bridge','--','python','-c',script))


def tunnel():
    proc = sp.Popen([*kc, '-n', NS, 'port-forward', '--address=127.0.0.1',
                     'service/inference-bridge', ':80'],stdout=sp.PIPE,text=True)
    try:
        if not select.select([proc.stdout],[],[],20)[0]:
            raise TimeoutError('No port-forward')
        line = proc.stdout.readline()
        port = re.search('127[.]0[.]0[.]1:([0-9]+)',line)[1]
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return [json.load(direct.open('http://127.0.0.1:'+port+'/',timeout=4))['pod'] for _ in range(3)]
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def sample(label, count):
    # The in-cluster client opens a fresh TCP connection for every request.
    script = """
import json, sys, urllib.request
rows=[]
for i in range(int(sys.argv[2])):
    rid=sys.argv[1]+str(i+1)
    msg='one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen '+rid
    body=json.dumps(dict(prompt=msg,model='phase8-synthetic-workbook-only',max_tokens=32)).encode()
    req=urllib.request.Request('http://replica:8000/v1/completions',data=body,
        headers={'Content-Type':'application/json','X-Request-ID':rid})
    with urllib.request.urlopen(req,timeout=6) as r:
        obj=json.load(r)
        assert r.status==200 and obj['choices'][0]['text']==msg and r.headers['X-Request-ID']==rid
        rows.append(dict(id=rid,pod=r.headers['X-Inference-Pod'],echo=True,status=r.status))
print(json.dumps(rows))
"""
    results = json.loads(k('exec','deploy/inference-bridge','--','python','-c',script,label,str(count)))
    save(label, results)
    return results


def collect_metrics(label):
    # Resolve the simulator Pods from the isolated test namespace.
    pods = json.loads(k("get", "pods", "-l", "app=replica", "-o", "json"))
    addresses = {p["metadata"]["name"]: p["status"]["podIP"] for p in pods["items"]
                 if not p["metadata"].get("deletionTimestamp")}
    script = """
import json, sys, urllib.request
out = {}
for pod, ip in json.loads(sys.argv[1]).items():
    with urllib.request.urlopen("http://"+ip+":8000/metrics", timeout=5) as resp:
        lines = resp.read().decode().splitlines()
    out[pod] = {s.split("{")[0]: float(s.split()[-1]) for s in lines if
                s.startswith(("vllm:prefix_cache_", "vllm:num_requests_"))}
print(json.dumps(out))
"""
    save(label, json.loads(k("exec", "deploy/inference-bridge", "--", "python", "-c", script,
                             json.dumps(addresses))))


def rollout(name):
    k('rollout','status','deploy/'+name,'--timeout=110s')


def load_image(image):
    archive = tmp/(image.replace('/','_')+'.tar')
    try:
        run('docker','image','save','--platform=linux/arm64','-o',str(archive),image)
        run(kind,'load','image-archive','--name',NAME,str(archive))
    except sp.CalledProcessError:
        run(kind,'load','docker-image','--name',NAME,image)


def experiment():
    run(kind,'create','cluster','--name',NAME,'--kubeconfig',config,'--image',NODE,
        '--wait','145s',timeout=260)
    assert run(kubectl,'--kubeconfig',config,'config','current-context')==CTX
    node = json.loads(run(*kc,'get','node','-o','json'))['items'][0]
    assert node['metadata']['name']==NAME+'-control-plane'
    assert node['status']['nodeInfo']['architecture']=='arm64'
    save('node', {x:node['status']['nodeInfo'][x] for x in ('kubeletVersion','architecture','operatingSystem')})
    run(*kc,'create','namespace',NS)
    load_image(PYTHON)
    load_image(IMAGE)
    k('apply','--dry-run=server','-k',str(ASSETS/'base'))
    k('apply','-k',str(ASSETS/'base'))
    rollout('inference-bridge')
    base=wait_for(lambda:endpoints('inference-bridge'),lambda r:len(r)==2)
    save('bridge',pods('inference-bridge'))
    if args.autoscale:
        import queue_lab
        queue_lab.exercise(sys.modules[__name__])
        return
    save('one_tunnel',tunnel())
    healthy=wait_for(bridge_request,lambda r:r['status']==200)
    assert healthy['pod'] in base
    save('healthy',healthy)
    k('apply','-k',str(ASSETS/'broken'))
    wait_for(lambda:endpoints('inference-bridge'),lambda r:len(r)==0)
    failed=wait_for(bridge_request,lambda r:r['status']==0)
    save('broken',dict(request=failed,ready_endpoints=endpoints('inference-bridge'),
                       unchanged_pods=pods('inference-bridge')==data['bridge']))
    k('apply','-k',str(ASSETS/'base'))
    wait_for(lambda:endpoints('inference-bridge'),lambda r:r==base)
    save('repaired',wait_for(bridge_request,lambda r:r['status']==200))
    spec=(ASSETS/'sim.yaml').read_text().replace('LOCAL_SIM_IMAGE',IMAGE)
    k('apply','-f','-',body=spec)
    rollout('replica')
    wait_for(lambda:endpoints('replica'),lambda r:len(r)==1)
    save('initial_sim',pods('replica'))
    sample('solo',1)
    k('scale','deploy/replica','--replicas=2')
    rollout('replica')
    ready=wait_for(lambda:endpoints('replica'),lambda r:len(r)==2)
    save('pool',pods('replica'))
    rows=sample('pair',10)
    assert all(r['pod'] in ready for r in rows)
    save('distinct_backends',len(set(r['pod'] for r in rows)))
    collect_metrics('metrics_after_pair')
    save('pause_seconds',5)
    time.sleep(5)
    settled=sample('settled',10)
    assert all(row['pod'] in ready for row in settled)
    collect_metrics('metrics_after_settled')
    k('delete','pod',ready[0],'--wait=false')
    after=wait_for(lambda:endpoints('replica'),lambda r:ready[0] not in r and len(r)>=1)
    save('during_replacement',after)
    try:
        sample('during',1)
    except sp.CalledProcessError as exc:
        save('during', {'request_failed': True, 'command_exit': exc.returncode})
    wait_for(lambda:endpoints('replica'),lambda r:ready[0] not in r and len(r)==2)
    save('replaced',pods('replica'))
    sample('healed',1)
    k('rollout','restart','deploy/replica')
    rollout('replica')
    changed=wait_for(lambda:endpoints('replica'),
                     lambda r:len(r)==2 and not set(r)&set(x['name'] for x in data['replaced']))
    save('rolled',pods('replica'))
    time.sleep(2)
    assert sample('afterrollout',1)[0]['pod'] in changed


def terminate(_signum,_frame):
    raise InterruptedError('Lab interrupted')


signal.signal(signal.SIGTERM,terminate)
with tempfile.TemporaryDirectory(dir=BIN.parent,prefix=NAME+'-') as work:
    tmp=Path(work)
    config=str(tmp/'config')
    (tmp/'docker').mkdir()
    os.environ.pop('DOCKER_CONTEXT',None)
    os.environ.update(KUBECONFIG=config,KIND_EXPERIMENTAL_PROVIDER='docker',
                      DOCKER_HOST='unix:///var/run/docker.sock', DOCKER_CONFIG=str(tmp/'docker'))
    kind=str(BIN/'kind')
    kubectl=str(BIN/'kubectl')
    kc=[kubectl,'--kubeconfig',config,'--context',CTX,'--cache-dir',str(tmp/'cache')]
    save('kind',run(kind,'version'))
    save('kubectl',run(kubectl,'version','--client'))
    assert not run('docker', 'ps', '-aq', '--filter', 'label=io.x-k8s.kind.cluster='+NAME)
    assert not run('docker', 'image', 'ls', '-q', IMAGE)
    for image in (NODE,PYTHON):
        arch=run('docker','image','inspect','--format','{{.Os}}/{{.Architecture}}',image)
        if arch!='linux/arm64':
            raise RuntimeError('Expected Linux ARM64 image '+image)
    pack=tmp/'simulator.tar'
    with tarfile.open(pack,mode='w') as f:
        names = ['simulator-linux']
        if args.autoscale:
            names.append('queue-adapter-linux')
        for name in names:
            binary = BIN / name
            header = tarfile.TarInfo(name)
            header.size = binary.stat().st_size
            header.mode = 0o755
            with binary.open('rb') as stream:
                f.addfile(header, stream)
    save('image_digest',run('docker','image','import','--platform=linux/arm64',str(pack),IMAGE))
    try:
        experiment()
    except BaseException:
        if Path(config).is_file():
            if args.autoscale:
                for extra in [('logs','deploy/queue-adapter','--tail=20'),('describe','hpa','queue-lab')]:
                    try:
                        print(k(*extra)[-2300:])
                    except sp.CalledProcessError:
                        pass
            for command in [('get','pods'),('get','events','--sort-by=.metadata.creationTimestamp'),
                            ('logs','deploy/replica','--tail=20')]:
                try:
                    print(k(*command)[-2500:])
                except sp.CalledProcessError:
                    pass
        raise
    finally:
        run(kind,'delete','cluster','--name',NAME,'--kubeconfig',config)
        run('docker','image','rm',IMAGE)
        assert not run('docker','ps','-aq','--filter','label=io.x-k8s.kind.cluster='+NAME)
        save('cleaned_up',True)
