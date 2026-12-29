"""Reproduce configuration staging on an isolated running Docker stack.

Requires the two source exports, private lab state, and CLI dependencies described
in receipts.md. Writes a compact report without dumping runtime credentials.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen
import yaml

ROOT = Path(os.environ["LATEST"]).resolve()
RUNTIME = Path(".vllm-sr/runtime-config.staging-lab.yaml")
RECEIPT = RUNTIME.with_suffix(".pending-activation.json")
NAME = "staging-lab-vllm-sr-router-container"
VERSION = {"parent": "04befaf86c4954c98b43ef9ef0408cce857d6b78",
           "fixed": "b7f9e3584b4852011d3fabfcf0c895ec302d1919"}
DEST = ROOT / "live-staging.json"

def cli(side, *args):
    folder = ROOT / side / "src/vllm-sr"
    assert (folder / "cli/main.py").is_file()
    return subprocess.run(
        [sys.executable, "-Bc", "from cli.main import main; main()", *args],
        env={**os.environ, "PYTHONPATH": str(folder)}, capture_output=True,
        timeout=180, text=True)

def health(port):
    try:
        with urlopen("http://127.0.0.1:%d/health" % port, timeout=4) as r:
            return r.status if json.load(r).get("status") == "healthy" else "other"
    except OSError as e:
        return type(getattr(e, "reason", e)).__name__

def state(stage):
    def inspect(field):
        return subprocess.check_output(["docker", "inspect", "--format", field, NAME],
                                       text=True).strip()
    mounts = json.loads(inspect("{{json .Mounts}}"))
    assert any(m["Destination"] == "/app/.vllm-sr" and
               Path(m["Source"]).resolve() == RUNTIME.parent.resolve() for m in mounts)
    publication = json.loads(inspect("{{json .HostConfig.PortBindings}}"))
    assert any(v == [{"HostIp":"127.0.0.1","HostPort":p}] for k,p in
               [("8081/tcp","8471"), ("8080/tcp","8470")] if (v:=publication.get(k)))
    active = cli("fixed", "status")
    record = json.loads(RECEIPT.read_text()) if RECEIPT.exists() else {}
    cfg = yaml.safe_load(RUNTIME.read_text())
    return dict(stage=stage, image=inspect("{{.Image}}"), ports=publication,
                health={str(i):health(i) for i in [8471,8470]},
                pending=bool(record), reason=record.get("reason"), origin=record.get("origin"),
                stored_port=cfg["global"]["services"]["management_api"]["port"],
                fixed_status_reports_running="Router  Running" in active.stdout + active.stderr)

def main():
    assert __debug__ and Path.cwd().resolve() == ROOT / "router"
    assert os.environ.get("VLLM_SR_STACK_NAME") == "staging-lab"
    assert os.environ.get("VLLM_SR_PORT_OFFSET") == "390"
    assert not DEST.exists()
    first=state("initial")
    assert first["health"]["8471"] == 200 and first["health"]["8470"] != 200
    assert first["stored_port"]==8081 and not first["pending"]
    data=dict(versions=VERSION, rows=[first])
    def record(row):
        print(row["stage"],row.get("exit_code"),row["stored_port"],row["pending"],row["health"],flush=True)
        data["rows"].append(row)
        DEST.write_text(json.dumps(data,indent=2)+"\n")
    for pos, side in enumerate(("parent","fixed","fixed")):
        result=cli(side,"config","apply","--config","retention-8080.yaml",
                   "--mode","replace","--endpoint","http://127.0.0.1:8471")
        row=state(side)
        combined=result.stdout+result.stderr
        row.update(exit_code=result.returncode,remote_guidance="helm upgrade" in combined,
                   pending_guidance="restart_required" in combined,
                   unchanged='"reason": "unchanged"' in combined,
                   reason_tracing="tracing configuration changed" in combined)
        record(row)
        assert row["health"]==first["health"]
        if side=="parent":
            assert result.returncode==1 and row["remote_guidance"] and not row["pending"]
            assert row["stored_port"]==8081
        else:
            assert result.returncode==0 and row["pending"]
            assert row["pending_guidance"] or (pos==2 and row["unchanged"])
            assert row["stored_port"]==8080 and row["reason"]=="restart"
    action=cli("fixed","serve","--config",str(Path("retention-8080.yaml").resolve()),
               "--gateway","extproc","--target","docker","--container-runtime","docker",
               "--minimal","--router-image","ghcr.io/vllm-project/semantic-router/vllm-sr:v0.4.0",
               "--envoy-image","envoyproxy/envoy:v1.35.3","--image-pull-policy","never")
    assert action.returncode==0, "Activation failed"
    final=state("activated")
    record(final)
    assert final["health"]["8470"] == 200 and final["health"]["8471"] != 200
    assert not final["pending"] and final["stored_port"]==8080

if __name__=="__main__":
    main()
