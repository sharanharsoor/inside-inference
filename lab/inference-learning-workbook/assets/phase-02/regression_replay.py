"""Replay two CLI regressions from immutable revisions without changing either checkout."""
from pathlib import Path
import hashlib, json, subprocess, tempfile, sys, os, re

CASES=[
("probe","90210457d66a10b434ce4e24c961f4b0a84da172","ef6630708e67e887c50fc720b22873445ca57723",
 "test_core_status.py","test_report_router_status_uses_active_management_port"),
("apply","04befaf86c4954c98b43ef9ef0408cce857d6b78","b7f9e3584b4852011d3fabfcf0c895ec302d1919",
 "test_config_apply_local_stack.py","test_custom_endpoint_stages_each_pending_change_at_the_running_port")]
def run(repo,case):
    label,base,fixed,name,test=case
    root="src/vllm-sr"
    def git(*args):
        return subprocess.check_output(["git","-C",str(repo),*args])
    assert git("rev-parse",fixed+"^").decode().strip()==base
    fixture=git("show",f"{fixed}:{root}/tests/{name}").decode()
    # Keep stubs compatible with the older module before it introduced each symbol.
    fixture=fixture.replace("runtime_service_status.ROUTER_MANAGEMENT_PORT_PATH",
                            'getattr(runtime_service_status,"ROUTER_MANAGEMENT_PORT_PATH","unused")')
    fixture=re.sub(r'(monkeypatch.setattr\(local_stack_config, "_(?:container_ports|router_management_port)", \w+)\)',r'\1, raising=False)',fixture)
    result=dict(name=label,test=test,test_sha256=hashlib.sha256(fixture.encode()).hexdigest(),runs=[])
    for rev in (base,fixed):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["tar","-xf","-","-C",tmp],input=git("archive",rev,root,"src/semantic-router/pkg/configschema/router-config-v0.3.schema.json"),check=True)
            project=Path(tmp)/root
            (project/"tests"/name).write_text(fixture)
            env={**os.environ,"PYTHONPATH":str(project),"PYTHONDONTWRITEBYTECODE":"1","PYTEST_DISABLE_PLUGIN_AUTOLOAD":"1"}
            proc=subprocess.run([sys.executable,"-m","pytest","-q","-p","no:cacheprovider","--disable-warnings","--tb=short",f"tests/{name}::{test}"],
                                cwd=project,env=env,text=True,capture_output=True)
            lines=proc.stdout.splitlines()
            print(label,rev[:8],proc.returncode,(proc.stdout+proc.stderr)[-900:])
            result["runs"].append(dict(rev=rev,code=proc.returncode,summary=lines[-1] if lines else "no summary",
                  failures=[s.split(" - ")[0] for s in lines if s.startswith("FAILED ")],
                  assertions=[s[:140] for s in lines if s.startswith("E  ")][:4]))
    return result

if __name__=="__main__":
    dest=Path(sys.argv[3])
    assert not dest.exists()
    rows=[run(Path(path),c) for path,c in zip(sys.argv[1:3],CASES)]
    dest.write_text(json.dumps(rows,indent=2)+"\n")
    for row in rows:
        before,after=row["runs"]
        assert before["code"]==1 and before["failures"] and after["code"]==0
