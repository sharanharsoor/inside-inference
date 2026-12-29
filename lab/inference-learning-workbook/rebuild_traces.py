"""Re-derive scheduler and distributed reports offline, using temporary copies."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile

if sys.version_info < (3,10):
    raise SystemExit("Use Python 3.10 or later for zip(strict=True).")
book=Path(__file__).resolve().parent
results=book.parent/"inference-results"

def invoke(phase,name,*args):
    tool=book/"assets"/("phase-"+phase)/name
    return subprocess.check_output([sys.executable,"-B",str(tool),*args],text=True)

def compare(original,recomputed):
    if json.loads(original.read_text())!=json.loads(recomputed):
        raise ValueError(f"Result differs from {original.name}")

with tempfile.TemporaryDirectory() as scratch:
    for lab in ("mac3-online","mac3-control","pressure"):
        original=results/"phase06"/lab
        root=Path(scratch)/lab
        shutil.copytree(original,root)
        report,tool=("pressure-summary.json","check_pressure.py") if lab=="pressure" else ("scheduler-trace.json","scheduler_trace.py")
        (root/report).unlink()
        invoke("06",tool,"--run",root)
        compare(original/report,(root/report).read_text())
        print("Rebuilt and matched",lab,report)
    saved=results/"phase08"
    compare(saved/"summary.json",invoke("08","check_evidence.py",saved))
    print("Rebuilt and matched Phase 8 routing and scaling report")
    for phase,test in [("01","test_redis_lab_offline.py"),("07","test_verification.py")]:
        invoke(phase,test)
        print("Passed",test)
