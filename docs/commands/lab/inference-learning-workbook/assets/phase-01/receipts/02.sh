lab_router_start retention-8081.yaml
python3 -B "$BOOK/assets/phase-01/stack_probe.py" changed.json
python3 -B "$BOOK/assets/phase-01/retention_control.py" retention-changed.json
lab_router_start retention-8080.yaml
python3 -B "$BOOK/assets/phase-01/stack_probe.py" restored.json
python3 -B "$BOOK/assets/phase-01/retention_control.py" retention-restored.json
python3 -B - <<'PY'
import json
from pathlib import Path
from urllib.request import urlopen
first = json.loads(Path("retention.json").read_text())["rows"][0]
with urlopen("http://127.0.0.1:9199/v1/responses/" + first["id"], timeout=15) as r:
    obj = json.load(r)
    result = dict(status=r.status, original=first["id"], id=obj["id"], answer=obj["output_text"])
print(result)
assert result["status"] == 200 and result["id"] == result["original"]
assert result["answer"] == first["answer"]
with open("post-restart.json", "x") as out:
    json.dump(result, out, indent=2)
PY
"$SR_CLI" stop
