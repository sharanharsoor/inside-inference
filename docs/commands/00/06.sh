python3 - <<'PY'
import json
from pathlib import Path
host = json.loads(Path("lab/inference-results/phase00/host.json").read_text())
for name in ("chip", "python-version", "isolated-cli-version", "docker-version"):
    print(host[name])
PY
