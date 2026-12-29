python3 -B - <<'PY'
import json, os
from pathlib import Path
base, run = Path(os.environ["BASE"]), Path(os.environ["RUN"])
data = base / "lab/inference-results/phase09"
for name, old in [
    ("release", data / "codec-release.json"),
    ("later", data / "codec-target-main.json"),
    ("fields", base / "examples/capstone/fields.json"),
]:
    before = json.loads(old.read_text())["cases"]
    after = json.loads((run / (name + ".json")).read_text())["cases"]
    print(name, len(after), "cases", "same" if before == after else "different")
PY
