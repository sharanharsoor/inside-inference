"$PHASE3/.venv/bin/python" - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import torch
import transformers
root = Path(os.environ["PHASE3"])
print("torch", torch.__version__, "transformers", transformers.__version__)
print("CPU teaching lane; MPS available:", torch.backends.mps.is_available())
print("Model config:", json.loads((root / "model" / "config.json").read_text()))
records = []
for path in sorted((root / "model").iterdir()):
    if path.is_file():
        digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
        records.append({"file": path.name, "bytes": path.stat().st_size, "sha256": digest})
(root / "evidence" / "artifact-manifest.json").write_text(json.dumps(records, indent=2))
print("Saved file identities. Import success does not yet prove model execution.")
PY
