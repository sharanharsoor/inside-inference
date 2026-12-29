"$HOME/Projects/learning/inference-lab/sr-from-scratch/.venv/bin/python" - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["SR_MODEL_DIR"])
names = ("config.json", "tokenizer.json", "category_mapping.json", "model.safetensors")
for name in names:
    path = root / name
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"Missing or empty required file: {name}")
    print(f"{name}: {path.stat().st_size:,} bytes")
config = json.loads((root / "config.json").read_text())
print("Architecture metadata:", json.dumps({
    name: config.get(name)
    for name in ("model_type", "architectures", "num_labels", "id2label", "classifier_pooling")
}, indent=2))
print("Category mapping:")
print(json.dumps(json.loads((root / "category_mapping.json").read_text()), indent=2))
PY
