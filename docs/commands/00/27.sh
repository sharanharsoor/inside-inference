python3 - <<'PY'
import json
from pathlib import Path
record = Path("lab/inference-results/phase01/hosted-summary.json")
chat = json.loads(record.read_text())["chat"]
print(chat["model"], chat["answer"])
print(chat["usage"])
PY
