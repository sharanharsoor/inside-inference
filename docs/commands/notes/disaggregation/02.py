import json
from pathlib import Path
from statistics import median

data = json.loads(Path("inference-results/phase05-transfer/transfer-benchmark.json").read_text())
for size in (4, 32, 128, 512):
    rows = [r for r in data["trials"] if r["prefix_length"] == size]
    gains = [r["recomputed"]["ready_ms"] - r["restored"]["ready_ms"] for r in rows]
    print(size, round(median(gains), 2), sum(g > 0 for g in gains))
