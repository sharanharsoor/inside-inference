import json
from pathlib import Path

path = Path("inference-results/phase06/stream-audit.json")
groups = json.loads(path.read_text())["vllm"]["by_concurrency"]
for limit in (100, 150, 2000):
    for workers, group in groups.items():
        hits = sum(
            r["success"] and r["label"] == "red"
            and r["first_ms"] <= limit and r["total_ms"] <= 4000
            for r in group["cases"]
        )
        print(limit, workers, hits, round(hits / group["sum_wall_seconds"], 2))
