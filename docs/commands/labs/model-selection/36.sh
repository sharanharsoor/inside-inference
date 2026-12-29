"$SR_PY" - <<'PY'
import collections
import json
import os
from pathlib import Path
root = Path(os.environ["PHASE2"])
calls = [json.loads(line) for line in (root / "fixture-calls.jsonl").read_text().splitlines()]
print("Cumulative fixture POSTs:", dict(collections.Counter(row["backend"] for row in calls)))
for variant in ("routing", "exact-cache"):
    paths = sorted((root / "evidence").glob(f"{variant}-*.json"))
    if not paths:
        raise SystemExit(f"STOP: no evidence file for {variant}")
    rows = json.loads(paths[-1].read_text())
    selected = {row["case"]: row["body"]["choices"][0]["message"]["content"] for row in rows}
    print(variant, "identical outputs:", selected["repeat-1"] == selected["repeat-2"])
    print("Per-case backend POST counts:", {row["case"]: row["fixture_post_delta"] for row in rows})
PY
docker logs --tail 1000 sr-routing-vllm-sr-router-container 2>&1 \
  | grep -E 'cache_hit|cache_miss|exact_cache' | tail -n 30
