import json
from pathlib import Path

root = Path("inference-results/phase02")
calls = json.loads((root / "routed.json").read_text())["rows"]
traces = json.loads((root / "joined.json").read_text())
by_label = {t["label"]: t for t in traces}
assert len(by_label) == len(traces) == 11
for call in calls:
    if call["label"] not in {"hash", "explicit-smol-tutor", "explicit-qwen-tutor"}:
        continue
    trace = by_label[call["label"]]
    assert trace["request_id"] in trace["access"]
    assert call["backend_completion_delta"][call["served"]] == 1
    print(call["requested"], trace["reason"], trace["port"], call["served"])
