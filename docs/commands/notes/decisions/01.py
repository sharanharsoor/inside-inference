import json
from math import isclose, log
from pathlib import Path

rows = json.loads(Path("inference-results/phase02/d3.json").read_text())["rows"]
by_top = by_confidence = 0
for row in rows:
    answer = row["response"]
    p = list(answer["probabilities"].values())
    entropy = -sum(x * log(x) for x in p if x > 0)
    confidence = 1 - entropy / log(len(p))
    assert isclose(confidence, answer["confidence"], abs_tol=1e-12)
    by_top += max(p) >= 0.95
    by_confidence += confidence >= 0.95
print(by_top, by_confidence)
