python3 - "$TIMING/transfer-benchmark.json" <<'PY'
import json, statistics, sys
data = json.load(open(sys.argv[1]))
for case in data["cases"]:
    n = case["prefix_length"]
    rows = [r for r in data["trials"] if r["prefix_length"] == n]
    savings = [r["recomputed"]["ready_ms"] - r["restored"]["ready_ms"] for r in rows]
    print(n, "paired savings in ms", [round(x, 2) for x in savings])
    print("median", round(statistics.median(savings), 2), "wins", sum(t > 0 for t in savings))
    print("control", case["identity_miss"]["lookup"])
    print("continuation", repr(case["six_token_check"]["decoded"]))
PY
