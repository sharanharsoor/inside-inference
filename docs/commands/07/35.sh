"$py" -B "$LAB7/cached_draft.py" --phase3 "$PHASE3" \
  --reference "$RUN7/model-lab.json" --out "$RUN7"
"$py" -B - "$RUN7/cached-draft.json" <<'PY'
from pathlib import Path
import json, sys
from statistics import median
for c in json.loads(Path(sys.argv[1]).read_text())["cases"]:
    print(c["prompt"])
    print("Median paired saving in ms", median(t["paired_savings_ms"] for t in c["trials"]))
    for i, row in enumerate(c["trials"][0]["draft"]["trace"], 1):
        if row["draft"]:
            print(i, row["before"], "+", row["fresh"], "-", row["discarded"], "=", row["after"])
PY
