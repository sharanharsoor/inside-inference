HF_HUB_OFFLINE=1 "$PY3" -B "$LAB7/cached_draft.py" \
  --phase3 "$PHASE3" --reference "$RUN7/model-lab.json" --out "$RUN7"
python3 - "$RUN7/cached-draft.json" <<'PY'
import json, sys
for case in json.load(open(sys.argv[1]))["cases"]:
    print(case["prompt"])
    for index, row in enumerate(case["trials"][0]["draft"]["trace"], 1):
        if row["draft"]:
            print("call", index, "before", row["before"], "fresh", row["fresh"],
                  "temporary", row["tentative"], "discarded", row["discarded"],
                  "remaining", row["after"])
    print("paired savings in ms", [round(t["paired_savings_ms"], 2) for t in case["trials"]])
PY
