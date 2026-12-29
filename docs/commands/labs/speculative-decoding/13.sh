python3 - "$RUN7/model-lab.json" <<'PY'
import json, sys
attention = json.load(open(sys.argv[1]))["attention"]
for row in attention["tile_checks"]:
    print("tile", row["tile"], "steps", row["steps"], "max error", row["max_error_vs_eager"])
    for piece in row["trace"] or []:
        print("   ", piece)
PY
