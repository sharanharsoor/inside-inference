python3 - "$RUN7/model-lab.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
print(json.dumps(data["precision"], indent=2))
PY
