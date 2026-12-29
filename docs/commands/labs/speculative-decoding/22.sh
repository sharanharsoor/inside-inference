python3 - "$RUN7/model-lab.json" <<'PY'
import json, sys
print(json.dumps(json.load(open(sys.argv[1]))["attention"]["output_projection"], indent=2))
PY
