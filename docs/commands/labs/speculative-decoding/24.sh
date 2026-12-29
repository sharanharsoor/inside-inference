python3 -B "$WORKBOOK_DIR/assets/distributed-labs/optimization_models.py" transfer \
  > "$RUN7/transfer.json"
cat "$RUN7/transfer.json"
python3 - "$RUN7/weight-file.json" <<'PY'
import json, sys
for row in json.load(open(sys.argv[1]))["ideal_transfer"]:
    print(row)
PY
