curl --fail --silent --show-error --max-time 15 \
  --output "$orders/read.json" --write-out 'HTTP %{http_code}\n' \
  "$gateway/v1/responses/${first_id:?Run the Turn A check}" &&
python3 - "$orders/read.json" "$first_id" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    saved = json.load(f)
print(saved["id"] == sys.argv[2], saved["output_text"])
print(saved["usage"]["input_tokens"], saved["usage"]["output_tokens"])
PY
