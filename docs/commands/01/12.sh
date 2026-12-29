: "${first_id:?Run the Turn A check}" &&
curl --fail --silent --show-error --max-time 90 \
  -H 'Content-Type: application/json' \
  --output "$orders/b.json" --write-out 'HTTP %{http_code}\n' \
  --data-binary @- "$gateway/v1/responses" <<JSON &&
{
  "model": "auto",
  "input": "What order number did I mention? Reply with the order number only.",
  "previous_response_id": "$first_id",
  "store": true,
  "stream": false,
  "max_output_tokens": 128,
  "reasoning": {"effort": "none"}
}
JSON
python3 - "$orders/b.json" "$first_id" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    b = json.load(f)
if b["status"] != "completed" or not b.get("id") or b["id"] == sys.argv[2]:
    raise SystemExit("Expected a completed response with a new ID")
print(b["previous_response_id"] == sys.argv[2], b["output_text"])
print(b["usage"]["input_tokens"], b["usage"]["output_tokens"])
PY
