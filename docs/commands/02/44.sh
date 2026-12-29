curl -fsS --max-time 90 \
  -H 'Content-Type: application/json' \
  -D "$ROUTING_LAB/one.headers" -o "$ROUTING_LAB/one.json" \
  --data-binary @- http://127.0.0.1:9199/v1/chat/completions <<'JSON'
{
  "model": "auto",
  "messages": [{"role":"user","content":"What is 65 minus 27? Reply with only a number."}],
  "stream": false, "temperature": 0, "max_tokens": 32
}
JSON

grep -Ei '^(HTTP/|x-vsr-(response-path|selected-(model|decision)):)' \
  "$ROUTING_LAB/one.headers"
python3 - "$ROUTING_LAB/one.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    reply = json.load(f)
print(reply["model"], reply["choices"][0]["message"]["content"])
PY
