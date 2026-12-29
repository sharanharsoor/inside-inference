curl --silent --show-error --max-time 90 \
  --dump-header "$PHASE9/evidence/direct.headers.txt" \
  --output "$PHASE9/evidence/direct.response.json" \
  --write-out 'HTTP %{http_code}\nTotal seconds %{time_total}\n' \
  -H 'Content-Type: application/json' \
  --data-binary @- http://127.0.0.1:8010/v1/chat/completions <<'JSON'
{
  "model": "lab-engine",
  "messages": [{"role": "user", "content": "Reply with exactly: Local capstone connected."}],
  "stream": false,
  "max_tokens": 64,
  "temperature": 0
}
JSON

python3 -m json.tool "$PHASE9/evidence/direct.response.json"
