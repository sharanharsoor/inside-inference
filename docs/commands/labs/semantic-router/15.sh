cat > "$SR_EVIDENCE/chat.request.json" <<'JSON'
{
  "model": "auto",
  "messages": [{"role": "user", "content": "Reply with exactly: SR backend connected."}],
  "stream": false,
  "reasoning_effort": "none",
  "max_tokens": 128
}
JSON

curl --silent --show-error --connect-timeout 10 --max-time 90 --retry 0 \
  --dump-header "$SR_EVIDENCE/chat.headers.txt" \
  --output "$SR_EVIDENCE/chat.response.json" \
  --write-out 'HTTP %{http_code}\nTotal seconds %{time_total}\n' \
  -H 'Content-Type: application/json' \
  --data-binary @"$SR_EVIDENCE/chat.request.json" \
  http://127.0.0.1:8899/v1/chat/completions

"$SR_LAB_DIR/.venv/bin/python" -m json.tool "$SR_EVIDENCE/chat.response.json"
grep -iE '^(HTTP/|x-vsr-|x-request-id:)' "$SR_EVIDENCE/chat.headers.txt"
