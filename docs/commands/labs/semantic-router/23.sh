cat > "$SR_EVIDENCE/turn-a.request.json" <<'JSON'
{
  "model": "auto",
  "input": "Remember for this conversation: my order number is ORD-42. Reply only: Noted.",
  "store": true,
  "stream": false,
  "max_output_tokens": 128,
  "reasoning": {"effort": "none"}
}
JSON
curl --silent --show-error --connect-timeout 10 --max-time 90 --retry 0 \
  --dump-header "$SR_EVIDENCE/turn-a.headers.txt" \
  --output "$SR_EVIDENCE/turn-a.response.json" \
  --write-out 'HTTP %{http_code}\n' -H 'Content-Type: application/json' \
  --data-binary @"$SR_EVIDENCE/turn-a.request.json" \
  http://127.0.0.1:8899/v1/responses
"$SR_LAB_DIR/.venv/bin/python" -m json.tool "$SR_EVIDENCE/turn-a.response.json"
