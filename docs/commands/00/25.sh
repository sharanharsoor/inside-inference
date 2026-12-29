curl --include --silent --show-error --max-time 90 \
  --write-out '\nTotal seconds %{time_total}\n' \
  -H 'Content-Type: application/json' --data-binary @- \
  http://127.0.0.1:8899/v1/chat/completions <<'JSON'
{
  "model": "auto",
  "messages": [{"role": "user", "content": "Reply with exactly: SR backend connected."}],
  "stream": false,
  "reasoning_effort": "none",
  "max_tokens": 128
}
JSON
