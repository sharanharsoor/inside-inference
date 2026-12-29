docker inspect --format '{{.Name}}: {{json .HostConfig.PortBindings}}' \
  sr-learning-vllm-sr-router-container sr-learning-vllm-sr-envoy-container
curl --silent --show-error --connect-timeout 10 --max-time 90 \
  --output "$SR_EVIDENCE/restored-baseline.response.json" \
  --write-out 'HTTP %{http_code}\n' \
  -H 'Content-Type: application/json' \
  --data-binary @- \
  http://127.0.0.1:8899/v1/chat/completions <<'JSON'
{
  "model": "auto",
  "messages": [{"role": "user", "content": "Reply with exactly: SR backend connected."}],
  "stream": false,
  "reasoning_effort": "none",
  "max_tokens": 128
}
JSON
"$SR_LAB_DIR/.venv/bin/python" -m json.tool "$SR_EVIDENCE/restored-baseline.response.json"
