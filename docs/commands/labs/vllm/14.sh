if curl --noproxy '*' --fail-with-body --silent --show-error --connect-timeout 5 --max-time 120 \
  --dump-header "$ENGINE_LAB/evidence/vllm-first.headers.txt" \
  --output "$ENGINE_LAB/evidence/vllm-first.response.json" \
  --write-out 'HTTP %{http_code}\nTotal seconds: %{time_total}\n' \
  -H 'Content-Type: application/json' \
  --data-binary @- \
  http://127.0.0.1:8010/v1/chat/completions <<'JSON'
{
  "model": "lab-engine",
  "messages": [{"role": "user", "content": "Explain a queue in two sentences."}],
  "temperature": 0,
  "max_tokens": 96,
  "stream": false
}
JSON
then
  "$VLLM_PYTHON" -m json.tool "$ENGINE_LAB/evidence/vllm-first.response.json"
fi
