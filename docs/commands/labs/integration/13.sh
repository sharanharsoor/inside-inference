curl --silent --show-error --max-time 90 \
  --dump-header "$PHASE9/evidence/routed.headers.txt" \
  --output "$PHASE9/evidence/routed.response.json" \
  --write-out 'HTTP %{http_code}\nTotal seconds %{time_total}\n' \
  -H 'Content-Type: application/json' \
  --data-binary @- http://127.0.0.1:9099/v1/chat/completions <<'JSON'
{
  "model": "auto",
  "messages": [{"role": "user", "content": "Reply with exactly: Local capstone connected."}],
  "stream": false,
  "max_tokens": 64,
  "temperature": 0
}
JSON

python3 -m json.tool "$PHASE9/evidence/routed.response.json"
grep -iE '^(HTTP/|x-vsr-|x-request-id:)' "$PHASE9/evidence/routed.headers.txt"
docker logs --tail 200 sr-capstone-vllm-sr-router-container 2>&1 \
  | grep -E 'routing_decision|neutral_response_decode_failed|upstream_response_decode_failed'
docker exec sr-capstone-vllm-sr-envoy-container tail -n 10 /var/log/envoy_access.log
